"""Stage 2 tests: Phase 3 additive tables, repository helpers, cache safety, and DB protection."""
from __future__ import annotations

from pathlib import Path
import shutil
import sqlite3

import pytest
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.database import repository
from app.models.database_models import (
    Base,
    TranscriptProcessingRun,
    TranscriptProcessingStatus,
    TranscriptSegmentEmbedding,
    TranscriptSourceType,
    TranscriptSummary,
    TranscriptSummaryStatus,
)
from app.services.youtube_service import VideoMetadata


def _sqlite_session(db_path: Path, *, foreign_keys: bool = True):
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _set_fk(dbapi_conn, _rec):
        cursor = dbapi_conn.cursor()
        cursor.execute(f"PRAGMA foreign_keys={'ON' if foreign_keys else 'OFF'}")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return engine, SessionLocal


def _seed_transcript(db, vid: str, texts: list[str]):
    meta = VideoMetadata(
        video_id=vid,
        title=f"Podcast {vid}",
        channel_title="PodChannel",
        channel_id=f"ch_{vid}",
        description="desc",
        published_at=None,
        thumbnail_url=None,
        view_count=100,
        like_count=10,
        comment_count=0,
        comments_disabled=False,
    )
    video = repository.get_or_create_video(db, meta, f"https://www.youtube.com/watch?v={vid}")
    segs_payload = [
        {
            "segment_index": idx,
            "start_seconds": float(idx * 10),
            "end_seconds": float(idx * 10 + 9),
            "text": txt,
        }
        for idx, txt in enumerate(texts)
    ]
    transcript, segments = repository.create_transcript_with_segments(
        db,
        video,
        source_type=TranscriptSourceType.UPLOADED_SRT,
        raw_content="\n".join(texts),
        segments=segs_payload,
        language="en",
        timestamp_available=True,
    )
    db.flush()
    return video, transcript, segments


def test_additive_tables_created_and_existing_tables_preserved(tmp_path):
    engine, _ = _sqlite_session(tmp_path / "schema.db")
    try:
        insp = inspect(engine)
        tables = set(insp.get_table_names())
        assert {
            "videos",
            "comments",
            "comment_analyses",
            "analysis_results",
            "transcripts",
            "video_transcript_preferences",
            "transcript_segments",
            "podcast_topics",
            "topic_segment_links",
            "comment_transcript_matches",
            "module_a_runs",
            "transcript_segment_embeddings",
            "transcript_summaries",
            "transcript_processing_runs",
        }.issubset(tables)

        emb_cols = {c["name"] for c in insp.get_columns("transcript_segment_embeddings")}
        assert {
            "id",
            "transcript_id",
            "segment_id",
            "model_name",
            "model_revision",
            "text_hash",
            "embedding_dim",
            "vector_blob",
            "created_at",
        }.issubset(emb_cols)

        sum_cols = {c["name"] for c in insp.get_columns("transcript_summaries")}
        assert {
            "id",
            "transcript_id",
            "summary_version",
            "content_hash",
            "model_name",
            "prompt_version",
            "status",
            "summary_text",
            "key_points_json",
            "chunk_summaries_json",
            "token_usage_json",
            "error_message",
            "is_force_reprocessed",
            "created_at",
            "updated_at",
        }.issubset(sum_cols)

        run_cols = {c["name"] for c in insp.get_columns("transcript_processing_runs")}
        assert {
            "id",
            "transcript_id",
            "status",
            "content_hash",
            "algorithm_version",
            "config_snapshot_json",
            "topic_count",
            "topics_status",
            "summary_status",
            "warnings_json",
            "error_message",
            "force_reprocess",
            "started_at",
            "completed_at",
        }.issubset(run_cols)
    finally:
        engine.dispose()


def test_embedding_storage_ownership_and_strict_cache_invalidation(tmp_path):
    engine, SessionLocal = _sqlite_session(tmp_path / "emb.db", foreign_keys=True)
    try:
        with SessionLocal() as db:
            _, t1, segs1 = _seed_transcript(db, "emb11111111", ["Segment one", "Segment two"])
            _, t2, segs2 = _seed_transcript(db, "emb22222222", ["Other video segment"])
            db.commit()

            vec0 = [0.1 * (i % 5) for i in range(384)]
            vec1 = [0.2 * (i % 3) for i in range(384)]
            hashes = {segs1[0].id: "hash_a", segs1[1].id: "hash_b"}

            saved = repository.upsert_transcript_segment_embeddings(
                db,
                t1.id,
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="rev-abc123",
                embedding_dim=384,
                items=[
                    {"segment_id": segs1[0].id, "text_hash": "hash_a", "vector": vec0},
                    {"segment_id": segs1[1].id, "text_hash": "hash_b", "vector": vec1},
                ],
            )
            db.commit()
            assert len(saved) == 2
            decoded0 = repository.deserialize_embedding_vector(saved[0].vector_blob, 384)
            assert decoded0 == pytest.approx(vec0, abs=1e-6)

            # Exact match cache hit
            assert (
                repository.is_embedding_cache_valid(
                    db,
                    t1.id,
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_revision="rev-abc123",
                    embedding_dim=384,
                    expected_hashes=hashes,
                )
                is True
            )

            # Changed text hash invalidates cache
            assert (
                repository.is_embedding_cache_valid(
                    db,
                    t1.id,
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_revision="rev-abc123",
                    embedding_dim=384,
                    expected_hashes={segs1[0].id: "hash_a", segs1[1].id: "CHANGED"},
                )
                is False
            )

            # Changed model revision invalidates cache
            assert (
                repository.is_embedding_cache_valid(
                    db,
                    t1.id,
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_revision="rev-NEW999",
                    embedding_dim=384,
                    expected_hashes=hashes,
                )
                is False
            )

            # Changed model name or dimensions invalidates cache
            assert (
                repository.is_embedding_cache_valid(
                    db,
                    t1.id,
                    model_name="other-model",
                    model_revision="rev-abc123",
                    embedding_dim=384,
                    expected_hashes=hashes,
                )
                is False
            )
            assert (
                repository.is_embedding_cache_valid(
                    db,
                    t1.id,
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_revision="rev-abc123",
                    embedding_dim=768,
                    expected_hashes=hashes,
                )
                is False
            )

            # Cross-transcript segment ownership rejected cleanly without writing partial rows
            with pytest.raises(ValueError, match="does not belong to transcript"):
                repository.upsert_transcript_segment_embeddings(
                    db,
                    t1.id,
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_revision="rev-NEW999",
                    embedding_dim=384,
                    items=[
                        {"segment_id": segs1[0].id, "text_hash": "hash_a", "vector": vec0},
                        {"segment_id": segs2[0].id, "text_hash": "hash_c", "vector": vec0},
                    ],
                )
            assert (
                db.query(TranscriptSegmentEmbedding)
                .filter_by(model_revision="rev-NEW999")
                .count()
                == 0
            )

            # Non-finite vector values rejected
            bad_vec = list(vec0)
            bad_vec[10] = float("nan")
            with pytest.raises(ValueError, match="non-finite"):
                repository.upsert_transcript_segment_embeddings(
                    db,
                    t1.id,
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_revision="rev-abc123",
                    embedding_dim=384,
                    items=[{"segment_id": segs1[0].id, "text_hash": "hash_a", "vector": bad_vec}],
                )
    finally:
        engine.dispose()


def test_summary_history_checkpoints_and_force_reprocessing(tmp_path):
    engine, SessionLocal = _sqlite_session(tmp_path / "sum.db", foreign_keys=True)
    try:
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "sum11111111", ["Intro line", "Main point"])
            db.commit()

            # 1. Start IN_PROGRESS summary and save partial chunk checkpoint
            s1 = repository.create_transcript_summary_record(
                db,
                t1.id,
                content_hash="chash_1",
                model_name="openai/gpt-oss-120b",
                prompt_version="v1",
                status=TranscriptSummaryStatus.IN_PROGRESS,
                chunk_summaries=[{"chunk": 0, "summary": "Intro covered."}],
            )
            db.commit()
            assert s1.summary_version == 1

            resumable = repository.get_resumable_in_progress_summary(
                db,
                t1.id,
                content_hash="chash_1",
                model_name="openai/gpt-oss-120b",
                prompt_version="v1",
            )
            assert resumable is not None and resumable.id == s1.id

            # 2. Finalize checkpoint to COMPLETED
            repository.update_transcript_summary_progress(
                db,
                resumable,
                status=TranscriptSummaryStatus.COMPLETED,
                summary_text="Episode summary v1 grounded in transcript.",
                key_points=[{"point": "Main point", "supporting_segment_indices": [1]}],
                token_usage={"input_tokens": 500, "output_tokens": 120},
            )
            db.commit()

            # Completed historical record cannot be silently overwritten
            with pytest.raises(ValueError, match="immutable"):
                repository.update_transcript_summary_progress(
                    db, s1, summary_text="Overwritten"
                )

            # 3. Force reprocess creates v2 while preserving completed v1
            s2 = repository.create_transcript_summary_record(
                db,
                t1.id,
                content_hash="chash_1",
                model_name="openai/gpt-oss-120b",
                prompt_version="v1",
                status=TranscriptSummaryStatus.COMPLETED,
                summary_text="Episode summary v2 after force reprocess.",
                is_force_reprocessed=True,
            )
            db.commit()
            assert s2.summary_version == 2

            history = repository.list_transcript_summaries(db, t1.id)
            assert [h.summary_version for h in history] == [2, 1]
            assert history[1].summary_text == "Episode summary v1 grounded in transcript."
            latest = repository.get_latest_completed_summary(
                db,
                t1.id,
                content_hash="chash_1",
                model_name="openai/gpt-oss-120b",
                prompt_version="v1",
            )
            assert latest is not None and latest.summary_version == 2
    finally:
        engine.dispose()


def test_processing_run_tracking_duplicate_prevention_and_independence(tmp_path):
    engine, SessionLocal = _sqlite_session(tmp_path / "run.db", foreign_keys=True)
    try:
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "run11111111", ["Host introduces AI topic."])
            db.commit()

            # Works cleanly with zero analysis_results rows in DB
            run1 = repository.create_transcript_processing_run(
                db,
                t1.id,
                content_hash="chash_r1",
                algorithm_version="bertopic-v1.0",
                config_snapshot={"min_cluster_size": 3, "span_gap": 90.0},
            )
            db.commit()
            assert run1.status == TranscriptProcessingStatus.PENDING
            assert run1.completed_at is None

            repository.update_transcript_processing_run(
                db, run1, status=TranscriptProcessingStatus.CLUSTERING
            )
            repository.update_transcript_processing_run(
                db,
                run1,
                status=TranscriptProcessingStatus.PARTIAL,
                topic_count=2,
                topics_status="completed",
                summary_status="failed",
                warnings=["Groq rate limited"],
                error_message="429 on reduce",
            )
            db.commit()
            assert run1.completed_at is not None

            # Topics completed -> duplicate topic run avoided when summary isn't required
            assert (
                repository.has_up_to_date_processing_run(
                    db,
                    t1.id,
                    content_hash="chash_r1",
                    algorithm_version="bertopic-v1.0",
                    require_completed_summary=False,
                )
                is True
            )
            # Requiring completed summary still flags PARTIAL run for summary completion
            assert (
                repository.has_up_to_date_processing_run(
                    db,
                    t1.id,
                    content_hash="chash_r1",
                    algorithm_version="bertopic-v1.0",
                    require_completed_summary=True,
                )
                is False
            )

            # Force reprocess / full completion -> True for both
            run2 = repository.create_transcript_processing_run(
                db,
                t1.id,
                content_hash="chash_r1",
                algorithm_version="bertopic-v1.0",
                config_snapshot={"min_cluster_size": 3},
                force_reprocess=True,
            )
            repository.update_transcript_processing_run(
                db,
                run2,
                status=TranscriptProcessingStatus.COMPLETED,
                topic_count=2,
                topics_status="completed",
                summary_status="completed",
            )
            db.commit()

            latest_ok = repository.get_latest_successful_processing_run(db, t1.id)
            assert latest_ok is not None and latest_ok.id == run2.id
            assert (
                repository.has_up_to_date_processing_run(
                    db,
                    t1.id,
                    content_hash="chash_r1",
                    algorithm_version="bertopic-v1.0",
                    require_completed_summary=True,
                )
                is True
            )
            # Algorithm change invalidates up-to-date check
            assert (
                repository.has_up_to_date_processing_run(
                    db,
                    t1.id,
                    content_hash="chash_r1",
                    algorithm_version="bertopic-v2.0",
                )
                is False
            )
    finally:
        engine.dispose()


@pytest.mark.parametrize("foreign_keys", [True, False])
def test_delete_video_cleans_phase3_tables_and_preserves_other_videos(tmp_path, foreign_keys):
    engine, SessionLocal = _sqlite_session(
        tmp_path / f"del_{foreign_keys}.db", foreign_keys=foreign_keys
    )
    try:
        with SessionLocal() as db:
            _, t1, segs1 = _seed_transcript(db, "del11111111", ["Target seg 0"])
            _, t2, segs2 = _seed_transcript(db, "keep2222222", ["Keep seg 0"])
            db.commit()

            for t_obj, s_list in ((t1, segs1), (t2, segs2)):
                repository.upsert_transcript_segment_embeddings(
                    db,
                    t_obj.id,
                    model_name="miniLM",
                    model_revision="rev1",
                    embedding_dim=4,
                    items=[{"segment_id": s_list[0].id, "text_hash": "h", "vector": [1.0, 0.0, 0.0, 0.0]}],
                )
                repository.create_transcript_summary_record(
                    db,
                    t_obj.id,
                    content_hash="c",
                    model_name="llm",
                    prompt_version="v1",
                    status=TranscriptSummaryStatus.COMPLETED,
                    summary_text="Summary text",
                )
                repository.create_transcript_processing_run(
                    db,
                    t_obj.id,
                    content_hash="c",
                    algorithm_version="v1.0",
                    config_snapshot={},
                )
            db.commit()

            assert repository.delete_video_by_video_id(db, "del11111111") is True
            assert db.query(TranscriptSegmentEmbedding).count() == 1
            assert db.query(TranscriptSummary).count() == 1
            assert db.query(TranscriptProcessingRun).count() == 1
            assert db.query(TranscriptSegmentEmbedding).one().transcript_id == t2.id

            fk_errors = db.execute(text("PRAGMA foreign_key_check")).fetchall()
            assert fk_errors == []
    finally:
        engine.dispose()


def test_transaction_rollback_preserves_phase3_state(tmp_path):
    engine, SessionLocal = _sqlite_session(tmp_path / "rb.db", foreign_keys=True)
    try:
        with SessionLocal() as db:
            _, t1, segs1 = _seed_transcript(db, "rbk11111111", ["Segment zero"])
            db.commit()

            repository.upsert_transcript_segment_embeddings(
                db,
                t1.id,
                model_name="miniLM",
                model_revision="rev1",
                embedding_dim=4,
                items=[{"segment_id": segs1[0].id, "text_hash": "h0", "vector": [1.0, 0.0, 0.0, 0.0]}],
            )
            db.commit()

            # Simulate failed transaction inserting duplicate summary_version=1 manually
            s1 = repository.create_transcript_summary_record(
                db,
                t1.id,
                content_hash="c",
                model_name="llm",
                prompt_version="v1",
                status=TranscriptSummaryStatus.COMPLETED,
                summary_text="Committed v1",
            )
            db.commit()

            dup = TranscriptSummary(
                transcript_id=t1.id,
                summary_version=1,
                content_hash="c",
                model_name="llm",
                prompt_version="v1",
                status=TranscriptSummaryStatus.COMPLETED,
                summary_text="Duplicate v1",
            )
            db.add(dup)
            with pytest.raises(IntegrityError):
                db.flush()
            db.rollback()

            assert db.query(TranscriptSummary).count() == 1
            assert db.get(TranscriptSummary, s1.id).summary_text == "Committed v1"
            assert db.query(TranscriptSegmentEmbedding).count() == 1
    finally:
        engine.dispose()


def test_additive_schema_on_copy_of_live_podlens_db(tmp_path):
    live_db = Path("podlens.db")
    if not live_db.is_file():
        pytest.skip("podlens.db not present in working directory")

    copy_db = tmp_path / "podlens_copy.db"
    shutil.copy2(live_db, copy_db)

    # Read baseline row counts before create_all
    conn_before = sqlite3.connect(copy_db)
    try:
        before_counts = {
            t: conn_before.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("videos", "comments", "comment_analyses", "analysis_results")
        }
    finally:
        conn_before.close()

    engine, _ = _sqlite_session(copy_db, foreign_keys=True)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("PRAGMA integrity_check")).fetchall() == [("ok",)]
            assert conn.execute(text("PRAGMA foreign_key_check")).fetchall() == []
            tables = set(inspect(engine).get_table_names())
            assert {
                "transcript_segment_embeddings",
                "transcript_summaries",
                "transcript_processing_runs",
            }.issubset(tables)
            for tbl, expected in before_counts.items():
                actual = conn.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar_one()
                assert actual == expected
    finally:
        engine.dispose()
