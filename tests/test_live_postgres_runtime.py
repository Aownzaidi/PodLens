"""Live PostgreSQL runtime verification tests gated on RUN_LIVE_POSTGRES_TESTS=1.

How to run against live Supabase (requires TEST_POSTGRES_URL in env or .env):
    $env:RUN_LIVE_POSTGRES_TESTS = "1"
    .\.venv\Scripts\python.exe -m pytest tests/test_live_postgres_runtime.py -vv

Skips cleanly during normal offline/SQLite pytest runs when RUN_LIVE_POSTGRES_TESTS is
unset, even if TEST_POSTGRES_URL is saved in local .env. Never prints, logs, or exposes
credentials, never touches podlens.db, and cleans up all test rows in `finally`.
"""
from __future__ import annotations

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from dotenv import dotenv_values
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.config import Settings, normalize_database_url
from app.database import alignment_repository, repository
from app.database.connection import create_configured_engine
from app.models.database_models import (
    AlignmentSource,
    AnalysisResult,
    AnalysisStatus,
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAlignmentRunStatus,
    CommentAlignmentSegmentMatch,
    CommentAnalysis,
    CommentTranscriptMatch,
    SentimentLabel,
    Transcript,
    TranscriptSegment,
    TranscriptSourceType,
    TranscriptStatus,
    User,
    UserBookmark,
    UserInterest,
    Video,
    YouTubeSearchCache,
)
from app.services.alignment_compatibility import (
    compute_alignment_compatibility_fingerprint,
    compute_source_comment_snapshot_fingerprint,
    compute_transcript_segment_fingerprint,
)
from app.services.alignment_orchestration_service import _begin_consistent_deferred_read_tx
from app.services.auth_service import is_locked
from app.services.comment_alignment_service import (
    compute_comment_content_hash,
    load_transcript_topic_links,
)
from app.services.comment_matching import (
    AlignmentMatchingConfig,
    CommentAlignmentItem,
    CommentAlignmentResult,
    SegmentMatchCandidate,
)
from app.services.youtube_service import CollectedComment, VideoMetadata

PREPROCESSING_VERSION = "prep-v1.0"


def _resolve_test_postgres_url() -> str | None:
    if os.environ.get("RUN_LIVE_POSTGRES_TESTS", "").strip().lower() not in {"1", "true", "yes"}:
        return None
    if "TEST_POSTGRES_URL" in os.environ:
        env_val = (os.environ.get("TEST_POSTGRES_URL") or "").strip()
        return normalize_database_url(env_val) if env_val else None
    file_vals = dotenv_values(".env")
    file_val = (file_vals.get("TEST_POSTGRES_URL") or "").strip()
    if file_val:
        return normalize_database_url(file_val)
    db_file_val = (file_vals.get("DATABASE_URL") or "").strip()
    if db_file_val.lower().startswith("postgresql"):
        return normalize_database_url(db_file_val)
    return None


@pytest.fixture(scope="module")
def pg_runtime():
    if os.environ.get("RUN_LIVE_POSTGRES_TESTS", "").strip().lower() not in {"1", "true", "yes"}:
        pytest.skip("Live PostgreSQL tests skipped (set RUN_LIVE_POSTGRES_TESTS=1 to run).")

    pg_url = _resolve_test_postgres_url()
    if not pg_url:
        pytest.skip("TEST_POSTGRES_URL is not configured; skipping live PostgreSQL tests.")

    cfg = Settings(_env_file=None, database_url=pg_url)
    engine = create_configured_engine(cfg)
    assert engine.dialect.name == "postgresql"
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    try:
        yield engine, SessionLocal
    finally:
        engine.dispose()


def _uid(prefix: str = "pg") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _cleanup_video(SessionLocal, video_id: str) -> None:
    with SessionLocal() as db:
        repository.delete_video_by_video_id(db, video_id)


def _cleanup_user(SessionLocal, email: str) -> None:
    with SessionLocal() as db:
        db.execute(delete(User).where(User.email == email))
        db.commit()


def _cleanup_cache_key(SessionLocal, cache_key: str) -> None:
    with SessionLocal() as db:
        db.execute(delete(YouTubeSearchCache).where(YouTubeSearchCache.cache_key == cache_key))
        db.commit()


def _seed_video_and_transcript(db, vid: str, *, segment_count: int = 2):
    meta = VideoMetadata(
        video_id=vid,
        title=f"Title {vid}",
        channel_title="Test Podcast",
        channel_id="UC_pgtest",
        description="Live PG verification",
        published_at=datetime.now(timezone.utc),
        thumbnail_url="https://example.com/t.jpg",
        view_count=100,
        like_count=10,
        comment_count=2,
        comments_disabled=False,
    )
    video = repository.get_or_create_video(db, meta, f"https://youtu.be/{vid}")
    c1 = CollectedComment(
        youtube_comment_id=f"{vid}_c1",
        text="Great explanation of embeddings at 00:30!",
        author_display_name="Alice",
        author_channel_id="UC_alice",
        like_count=4,
        published_at=datetime.now(timezone.utc),
        updated_at=None,
    )
    c2 = CollectedComment(
        youtube_comment_id=f"{vid}_c2",
        text="Very clear discussion about vector databases.",
        author_display_name="Bob",
        author_channel_id="UC_bob",
        like_count=1,
        published_at=datetime.now(timezone.utc),
        updated_at=None,
    )
    comments = repository.upsert_comments(
        db, video, [(c1, c1.text), (c2, c2.text)]
    )
    for idx, c in enumerate(comments):
        repository.save_comment_analysis(
            db,
            c,
            is_spam=False,
            spam_confidence=0.95,
            spam_model_version="bert-tiny",
            sentiment_label="positive" if idx == 0 else "neutral",
            sentiment_confidence=0.92,
            sentiment_model_version="roberta",
            importance_score=0.8,
            is_important=(idx == 0),
        )
    segments_payload = [
        {
            "segment_index": i,
            "start_seconds": float(i * 30),
            "end_seconds": float((i + 1) * 30),
            "text": f"Segment {i} discussing embeddings and PostgreSQL storage.",
        }
        for i in range(segment_count)
    ]
    transcript, segs = repository.create_transcript_with_segments(
        db,
        video,
        source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
        raw_content=" ".join(s["text"] for s in segments_payload),
        segments=segments_payload,
        language="en",
        timestamp_available=True,
    )
    db.commit()
    return video, comments, transcript, segs


def test_a_orm_crud_across_core_tables(pg_runtime):
    _, SessionLocal = pg_runtime
    vid = _uid("pgcrud")
    email = f"{_uid('usr')}@example.com"
    cache_key = _uid("cache")

    try:
        with SessionLocal() as db:
            video, comments, transcript, segs = _seed_video_and_transcript(db, vid)
            tx_id = transcript.id
            c0_id = comments[0].id
            ar = repository.create_analysis_result(db, video)
            db.commit()
            ar_id = ar.id

            u = User(email=email, name="Before Update", is_approved=False, is_admin=False)
            db.add(u)
            db.flush()
            db.add(UserBookmark(user_id=u.id, video_id=vid, title=video.title))
            db.add(
                YouTubeSearchCache(
                    cache_key=cache_key,
                    cache_kind="search",
                    results_json='{"items":[]}',
                    expires_at=datetime.now(timezone.utc) + timedelta(minutes=30),
                )
            )
            db.commit()

        # Read & Update
        with SessionLocal() as db:
            loaded_video = repository.get_video_by_video_id(db, vid)
            assert loaded_video is not None
            assert len(loaded_video.comments) == 2
            assert len(repository.get_transcript_segments(db, tx_id)) == 2
            loaded_video.title = "Updated PG Title"

            loaded_ar = repository.get_analysis_result(db, ar_id)
            assert loaded_ar is not None
            repository.finalize_analysis_result(
                db,
                loaded_ar,
                status=AnalysisStatus.COMPLETED,
                total_comments_collected=2,
                total_comments_analyzed=2,
                spam_count=0,
                spam_percentage=0.0,
                positive_count=1,
                negative_count=0,
                neutral_count=1,
                important_comment_ids=[c0_id],
                audience_summary="Summary text",
                discussion_themes=["embeddings"],
                future_topics=["pgvector"],
                insights_status="available",
                insights_error=None,
                warnings=[],
            )

            loaded_user = db.scalar(select(User).where(User.email == email))
            assert loaded_user is not None
            loaded_user.name = "After Update"
            loaded_user.is_approved = True
            db.commit()

        # Verify Update persisted
        with SessionLocal() as db:
            v_check = repository.get_video_by_video_id(db, vid)
            assert v_check is not None and v_check.title == "Updated PG Title"
            ar_check = repository.get_analysis_result(db, ar_id)
            assert ar_check is not None and ar_check.status == AnalysisStatus.COMPLETED
            u_check = db.scalar(select(User).where(User.email == email))
            assert u_check is not None and u_check.name == "After Update" and u_check.is_approved is True

        # Delete & Verify deleted
        _cleanup_video(SessionLocal, vid)
        _cleanup_user(SessionLocal, email)
        _cleanup_cache_key(SessionLocal, cache_key)

        with SessionLocal() as db:
            assert repository.get_video_by_video_id(db, vid) is None
            assert db.scalar(select(User).where(User.email == email)) is None
            assert db.scalar(select(YouTubeSearchCache).where(YouTubeSearchCache.cache_key == cache_key)) is None
    finally:
        _cleanup_video(SessionLocal, vid)
        _cleanup_user(SessionLocal, email)
        _cleanup_cache_key(SessionLocal, cache_key)


def test_b_foreign_keys_and_cascades(pg_runtime):
    _, SessionLocal = pg_runtime
    vid = _uid("pgfk")
    email = f"{_uid('fkusr')}@example.com"

    try:
        # Strict FK enforcement rejects orphan Comment
        with SessionLocal() as db:
            db.add(
                Comment(
                    video_id=999999999,
                    youtube_comment_id="orphan_c",
                    original_text="orphan",
                    processed_text="orphan",
                )
            )
            with pytest.raises(IntegrityError):
                db.flush()
            db.rollback()

        # SQL ON DELETE CASCADE for User -> UserInterest / UserBookmark
        with SessionLocal() as db:
            u = User(email=email, name="Cascade User", is_approved=True)
            db.add(u)
            db.flush()
            uid = u.id
            db.add(UserInterest(user_id=uid, topic_tag="ai"))
            db.add(UserBookmark(user_id=uid, video_id=vid, title="Saved"))
            db.commit()

        with SessionLocal() as db:
            db.execute(delete(User).where(User.id == uid))
            db.commit()
            assert db.scalar(select(func.count(UserInterest.id)).where(UserInterest.user_id == uid)) == 0
            assert db.scalar(select(func.count(UserBookmark.id)).where(UserBookmark.user_id == uid)) == 0

        # Cascade deletion of complete video + transcript + alignment hierarchy
        with SessionLocal() as db:
            video, comments, transcript, segs = _seed_video_and_transcript(db, vid)
            run = CommentAlignmentRun(
                transcript_id=transcript.id,
                video_id_snapshot=vid,
                transcript_version_snapshot=transcript.version_number,
                selection_mode="automatic",
                result_metadata_schema_version="align-schema-v1",
                status=CommentAlignmentRunStatus.COMPLETED,
                readiness_status="ready",
                semantic_status="completed",
                semantic_ready=True,
                timestamp_ready=True,
                alignment_algorithm_version="align-v1.0",
                preprocessing_version="prep-v1.0",
                embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
                embedding_model_revision="rev1",
                embedding_dimensions=384,
                transcript_segment_fingerprint="sfp",
                topic_attribution_status="none",
                source_comment_snapshot_fingerprint="cfp",
                alignment_compatibility_fingerprint="afp",
                configuration_snapshot_json="{}",
            )
            db.add(run)
            db.flush()
            dec = CommentAlignmentDecision(
                alignment_run_id=run.id,
                transcript_id=transcript.id,
                comment_id=comments[0].id,
                youtube_comment_id_snapshot=comments[0].youtube_comment_id,
                comment_content_hash="h1",
                alignment_compatibility_fingerprint="afp",
                spam_status="not_spam",
                outcome_status="matched_semantic",
                is_matched=True,
                semantic_evaluated=True,
                cache_eligible=True,
                retry_recommended=False,
                expected_match_count=1,
            )
            db.add(dec)
            db.flush()
            db.add(
                CommentAlignmentSegmentMatch(
                    decision_id=dec.id,
                    segment_id=segs[0].id,
                    segment_index_snapshot=0,
                    rank=1,
                    similarity_score=0.75,
                    alignment_source="semantic",
                )
            )
            db.commit()
            run_id = run.id
            dec_id = dec.id
            tx_id = transcript.id

        with SessionLocal() as db:
            assert repository.delete_video_by_video_id(db, vid) is True

        with SessionLocal() as db:
            assert db.scalar(select(func.count(CommentAlignmentRun.id)).where(CommentAlignmentRun.id == run_id)) == 0
            assert db.scalar(select(func.count(CommentAlignmentDecision.id)).where(CommentAlignmentDecision.id == dec_id)) == 0
            assert db.scalar(select(func.count(CommentAlignmentSegmentMatch.id)).where(CommentAlignmentSegmentMatch.decision_id == dec_id)) == 0
            assert db.scalar(select(func.count(TranscriptSegment.id)).where(TranscriptSegment.transcript_id == tx_id)) == 0
    finally:
        _cleanup_video(SessionLocal, vid)
        _cleanup_user(SessionLocal, email)


def test_c_boolean_check_constraints_and_legacy_uppercase_enum_compat(pg_runtime):
    _, SessionLocal = pg_runtime
    vid = _uid("pgenum")

    try:
        with SessionLocal() as db:
            video, comments, transcript, segs = _seed_video_and_transcript(db, vid)
            vid_pk = video.id
            c2_id = comments[1].id

            # Boolean CheckConstraint rejects invalid CommentTranscriptMatch
            bad_match = CommentTranscriptMatch(
                comment_id=comments[0].id,
                transcript_id=transcript.id,
                segment_id=segs[0].id,
                is_matched=False,
                alignment_source=AlignmentSource.UNMATCHED,
            )
            db.add(bad_match)
            with pytest.raises(IntegrityError):
                db.flush()
            db.rollback()

            # Non-native Enum: insert legacy uppercase values directly via SQL
            db.execute(
                text(
                    "UPDATE comment_analyses SET sentiment_label = 'NEGATIVE' WHERE comment_id = :cid"
                ),
                {"cid": c2_id},
            )
            db.execute(
                text(
                    "INSERT INTO analysis_results ("
                    "video_id, status, total_comments_collected, total_comments_analyzed, "
                    "spam_count, spam_percentage, positive_count, negative_count, neutral_count, "
                    "created_at, updated_at"
                    ") VALUES (:vid, 'COMPLETED', 2, 2, 0, 0.0, 1, 1, 0, NOW(), NOW())"
                ),
                {"vid": vid_pk},
            )
            db.commit()

        with SessionLocal() as db:
            c2_row = db.scalar(select(CommentAnalysis).where(CommentAnalysis.comment_id == c2_id))
            assert c2_row is not None and c2_row.sentiment_label == SentimentLabel.NEGATIVE

            latest = repository.get_latest_completed_analysis(db, vid_pk)
            assert latest is not None and latest.status == AnalysisStatus.COMPLETED
    finally:
        _cleanup_video(SessionLocal, vid)


def test_d_timezone_aware_utc_persistence(pg_runtime):
    _, SessionLocal = pg_runtime
    email = f"{_uid('tzusr')}@example.com"
    cache_key = _uid("tzcache")

    try:
        future_lock = datetime.now(timezone.utc) + timedelta(minutes=15)
        future_exp = datetime.now(timezone.utc) + timedelta(hours=1)
        with SessionLocal() as db:
            tz = db.execute(text("SHOW TIME ZONE")).scalar()
            assert tz == "UTC"

            u = User(email=email, name="TZ User", is_approved=True, locked_until=future_lock)
            db.add(u)
            db.add(
                YouTubeSearchCache(
                    cache_key=cache_key,
                    cache_kind="feed",
                    results_json="[]",
                    expires_at=future_exp,
                )
            )
            db.commit()

        with SessionLocal() as db:
            u_loaded = db.scalar(select(User).where(User.email == email))
            assert u_loaded is not None
            assert is_locked(u_loaded) is True

            cache_loaded = db.scalar(
                select(YouTubeSearchCache).where(YouTubeSearchCache.cache_key == cache_key)
            )
            assert cache_loaded is not None and cache_loaded.expires_at is not None
            exp_utc = (
                cache_loaded.expires_at.replace(tzinfo=timezone.utc)
                if cache_loaded.expires_at.tzinfo is None
                else cache_loaded.expires_at.astimezone(timezone.utc)
            )
            assert abs((exp_utc - future_exp).total_seconds()) < 2.0
    finally:
        _cleanup_user(SessionLocal, email)
        _cleanup_cache_key(SessionLocal, cache_key)


def test_e_bytea_embedding_storage_round_trip(pg_runtime):
    _, SessionLocal = pg_runtime
    vid = _uid("pgemb")
    vec0 = [float((i % 19) - 9) * 0.05 for i in range(384)]
    vec1 = [float(((i + 7) % 17) - 8) * 0.04 for i in range(384)]

    try:
        with SessionLocal() as db:
            _, _, transcript, segs = _seed_video_and_transcript(db, vid)
            tx_id = transcript.id
            s0, s1 = segs[0].id, segs[1].id
            repository.upsert_transcript_segment_embeddings(
                db,
                tx_id,
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="pg-test-rev",
                embedding_dim=384,
                items=[
                    {"segment_id": s0, "text_hash": "h0", "vector": vec0},
                    {"segment_id": s1, "text_hash": "h1", "vector": vec1},
                ],
            )
            db.commit()

        with SessionLocal() as db:
            cached = repository.get_cached_embeddings_for_transcript(
                db,
                tx_id,
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="pg-test-rev",
                embedding_dim=384,
                expected_hashes={s0: "h0", s1: "h1"},
            )
            assert set(cached.keys()) == {s0, s1}
            assert isinstance(cached[s0].vector_blob, (bytes, bytearray, memoryview))
            raw0 = bytes(cached[s0].vector_blob)
            raw1 = bytes(cached[s1].vector_blob)
            assert len(raw0) == 384 * 4
            decoded0 = repository.deserialize_embedding_vector(raw0, 384)
            decoded1 = repository.deserialize_embedding_vector(raw1, 384)
            assert decoded0 == pytest.approx(vec0, rel=1e-6, abs=1e-6)
            assert decoded1 == pytest.approx(vec1, rel=1e-6, abs=1e-6)
    finally:
        _cleanup_video(SessionLocal, vid)


def test_f_transaction_commit_and_rollback(pg_runtime):
    _, SessionLocal = pg_runtime
    vid_commit = _uid("pgcmt")
    vid_rb = _uid("pgrbk")

    try:
        with SessionLocal() as db:
            v_ok = Video(video_id=vid_commit, url=f"https://youtu.be/{vid_commit}", title="Committed")
            db.add(v_ok)
            db.commit()

        with SessionLocal() as db:
            assert repository.get_video_by_video_id(db, vid_commit) is not None

            # Rolled-back outer transaction leaves no trace
            db.add(Video(video_id=vid_rb, url=f"https://youtu.be/{vid_rb}", title="RolledBack"))
            db.flush()
            db.rollback()

        with SessionLocal() as db:
            assert repository.get_video_by_video_id(db, vid_rb) is None

            # Savepoint rollback preserves outer work
            with db.begin_nested():
                db.add(Video(video_id=vid_rb, url=f"https://youtu.be/{vid_rb}", title="Savepoint"))
                db.flush()
            # Explicitly test savepoint rollback via caught error
            try:
                with db.begin_nested():
                    db.add(Video(video_id=f"{vid_rb}_sp", url="https://youtu.be/sp", title="SP"))
                    db.flush()
                    raise ValueError("trigger savepoint rollback")
            except ValueError:
                pass
            db.commit()

        with SessionLocal() as db:
            assert repository.get_video_by_video_id(db, vid_rb) is not None
            assert repository.get_video_by_video_id(db, f"{vid_rb}_sp") is None
    finally:
        _cleanup_video(SessionLocal, vid_commit)
        _cleanup_video(SessionLocal, vid_rb)


def test_g_concurrent_alignment_writes(pg_runtime):
    _, SessionLocal = pg_runtime
    vid = _uid("pgconc")

    try:
        with SessionLocal() as db:
            video, comments, transcript, segs = _seed_video_and_transcript(db, vid)
            tx_id = transcript.id
            tx_ver = transcript.version_number
            c1_id, c1_ytid = comments[0].id, comments[0].youtube_comment_id
            c2_id, c2_ytid = comments[1].id, comments[1].youtube_comment_id
            s0_id, s0_idx = segs[0].id, segs[0].segment_index
            s0_start, s0_end = segs[0].start_seconds, segs[0].end_seconds
            topic_fp = load_transcript_topic_links(db, tx_id).fingerprint

            cfg = AlignmentMatchingConfig()
            seg_fp, cov_start, cov_end = compute_transcript_segment_fingerprint(
                transcript_id=tx_id,
                transcript_version=tx_ver,
                timestamp_available=True,
                segments=segs,
            )
            hashes = [
                (
                    c.id,
                    compute_comment_content_hash(
                        original_text=c.original_text,
                        processed_text=c.processed_text,
                        spam_status="not_spam",
                        is_reply=False,
                        parent_youtube_comment_id=None,
                        preprocessing_version=PREPROCESSING_VERSION,
                        filter_spam=True,
                    ),
                )
                for c in comments
            ]
            src_fp = compute_source_comment_snapshot_fingerprint(hashes)
            compat_fp = compute_alignment_compatibility_fingerprint(
                transcript_id=tx_id,
                transcript_version=tx_ver,
                transcript_segment_fingerprint=seg_fp,
                timestamp_available=True,
                coverage_start_seconds=cov_start,
                coverage_end_seconds=cov_end,
                video_duration_seconds=600.0,
                max_timestamp_hours=24,
                timestamp_duration_tolerance_seconds=2.0,
                embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
                embedding_model_revision="pg-conc-rev",
                embedding_dimensions=384,
                embedding_max_seq_length=256,
                embedding_batch_size=32,
                embedding_force_cpu=False,
                preprocessing_version=PREPROCESSING_VERSION,
                filter_spam=True,
                matching_config=cfg,
                topic_attribution_status="no_topics",
                topic_attribution_fingerprint=topic_fp,
            )

        def _make_result(score: float) -> CommentAlignmentResult:
            m1 = SegmentMatchCandidate(
                segment_id=s0_id,
                segment_index=s0_idx,
                rank=1,
                similarity_score=score,
                raw_similarity_score=score,
                threshold_used=0.38,
                alignment_source="semantic",
                supporting_evidence=["semantic"],
                start_seconds=s0_start,
                end_seconds=s0_end,
            )
            it1 = CommentAlignmentItem(
                comment_id=c1_id,
                youtube_comment_id=c1_ytid,
                comment_content_hash=hashes[0][1],
                spam_status="not_spam",
                is_matched=True,
                outcome_status="matched_semantic",
                primary_match=m1,
                accepted_matches=[m1],
                semantic_evaluated=True,
                cache_eligible=True,
                retry_recommended=False,
            )
            it2 = CommentAlignmentItem(
                comment_id=c2_id,
                youtube_comment_id=c2_ytid,
                comment_content_hash=hashes[1][1],
                spam_status="not_spam",
                is_matched=False,
                outcome_status="unmatched",
                primary_match=None,
                accepted_matches=[],
                rejection_reason="below_min_similarity",
                semantic_evaluated=True,
                cache_eligible=True,
                retry_recommended=False,
            )
            return CommentAlignmentResult(
                video_id=vid,
                transcript_id=tx_id,
                transcript_version=tx_ver,
                selection_mode="automatic",
                embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
                embedding_model_revision="pg-conc-rev",
                alignment_algorithm_version=cfg.alignment_algorithm_version,
                configuration_snapshot=cfg.to_snapshot(),
                semantic_ready=True,
                timestamp_ready=True,
                readiness_status="ready",
                topic_attribution_status="no_topics",
                total_comments=2,
                eligible_comments=2,
                matched_comments=1,
                unmatched_comments=1,
                excluded_comments=0,
                failed_comments=0,
                semantic_match_count=1,
                timestamp_match_count=0,
                timestamp_only_match_count=0,
                conflict_count=0,
                total_accepted_segment_matches=1,
                status=CommentAlignmentRunStatus.COMPLETED.value,
                items=[it1, it2],
                topic_links_fingerprint=topic_fp,
                semantic_status="completed",
                is_degraded=False,
                cache_eligible=True,
                retry_recommended=False,
            )

        barrier = threading.Barrier(2, timeout=15)

        def _worker(score: float) -> int:
            barrier.wait()
            pending_run_id = alignment_repository.create_pending_alignment_attempt(
                SessionLocal,
                video_id=vid,
                transcript_id=tx_id,
                transcript_version=tx_ver,
                selection_mode="automatic",
                alignment_algorithm_version=cfg.alignment_algorithm_version,
                preprocessing_version=PREPROCESSING_VERSION,
                embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
                embedding_model_revision="pg-conc-rev",
                embedding_dimensions=384,
                transcript_segment_fingerprint=seg_fp,
                topic_snapshot_fingerprint=topic_fp,
                source_comment_snapshot_fingerprint=src_fp,
                alignment_compatibility_fingerprint=compat_fp,
                force_reprocess=True,
            )
            persisted = alignment_repository.save_comment_alignment_result(
                _make_result(score),
                transcript_segment_fingerprint=seg_fp,
                source_comment_snapshot_fingerprint=src_fp,
                alignment_compatibility_fingerprint=compat_fp,
                preprocessing_version=PREPROCESSING_VERSION,
                embedding_dimensions=384,
                embedding_batch_size=32,
                embedding_max_seq_length=256,
                embedding_force_cpu=False,
                filter_spam=True,
                max_timestamp_hours=24,
                timestamp_duration_tolerance_seconds=2.0,
                video_duration_seconds=600.0,
                force_reprocess=True,
                retire_pending_run_id=pending_run_id,
                session_factory=SessionLocal,
            )
            return persisted.run_id

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_worker, 0.81)
            f2 = pool.submit(_worker, 0.82)
            r1 = f1.result()
            r2 = f2.result()

        assert r1 != r2
        with SessionLocal() as db:
            runs = alignment_repository.get_alignment_runs_for_transcript(db, tx_id)
            assert len(runs) == 2
            assert all(r.status == CommentAlignmentRunStatus.COMPLETED for r in runs)
    finally:
        _cleanup_video(SessionLocal, vid)


def test_h_postgres_locking_and_repeatable_read_snapshot(pg_runtime):
    _, SessionLocal = pg_runtime
    vid = _uid("pglock")

    try:
        with SessionLocal() as db:
            _, _, transcript, _ = _seed_video_and_transcript(db, vid)
            tx_id = transcript.id
            tx_ver = transcript.version_number

        # 1. Consistent read snapshot sets REPEATABLE READ READ ONLY
        with SessionLocal() as ro_db:
            _begin_consistent_deferred_read_tx(ro_db)
            assert ro_db.execute(text("SHOW transaction_isolation")).scalar() == "repeatable read"
            assert ro_db.execute(text("SHOW transaction_read_only")).scalar() == "on"
            ro_db.rollback()

        # 2. Row-level FOR UPDATE lock + pending lifecycle & stale recovery
        stale_id = alignment_repository.create_pending_alignment_attempt(
            SessionLocal,
            video_id=vid,
            transcript_id=tx_id,
            transcript_version=tx_ver,
            selection_mode="automatic",
            alignment_algorithm_version="align-v1.0",
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
            embedding_model_revision="pg-lock-rev",
            embedding_dimensions=384,
            alignment_compatibility_fingerprint="fp-lock",
            started_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )
        fail_id = alignment_repository.create_pending_alignment_attempt(
            SessionLocal,
            video_id=vid,
            transcript_id=tx_id,
            transcript_version=tx_ver,
            selection_mode="automatic",
            alignment_algorithm_version="align-v1.0",
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
            embedding_model_revision="pg-lock-rev",
            embedding_dimensions=384,
            alignment_compatibility_fingerprint="fp-lock",
        )
        assert alignment_repository.mark_alignment_attempt_failed(
            SessionLocal, fail_id, error_message="pg lock test failure"
        ) is True
        recovered = alignment_repository.recover_stale_pending_alignment_runs(
            SessionLocal,
            transcript_id=tx_id,
            stale_after_seconds=0.0,
            active_attempt_ids=(),
        )
        assert stale_id in recovered

        # 3. Verify explicit FOR UPDATE lock succeeds on Transcript row
        with SessionLocal() as db:
            assert alignment_repository.acquire_alignment_write_lock(db, transcript_id=tx_id) is True
            db.rollback()
    finally:
        _cleanup_video(SessionLocal, vid)


@pytest.mark.real_auth
def test_i_authenticated_alignment_and_timeline_endpoints_with_open_auth_tx(
    pg_runtime, monkeypatch
):
    import base64
    import json
    from fastapi.testclient import TestClient
    from itsdangerous import TimestampSigner
    from app.config import get_settings
    from app.database.connection import get_db
    from app.main import app

    _, SessionLocal = pg_runtime
    vid = f"P{uuid.uuid4().hex[:10]}"
    email = f"pg_auth_{uuid.uuid4().hex[:10]}@example.com"

    def _override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    try:
        with SessionLocal() as db:
            user = User(
                email=email,
                name="Live PG Auth Test",
                is_approved=True,
                is_admin=False,
                failed_attempts=0,
            )
            db.add(user)
            db.flush()
            uid = int(user.id)

            video = repository.get_or_create_video(
                db,
                VideoMetadata(
                    video_id=vid,
                    title="PG Auth Read Snapshot Test",
                    channel_title="PG Test",
                    channel_id="UC_pgtest",
                    description="Live PG authenticated endpoint verification",
                    published_at=datetime.now(timezone.utc),
                    thumbnail_url="https://example.com/thumb.jpg",
                    view_count=10,
                    like_count=1,
                    comment_count=0,
                    comments_disabled=False,
                ),
                f"https://youtu.be/{vid}",
            )
            tx = Transcript(
                video_id=video.id,
                version_number=1,
                source_type=TranscriptSourceType.UPLOADED_TXT,
                status=TranscriptStatus.AVAILABLE,
                timestamp_available=False,
                language="en",
                raw_content="Untimestamped plain text transcript segment.",
                created_at=datetime.now(timezone.utc),
            )
            db.add(tx)
            db.flush()
            db.add(
                TranscriptSegment(
                    transcript_id=tx.id,
                    segment_index=0,
                    start_seconds=None,
                    end_seconds=None,
                    text="Untimestamped plain text transcript segment.",
                )
            )
            db.commit()

        monkeypatch.setattr("app.main.init_db", lambda: None)
        app.dependency_overrides[get_db] = _override_get_db
        try:
            signer = TimestampSigner(get_settings().resolved_secret_key())
            payload = base64.b64encode(json.dumps({"user_id": uid}).encode("utf-8"))
            cookie_val = signer.sign(payload).decode("utf-8")

            with TestClient(app) as client:
                client.cookies.set("podlens_session", cookie_val)

                r_overview = client.get(f"/api/videos/{vid}/comment-alignment")
                assert r_overview.status_code == 200, r_overview.text
                assert r_overview.json()["video_id"] == vid

                r_status = client.get(f"/api/videos/{vid}/comment-alignment/status")
                assert r_status.status_code == 200, r_status.text
                assert r_status.json()["video_id"] == vid

                r_timeline = client.get(f"/api/videos/{vid}/sentiment-timeline")
                assert r_timeline.status_code == 200, r_timeline.text
                assert r_timeline.json()["video_id"] == vid
        finally:
            app.dependency_overrides.pop(get_db, None)
    finally:
        _cleanup_video(SessionLocal, vid)
        _cleanup_user(SessionLocal, email)
