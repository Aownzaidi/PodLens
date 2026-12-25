"""Module A — Phase 4 Stage 4B tests: schema, persistence, reconstruction & atomicity.

Covers Stage 4B test matrix Groups A, B, C, G, and H:
- Additive schema initialization & disposable live podlens.db upgrade (14 -> 17 tables)
- Structural constraints, counters, denormalized & cross-transcript/video guards
- Lossless JSON serialization/deserialization & strict NaN/Inf/schema validation
- Short-lived atomic persistence with SQLite BEGIN IMMEDIATE & stale-snapshot rejection
- Guarded caller-owned session persistence (rejecting unsafe bare SQLite savepoints)
- FK=ON and FK=OFF bottom-up deletion safety via delete_video_by_video_id & delete_alignment_run
"""
from __future__ import annotations

import json
import math
import shutil
import sqlite3
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import create_engine, event, func, inspect, select, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import sessionmaker

from app.core.exceptions import (
    AlignmentBusyError,
    AlignmentPersistenceError,
    CorruptedAlignmentPersistenceError,
    HistoricalAlignmentIncompleteError,
    StaleAlignmentSnapshotError,
)
from app.database.alignment_repository import (
    begin_immediate_sqlite_transaction,
    delete_alignment_run,
    get_alignment_runs_for_transcript,
    get_comment_alignment_decisions_with_matches,
    get_comment_alignment_run,
    get_latest_alignment_run,
    reconstruct_alignment_result,
    save_comment_alignment_result,
    save_comment_alignment_result_in_session,
    validate_run_historical_completeness,
)
from app.database.connection import Base
from app.database.repository import delete_video_by_video_id
from app.models.database_models import (
    AlignmentSource,
    AnalysisResult,
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAlignmentRunStatus,
    CommentAlignmentSegmentMatch,
    CommentAnalysis,
    CommentTranscriptMatch,
    PodcastTopic,
    SentimentLabel,
    TopicSegmentLink,
    Transcript,
    TranscriptSegment,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
)
from app.services.alignment_compatibility import (
    RESULT_METADATA_SCHEMA_VERSION,
    canonical_json_dumps,
    canonical_json_sha256,
    compute_alignment_compatibility_fingerprint,
    compute_source_comment_snapshot_fingerprint,
    compute_transcript_segment_fingerprint,
    validate_finite_json_value,
)
from app.services.comment_alignment_service import (
    ParsedTimestampRef,
    compute_comment_content_hash,
    load_transcript_topic_links,
)

PREPROCESSING_VERSION = "prep-v1.0"
from app.services.comment_matching import (
    AlignmentMatchingConfig,
    CommentAlignmentItem,
    CommentAlignmentResult,
    DiagnosticSegmentCandidate,
    SegmentMatchCandidate,
    TimestampReferenceOutcome,
    TopicAttributionRef,
)


def _sqlite_session_factory(db_path: Path, *, foreign_keys: bool = True):
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 0.1},
    )

    @event.listens_for(engine, "connect")
    def _set_fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute(f"PRAGMA foreign_keys = {'ON' if foreign_keys else 'OFF'}")
        cur.close()

    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, expire_on_commit=False, bind=engine)
    return engine, Session


def _seed_video_fixture(
    db,
    *,
    video_id: str = "vid_p4_001",
    timestamp_available: bool = True,
    with_topics: bool = True,
    duration: int | None = 600,
):
    video = Video(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
        title=f"Podcast {video_id}",
        channel_title="PodLens Host",
        comment_count=3,
    )
    db.add(video)
    db.flush()

    transcript = Transcript(
        video_id=video.id,
        version_number=1,
        source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
        language="en",
        raw_content="Segment zero about RAG. Segment one about vector search. Segment two about evaluation.",
        status=TranscriptStatus.AVAILABLE,
        timestamp_available=timestamp_available,
    )
    db.add(transcript)
    db.flush()

    segs = [
        TranscriptSegment(
            transcript_id=transcript.id,
            segment_index=0,
            start_seconds=0.0 if timestamp_available else None,
            end_seconds=30.0 if timestamp_available else None,
            text="Segment zero discusses retrieval augmented generation and indexing.",
        ),
        TranscriptSegment(
            transcript_id=transcript.id,
            segment_index=1,
            start_seconds=30.0 if timestamp_available else None,
            end_seconds=60.0 if timestamp_available else None,
            text="Segment one explains cosine similarity and dense embeddings.",
        ),
        TranscriptSegment(
            transcript_id=transcript.id,
            segment_index=2,
            start_seconds=60.0 if timestamp_available else None,
            end_seconds=90.0 if timestamp_available else None,
            text="Segment two evaluates benchmark metrics and latency.",
        ),
    ]
    db.add_all(segs)
    db.flush()

    comments = [
        Comment(
            video_id=video.id,
            youtube_comment_id=f"{video_id}_c1",
            author_display_name="Alice",
            original_text="Great point at 0:45 about cosine similarity and retrieval!",
            processed_text="Great point about cosine similarity and retrieval!",
            like_count=12,
        ),
        Comment(
            video_id=video.id,
            youtube_comment_id=f"{video_id}_c2",
            author_display_name="Bob",
            original_text="Buy cheap crypto followers now!!!",
            processed_text="Buy cheap crypto followers now",
            like_count=0,
        ),
        Comment(
            video_id=video.id,
            youtube_comment_id=f"{video_id}_c3",
            author_display_name="Charlie",
            original_text="Interesting podcast overall, though I am not sure which part.",
            processed_text="Interesting podcast overall though I am not sure which part",
            like_count=2,
        ),
    ]
    db.add_all(comments)
    db.flush()

    db.add_all(
        [
            CommentAnalysis(comment_id=comments[0].id, is_spam=False, spam_confidence=0.98, sentiment_label=SentimentLabel.POSITIVE),
            CommentAnalysis(comment_id=comments[1].id, is_spam=True, spam_confidence=0.99, sentiment_label=SentimentLabel.NEUTRAL),
            CommentAnalysis(comment_id=comments[2].id, is_spam=False, spam_confidence=0.90, sentiment_label=SentimentLabel.NEUTRAL),
        ]
    )

    topic_map_fp = None
    topic = None
    if with_topics:
        topic = PodcastTopic(
            transcript_id=transcript.id,
            topic_index=0,
            label="Embeddings & Search",
            keywords_json='["cosine", "embeddings"]',
            segment_count=2,
        )
        db.add(topic)
        db.flush()
        db.add_all(
            [
                TopicSegmentLink(topic_id=topic.id, segment_id=segs[0].id),
                TopicSegmentLink(topic_id=topic.id, segment_id=segs[1].id),
            ]
        )
    db.flush()
    topic_map_fp = load_transcript_topic_links(db, transcript.id).fingerprint
    db.commit()
    return video, transcript, segs, comments, topic, topic_map_fp


def _build_rich_alignment_bundle(
    transcript: Transcript,
    segs: list[TranscriptSegment],
    comments: list[Comment],
    *,
    topic: PodcastTopic | None = None,
    topic_map_fp: str | None = None,
    duration: float | None = 600.0,
):
    cfg = AlignmentMatchingConfig()
    seg_fp, cov_start, cov_end = compute_transcript_segment_fingerprint(
        transcript_id=transcript.id,
        transcript_version=transcript.version_number,
        timestamp_available=bool(transcript.timestamp_available),
        segments=segs,
    )
    hashes: list[tuple[int, str]] = []
    spam_states = {comments[0].id: "not_spam", comments[1].id: "spam", comments[2].id: "not_spam"}
    for c in comments:
        st = spam_states[c.id]
        h = compute_comment_content_hash(
            original_text=c.original_text,
            processed_text=c.processed_text,
            spam_status=st,
            is_reply=bool(c.is_reply),
            parent_youtube_comment_id=c.parent_youtube_comment_id,
            preprocessing_version=PREPROCESSING_VERSION,
            filter_spam=True,
        )
        hashes.append((c.id, h))
    src_fp = compute_source_comment_snapshot_fingerprint(hashes)
    t_status = "loaded" if topic is not None else "no_topics"
    compat_fp = compute_alignment_compatibility_fingerprint(
        transcript_id=transcript.id,
        transcript_version=transcript.version_number,
        transcript_segment_fingerprint=seg_fp,
        timestamp_available=bool(transcript.timestamp_available),
        coverage_start_seconds=cov_start,
        coverage_end_seconds=cov_end,
        video_duration_seconds=duration,
        max_timestamp_hours=24,
        timestamp_duration_tolerance_seconds=2.0,
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision="rev-sha-1234",
        embedding_dimensions=384,
        embedding_max_seq_length=256,
        embedding_batch_size=32,
        embedding_force_cpu=True,
        preprocessing_version=PREPROCESSING_VERSION,
        filter_spam=True,
        matching_config=cfg,
        topic_attribution_status=t_status,
        topic_attribution_fingerprint=topic_map_fp,
    )

    trefs = (
        [TopicAttributionRef(topic_id=topic.id, topic_index=0, label=topic.label, transcript_id=transcript.id)]
        if topic is not None
        else []
    )
    tids = [topic.id] if topic is not None else []

    m1 = SegmentMatchCandidate(
        segment_id=segs[1].id,
        segment_index=segs[1].segment_index,
        rank=1,
        similarity_score=0.72,
        raw_similarity_score=0.70,
        threshold_used=cfg.alignment_min_similarity,
        alignment_source=AlignmentSource.SEMANTIC.value,
        supporting_evidence=(
            ["semantic", "explicit_timestamp"] if transcript.timestamp_available else ["semantic"]
        ),
        start_seconds=segs[1].start_seconds,
        end_seconds=segs[1].end_seconds,
        explicit_timestamp_seconds=45.0 if transcript.timestamp_available else None,
        explicit_timestamps=[45.0] if transcript.timestamp_available else [],
        timestamp_resolution_type="exact_interval" if transcript.timestamp_available else None,
        timestamp_distance_seconds=0.0 if transcript.timestamp_available else None,
        overlapping_segment_ids=[segs[1].id] if transcript.timestamp_available else [],
        discussion_relation="direct_and_timestamp",
        evidence_group_id=1,
        topic_ids=list(tids),
        topics=list(trefs),
        warnings=["minor_note"],
    )
    m2 = SegmentMatchCandidate(
        segment_id=segs[0].id,
        segment_index=segs[0].segment_index,
        rank=2,
        similarity_score=0.61,
        raw_similarity_score=0.61,
        threshold_used=cfg.alignment_secondary_min_similarity,
        alignment_source=AlignmentSource.SEMANTIC.value,
        supporting_evidence=["semantic"],
        start_seconds=segs[0].start_seconds,
        end_seconds=segs[0].end_seconds,
        discussion_relation="adjacent_context",
        evidence_group_id=1,
        topic_ids=list(tids),
        topics=list(trefs),
    )

    parsed_ts = (
        [
            ParsedTimestampRef(
                raw_text="0:45",
                seconds=45.0,
                source_start=15,
                source_end=19,
                syntax_valid=True,
                duration_valid=True,
                within_transcript_coverage=True,
                duration_status="valid",
                context_ambiguous=False,
                usable_for_alignment=True,
            )
        ]
        if transcript.timestamp_available
        else []
    )
    ts_outcomes = (
        [
            TimestampReferenceOutcome(
                raw_text="0:45",
                seconds=45.0,
                segment_id=segs[1].id,
                segment_index=segs[1].segment_index,
                status="corroborated",
                resolution_type="exact_interval",
                distance_seconds=0.0,
                similarity_score=0.72,
                reason=None,
            )
        ]
        if transcript.timestamp_available
        else []
    )

    item1 = CommentAlignmentItem(
        comment_id=comments[0].id,
        youtube_comment_id=comments[0].youtube_comment_id,
        comment_content_hash=hashes[0][1],
        spam_status="not_spam",
        is_matched=True,
        outcome_status="matched_semantic_and_timestamp" if transcript.timestamp_available else "matched_semantic",
        primary_match=m1,
        accepted_matches=[m1, m2],
        diagnostic_candidates=[
            DiagnosticSegmentCandidate(
                segment_id=segs[1].id,
                segment_index=segs[1].segment_index,
                rank=1,
                similarity_score=0.72,
                raw_similarity_score=0.70,
                start_seconds=segs[1].start_seconds,
                end_seconds=segs[1].end_seconds,
                source_hint="semantic_top",
                explicit_timestamp_seconds=45.0 if transcript.timestamp_available else None,
                overlapping_segment_ids=[segs[1].id] if transcript.timestamp_available else [],
                topic_ids=list(tids),
                note="primary",
            )
        ],
        parsed_timestamps=parsed_ts,
        evidence_conflict=False,
        warnings=["item_warning"],
        timestamp_outcomes=ts_outcomes,
        semantic_evaluated=True,
        cache_eligible=True,
        retry_recommended=False,
    )
    item2 = CommentAlignmentItem(
        comment_id=comments[1].id,
        youtube_comment_id=comments[1].youtube_comment_id,
        comment_content_hash=hashes[1][1],
        spam_status="spam",
        is_matched=False,
        outcome_status="excluded",
        primary_match=None,
        accepted_matches=[],
        rejection_reason="spam",
        semantic_evaluated=False,
        cache_eligible=True,
        retry_recommended=False,
    )
    item3 = CommentAlignmentItem(
        comment_id=comments[2].id,
        youtube_comment_id=comments[2].youtube_comment_id,
        comment_content_hash=hashes[2][1],
        spam_status="not_spam",
        is_matched=False,
        outcome_status="unmatched",
        primary_match=None,
        accepted_matches=[],
        rejection_reason="below_min_similarity",
        ambiguity_status="clear_margin",
        diagnostic_candidates=[
            DiagnosticSegmentCandidate(
                segment_id=segs[2].id,
                segment_index=segs[2].segment_index,
                rank=1,
                similarity_score=0.21,
                raw_similarity_score=0.21,
                start_seconds=segs[2].start_seconds,
                end_seconds=segs[2].end_seconds,
                source_hint="rejected_top",
            )
        ],
        semantic_evaluated=True,
        cache_eligible=True,
        retry_recommended=False,
    )

    result = CommentAlignmentResult(
        video_id=transcript.video.video_id,
        transcript_id=transcript.id,
        transcript_version=transcript.version_number,
        selection_mode="automatic",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision="rev-sha-1234",
        alignment_algorithm_version=cfg.alignment_algorithm_version,
        configuration_snapshot=cfg.to_snapshot(),
        semantic_ready=True,
        timestamp_ready=bool(transcript.timestamp_available),
        readiness_status="ready" if transcript.timestamp_available else "semantic_only",
        topic_attribution_status=t_status,
        total_comments=3,
        eligible_comments=2,
        matched_comments=1,
        unmatched_comments=1,
        excluded_comments=1,
        failed_comments=0,
        semantic_match_count=1,
        timestamp_match_count=1 if transcript.timestamp_available else 0,
        timestamp_only_match_count=0,
        conflict_count=0,
        total_accepted_segment_matches=2,
        status=(
            CommentAlignmentRunStatus.COMPLETED.value
            if transcript.timestamp_available
            else CommentAlignmentRunStatus.SEMANTIC_ONLY_COMPLETED.value
        ),
        warnings=["run_notice"],
        items=[item1, item2, item3],
        topic_links_fingerprint=topic_map_fp,
        semantic_status="completed",
        is_degraded=False,
        cache_eligible=True,
        retry_recommended=False,
    )
    return {
        "result": result,
        "cfg": cfg,
        "seg_fp": seg_fp,
        "src_fp": src_fp,
        "compat_fp": compat_fp,
        "hashes": hashes,
    }


# ---------------------------------------------------------------------------
# Group A: Additive Schema & Disposable Live DB Preservation
# ---------------------------------------------------------------------------


def test_group_a_fresh_schema_and_legacy_table_coexistence(tmp_path: Path):
    db_path = tmp_path / "fresh_stage4b.db"
    engine, Session = _sqlite_session_factory(db_path)

    insp = inspect(engine)
    tables = set(insp.get_table_names())
    # 17 analysis tables + "users" (authentication) + 3 Discovery tables
    # (youtube_search_cache, user_interests, user_bookmarks) + "user_videos"
    # (per-user ownership). The count is pinned so that a table cannot be added
    # without updating this guard explicitly.
    assert len(tables) == 22
    assert {
        "comment_alignment_runs",
        "comment_alignment_decisions",
        "comment_alignment_segment_matches",
        "comment_transcript_matches",
        "users",
        "youtube_search_cache",
        "user_interests",
        "user_bookmarks",
        "user_videos",
    }.issubset(tables)

    # Idempotent repeated create_all
    Base.metadata.create_all(bind=engine)
    assert len(inspect(engine).get_table_names()) == 22

    with Session() as db:
        _, transcript, segs, comments, _, _ = _seed_video_fixture(db)
        # Legacy table remains usable and isolated
        legacy = CommentTranscriptMatch(
            comment_id=comments[0].id,
            transcript_id=transcript.id,
            segment_id=segs[0].id,
            similarity_score=0.5,
            is_matched=True,
            alignment_source=AlignmentSource.SEMANTIC,
        )
        db.add(legacy)
        db.commit()
        assert db.scalar(select(func.count(CommentTranscriptMatch.id))) == 1
        assert db.scalar(select(func.count(CommentAlignmentRun.id))) == 0
    engine.dispose()


def test_group_a_disposable_live_podlens_db_upgrade(tmp_path: Path):
    """create_all on a copy of the live DB adds exactly the missing tables, nothing else.

    Deliberately makes no assumption about how many tables podlens.db currently has:
    the expectation is derived from Base.metadata, so this holds before and after the
    Phase 4 tables exist in the live database.
    """
    live_db = Path(__file__).resolve().parents[1] / "podlens.db"
    if not live_db.exists():
        pytest.skip("podlens.db not present in repository root")

    copy_db = tmp_path / "podlens_stage4b_copy.db"
    shutil.copy2(live_db, copy_db)

    _TABLES_Q = (
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )

    with sqlite3.connect(copy_db) as raw:
        before_tables = {r[0]: r[1] for r in raw.execute(_TABLES_Q).fetchall()}
        before_counts = {
            name: raw.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            for name in before_tables
        }

    expected_names = set(Base.metadata.tables.keys())
    missing_before = expected_names - set(before_tables)

    engine = create_engine(f"sqlite:///{copy_db}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    with sqlite3.connect(copy_db) as raw:
        after_first = {r[0] for r in raw.execute(_TABLES_Q).fetchall()}
    # Repeat create_all idempotently
    Base.metadata.create_all(bind=engine)
    engine.dispose()

    with sqlite3.connect(copy_db) as raw:
        after_tables = {r[0]: r[1] for r in raw.execute(_TABLES_Q).fetchall()}

        # Exactly the tables that were missing were added -- no more, no fewer.
        assert set(after_tables) - set(before_tables) == missing_before
        assert set(after_tables) == set(before_tables) | expected_names
        assert expected_names.issubset(after_tables.keys())
        # The Phase 4 tables exist either way (pre-existing or just created).
        assert {
            "comment_alignment_runs",
            "comment_alignment_decisions",
            "comment_alignment_segment_matches",
        }.issubset(after_tables.keys())
        # create_all is idempotent
        assert after_first == set(after_tables)

        # All original DDLs & row counts preserved identically
        for name, ddl in before_tables.items():
            assert after_tables[name] == ddl, f"DDL changed for {name}"
            assert (
                raw.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                == before_counts[name]
            ), f"Row count changed for {name}"
        assert raw.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert raw.execute("PRAGMA foreign_key_check").fetchall() == []


# ---------------------------------------------------------------------------
# Group B: Structural Persistence, Constraints & Counter Contracts
# ---------------------------------------------------------------------------


def test_group_b_multi_match_rank_primary_and_reconstruction(tmp_path: Path):
    db_path = tmp_path / "multi_match.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        video, transcript, segs, comments, topic, topic_fp = _seed_video_fixture(db)
        bundle = _build_rich_alignment_bundle(transcript, segs, comments, topic=topic, topic_map_fp=topic_fp)

    persisted = save_comment_alignment_result(
        bundle["result"],
        transcript_segment_fingerprint=bundle["seg_fp"],
        source_comment_snapshot_fingerprint=bundle["src_fp"],
        alignment_compatibility_fingerprint=bundle["compat_fp"],
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=600.0,
        session_factory=Session,
    )
    assert persisted.accepted_segment_match_count == 2
    assert persisted.matched_comments == 1
    assert persisted.result.items[0].primary_match.segment_id == segs[1].id
    assert persisted.result.items[0].accepted_matches[1].segment_id == segs[0].id

    with Session() as db:
        loaded_run = get_comment_alignment_run(db, persisted.run_id)
        latest_run = get_latest_alignment_run(db, transcript.id)
        runs = get_alignment_runs_for_transcript(db, transcript.id)
        decisions = get_comment_alignment_decisions_with_matches(db, persisted.run_id)
        assert loaded_run is not None and latest_run is not None
        assert loaded_run.id == latest_run.id == runs[0].id
        assert len(decisions) == 3

        reconstructed = reconstruct_alignment_result(loaded_run, decisions, db=db)
        assert reconstructed.items[0].primary_match is not None
        assert reconstructed.items[0].primary_match.rank == 1
        assert len(reconstructed.items[0].accepted_matches) == 2
        assert reconstructed.items[0].parsed_timestamps[0].raw_text == "0:45"
        assert reconstructed.items[0].timestamp_outcomes[0].status == "corroborated"
        assert reconstructed.items[0].diagnostic_candidates[0].note == "primary"
        assert reconstructed.items[0].accepted_matches[0].topics[0].label == "Embeddings & Search"
        assert reconstructed.items[0].accepted_matches[0].raw_similarity_score == pytest.approx(0.70)
        assert reconstructed.items[0].accepted_matches[0].similarity_score == pytest.approx(0.72)
        assert reconstructed.items[1].outcome_status == "excluded"
        assert reconstructed.items[2].outcome_status == "unmatched"
        assert reconstructed.items[2].ambiguity_status == "clear_margin"

        rep = validate_run_historical_completeness(db, loaded_run, decisions)
        assert rep.is_complete is True
    engine.dispose()


def test_group_b_db_unique_and_check_constraints(tmp_path: Path):
    db_path = tmp_path / "constraints.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, comments, topic, topic_fp = _seed_video_fixture(db)
        bundle = _build_rich_alignment_bundle(transcript, segs, comments, topic=topic, topic_map_fp=topic_fp)

    persisted = save_comment_alignment_result(
        bundle["result"],
        transcript_segment_fingerprint=bundle["seg_fp"],
        source_comment_snapshot_fingerprint=bundle["src_fp"],
        alignment_compatibility_fingerprint=bundle["compat_fp"],
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=600.0,
        session_factory=Session,
    )

    # Unique (alignment_run_id, comment_id)
    with Session() as db:
        dup_dec = CommentAlignmentDecision(
            alignment_run_id=persisted.run_id,
            transcript_id=transcript.id,
            comment_id=comments[0].id,
            youtube_comment_id_snapshot=comments[0].youtube_comment_id,
            comment_content_hash="x" * 64,
            alignment_compatibility_fingerprint=bundle["compat_fp"],
            spam_status="not_spam",
            outcome_status="unmatched",
            is_matched=False,
            semantic_evaluated=True,
            cache_eligible=True,
            retry_recommended=False,
            expected_match_count=0,
        )
        db.add(dup_dec)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

    # Unique (decision_id, segment_id) & (decision_id, rank) & check sim range
    with Session() as db:
        dec0 = db.scalars(
            select(CommentAlignmentDecision).where(
                CommentAlignmentDecision.alignment_run_id == persisted.run_id,
                CommentAlignmentDecision.comment_id == comments[0].id,
            )
        ).one()

        # Duplicate segment_id on rank 3
        db.add(
            CommentAlignmentSegmentMatch(
                decision_id=dec0.id,
                segment_id=segs[0].id,
                segment_index_snapshot=0,
                segment_start_seconds_snapshot=0.0,
                segment_end_seconds_snapshot=30.0,
                rank=3,
                similarity_score=0.4,
                raw_similarity_score=0.4,
                threshold_used=0.35,
                alignment_source="semantic",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Duplicate rank 1 on unused segment 2
        db.add(
            CommentAlignmentSegmentMatch(
                decision_id=dec0.id,
                segment_id=segs[2].id,
                segment_index_snapshot=2,
                segment_start_seconds_snapshot=60.0,
                segment_end_seconds_snapshot=90.0,
                rank=1,
                similarity_score=0.4,
                raw_similarity_score=0.4,
                threshold_used=0.35,
                alignment_source="semantic",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

        # Out-of-range similarity score (>1.0)
        db.add(
            CommentAlignmentSegmentMatch(
                decision_id=dec0.id,
                segment_id=segs[2].id,
                segment_index_snapshot=2,
                segment_start_seconds_snapshot=60.0,
                segment_end_seconds_snapshot=90.0,
                rank=3,
                similarity_score=1.5,
                raw_similarity_score=0.4,
                threshold_used=0.35,
                alignment_source="semantic",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
    engine.dispose()


def test_group_b_nullable_ts_only_failed_unknown_spam_and_non_contiguous_rank_rejection(tmp_path: Path):
    db_path = tmp_path / "special_states.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, comments, _, topic_fp = _seed_video_fixture(db, with_topics=False)
        # Set comment 3 spam to unknown (delete CommentAnalysis)
        db.query(CommentAnalysis).filter(CommentAnalysis.comment_id == comments[2].id).delete()
        db.commit()

    with Session() as db:
        transcript = db.get(Transcript, transcript.id)
        segs = list(db.scalars(select(TranscriptSegment).where(TranscriptSegment.transcript_id == transcript.id).order_by(TranscriptSegment.segment_index)).all())
        comments = list(db.scalars(select(Comment).where(Comment.video_id == transcript.video_id).order_by(Comment.id)).all())
        cfg = AlignmentMatchingConfig()
        seg_fp, cov_s, cov_e = compute_transcript_segment_fingerprint(
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            timestamp_available=True,
            segments=segs,
        )
        h0 = compute_comment_content_hash(
            original_text=comments[0].original_text,
            processed_text=comments[0].processed_text,
            spam_status="not_spam",
            is_reply=False,
            parent_youtube_comment_id=None,
            preprocessing_version=PREPROCESSING_VERSION,
            filter_spam=True,
        )
        h1 = compute_comment_content_hash(
            original_text=comments[1].original_text,
            processed_text=comments[1].processed_text,
            spam_status="spam",
            is_reply=False,
            parent_youtube_comment_id=None,
            preprocessing_version=PREPROCESSING_VERSION,
            filter_spam=True,
        )
        h2 = compute_comment_content_hash(
            original_text=comments[2].original_text,
            processed_text=comments[2].processed_text,
            spam_status="unknown",
            is_reply=False,
            parent_youtube_comment_id=None,
            preprocessing_version=PREPROCESSING_VERSION,
            filter_spam=True,
        )
        src_fp = compute_source_comment_snapshot_fingerprint([(comments[0].id, h0), (comments[1].id, h1), (comments[2].id, h2)])
        compat_fp = compute_alignment_compatibility_fingerprint(
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            transcript_segment_fingerprint=seg_fp,
            timestamp_available=True,
            coverage_start_seconds=cov_s,
            coverage_end_seconds=cov_e,
            video_duration_seconds=600.0,
            max_timestamp_hours=24,
            timestamp_duration_tolerance_seconds=2.0,
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
            embedding_model_revision="rev1",
            embedding_dimensions=384,
            embedding_max_seq_length=256,
            embedding_batch_size=32,
            embedding_force_cpu=True,
            preprocessing_version=PREPROCESSING_VERSION,
            filter_spam=True,
            matching_config=cfg,
            topic_attribution_status="no_topics",
            topic_attribution_fingerprint=topic_fp,
        )

    # Timestamp-only match with NULL similarity + failed comment + unknown spam
    ts_only_match = SegmentMatchCandidate(
        segment_id=segs[1].id,
        segment_index=segs[1].segment_index,
        rank=1,
        similarity_score=None,
        raw_similarity_score=None,
        threshold_used=None,
        alignment_source=AlignmentSource.EXPLICIT_TIMESTAMP.value,
        supporting_evidence=["explicit_timestamp"],
        start_seconds=segs[1].start_seconds,
        end_seconds=segs[1].end_seconds,
        explicit_timestamp_seconds=45.0,
        explicit_timestamps=[45.0],
        timestamp_resolution_type="exact_interval",
        timestamp_distance_seconds=0.0,
    )
    items = [
        CommentAlignmentItem(
            comment_id=comments[0].id,
            youtube_comment_id=comments[0].youtube_comment_id,
            comment_content_hash=h0,
            spam_status="not_spam",
            is_matched=True,
            outcome_status="matched_timestamp_only",
            primary_match=ts_only_match,
            accepted_matches=[ts_only_match],
            semantic_evaluated=False,
            cache_eligible=True,
            retry_recommended=False,
        ),
        CommentAlignmentItem(
            comment_id=comments[1].id,
            youtube_comment_id=comments[1].youtube_comment_id,
            comment_content_hash=h1,
            spam_status="spam",
            is_matched=False,
            outcome_status="excluded",
            primary_match=None,
            rejection_reason="spam",
            semantic_evaluated=False,
            cache_eligible=True,
            retry_recommended=False,
        ),
        CommentAlignmentItem(
            comment_id=comments[2].id,
            youtube_comment_id=comments[2].youtube_comment_id,
            comment_content_hash=h2,
            spam_status="unknown",
            is_matched=False,
            outcome_status="failed",
            primary_match=None,
            rejection_reason="comment_encoding_failed",
            semantic_evaluated=False,
            cache_eligible=False,
            retry_recommended=True,
        ),
    ]
    res = CommentAlignmentResult(
        video_id="vid_p4_001",
        transcript_id=transcript.id,
        transcript_version=1,
        selection_mode="automatic",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision="rev1",
        alignment_algorithm_version=cfg.alignment_algorithm_version,
        configuration_snapshot=cfg.to_snapshot(),
        semantic_ready=False,
        timestamp_ready=True,
        readiness_status="timestamp_only",
        topic_attribution_status="no_topics",
        total_comments=3,
        eligible_comments=2,
        matched_comments=1,
        unmatched_comments=0,
        excluded_comments=1,
        failed_comments=1,
        semantic_match_count=0,
        timestamp_match_count=1,
        timestamp_only_match_count=1,
        conflict_count=0,
        total_accepted_segment_matches=1,
        status=CommentAlignmentRunStatus.PARTIAL_TIMESTAMP_ONLY.value,
        items=items,
        topic_links_fingerprint=topic_fp,
        is_degraded=True,
        cache_eligible=True,
        retry_recommended=True,
    )
    persisted = save_comment_alignment_result(
        res,
        transcript_segment_fingerprint=seg_fp,
        source_comment_snapshot_fingerprint=src_fp,
        alignment_compatibility_fingerprint=compat_fp,
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=600.0,
        session_factory=Session,
    )
    with Session() as db:
        decs = get_comment_alignment_decisions_with_matches(db, persisted.run_id)
        reconstructed = reconstruct_alignment_result(get_comment_alignment_run(db, persisted.run_id), decs, db=db)
        assert reconstructed.items[0].primary_match.similarity_score is None
        assert reconstructed.items[0].outcome_status == "matched_timestamp_only"
        assert reconstructed.items[2].spam_status == "unknown"
        assert reconstructed.items[2].outcome_status == "failed"

    # Non-contiguous rank (rank=2 instead of 1) rejected
    bad_rank_match = replace(ts_only_match, rank=2)
    bad_items = [
        replace(items[0], primary_match=bad_rank_match, accepted_matches=[bad_rank_match]),
        items[1],
        items[2],
    ]
    with pytest.raises(CorruptedAlignmentPersistenceError, match="Non-contiguous match ranks"):
        save_comment_alignment_result(
            replace(res, items=bad_items),
            transcript_segment_fingerprint=seg_fp,
            source_comment_snapshot_fingerprint=src_fp,
            alignment_compatibility_fingerprint=compat_fp,
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_dimensions=384,
            video_duration_seconds=600.0,
            session_factory=Session,
        )

    # Non-finite NaN similarity score rejected before DB insert
    nan_match = replace(ts_only_match, similarity_score=float("nan"), alignment_source=AlignmentSource.SEMANTIC.value)
    nan_items = [
        replace(items[0], primary_match=nan_match, accepted_matches=[nan_match], outcome_status="matched_semantic"),
        items[1],
        items[2],
    ]
    with pytest.raises(CorruptedAlignmentPersistenceError):
        save_comment_alignment_result(
            replace(res, items=nan_items),
            transcript_segment_fingerprint=seg_fp,
            source_comment_snapshot_fingerprint=src_fp,
            alignment_compatibility_fingerprint=compat_fp,
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_dimensions=384,
            video_duration_seconds=600.0,
            session_factory=Session,
        )
    engine.dispose()


def test_group_b_cross_transcript_and_denormalized_mismatch_rejections(tmp_path: Path):
    db_path = tmp_path / "cross_checks.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, t1, segs1, comments1, _, _ = _seed_video_fixture(db, video_id="vid_a", with_topics=False)
        _, t2, segs2, _, _, _ = _seed_video_fixture(db, video_id="vid_b", with_topics=False)
        bundle = _build_rich_alignment_bundle(t1, segs1, comments1)

    # Cross-transcript accepted segment_id rejected
    bad_match = replace(bundle["result"].items[0].accepted_matches[0], segment_id=segs2[0].id)
    bad_item0 = replace(bundle["result"].items[0], primary_match=bad_match, accepted_matches=[bad_match, bundle["result"].items[0].accepted_matches[1]])
    with pytest.raises(StaleAlignmentSnapshotError):
        save_comment_alignment_result(
            replace(bundle["result"], items=[bad_item0, bundle["result"].items[1], bundle["result"].items[2]]),
            transcript_segment_fingerprint=bundle["seg_fp"],
            source_comment_snapshot_fingerprint=bundle["src_fp"],
            alignment_compatibility_fingerprint=bundle["compat_fp"],
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_dimensions=384,
            video_duration_seconds=600.0,
            session_factory=Session,
        )

    # Segment index snapshot mismatch rejected
    wrong_idx_match = replace(bundle["result"].items[0].accepted_matches[0], segment_index=99)
    wrong_idx_item = replace(bundle["result"].items[0], primary_match=wrong_idx_match, accepted_matches=[wrong_idx_match, bundle["result"].items[0].accepted_matches[1]])
    with pytest.raises(CorruptedAlignmentPersistenceError):
        save_comment_alignment_result(
            replace(bundle["result"], items=[wrong_idx_item, bundle["result"].items[1], bundle["result"].items[2]]),
            transcript_segment_fingerprint=bundle["seg_fp"],
            source_comment_snapshot_fingerprint=bundle["src_fp"],
            alignment_compatibility_fingerprint=bundle["compat_fp"],
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_dimensions=384,
            video_duration_seconds=600.0,
            session_factory=Session,
        )

    # Cross-video result.video_id rejected
    with pytest.raises(StaleAlignmentSnapshotError):
        save_comment_alignment_result(
            replace(bundle["result"], video_id="vid_b"),
            transcript_segment_fingerprint=bundle["seg_fp"],
            source_comment_snapshot_fingerprint=bundle["src_fp"],
            alignment_compatibility_fingerprint=bundle["compat_fp"],
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_dimensions=384,
            video_duration_seconds=600.0,
            session_factory=Session,
        )
    engine.dispose()


# ---------------------------------------------------------------------------
# Group C: Lossless Round-Trip & Strict JSON Corruption Rejection
# ---------------------------------------------------------------------------


def test_group_c_untimestamped_and_strict_json_corruption(tmp_path: Path):
    db_path = tmp_path / "roundtrip_corrupt.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, comments, _, topic_fp = _seed_video_fixture(
            db, video_id="vid_untime", timestamp_available=False, with_topics=False, duration=None
        )
        bundle = _build_rich_alignment_bundle(transcript, segs, comments, topic_map_fp=topic_fp, duration=None)

    persisted = save_comment_alignment_result(
        bundle["result"],
        transcript_segment_fingerprint=bundle["seg_fp"],
        source_comment_snapshot_fingerprint=bundle["src_fp"],
        alignment_compatibility_fingerprint=bundle["compat_fp"],
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=None,
        session_factory=Session,
    )

    with Session() as db:
        run_row = get_comment_alignment_run(db, persisted.run_id)
        decs = get_comment_alignment_decisions_with_matches(db, persisted.run_id)
        reconstructed = reconstruct_alignment_result(run_row, decs, db=db)
        assert reconstructed.timestamp_ready is False
        assert reconstructed.items[0].primary_match.start_seconds is None
        assert reconstructed.items[0].primary_match.end_seconds is None

        # Unsupported schema version rejection
        run_row.result_metadata_schema_version = "align-meta-v999"
        db.commit()
        with pytest.raises(CorruptedAlignmentPersistenceError, match="schema version"):
            reconstruct_alignment_result(run_row, decs, db=db)
        run_row.result_metadata_schema_version = RESULT_METADATA_SCHEMA_VERSION

        # Corrupted JSON / non-finite NaN JSON constant rejection
        decs[0].parsed_timestamps_json = "[NaN]"
        db.commit()
        with pytest.raises(CorruptedAlignmentPersistenceError, match="non-finite JSON"):
            reconstruct_alignment_result(run_row, decs, db=db)

        decs[0].parsed_timestamps_json = "{broken_json"
        db.commit()
        with pytest.raises(CorruptedAlignmentPersistenceError, match="Malformed JSON"):
            reconstruct_alignment_result(run_row, decs, db=db)

    # Direct canonical_json_dumps rejects NaN / Infinity
    with pytest.raises(CorruptedAlignmentPersistenceError):
        canonical_json_dumps({"x": float("nan")})
    with pytest.raises(CorruptedAlignmentPersistenceError):
        validate_finite_json_value([1.0, float("inf")])
    engine.dispose()


# ---------------------------------------------------------------------------
# Group G: Atomicity, Concurrency, Stale Snapshot & Caller Session Safety
# ---------------------------------------------------------------------------


def test_group_g_atomic_rollback_on_injected_failure_preserves_prior_run(tmp_path: Path):
    db_path = tmp_path / "atomic_rb.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, comments, topic, topic_fp = _seed_video_fixture(db)
        bundle = _build_rich_alignment_bundle(transcript, segs, comments, topic=topic, topic_map_fp=topic_fp)

    # First run succeeds
    p1 = save_comment_alignment_result(
        bundle["result"],
        transcript_segment_fingerprint=bundle["seg_fp"],
        source_comment_snapshot_fingerprint=bundle["src_fp"],
        alignment_compatibility_fingerprint=bundle["compat_fp"],
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=600.0,
        session_factory=Session,
    )

    # Inject OperationalError during CommentAlignmentSegmentMatch insert on second run
    # Inject SQLite failure separately on run, decision, and match INSERT statements!
    for target_table in (
        "comment_alignment_runs",
        "comment_alignment_decisions",
        "comment_alignment_segment_matches",
    ):
        @event.listens_for(engine, "before_cursor_execute")
        def _fail_on_second_run_sql(_conn, _cursor, statement, _params, _ctx, _execmany, _tbl=target_table):
            if statement.lstrip().upper().startswith("INSERT") and f"INSERT INTO {_tbl}" in statement:
                raise sqlite3.OperationalError(f"injected {_tbl} write failure")

        try:
            with pytest.raises(AlignmentPersistenceError):
                save_comment_alignment_result(
                    bundle["result"],
                    transcript_segment_fingerprint=bundle["seg_fp"],
                    source_comment_snapshot_fingerprint=bundle["src_fp"],
                    alignment_compatibility_fingerprint=bundle["compat_fp"],
                    preprocessing_version=PREPROCESSING_VERSION,
                    embedding_dimensions=384,
                    video_duration_seconds=600.0,
                    force_reprocess=True,
                    session_factory=Session,
                )
        finally:
            event.remove(engine, "before_cursor_execute", _fail_on_second_run_sql)

        with Session() as observer:
            assert observer.scalar(select(func.count(CommentAlignmentRun.id))) == 1
            assert observer.scalar(select(func.count(CommentAlignmentDecision.id))) == 3
            assert observer.scalar(select(func.count(CommentAlignmentSegmentMatch.id))) == 2
            assert get_latest_alignment_run(observer, transcript.id).id == p1.run_id
    engine.dispose()


@pytest.mark.parametrize(
    "mutation_kind",
    ["edit_comment", "edit_spam", "insert_comment", "delete_comment", "edit_segment", "regenerate_topic"],
)
def test_group_g_stale_snapshot_detection_under_concurrent_db_mutation(tmp_path: Path, mutation_kind: str):
    db_path = tmp_path / f"stale_{mutation_kind}.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        video, transcript, segs, comments, topic, topic_fp = _seed_video_fixture(db)
        bundle = _build_rich_alignment_bundle(transcript, segs, comments, topic=topic, topic_map_fp=topic_fp)

    # Simulate external concurrent writer changing DB after alignment computed in memory
    with Session() as ext:
        if mutation_kind == "edit_comment":
            c = ext.get(Comment, comments[0].id)
            c.original_text = "Completely edited comment text"
            c.processed_text = "Completely edited comment text"
        elif mutation_kind == "edit_spam":
            ca = ext.scalar(select(CommentAnalysis).where(CommentAnalysis.comment_id == comments[0].id))
            ca.is_spam = True
        elif mutation_kind == "insert_comment":
            ext.add(
                Comment(
                    video_id=video.id,
                    youtube_comment_id="vid_p4_001_c4",
                    author_display_name="Dave",
                    original_text="Brand new concurrent comment!",
                    processed_text="Brand new concurrent comment",
                )
            )
        elif mutation_kind == "delete_comment":
            ext.delete(ext.get(Comment, comments[2].id))
        elif mutation_kind == "edit_segment":
            s = ext.get(TranscriptSegment, segs[0].id)
            s.text = "Mutated segment text concurrently."
        elif mutation_kind == "regenerate_topic":
            t_new = PodcastTopic(
                transcript_id=transcript.id,
                topic_index=1,
                label="New Topic",
                keywords_json='["new"]',
                segment_count=1,
            )
            ext.add(t_new)
            ext.flush()
            ext.add(TopicSegmentLink(topic_id=t_new.id, segment_id=segs[2].id))
        ext.commit()

    with pytest.raises(StaleAlignmentSnapshotError):
        save_comment_alignment_result(
            bundle["result"],
            transcript_segment_fingerprint=bundle["seg_fp"],
            source_comment_snapshot_fingerprint=bundle["src_fp"],
            alignment_compatibility_fingerprint=bundle["compat_fp"],
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_dimensions=384,
            video_duration_seconds=600.0,
            session_factory=Session,
        )

    with Session() as db:
        assert db.scalar(select(func.count(CommentAlignmentRun.id))) == 0
    engine.dispose()


def test_group_g_sqlite_busy_raises_alignment_busy_error(tmp_path: Path):
    db_path = tmp_path / "busy_lock.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, comments, topic, topic_fp = _seed_video_fixture(db)
        bundle = _build_rich_alignment_bundle(transcript, segs, comments, topic=topic, topic_map_fp=topic_fp)

    # Hold an external SQLite IMMEDIATE writer lock so save_comment_alignment_result hits lock timeout
    holder = sqlite3.connect(db_path, timeout=0.05)
    holder.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(AlignmentBusyError):
            save_comment_alignment_result(
                bundle["result"],
                transcript_segment_fingerprint=bundle["seg_fp"],
                source_comment_snapshot_fingerprint=bundle["src_fp"],
                alignment_compatibility_fingerprint=bundle["compat_fp"],
                preprocessing_version=PREPROCESSING_VERSION,
                embedding_dimensions=384,
                video_duration_seconds=600.0,
                session_factory=Session,
            )
    finally:
        holder.rollback()
        holder.close()
    engine.dispose()


def test_group_g_caller_owned_session_commit_rollback_dirty_and_bare_savepoint_rejection(tmp_path: Path):
    db_path = tmp_path / "caller_tx.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, comments, topic, topic_fp = _seed_video_fixture(db)
        bundle = _build_rich_alignment_bundle(transcript, segs, comments, topic=topic, topic_map_fp=topic_fp)

    # Scenario 109: bare outermost savepoint WITHOUT outer BEGIN IMMEDIATE must fail
    with Session() as db:
        with db.begin_nested():
            with pytest.raises(AlignmentPersistenceError, match="not established via begin_immediate_sqlite_transaction"):
                save_comment_alignment_result_in_session(
                    db,
                    bundle["result"],
                    transcript_segment_fingerprint=bundle["seg_fp"],
                    source_comment_snapshot_fingerprint=bundle["src_fp"],
                    alignment_compatibility_fingerprint=bundle["compat_fp"],
                    preprocessing_version=PREPROCESSING_VERSION,
                    embedding_dimensions=384,
                    video_duration_seconds=600.0,
                )

    # Valid outer BEGIN IMMEDIATE + nested savepoint succeeds and stays uncommitted until caller commits
    with Session() as db:
        begin_immediate_sqlite_transaction(db)
        with db.begin_nested():
            rec = save_comment_alignment_result_in_session(
                db,
                bundle["result"],
                transcript_segment_fingerprint=bundle["seg_fp"],
                source_comment_snapshot_fingerprint=bundle["src_fp"],
                alignment_compatibility_fingerprint=bundle["compat_fp"],
                preprocessing_version=PREPROCESSING_VERSION,
                embedding_dimensions=384,
                video_duration_seconds=600.0,
            )
            assert rec.run_id is not None
        # Still invisible before caller commit
        with Session() as reader:
            assert reader.scalar(select(func.count(CommentAlignmentRun.id))) == 0
        # Caller rollback discards everything including nested savepoint!
        db.rollback()

    with Session() as reader:
        assert reader.scalar(select(func.count(CommentAlignmentRun.id))) == 0

    # Caller commit persists atomically
    with Session() as db:
        begin_immediate_sqlite_transaction(db)
        save_comment_alignment_result_in_session(
            db,
            bundle["result"],
            transcript_segment_fingerprint=bundle["seg_fp"],
            source_comment_snapshot_fingerprint=bundle["src_fp"],
            alignment_compatibility_fingerprint=bundle["compat_fp"],
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_dimensions=384,
            video_duration_seconds=600.0,
        )
        db.commit()

    with Session() as reader:
        assert reader.scalar(select(func.count(CommentAlignmentRun.id))) == 1
    engine.dispose()


# ---------------------------------------------------------------------------
# Group H: Cascade & delete_video_by_video_id under FK=ON and FK=OFF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("foreign_keys", [True, False])
def test_group_h_delete_video_and_delete_alignment_run_fk_on_and_off(tmp_path: Path, foreign_keys: bool):
    db_path = tmp_path / f"delete_fk_{foreign_keys}.db"
    engine, Session = _sqlite_session_factory(db_path, foreign_keys=foreign_keys)
    with Session() as db:
        _, t1, segs1, comments1, topic1, fp1 = _seed_video_fixture(db, video_id="vid_del_1")
        _, t2, segs2, comments2, topic2, fp2 = _seed_video_fixture(db, video_id="vid_keep_2")
        b1 = _build_rich_alignment_bundle(t1, segs1, comments1, topic=topic1, topic_map_fp=fp1)
        b2 = _build_rich_alignment_bundle(t2, segs2, comments2, topic=topic2, topic_map_fp=fp2)

    p1 = save_comment_alignment_result(
        b1["result"],
        transcript_segment_fingerprint=b1["seg_fp"],
        source_comment_snapshot_fingerprint=b1["src_fp"],
        alignment_compatibility_fingerprint=b1["compat_fp"],
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=600.0,
        session_factory=Session,
    )
    # Second run on vid_del_1 reusing decision from first run (self-referential reused_from_decision_id)
    with Session() as db:
        decs_p1 = get_comment_alignment_decisions_with_matches(db, p1.run_id)
        p1_d0_id = next(d.id for d in decs_p1 if d.comment_id == comments1[0].id)
    p1_b = save_comment_alignment_result(
        b1["result"],
        transcript_segment_fingerprint=b1["seg_fp"],
        source_comment_snapshot_fingerprint=b1["src_fp"],
        alignment_compatibility_fingerprint=b1["compat_fp"],
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=600.0,
        reused_decision_ids_by_comment_id={comments1[0].id: p1_d0_id},
        session_factory=Session,
    )
    p2 = save_comment_alignment_result(
        b2["result"],
        transcript_segment_fingerprint=b2["seg_fp"],
        source_comment_snapshot_fingerprint=b2["src_fp"],
        alignment_compatibility_fingerprint=b2["compat_fp"],
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=600.0,
        session_factory=Session,
    )

    # First test delete_alignment_run on p1 (referenced via reused_from_decision_id by p1_b!)
    with Session() as db:
        assert delete_alignment_run(db, p1.run_id) is True
        db.commit()
        p1b_dec = next(
            d
            for d in get_comment_alignment_decisions_with_matches(db, p1_b.run_id)
            if d.comment_id == comments1[0].id
        )
        assert p1b_dec is not None
        assert p1b_dec.reused_from_decision_id is None

    # Now delete entire video vid_del_1 using repository.delete_video_by_video_id
    with Session() as db:
        assert delete_video_by_video_id(db, "vid_del_1") is True
        # No dangling alignment rows remain for vid_del_1
        assert db.scalar(select(func.count(CommentAlignmentRun.id))) == 1
        assert db.scalar(select(func.count(CommentAlignmentDecision.id))) == 3
        assert db.scalar(select(func.count(CommentAlignmentSegmentMatch.id))) == 2
        assert get_comment_alignment_run(db, p2.run_id) is not None
    engine.dispose()


# ---------------------------------------------------------------------------
# Audit Additions: Sections 5, 6, 7, 10 — Hardened Caller Tx, Competing Writers,
# Distinguishability of Incomplete vs Corrupted History, Reuse Lineage & Indexes
# ---------------------------------------------------------------------------


def test_audit_sec5_caller_tx_deferred_marker_spoofing_invalidation_and_session_reuse(
    tmp_path: Path,
):
    db_path = tmp_path / "audit_caller_tx.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, comments, topic, topic_fp = _seed_video_fixture(db)
        bundle = _build_rich_alignment_bundle(
            transcript, segs, comments, topic=topic, topic_map_fp=topic_fp
        )

    call_kwargs = dict(
        transcript_segment_fingerprint=bundle["seg_fp"],
        source_comment_snapshot_fingerprint=bundle["src_fp"],
        alignment_compatibility_fingerprint=bundle["compat_fp"],
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=600.0,
    )

    # 1. Fresh session without transaction -> rejected
    with Session() as db:
        with pytest.raises(AlignmentPersistenceError):
            save_comment_alignment_result_in_session(db, bundle["result"], **call_kwargs)

    # 2. Physical BEGIN DEFERRED without writer reservation (even with spoofed db.info marker!) -> rejected
    with Session() as db:
        conn = db.connection()
        conn.exec_driver_sql("BEGIN DEFERRED")
        root_tx = db.get_transaction()
        db.info["_podlens_sqlite_physical_tx_id"] = id(root_tx)
        with pytest.raises(AlignmentPersistenceError, match="not established via begin_immediate"):
            save_comment_alignment_result_in_session(db, bundle["result"], **call_kwargs)
        db.rollback()

    # 3. Commit / rollback followed by reuse of SAME Session clears marker & blocks reuse without new BEGIN IMMEDIATE
    with Session() as db:
        begin_immediate_sqlite_transaction(db)
        rec = save_comment_alignment_result_in_session(db, bundle["result"], **call_kwargs)
        assert rec.run_id >= 1
        db.commit()
        assert "_podlens_sqlite_physical_tx_id" not in db.info

        # Reusing same Session under implicit/deferred begin without calling begin_immediate again must fail
        conn2 = db.connection()
        conn2.exec_driver_sql("BEGIN DEFERRED")
        with pytest.raises(AlignmentPersistenceError, match="not established via begin_immediate"):
            save_comment_alignment_result_in_session(db, bundle["result"], **call_kwargs)
        db.rollback()

    # 4. Rollback after valid persistence keeps marker cleared and next deferred reuse blocked
    with Session() as db:
        begin_immediate_sqlite_transaction(db)
        save_comment_alignment_result_in_session(db, bundle["result"], **call_kwargs)
        db.rollback()
        assert "_podlens_sqlite_physical_tx_id" not in db.info

    # 5. Connection invalidation / raw ROLLBACK invalidates active marker
    with Session() as db:
        begin_immediate_sqlite_transaction(db)
        db.connection().exec_driver_sql("ROLLBACK")
        with pytest.raises(AlignmentPersistenceError):
            save_comment_alignment_result_in_session(db, bundle["result"], **call_kwargs)

    with Session() as db:
        begin_immediate_sqlite_transaction(db)
        db.connection().invalidate()
        with pytest.raises(AlignmentPersistenceError):
            save_comment_alignment_result_in_session(db, bundle["result"], **call_kwargs)

    # 6. Dirty caller session rejected without flushing unrelated ORM changes
    with Session() as db:
        v_extra = Video(
            video_id="vid_dirty_unflushed",
            url="https://youtube.com/watch?v=dirty",
            title="Dirty",
        )
        db.add(v_extra)
        with pytest.raises(Exception, match="uncommitted"):
            save_comment_alignment_result_in_session(db, bundle["result"], **call_kwargs)
        db.rollback()

    # 7. Competing SQLite writer blocked while caller holds BEGIN IMMEDIATE reservation
    with Session() as db:
        begin_immediate_sqlite_transaction(db)
        competing = sqlite3.connect(db_path, timeout=0.05)
        try:
            with pytest.raises(sqlite3.OperationalError):
                competing.execute("BEGIN IMMEDIATE")
        finally:
            competing.close()
        db.rollback()

    with Session() as observer:
        assert observer.scalar(select(func.count(CommentAlignmentRun.id))) == 1
    engine.dispose()


def test_audit_sec6_competing_writer_blocked_between_revalidation_and_commit_and_lock_released(
    tmp_path: Path,
):
    db_path = tmp_path / "audit_lock_order.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, comments, topic, topic_fp = _seed_video_fixture(db)
        bundle = _build_rich_alignment_bundle(
            transcript, segs, comments, topic=topic, topic_map_fp=topic_fp
        )

    observed_events: list[str] = []

    @event.listens_for(engine, "before_cursor_execute")
    def _probe(_conn, _cursor, statement, _params, _ctx, _execmany):
        up = statement.lstrip().upper()
        if "SELECT" in up and "FROM comments" in statement:
            # While inside BEGIN IMMEDIATE revalidation, competing writer MUST already be locked out!
            c2 = sqlite3.connect(db_path, timeout=0.02)
            try:
                c2.execute("BEGIN IMMEDIATE")
                observed_events.append("UNEXPECTED_ACQUIRED")
            except sqlite3.OperationalError:
                observed_events.append("COMPETING_BLOCKED_DURING_REVALIDATION")
            finally:
                c2.close()
        elif up.startswith("INSERT INTO COMMENT_ALIGNMENT_SEGMENT_MATCHES"):
            observed_events.append("FAIL_ON_MATCH")
            raise sqlite3.OperationalError("injected mid-commit failure")

    try:
        with pytest.raises(AlignmentPersistenceError):
            save_comment_alignment_result(
                bundle["result"],
                transcript_segment_fingerprint=bundle["seg_fp"],
                source_comment_snapshot_fingerprint=bundle["src_fp"],
                alignment_compatibility_fingerprint=bundle["compat_fp"],
                preprocessing_version=PREPROCESSING_VERSION,
                embedding_dimensions=384,
                video_duration_seconds=600.0,
                session_factory=Session,
            )
    finally:
        event.remove(engine, "before_cursor_execute", _probe)

    assert "COMPETING_BLOCKED_DURING_REVALIDATION" in observed_events
    assert "UNEXPECTED_ACQUIRED" not in observed_events

    # After rollback, NO lock is retained — observer connection acquires writer lock immediately
    c3 = sqlite3.connect(db_path, timeout=0.1)
    try:
        c3.execute("BEGIN IMMEDIATE")
        c3.rollback()
    finally:
        c3.close()

    with Session() as observer:
        assert observer.scalar(select(func.count(CommentAlignmentRun.id))) == 0
    engine.dispose()


def test_audit_sec7_historical_completeness_vs_corruption_and_lineage_survival(
    tmp_path: Path,
):
    db_path = tmp_path / "audit_completeness_matrix.db"
    engine, Session = _sqlite_session_factory(db_path, foreign_keys=False)
    with Session() as db:
        _, transcript, segs, comments, topic, topic_fp = _seed_video_fixture(db)
        _, t_other, segs_other, _, _, _ = _seed_video_fixture(
            db, video_id="vid_other_sec7", with_topics=False
        )
        bundle = _build_rich_alignment_bundle(
            transcript, segs, comments, topic=topic, topic_map_fp=topic_fp
        )

    p1 = save_comment_alignment_result(
        bundle["result"],
        transcript_segment_fingerprint=bundle["seg_fp"],
        source_comment_snapshot_fingerprint=bundle["src_fp"],
        alignment_compatibility_fingerprint=bundle["compat_fp"],
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=600.0,
        session_factory=Session,
    )
    with Session() as db:
        d0_id = next(
            d.id
            for d in get_comment_alignment_decisions_with_matches(db, p1.run_id)
            if d.comment_id == comments[0].id
        )
    # Run 2 copies/reuses decision d0 from Run 1
    p2 = save_comment_alignment_result(
        bundle["result"],
        transcript_segment_fingerprint=bundle["seg_fp"],
        source_comment_snapshot_fingerprint=bundle["src_fp"],
        alignment_compatibility_fingerprint=bundle["compat_fp"],
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=600.0,
        reused_decision_ids_by_comment_id={comments[0].id: d0_id},
        session_factory=Session,
    )

    # Deleting source Run 1 nullifies reused_from_decision_id on Run 2 WITHOUT invalidating Run 2!
    with Session() as db:
        assert delete_alignment_run(db, p1.run_id) is True
        db.commit()
        r2 = get_comment_alignment_run(db, p2.run_id)
        decs2 = get_comment_alignment_decisions_with_matches(db, p2.run_id)
        assert decs2[0].reused_from_decision_id is None
        assert validate_run_historical_completeness(db, r2, decs2).is_complete is True
        rec2 = reconstruct_alignment_result(r2, decs2, db=db)
        assert rec2.matched_comments == 1

    # Now test corruption vs incompleteness distinctions in isolated in-memory clones/mutations:
    with Session() as db:
        r2 = get_comment_alignment_run(db, p2.run_id)
        decs2 = get_comment_alignment_decisions_with_matches(db, p2.run_id)

        # (a) Corrupt compat_fp relationship -> CorruptedAlignmentPersistenceError
        orig_fp = decs2[0].alignment_compatibility_fingerprint
        decs2[0].alignment_compatibility_fingerprint = "tampered_fp"
        with pytest.raises(CorruptedAlignmentPersistenceError):
            reconstruct_alignment_result(r2, decs2, db=db)
        decs2[0].alignment_compatibility_fingerprint = orig_fp

        # (b) Corrupt denormalized video_id_snapshot -> CorruptedAlignmentPersistenceError
        orig_vid = r2.video_id_snapshot
        r2.video_id_snapshot = "vid_other_sec7"
        with pytest.raises(CorruptedAlignmentPersistenceError):
            reconstruct_alignment_result(r2, decs2, db=db)
        r2.video_id_snapshot = orig_vid

        # (c) Cross-transcript segment relationship -> CorruptedAlignmentPersistenceError
        orig_seg_id = decs2[0].segment_matches[0].segment_id
        decs2[0].segment_matches[0].segment_id = segs_other[0].id
        with pytest.raises(CorruptedAlignmentPersistenceError):
            reconstruct_alignment_result(r2, decs2, db=db)
        decs2[0].segment_matches[0].segment_id = orig_seg_id

        # (d) Invalid nested timestamp status / span / match asymmetric snapshot -> CorruptedAlignmentPersistenceError
        orig_ts_out = decs2[0].timestamp_outcomes_json
        decs2[0].timestamp_outcomes_json = '[{"raw_text":"0:45","seconds":45.0,"segment_id":null,"segment_index":null,"status":"bogus_status","resolution_type":null,"distance_seconds":null,"similarity_score":null,"reason":null}]'
        with pytest.raises(CorruptedAlignmentPersistenceError):
            reconstruct_alignment_result(r2, decs2, db=db)
        decs2[0].timestamp_outcomes_json = orig_ts_out

        orig_start = decs2[0].segment_matches[0].segment_start_seconds_snapshot
        decs2[0].segment_matches[0].segment_start_seconds_snapshot = None
        with pytest.raises(CorruptedAlignmentPersistenceError):
            reconstruct_alignment_result(r2, decs2, db=db)
        decs2[0].segment_matches[0].segment_start_seconds_snapshot = orig_start

        # (e) Tampered non-contiguous rank [1, 3] with expected_match_count=2 -> CorruptedAlignmentPersistenceError
        orig_rank2 = decs2[0].segment_matches[1].rank
        decs2[0].segment_matches[1].rank = 3
        with pytest.raises(CorruptedAlignmentPersistenceError):
            reconstruct_alignment_result(r2, decs2, db=db)
        decs2[0].segment_matches[1].rank = orig_rank2

        # (f) Delete rank-1 match row (while rank-2 remains) -> HistoricalAlignmentIncompleteError
        db.delete(decs2[0].segment_matches[0])
        db.commit()

    with Session() as db:
        r2 = get_comment_alignment_run(db, p2.run_id)
        decs2 = get_comment_alignment_decisions_with_matches(db, p2.run_id)
        rep = validate_run_historical_completeness(db, r2, decs2)
        assert rep.is_complete is False
        with pytest.raises(HistoricalAlignmentIncompleteError):
            reconstruct_alignment_result(r2, decs2, db=db)

        # (g) Missing parent Comment under FK=OFF -> HistoricalAlignmentIncompleteError
        db.execute(text(f"DELETE FROM comments WHERE id = {comments[2].id}"))
        db.commit()
        decs2_after = get_comment_alignment_decisions_with_matches(db, p2.run_id)
        rep2 = validate_run_historical_completeness(db, r2, decs2_after)
        assert rep2.is_complete is False
        assert any("missing_source_comments" in reason for reason in rep2.reasons)
    engine.dispose()


def test_audit_sec10_schema_indexes_and_unique_constraint_names(tmp_path: Path):
    db_path = tmp_path / "audit_indexes.db"
    engine, _ = _sqlite_session_factory(db_path)
    insp = inspect(engine)

    run_idx = {idx["name"] for idx in insp.get_indexes("comment_alignment_runs")}
    dec_idx = {idx["name"] for idx in insp.get_indexes("comment_alignment_decisions")}
    match_idx = {idx["name"] for idx in insp.get_indexes("comment_alignment_segment_matches")}
    dec_uq = {uq["name"] for uq in insp.get_unique_constraints("comment_alignment_decisions")}
    match_uq = {uq["name"] for uq in insp.get_unique_constraints("comment_alignment_segment_matches")}

    assert {"ix_align_runs_transcript_created", "ix_align_runs_compat_status"}.issubset(run_idx)
    assert {"ix_align_decisions_cache_lookup", "ix_align_decisions_comment_id"}.issubset(dec_idx)
    assert "ix_align_seg_matches_segment_id" in match_idx
    assert "uq_align_decision_run_comment" in dec_uq
    assert {"uq_align_seg_match_decision_segment", "uq_align_seg_match_decision_rank"}.issubset(match_uq)
    engine.dispose()

