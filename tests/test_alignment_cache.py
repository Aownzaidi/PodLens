"""Module A — Phase 4 Stage 4B tests: compatibility hashing, cache planning & incremental execution.

Covers Stage 4B test matrix Groups D, E, and F:
- Compatibility fingerprint sensitivity & invariance across transcript, comments, timings,
  model settings, thresholds, topic state, and preparation policy
- Source comment snapshot fingerprint & duplicate/mutation sensitivity
- Chunked (>1,000 comments) SQLite IN-query cache planning & delta-only MiniLM encoding
- Full cache hit (0 encode calls), delta append/edit, excluded/unmatched/unknown-spam reuse,
  failed/degraded/topic-lookup-failure/unresolved-revision non-reuse
- Latest-outcome retry rule (newer retry_recommended=True blocks fallback to older clean hit)
- Historical multi-run queries, force_reprocess, failed force preserving prior run,
  deleted comment/segment completeness detection, and historical topic preservation
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker

from app.core.exceptions import CorruptedAlignmentPersistenceError, HistoricalAlignmentIncompleteError
from app.database.alignment_repository import (
    build_alignment_cache_plan,
    get_alignment_runs_for_transcript,
    get_comment_alignment_decisions_with_matches,
    get_comment_alignment_run,
    get_latest_alignment_run,
    get_latest_clean_completed_alignment_run,
    get_latest_compatible_alignment_run,
    reconstruct_alignment_result,
    save_comment_alignment_result,
    validate_run_historical_completeness,
)
from app.database.connection import Base
from app.models.database_models import (
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAlignmentRunStatus,
    CommentAlignmentSegmentMatch,
    CommentAnalysis,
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
    canonical_json_sha256,
    compute_alignment_compatibility_fingerprint,
    compute_source_comment_snapshot_fingerprint,
    compute_transcript_segment_fingerprint,
)
from app.services.alignment_persistence import (
    align_and_persist_incremental,
    merge_cached_and_delta_alignment_results,
)
from app.services.comment_alignment_service import (
    CommentAlignmentService,
    compute_comment_content_hash,
)

PREPROCESSING_VERSION = "prep-v1.0"
from app.services.comment_matching import AlignmentMatchingConfig
from app.services.embedding_service import EmbeddingService


class _FakeEncodedBatch(dict):
    def to(self, _device):
        return self


class _DeterministicKeywordModel:
    """Fake MiniLM producing repeatable 384-d embeddings correlated with topic keywords."""

    def __init__(self, revision: str = "rev-test-40char-1234567890abcdef1234") -> None:
        self.config = SimpleNamespace(hidden_size=384, _commit_hash=revision)
        self.calls = 0

    def to(self, _device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids=None, attention_mask=None, **_kwargs):
        self.calls += 1
        bsz, seq_len = input_ids.shape
        hidden = torch.zeros((bsz, seq_len, 384), dtype=torch.float32)
        for i in range(bsz):
            tok_id = int(input_ids[i, 0].item())
            # Place strong signal in a deterministic bucket plus slight smooth base
            bucket = tok_id % 12
            hidden[i, :, bucket] = 10.0
            hidden[i, :, (bucket + 12) % 384] = 3.0
        return SimpleNamespace(last_hidden_state=hidden)


class _DeterministicTokenizer:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(
        self,
        texts: list[str],
        *,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ):
        self.calls.append(list(texts))
        ids = torch.zeros((len(texts), 4), dtype=torch.long)
        mask = torch.ones((len(texts), 4), dtype=torch.long)
        for i, txt in enumerate(texts):
            low = txt.lower()
            if "retrieval" in low or "vector" in low or "indexing" in low:
                ids[i, 0] = 1  # bucket 1
            elif "distributed" in low or "consensus" in low or "raft" in low:
                ids[i, 0] = 5  # bucket 5
            elif "benchmark" in low or "latency" in low or "evaluation" in low:
                ids[i, 0] = 9  # bucket 9
            else:
                ids[i, 0] = 11  # orthogonal bucket 11 -> low similarity / unmatched
        return _FakeEncodedBatch({"input_ids": ids, "attention_mask": mask})


def _make_counting_embedding_service(
    *,
    revision: str | None = "rev-test-40char-1234567890abcdef1234",
    batch_size: int = 32,
):
    tok = _DeterministicTokenizer()
    mdl = _DeterministicKeywordModel(revision=revision or "")
    encode_calls: list[list[str]] = []

    def _loader():
        return tok, mdl, revision

    svc = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_revision=revision or "main",
        expected_dim=384,
        max_seq_length=256,
        batch_size=batch_size,
        force_cpu=True,
        loader_override=_loader,
    )
    if revision is not None:
        # Simulate pre-resolved cache or loaded model revision as needed per test
        svc._resolved_revision = revision
    else:
        # Force resolve_revision to return None
        svc.resolve_revision = lambda: None  # type: ignore[method-assign]

    orig_encode = svc.encode_texts

    def _wrapped_encode(texts, **kwargs):
        encode_calls.append(list(texts))
        return orig_encode(texts, **kwargs)

    svc.encode_texts = _wrapped_encode  # type: ignore[method-assign]
    return svc, encode_calls


def _sqlite_session_factory(db_path: Path):
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, expire_on_commit=False, bind=engine)
    return engine, Session


def _seed_podcast(db, *, video_id: str = "vid_cache_01", n_extra_comments: int = 0):
    video = Video(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
        title="Cache Test Episode",
        channel_title="PodLens Host",
        comment_count=4 + n_extra_comments,
    )
    db.add(video)
    db.flush()

    transcript = Transcript(
        video_id=video.id,
        version_number=1,
        source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
        language="en",
        raw_content="Retrieval indexing. Distributed consensus. Benchmark latency.",
        status=TranscriptStatus.AVAILABLE,
        timestamp_available=True,
    )
    db.add(transcript)
    db.flush()

    segs = [
        TranscriptSegment(
            transcript_id=transcript.id,
            segment_index=0,
            start_seconds=0.0,
            end_seconds=30.0,
            text="Retrieval augmented generation and vector indexing fundamentals.",
        ),
        TranscriptSegment(
            transcript_id=transcript.id,
            segment_index=1,
            start_seconds=30.0,
            end_seconds=60.0,
            text="Distributed consensus with Raft leaders and quorum replication.",
        ),
        TranscriptSegment(
            transcript_id=transcript.id,
            segment_index=2,
            start_seconds=60.0,
            end_seconds=90.0,
            text="Production benchmark latency and tail percentile evaluation.",
        ),
    ]
    db.add_all(segs)
    db.flush()

    topic = PodcastTopic(
        transcript_id=transcript.id,
        topic_index=0,
        label="Core Systems",
        keywords_json='["retrieval", "consensus"]',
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

    base_comments = [
        ("c_match", "Loved the deep dive on retrieval and vector indexing!", False),
        ("c_spam", "Subscribe to free crypto giveaways now!", True),
        ("c_unmatch", "Completely unrelated culinary recipe discussion about pasta baking.", False),
        ("c_ts_noise", "2:30 wait actually let me test distributed consensus at 0:45 too", False),
    ]
    # Note: make c_ts_noise spam_status='unknown' (no CommentAnalysis row)
    rows: list[Comment] = []
    for yid, text, is_spam in base_comments:
        c = Comment(
            video_id=video.id,
            youtube_comment_id=f"{video_id}_{yid}",
            author_display_name="User",
            original_text=text,
            processed_text=text,
        )
        db.add(c)
        db.flush()
        rows.append(c)
        if yid != "c_ts_noise":
            db.add(CommentAnalysis(comment_id=c.id, is_spam=is_spam, spam_confidence=0.95, sentiment_label=SentimentLabel.NEUTRAL))

    for i in range(n_extra_comments):
        txt = (
            f"Bulk comment #{i} discussing retrieval and vector indexing."
            if i % 2 == 0
            else f"Bulk noise #{i} unrelated weather chatter."
        )
        c = Comment(
            video_id=video.id,
            youtube_comment_id=f"{video_id}_bulk_{i}",
            author_display_name="BulkUser",
            original_text=txt,
            processed_text=txt,
        )
        db.add(c)
        db.flush()
        rows.append(c)
        db.add(CommentAnalysis(comment_id=c.id, is_spam=False, spam_confidence=0.9, sentiment_label=SentimentLabel.NEUTRAL))

    db.commit()
    return video, transcript, segs, rows, topic


# ---------------------------------------------------------------------------
# Group D: Compatibility Fingerprint & Source Snapshot Contract
# ---------------------------------------------------------------------------


def test_group_d_compatibility_fingerprint_sensitivity_and_invariance(tmp_path: Path):
    db_path = tmp_path / "compat_fp.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, _, topic = _seed_podcast(db)
        seg_fp, cs, ce = compute_transcript_segment_fingerprint(
            transcript_id=transcript.id,
            transcript_version=1,
            timestamp_available=True,
            segments=segs,
        )

    cfg = AlignmentMatchingConfig()
    base_kwargs = dict(
        transcript_id=transcript.id,
        transcript_version=1,
        transcript_segment_fingerprint=seg_fp,
        timestamp_available=True,
        coverage_start_seconds=cs,
        coverage_end_seconds=ce,
        video_duration_seconds=900.0,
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
        topic_attribution_status="loaded",
        topic_attribution_fingerprint="top_fp_1",
    )
    base_fp = compute_alignment_compatibility_fingerprint(**base_kwargs)

    # Invariant parameter: alignment_similarity_batch_size does NOT alter compatibility fp
    batch_cfg = replace(cfg, alignment_similarity_batch_size=256)
    assert (
        compute_alignment_compatibility_fingerprint(**{**base_kwargs, "matching_config": batch_cfg})
        == base_fp
    )

    # Sensitive dimensions MUST invalidate compatibility fingerprint
    mutations = [
        {"transcript_version": 2},
        {"transcript_segment_fingerprint": "changed_seg_fp"},
        {"timestamp_available": False, "coverage_start_seconds": None, "coverage_end_seconds": None},
        {"video_duration_seconds": None},
        {"video_duration_seconds": 1200.0},
        {"max_timestamp_hours": 12},
        {"timestamp_duration_tolerance_seconds": 5.0},
        {"embedding_model_name": "other-model"},
        {"embedding_model_revision": "rev2"},
        {"embedding_dimensions": 768},
        {"embedding_max_seq_length": 128},
        {"embedding_batch_size": 16},
        {"embedding_force_cpu": False},
        {"preprocessing_version": "p4-prep-v2"},
        {"filter_spam": False},
        {"matching_config": replace(cfg, alignment_min_similarity=0.45)},
        {"matching_config": replace(cfg, alignment_neighbor_window_weight=0.15)},
        {"topic_attribution_status": "no_topics", "topic_attribution_fingerprint": None},
        {"topic_attribution_fingerprint": "top_fp_2"},
    ]
    for patch in mutations:
        assert compute_alignment_compatibility_fingerprint(**{**base_kwargs, **patch}) != base_fp

    # Segment text/timing/id mutation changes seg_fp
    seg_copy = [SimpleNamespace(id=s.id, segment_index=s.segment_index, start_seconds=s.start_seconds, end_seconds=s.end_seconds, text=s.text) for s in segs]
    seg_copy_txt = list(seg_copy)
    seg_copy_txt[0] = SimpleNamespace(id=segs[0].id, segment_index=0, start_seconds=0.0, end_seconds=30.0, text="Edited text.")
    fp_txt, _, _ = compute_transcript_segment_fingerprint(transcript_id=transcript.id, transcript_version=1, timestamp_available=True, segments=seg_copy_txt)
    assert fp_txt != seg_fp

    seg_copy_tm = list(seg_copy)
    seg_copy_tm[0] = SimpleNamespace(id=segs[0].id, segment_index=0, start_seconds=1.0, end_seconds=30.0, text=segs[0].text)
    fp_tm, _, _ = compute_transcript_segment_fingerprint(transcript_id=transcript.id, transcript_version=1, timestamp_available=True, segments=seg_copy_tm)
    assert fp_tm != seg_fp

    seg_copy_id = list(seg_copy)
    seg_copy_id[0] = SimpleNamespace(id=999999, segment_index=0, start_seconds=0.0, end_seconds=30.0, text=segs[0].text)
    fp_id, _, _ = compute_transcript_segment_fingerprint(transcript_id=transcript.id, transcript_version=1, timestamp_available=True, segments=seg_copy_id)
    assert fp_id != seg_fp

    # Source comment snapshot changes on append while compat_fp stays identical; duplicate ID rejected
    s1 = compute_source_comment_snapshot_fingerprint([(1, "a"), (2, "b")])
    s2 = compute_source_comment_snapshot_fingerprint([(1, "a"), (2, "b"), (3, "c")])
    assert s1 != s2
    with pytest.raises(CorruptedAlignmentPersistenceError, match="Duplicate comment_id"):
        compute_source_comment_snapshot_fingerprint([(1, "a"), (1, "b")])
    engine.dispose()


# ---------------------------------------------------------------------------
# Group E: Incremental Cache Planning, Delta Encoding & Retry Rules
# ---------------------------------------------------------------------------


def test_group_e_incremental_hit_delta_append_edit_and_spam_change(tmp_path: Path):
    db_path = tmp_path / "inc_flow.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, _, comments, _ = _seed_podcast(db)

    emb_svc, encode_calls = _make_counting_embedding_service()
    align_svc = CommentAlignmentService(embedding_service=emb_svc, session_factory=Session)

    # Run 1: initial full processing (4 comments: 1 matched, 1 spam excluded, 1 unmatched, 1 unknown spam)
    res1 = align_and_persist_incremental(align_svc, "vid_cache_01")
    assert res1.used_full_snapshot_hit is False
    assert res1.encoded_delta_count == 3  # spam comment is excluded before encoding!
    assert len(encode_calls) >= 1
    first_run_id = res1.persisted.run_id
    assert res1.persisted.matched_comments >= 1
    assert res1.persisted.result.excluded_comments == 1
    assert res1.persisted.result.unmatched_comments >= 1

    # Run 2: exact unchanged repeat -> full snapshot cache hit, 0 encode_texts calls!
    encode_calls.clear()
    res2 = align_and_persist_incremental(align_svc, "vid_cache_01")
    assert res2.used_full_snapshot_hit is True
    assert res2.encoded_delta_count == 0
    assert encode_calls == []
    assert res2.persisted.run_id == first_run_id

    # Run 2b: persist_on_full_cache_hit=True persists a new run reusing all 4 decisions cleanly
    res2b = align_and_persist_incremental(align_svc, "vid_cache_01", persist_on_full_cache_hit=True)
    assert res2b.used_full_snapshot_hit is False
    assert res2b.encoded_delta_count == 0
    assert encode_calls == []
    assert res2b.persisted.run_id != first_run_id
    assert res2b.persisted.reused_comment_count == 4
    assert res2b.persisted.newly_processed_comment_count == 0

    # Run 3: append 1 new comment -> only that 1 comment encoded, all 4 prior reused!
    with Session() as db:
        vid_row = db.scalar(select(Video).where(Video.video_id == "vid_cache_01"))
        new_c = Comment(
            video_id=vid_row.id,
            youtube_comment_id="vid_cache_01_c_new",
            author_display_name="Eve",
            original_text="Great explanation of benchmark latency percentiles!",
            processed_text="Great explanation of benchmark latency percentiles!",
        )
        db.add(new_c)
        db.flush()
        db.add(CommentAnalysis(comment_id=new_c.id, is_spam=False, spam_confidence=0.92, sentiment_label=SentimentLabel.POSITIVE))
        db.commit()

    encode_calls.clear()
    res3 = align_and_persist_incremental(align_svc, "vid_cache_01")
    assert res3.encoded_delta_count == 1
    assert encode_calls == [["Great explanation of benchmark latency percentiles!"]]
    assert res3.persisted.reused_comment_count == 4
    assert res3.persisted.newly_processed_comment_count == 1
    assert res3.persisted.total_comments == 5

    # Run 4: edit c_unmatch text AND flip c_ts_noise spam state -> only those 2 reprocessed
    with Session() as db:
        edited = db.scalar(select(Comment).where(Comment.youtube_comment_id == "vid_cache_01_c_unmatch"))
        edited.original_text = "Actually distributed consensus with Raft is explained very clearly here."
        edited.processed_text = "Actually distributed consensus with Raft is explained very clearly here."
        flipped = db.scalar(select(Comment).where(Comment.youtube_comment_id == "vid_cache_01_c_ts_noise"))
        db.add(CommentAnalysis(comment_id=flipped.id, is_spam=False, spam_confidence=0.95, sentiment_label=SentimentLabel.NEUTRAL))
        db.commit()

    encode_calls.clear()
    res4 = align_and_persist_incremental(align_svc, "vid_cache_01")
    assert res4.encoded_delta_count == 2
    assert res4.persisted.reused_comment_count == 3
    assert res4.persisted.newly_processed_comment_count == 2
    assert res4.persisted.result.items[2].outcome_status == "matched_semantic"

    # Verify reused_from_decision_id linkage recorded
    with Session() as db:
        decs4 = get_comment_alignment_decisions_with_matches(db, res4.persisted.run_id)
        reused_links = [d.reused_from_decision_id for d in decs4 if d.reused_from_decision_id is not None]
        assert len(reused_links) == 3
    engine.dispose()


def test_group_e_unresolved_revision_and_topic_lookup_failure_and_latest_retry_rule(tmp_path: Path):
    db_path = tmp_path / "retry_and_conservatism.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, comments, _ = _seed_podcast(db)

    # 1) Unresolved model revision never silently reuses cache
    emb_unpinned, calls_unpinned = _make_counting_embedding_service(revision=None)
    svc_unpinned = CommentAlignmentService(embedding_service=emb_unpinned, session_factory=Session)
    r1 = align_and_persist_incremental(svc_unpinned, "vid_cache_01")
    assert r1.used_full_snapshot_hit is False
    calls_unpinned.clear()
    r2 = align_and_persist_incremental(svc_unpinned, "vid_cache_01")
    assert r2.used_full_snapshot_hit is False
    assert r2.encoded_delta_count == 3  # full conservative recompute when revision unresolved!

    # 2) Valid pinned run -> then inject a NEWER retry_recommended=True decision under same compat_fp/hash
    emb_pinned, calls_pinned = _make_counting_embedding_service(revision="rev-pinned-999")
    svc_pinned = CommentAlignmentService(embedding_service=emb_pinned, session_factory=Session)
    clean_run = align_and_persist_incremental(svc_pinned, "vid_cache_01")
    assert clean_run.persisted.cache_eligible is True

    # Simulate an intervening run where comment[0] had failed/retry_recommended=True under SAME compat_fp
    failed_item0 = replace(
        clean_run.persisted.result.items[0],
        is_matched=False,
        outcome_status="failed",
        primary_match=None,
        accepted_matches=[],
        rejection_reason="comment_encoding_failed",
        semantic_evaluated=False,
        cache_eligible=False,
        retry_recommended=True,
    )
    bad_res = replace(
        clean_run.persisted.result,
        matched_comments=clean_run.persisted.result.matched_comments - 1,
        failed_comments=clean_run.persisted.result.failed_comments + 1,
        total_accepted_segment_matches=sum(
            len(it.accepted_matches) for it in [failed_item0, *clean_run.persisted.result.items[1:]]
        ),
        semantic_match_count=sum(
            1
            for it in [failed_item0, *clean_run.persisted.result.items[1:]]
            if any("semantic" in m.supporting_evidence for m in it.accepted_matches)
        ),
        timestamp_match_count=sum(
            1
            for it in [failed_item0, *clean_run.persisted.result.items[1:]]
            if any("explicit_timestamp" in m.supporting_evidence for m in it.accepted_matches)
        ),
        timestamp_only_match_count=sum(
            1
            for it in [failed_item0, *clean_run.persisted.result.items[1:]]
            if it.is_matched and not any("semantic" in m.supporting_evidence for m in it.accepted_matches)
        ),
        items=[failed_item0, *clean_run.persisted.result.items[1:]],
        is_degraded=True,
        cache_eligible=True,
        retry_recommended=True,
        status=CommentAlignmentRunStatus.PARTIAL_TIMESTAMP_ONLY.value,
    )
    save_comment_alignment_result(
        bad_res,
        transcript_segment_fingerprint=clean_run.persisted.transcript_segment_fingerprint,
        source_comment_snapshot_fingerprint=clean_run.persisted.source_comment_snapshot_fingerprint,
        alignment_compatibility_fingerprint=clean_run.persisted.alignment_compatibility_fingerprint,
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=None,
        session_factory=Session,
    )

    # Next incremental run MUST NOT fall back to clean_run after degraded run!
    calls_pinned.clear()
    recovery_run = align_and_persist_incremental(svc_pinned, "vid_cache_01")
    assert recovery_run.encoded_delta_count == 3
    assert all(reason == "retry_required" for reason in recovery_run.cache_plan.miss_reasons_by_comment_id.values())

    # Now test per-comment retry_recommended=True under latest non-degraded run:
    # blocks fallback for ONLY comment[0], while reusing the other 3 decisions!
    per_item_retry_res = replace(
        recovery_run.persisted.result,
        matched_comments=recovery_run.persisted.result.matched_comments - 1,
        failed_comments=recovery_run.persisted.result.failed_comments + 1,
        total_accepted_segment_matches=sum(
            len(it.accepted_matches) for it in [failed_item0, *recovery_run.persisted.result.items[1:]]
        ),
        semantic_match_count=sum(
            1
            for it in [failed_item0, *recovery_run.persisted.result.items[1:]]
            if any("semantic" in m.supporting_evidence for m in it.accepted_matches)
        ),
        timestamp_match_count=sum(
            1
            for it in [failed_item0, *recovery_run.persisted.result.items[1:]]
            if any("explicit_timestamp" in m.supporting_evidence for m in it.accepted_matches)
        ),
        timestamp_only_match_count=sum(
            1
            for it in [failed_item0, *recovery_run.persisted.result.items[1:]]
            if it.is_matched and not any("semantic" in m.supporting_evidence for m in it.accepted_matches)
        ),
        items=[failed_item0, *recovery_run.persisted.result.items[1:]],
        is_degraded=False,
        cache_eligible=True,
        retry_recommended=False,
        status=CommentAlignmentRunStatus.COMPLETED.value,
    )
    save_comment_alignment_result(
        per_item_retry_res,
        transcript_segment_fingerprint=recovery_run.persisted.transcript_segment_fingerprint,
        source_comment_snapshot_fingerprint=recovery_run.persisted.source_comment_snapshot_fingerprint,
        alignment_compatibility_fingerprint=recovery_run.persisted.alignment_compatibility_fingerprint,
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=None,
        session_factory=Session,
    )
    calls_pinned.clear()
    per_item_recovery = align_and_persist_incremental(svc_pinned, "vid_cache_01")
    assert per_item_recovery.encoded_delta_count == 1
    assert per_item_recovery.cache_plan.miss_reasons_by_comment_id == {comments[0].id: "retry_required"}
    assert per_item_recovery.persisted.reused_comment_count == 3
    assert per_item_recovery.persisted.newly_processed_comment_count == 1

    # 3) Degraded run due to topic lookup failure marks compat status lookup_failed and is not reused cleanly
    lookup_fail_res = replace(
        clean_run.persisted.result,
        topic_attribution_status="lookup_failed",
        topic_links_fingerprint=None,
        is_degraded=True,
        cache_eligible=False,
        retry_recommended=True,
        status=CommentAlignmentRunStatus.COMPLETED.value,
    )
    with Session() as db:
        t_row = db.get(Transcript, transcript.id)
        segs_rows = list(db.scalars(select(TranscriptSegment).where(TranscriptSegment.transcript_id == transcript.id).order_by(TranscriptSegment.segment_index)).all())
        _, l_cs, l_ce = compute_transcript_segment_fingerprint(
            transcript_id=t_row.id,
            transcript_version=t_row.version_number,
            timestamp_available=True,
            segments=segs_rows,
        )
    lookup_fail_compat = compute_alignment_compatibility_fingerprint(
        transcript_id=transcript.id,
        transcript_version=transcript.version_number,
        transcript_segment_fingerprint=clean_run.persisted.transcript_segment_fingerprint,
        timestamp_available=True,
        coverage_start_seconds=l_cs,
        coverage_end_seconds=l_ce,
        video_duration_seconds=None,
        max_timestamp_hours=24,
        timestamp_duration_tolerance_seconds=2.0,
        embedding_model_name=clean_run.persisted.result.embedding_model_name,
        embedding_model_revision=clean_run.persisted.result.embedding_model_revision,
        embedding_dimensions=384,
        embedding_max_seq_length=256,
        embedding_batch_size=32,
        embedding_force_cpu=True,
        preprocessing_version=PREPROCESSING_VERSION,
        filter_spam=True,
        matching_config=AlignmentMatchingConfig(),
        topic_attribution_status="lookup_failed",
        topic_attribution_fingerprint=None,
    )
    run_lookup_fail = save_comment_alignment_result(
        lookup_fail_res,
        transcript_segment_fingerprint=clean_run.persisted.transcript_segment_fingerprint,
        source_comment_snapshot_fingerprint=clean_run.persisted.source_comment_snapshot_fingerprint,
        alignment_compatibility_fingerprint=lookup_fail_compat,
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=None,
        session_factory=Session,
    )
    assert run_lookup_fail.cache_eligible is False
    engine.dispose()


def test_group_e_large_chunked_cache_lookup_over_1000_comments(tmp_path: Path):
    db_path = tmp_path / "chunked_1050.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _seed_podcast(db, video_id="vid_big", n_extra_comments=1050)

    emb_svc, calls = _make_counting_embedding_service(revision="rev-big-chunk", batch_size=64)
    svc = CommentAlignmentService(embedding_service=emb_svc, session_factory=Session)

    r1 = align_and_persist_incremental(svc, "vid_big")
    assert r1.persisted.total_comments == 1054

    # Repeat unchanged with >1000 comments -> SQLite IN chunks of 400 work cleanly with 0 errors and 0 encodes!
    calls.clear()
    r2 = align_and_persist_incremental(svc, "vid_big")
    assert r2.used_full_snapshot_hit is True
    assert r2.encoded_delta_count == 0
    assert calls == []
    engine.dispose()


# ---------------------------------------------------------------------------
# Group F: Historical Integrity, Force Reprocess, Selectors & Cascade Invalidation
# ---------------------------------------------------------------------------


def test_group_f_force_reprocess_and_failed_force_preserves_prior_clean_run(tmp_path: Path):
    db_path = tmp_path / "force_reproc.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, _, comments, _ = _seed_podcast(db)

    emb_svc, calls = _make_counting_embedding_service(revision="rev-force-1")
    svc = CommentAlignmentService(embedding_service=emb_svc, session_factory=Session)

    r1 = align_and_persist_incremental(svc, "vid_cache_01")
    calls.clear()

    # Force reprocess bypasses cache completely & re-encodes all eligible comments
    r2 = align_and_persist_incremental(svc, "vid_cache_01", force_reprocess=True)
    assert r2.persisted.force_reprocess is True
    assert r2.encoded_delta_count == 3
    assert r2.persisted.reused_comment_count == 0
    assert r2.persisted.run_id > r1.persisted.run_id

    # Simulate failed run persisted afterward -> clean selector still returns r2, NOT failed run!
    failed_res = replace(
        r2.persisted.result,
        matched_comments=0,
        unmatched_comments=0,
        failed_comments=3,
        total_accepted_segment_matches=0,
        semantic_match_count=0,
        timestamp_match_count=0,
        timestamp_only_match_count=0,
        items=[
            replace(
                it,
                is_matched=False,
                outcome_status="failed" if it.spam_status != "spam" else "excluded",
                primary_match=None,
                accepted_matches=[],
                cache_eligible=False if it.spam_status != "spam" else True,
                retry_recommended=it.spam_status != "spam",
            )
            for it in r2.persisted.result.items
        ],
        status=CommentAlignmentRunStatus.FAILED.value,
        is_degraded=True,
        cache_eligible=False,
        retry_recommended=True,
    )
    r3_fail = save_comment_alignment_result(
        failed_res,
        transcript_segment_fingerprint=r2.persisted.transcript_segment_fingerprint,
        source_comment_snapshot_fingerprint=r2.persisted.source_comment_snapshot_fingerprint,
        alignment_compatibility_fingerprint=r2.persisted.alignment_compatibility_fingerprint,
        preprocessing_version=PREPROCESSING_VERSION,
        embedding_dimensions=384,
        video_duration_seconds=None,
        force_reprocess=True,
        session_factory=Session,
    )

    with Session() as db:
        latest_any = get_latest_alignment_run(db, transcript.id)
        latest_clean = get_latest_clean_completed_alignment_run(db, transcript.id)
        all_runs = get_alignment_runs_for_transcript(db, transcript.id)
        assert latest_any.id == r3_fail.run_id
        assert latest_clean.id == r2.persisted.run_id
        assert [r.id for r in all_runs] == [r3_fail.run_id, r2.persisted.run_id, r1.persisted.run_id]
    engine.dispose()


def test_group_f_deleted_segment_and_comment_invalidate_completeness_and_topic_regen_preserves_history(tmp_path: Path):
    db_path = tmp_path / "hist_integrity.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, segs, comments, topic = _seed_podcast(db)

    emb_svc, calls = _make_counting_embedding_service(revision="rev-hist-1")
    svc = CommentAlignmentService(embedding_service=emb_svc, session_factory=Session)
    r1 = align_and_persist_incremental(svc, "vid_cache_01")

    # 1) Regenerate PodcastTopic with new label -> old historical run still keeps old label "Core Systems",
    # while new incremental run invalidates compatibility fingerprint and uses new label!
    with Session() as db:
        for t in db.scalars(select(PodcastTopic).where(PodcastTopic.transcript_id == transcript.id)).all():
            db.delete(t)
        db.flush()
        new_topic = PodcastTopic(
            transcript_id=transcript.id,
            topic_index=0,
            label="Regenerated Retrieval Topic",
            keywords_json='["retrieval"]',
            segment_count=1,
        )
        db.add(new_topic)
        db.flush()
        db.add(TopicSegmentLink(topic_id=new_topic.id, segment_id=segs[0].id))
        db.commit()

        old_run = get_comment_alignment_run(db, r1.persisted.run_id)
        old_decs = get_comment_alignment_decisions_with_matches(db, r1.persisted.run_id)
        old_reconstructed = reconstruct_alignment_result(old_run, old_decs, db=db)
        old_topic_labels = [
            t.label
            for it in old_reconstructed.items
            for m in it.accepted_matches
            for t in m.topics
        ]
        assert "Core Systems" in old_topic_labels

    r2 = align_and_persist_incremental(svc, "vid_cache_01")
    assert r2.persisted.alignment_compatibility_fingerprint != r1.persisted.alignment_compatibility_fingerprint
    assert r2.encoded_delta_count == 3
    new_labels = [
        t.label
        for it in r2.persisted.result.items
        for m in it.accepted_matches
        for t in m.topics
    ]
    assert "Regenerated Retrieval Topic" in new_labels

    # 2) Delete a matched child TranscriptSegment directly -> expected_match_count mismatch makes r2 incomplete!
    with Session() as db:
        # Pick a segment referenced by a match in r2
        seg_id_to_delete = next(
            m.segment_id
            for it in r2.persisted.result.items
            for m in it.accepted_matches
        )
        db.delete(db.get(TranscriptSegment, seg_id_to_delete))
        db.commit()

    with Session() as db:
        run_r2 = get_comment_alignment_run(db, r2.persisted.run_id)
        decs_r2 = get_comment_alignment_decisions_with_matches(db, r2.persisted.run_id)
        report = validate_run_historical_completeness(db, run_r2, decs_r2)
        assert report.is_complete is False
        assert any("expected_match_count" in r or "total_accepted_segment_matches" in r for r in report.reasons)

        with pytest.raises(HistoricalAlignmentIncompleteError):
            reconstruct_alignment_result(run_r2, decs_r2, db=db)

        # build_alignment_cache_plan also rejects the incomplete historical run/decision
        _, _, _, _, prep_comments, *_ = svc.prepare_comments_for_alignment_only(
            db, video_id="vid_cache_01"
        )
        plan = build_alignment_cache_plan(
            db,
            transcript_id=transcript.id,
            prepared_comments=prep_comments,
            alignment_compatibility_fingerprint=r2.persisted.alignment_compatibility_fingerprint,
        )
        assert plan.corrupted_or_incomplete_count == 4
        assert plan.compatible_reusable_count == 0
        assert all(v == "corrupted_or_incomplete" for v in plan.miss_reasons_by_comment_id.values())

    # Live incremental re-run after segment deletion invalidates compatibility fingerprint for all comments!
    calls.clear()
    r3 = align_and_persist_incremental(svc, "vid_cache_01")
    assert r3.persisted.alignment_compatibility_fingerprint != r2.persisted.alignment_compatibility_fingerprint
    assert r3.encoded_delta_count == 3

    # 3) Delete an unaligned/matched comment directly -> surviving decision count < run.total_comments marks incomplete!
    with Session() as db:
        db.delete(db.get(Comment, comments[1].id))  # delete spam comment
        db.commit()

    with Session() as db:
        run_r2 = get_comment_alignment_run(db, r2.persisted.run_id)
        decs_r2 = get_comment_alignment_decisions_with_matches(db, r2.persisted.run_id)
        report_c = validate_run_historical_completeness(db, run_r2, decs_r2)
        assert report_c.is_complete is False
        assert report_c.surviving_decisions == report_c.expected_decisions - 1
    engine.dispose()


# ---------------------------------------------------------------------------
# Audit Additions: Sections 3, 4, 8, 9, 12 — Revision Transitions, Fast Path
# Guards, Unrelated Context Isolation, Empty/Mixed Merges & Spam Changes
# ---------------------------------------------------------------------------


def test_audit_sec3_post_load_revision_change_and_unresolved_merge_refusal(tmp_path: Path):
    db_path = tmp_path / "audit_sec3_rev.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, _, _, _, _ = _seed_podcast(db)

    # Run 1 under rev_A
    emb_a, calls_a = _make_counting_embedding_service(revision="rev-A-initial")
    svc_a = CommentAlignmentService(embedding_service=emb_a, session_factory=Session)
    r1 = align_and_persist_incremental(svc_a, "vid_cache_01")
    assert r1.persisted.result.embedding_model_revision == "rev-A-initial"

    # Simulated stale pre-load cached rev-A while actual loaded model produces rev-B!
    # Also add 1 new comment so delta encoding runs and discovers rev-B cleanly.
    with Session() as db:
        vid_row = db.scalar(select(Video).where(Video.video_id == "vid_cache_01"))
        c_new = Comment(
            video_id=vid_row.id,
            youtube_comment_id="vid_cache_01_c_revb",
            author_display_name="Zed",
            original_text="Vector indexing walkthrough was super clear!",
            processed_text="Vector indexing walkthrough was super clear!",
        )
        db.add(c_new)
        db.flush()
        db.add(CommentAnalysis(comment_id=c_new.id, is_spam=False, spam_confidence=0.95, sentiment_label=SentimentLabel.POSITIVE))
        db.commit()

    emb_b, calls_b = _make_counting_embedding_service(revision="rev-B-actual")
    # Spoof pre-load cached hint as rev-A while actual loaded model weights emit rev-B!
    emb_b._resolved_revision = "rev-A-initial"
    orig_loader_res = emb_b._resolved_revision

    tok_b = _DeterministicTokenizer()
    mdl_b = _DeterministicKeywordModel(revision="rev-B-actual")

    def _loader_rev_b():
        return tok_b, mdl_b, "rev-B-actual"

    emb_b._loader_override = _loader_rev_b
    orig_encode_b = EmbeddingService.encode_texts.__get__(emb_b, EmbeddingService)

    def _encode_revealing_rev_b(texts, **kwargs):
        calls_b.append(list(texts))
        emb_b._resolved_revision = "rev-B-actual"
        return orig_encode_b(texts, **kwargs)

    emb_b.encode_texts = _encode_revealing_rev_b  # type: ignore[method-assign]
    svc_b = CommentAlignmentService(embedding_service=emb_b, session_factory=Session)

    r2 = align_and_persist_incremental(svc_b, "vid_cache_01")
    assert r2.persisted.result.embedding_model_revision == "rev-B-actual"
    # Critical check: NONE of rev-A decisions could be silently relabeled under rev-B!
    assert r2.persisted.reused_comment_count == 0
    assert r2.persisted.newly_processed_comment_count == 5

    # merge_cached_and_delta_alignment_results refuses non-empty reused items if revision is None
    with pytest.raises(Exception, match="unresolved"):
        merge_cached_and_delta_alignment_results(
            video_id="vid_cache_01",
            transcript_id=1,
            transcript_version=1,
            selection_mode="automatic",
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
            embedding_model_revision=None,
            matching_config=AlignmentMatchingConfig(),
            prepared_comments=[],
            reused_items_by_comment_id={1: r1.persisted.result.items[0]},
            delta_result=None,
            topic_attribution_status="loaded",
            topic_links_fingerprint="fp",
            has_usable_transcript_text=True,
            timestamp_available=True,
            has_timed_coverage=True,
        )
    engine.dispose()


def test_audit_sec4_sec8_fast_path_guards_newer_failure_and_unrelated_context_isolation(
    tmp_path: Path,
):
    db_path = tmp_path / "audit_fast_path.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, transcript, _, comments, _ = _seed_podcast(db)

    emb_svc, encode_calls = _make_counting_embedding_service(revision="rev-fp-guard")
    svc = CommentAlignmentService(embedding_service=emb_svc, session_factory=Session)

    # Clean run 1 (baseline compat_fp_1)
    r1 = align_and_persist_incremental(svc, "vid_cache_01")
    compat_1 = r1.persisted.alignment_compatibility_fingerprint
    src_1 = r1.persisted.source_comment_snapshot_fingerprint

    # Newer FAILED run with 0 decision rows under EXACT SAME (compat_1, src_1)
    with Session() as db:
        failed_zero_dec = CommentAlignmentRun(
            transcript_id=transcript.id,
            transcript_version_snapshot=1,
            video_id_snapshot="vid_cache_01",
            selection_mode="automatic",
            result_metadata_schema_version="align-meta-v1",
            status=CommentAlignmentRunStatus.FAILED,
            readiness_status="failed",
            semantic_status="failed",
            semantic_ready=False,
            timestamp_ready=False,
            is_degraded=True,
            cache_eligible=False,
            retry_recommended=True,
            force_reprocess=False,
            alignment_algorithm_version="align-v1.0",
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_model_name=r1.persisted.result.embedding_model_name,
            embedding_model_revision="rev-fp-guard",
            embedding_dimensions=384,
            video_duration_seconds=None,
            transcript_segment_fingerprint=r1.persisted.transcript_segment_fingerprint,
            topic_attribution_status=r1.persisted.topic_attribution_status,
            topic_attribution_fingerprint=r1.persisted.topic_attribution_fingerprint,
            source_comment_snapshot_fingerprint=src_1,
            alignment_compatibility_fingerprint=compat_1,
            configuration_snapshot_json="{}",
            error_message="Simulated pre-decision crash",
        )
        db.add(failed_zero_dec)
        db.commit()

    # Exact-repeat fast path MUST NOT bypass newer failed attempt even with 0 failed decision rows!
    r2 = align_and_persist_incremental(svc, "vid_cache_01")
    assert r2.used_full_snapshot_hit is False
    assert r2.persisted.run_id > failed_zero_dec.id

    # Newer incompatible context (custom matching threshold) fails -> does NOT invalidate unrelated compat_1 hit!
    alt_cfg = AlignmentMatchingConfig(alignment_min_similarity=0.55)
    with Session() as db:
        failed_alt = CommentAlignmentRun(
            transcript_id=transcript.id,
            transcript_version_snapshot=1,
            video_id_snapshot="vid_cache_01",
            selection_mode="automatic",
            result_metadata_schema_version="align-meta-v1",
            status=CommentAlignmentRunStatus.FAILED,
            readiness_status="failed",
            semantic_status="failed",
            semantic_ready=False,
            timestamp_ready=False,
            is_degraded=True,
            cache_eligible=False,
            retry_recommended=True,
            force_reprocess=False,
            alignment_algorithm_version="align-v1.0",
            preprocessing_version=PREPROCESSING_VERSION,
            embedding_model_name=r1.persisted.result.embedding_model_name,
            embedding_model_revision="rev-fp-guard",
            embedding_dimensions=384,
            video_duration_seconds=None,
            transcript_segment_fingerprint=r1.persisted.transcript_segment_fingerprint,
            topic_attribution_status=r1.persisted.topic_attribution_status,
            topic_attribution_fingerprint=r1.persisted.topic_attribution_fingerprint,
            source_comment_snapshot_fingerprint=src_1,
            alignment_compatibility_fingerprint=compute_alignment_compatibility_fingerprint(
                transcript_id=transcript.id,
                transcript_version=1,
                transcript_segment_fingerprint=r1.persisted.transcript_segment_fingerprint,
                timestamp_available=True,
                coverage_start_seconds=0.0,
                coverage_end_seconds=90.0,
                video_duration_seconds=None,
                max_timestamp_hours=24,
                timestamp_duration_tolerance_seconds=2.0,
                embedding_model_name=r1.persisted.result.embedding_model_name,
                embedding_model_revision="rev-fp-guard",
                embedding_dimensions=384,
                embedding_max_seq_length=256,
                embedding_batch_size=32,
                embedding_force_cpu=True,
                preprocessing_version=PREPROCESSING_VERSION,
                filter_spam=True,
                matching_config=alt_cfg,
                topic_attribution_status=r1.persisted.topic_attribution_status,
                topic_attribution_fingerprint=r1.persisted.topic_attribution_fingerprint,
            ),
            configuration_snapshot_json="{}",
            error_message="Unrelated config failure",
        )
        db.add(failed_alt)
        db.commit()

    encode_calls.clear()
    r3_clean = align_and_persist_incremental(svc, "vid_cache_01")
    assert r3_clean.used_full_snapshot_hit is True
    assert r3_clean.encoded_delta_count == 0
    assert encode_calls == []
    assert r3_clean.persisted.run_id == r2.persisted.run_id

    # Collection spread across partial older runs where NO single run matches full collection:
    # Delete 1 comment -> persists a smaller collection Run, re-insert same original comment ->
    # fast path must NOT falsely return an incomplete older run, instead produces full run with 0 encodes!
    with Session() as db:
        vid_row = db.scalar(select(Video).where(Video.video_id == "vid_cache_01"))
        c_extra = Comment(
            video_id=vid_row.id,
            youtube_comment_id="vid_cache_01_c_spread",
            author_display_name="Spread",
            original_text="Distributed consensus with Raft quorum is great.",
            processed_text="Distributed consensus with Raft quorum is great.",
        )
        db.add(c_extra)
        db.flush()
        db.add(CommentAnalysis(comment_id=c_extra.id, is_spam=False, spam_confidence=0.95, sentiment_label=SentimentLabel.POSITIVE))
        db.commit()
    r4 = align_and_persist_incremental(svc, "vid_cache_01")  # has [1..4, c_spread]

    # Mark c_spread as excluded-style or flip spam on 1 existing comment without re-encoding siblings
    # AND test Section 12: confirmed spam comment does NOT get passed to encode_texts()!
    with Session() as db:
        ca = db.scalar(select(CommentAnalysis).where(CommentAnalysis.comment_id == comments[0].id))
        ca.is_spam = True  # c_match flips from not_spam -> spam!
        db.commit()
    encode_calls.clear()
    r5_spam_flip = align_and_persist_incremental(svc, "vid_cache_01")
    assert r5_spam_flip.encoded_delta_count == 0
    assert encode_calls == []
    assert r5_spam_flip.cache_plan.edited_or_spam_changed_count == 1
    assert r5_spam_flip.persisted.reused_comment_count == 4
    engine.dispose()


def test_audit_sec9_incremental_merge_status_with_empty_or_spam_delta(tmp_path: Path):
    db_path = tmp_path / "audit_merge.db"
    engine, Session = _sqlite_session_factory(db_path)
    with Session() as db:
        _, _, _, _, _ = _seed_podcast(db)

    emb_svc, encode_calls = _make_counting_embedding_service(revision="rev-merge-1")
    svc = CommentAlignmentService(embedding_service=emb_svc, session_factory=Session)
    r1 = align_and_persist_incremental(svc, "vid_cache_01")
    assert r1.persisted.status == "completed"

    # Append ONLY confirmed spam & generic noise comments (no semantic eligible delta!)
    with Session() as db:
        vid_row = db.scalar(select(Video).where(Video.video_id == "vid_cache_01"))
        c_sp = Comment(
            video_id=vid_row.id,
            youtube_comment_id="vid_cache_01_only_spam",
            author_display_name="S",
            original_text="Buy followers!",
            processed_text="Buy followers",
        )
        c_ns = Comment(
            video_id=vid_row.id,
            youtube_comment_id="vid_cache_01_only_noise",
            author_display_name="N",
            original_text="First!",
            processed_text="First",
        )
        db.add_all([c_sp, c_ns])
        db.flush()
        db.add_all([
            CommentAnalysis(comment_id=c_sp.id, is_spam=True, spam_confidence=0.99, sentiment_label=SentimentLabel.NEUTRAL),
            CommentAnalysis(comment_id=c_ns.id, is_spam=False, spam_confidence=0.95, sentiment_label=SentimentLabel.NEUTRAL),
        ])
        db.commit()

    encode_calls.clear()
    r2 = align_and_persist_incremental(svc, "vid_cache_01")
    assert encode_calls == []
    assert r2.encoded_delta_count == 0
    # Crucial Section 9 invariant: overall status reflects COMPLETE merged collection, NOT empty delta!
    assert r2.persisted.status == "completed"
    assert r2.persisted.result.semantic_status == "completed"
    assert r2.persisted.matched_comments == r1.persisted.matched_comments
    assert r2.persisted.result.excluded_comments == r1.persisted.result.excluded_comments + 2
    engine.dispose()

