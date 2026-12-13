"""R5 regression tests: the relevance gate (opt-in) must survive Stage 5 persistence.

Part 7B revision R2 added ``alignment_relevance_gate_enabled`` to both the comment content
hash and the alignment compatibility fingerprint, but every R2 test exercised the *producer*
side only (``prepare_comment_for_alignment`` / ``compute_comment_content_hash`` /
``compute_alignment_compatibility_fingerprint`` called directly). Nothing drove a gate-ON
request through Stage 5 persistence, where the repository re-derives both values. Part 7C's
benchmark did, and found that the gate-ON path could never persist a run at all.

These tests close that gap: they are the first to round-trip a gate-ON run through the real
``AlignmentOrchestrationService`` and ``save_comment_alignment_result``.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

from sqlalchemy import func, select

from app.config import Settings
from app.database.alignment_repository import _matching_config_from_snapshot
from app.models.database_models import (
    Comment,
    CommentAlignmentDecision,
    CommentAnalysis,
    SentimentLabel,
    Transcript,
    TranscriptSegment,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
)
from app.services.alignment_orchestration_service import (
    AlignmentExecutionStage,
    AlignmentLifecycleStatus,
    AlignmentOrchestrationRequest,
    AlignmentOrchestrationService,
)
from app.services.comment_matching import AlignmentMatchingConfig

# Reuse the existing offline Stage 5 fixtures (file-backed SQLite + deterministic
# 8-dimensional fake encoder) so these tests load no model and touch no network.
from tests.test_alignment_orchestration_service import (
    _make_fake_embedding_service,
    _make_file_db,
)

# Proven gate-ON exclusion text (see tests/test_relevance_gate.py:332): fires
# ``guest_meta_request`` with the gate on and passes through untouched with it off.
GATED_COMMENT_TEXT = "please bring Elon Musk on the show"

ON_TOPIC_COMMENT_TEXTS = [
    "Great welcome intro to this episode.",
    "The pricing cost breakdown was super clear.",
    "Loved the model benchmark comparison.",
]


def _gate_off_settings() -> Settings:
    return Settings()


def _gate_on_settings() -> Settings:
    return Settings(
        alignment_relevance_gate_enabled=True,
        alignment_algorithm_version="align-v1.1",
    )


def _seed_video_with_a_gated_comment(SessionFactory, *, video_id: str) -> tuple[int, int, int]:
    """Seed one transcript plus 3 on-topic comments and 1 gate-excludable comment.

    Returns ``(transcript_id, total_comment_count, gated_comment_id)``.
    """
    now = datetime.now(timezone.utc)
    with SessionFactory() as db:
        v = Video(
            video_id=video_id,
            url=f"https://www.youtube.com/watch?v={video_id}",
            title="Test Podcast Episode",
            channel_title="Test Channel",
            collected_at=now,
        )
        db.add(v)
        db.flush()
        t = Transcript(
            video_id=v.id,
            version_number=1,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            status=TranscriptStatus.AVAILABLE,
            timestamp_available=True,
            language="en",
            raw_content="Welcome intro. Pricing details. Model benchmark.",
            created_at=now,
        )
        db.add(t)
        db.flush()
        db.add_all(
            [
                TranscriptSegment(
                    transcript_id=t.id,
                    segment_index=0,
                    start_seconds=0.0,
                    end_seconds=30.0,
                    text="Welcome intro to the podcast episode.",
                ),
                TranscriptSegment(
                    transcript_id=t.id,
                    segment_index=1,
                    start_seconds=30.0,
                    end_seconds=90.0,
                    text="Pricing details and subscription cost breakdown.",
                ),
                TranscriptSegment(
                    transcript_id=t.id,
                    segment_index=2,
                    start_seconds=90.0,
                    end_seconds=150.0,
                    text="Model benchmark and inference latency.",
                ),
            ]
        )

        gated_comment_id = -1
        texts = [*ON_TOPIC_COMMENT_TEXTS, GATED_COMMENT_TEXT]
        for i, txt in enumerate(texts):
            c = Comment(
                video_id=v.id,
                youtube_comment_id=f"{video_id}_c_{i}",
                author_display_name=f"User {i}",
                original_text=txt,
                processed_text=txt,
                like_count=i,
                collected_at=now,
            )
            db.add(c)
            db.flush()
            db.add(
                CommentAnalysis(
                    comment_id=c.id,
                    is_spam=False,
                    spam_confidence=0.05,
                    sentiment_label=SentimentLabel.POSITIVE,
                )
            )
            if txt == GATED_COMMENT_TEXT:
                gated_comment_id = int(c.id)
        db.commit()
        return int(t.id), len(texts), gated_comment_id


def _decisions_for_run(SessionFactory, run_id: int) -> list[CommentAlignmentDecision]:
    with SessionFactory() as db:
        return list(
            db.execute(
                select(CommentAlignmentDecision)
                .where(CommentAlignmentDecision.alignment_run_id == int(run_id))
                .order_by(CommentAlignmentDecision.comment_id.asc())
            )
            .scalars()
            .all()
        )


# ---------------------------------------------------------------------------
# Bug-class prevention: snapshot -> config round-trip must never drop a field
# ---------------------------------------------------------------------------


def test_matching_config_snapshot_round_trip_preserves_every_field():
    """Every dataclass field survives cfg -> to_snapshot() -> _matching_config_from_snapshot().

    The gate flag was dropped because both persistence call sites rebuilt the config field
    by field and simply forgot one. This pins the whole field set for gate OFF and gate ON.
    """
    configs = {
        "gate_off": AlignmentMatchingConfig(),
        "gate_on": AlignmentMatchingConfig(
            alignment_algorithm_version="align-v1.1",
            alignment_relevance_gate_enabled=True,
        ),
    }
    for label, cfg in configs.items():
        rebuilt = _matching_config_from_snapshot(cfg.to_snapshot())
        assert rebuilt == cfg, label
        for f in dataclasses.fields(AlignmentMatchingConfig):
            assert getattr(rebuilt, f.name) == getattr(cfg, f.name), f"{label}:{f.name}"

    # to_snapshot() must keep covering every field, or a future field could be dropped
    # without this test noticing.
    snapshot_keys = set(AlignmentMatchingConfig().to_snapshot().keys())
    assert snapshot_keys == {f.name for f in dataclasses.fields(AlignmentMatchingConfig)}


def test_matching_config_snapshot_round_trip_tolerates_legacy_snapshots():
    """Runs persisted before the newer keys existed still rebuild at the dataclass default."""
    cfg = AlignmentMatchingConfig()
    legacy = {
        k: v
        for k, v in cfg.to_snapshot().items()
        if k not in ("alignment_similarity_batch_size", "alignment_relevance_gate_enabled")
    }
    assert _matching_config_from_snapshot(legacy) == cfg


# ---------------------------------------------------------------------------
# (a) A gate-ON run completes end to end through Stage 5 persistence
# ---------------------------------------------------------------------------


def test_gate_on_run_completes_end_to_end_through_stage5_persistence(tmp_path):
    _db_path, _engine, SessionFactory = _make_file_db(tmp_path, "gate_on_persist.db")
    t_id, total_comments, gated_cid = _seed_video_with_a_gated_comment(
        SessionFactory, video_id="gateOnVid1"
    )

    orch = AlignmentOrchestrationService(
        embedding_service=_make_fake_embedding_service(),
        session_factory=SessionFactory,
        settings=_gate_on_settings(),
    )
    res = orch.run(
        AlignmentOrchestrationRequest(
            video_id="gateOnVid1", transcript_id=t_id, raise_on_failure=True
        )
    )

    assert res.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert res.execution_stage == AlignmentExecutionStage.COMPLETED
    assert res.error_message is None
    assert res.run_id is not None

    with SessionFactory() as db:
        row_count = db.execute(
            select(func.count())
            .select_from(CommentAlignmentDecision)
            .where(CommentAlignmentDecision.alignment_run_id == int(res.run_id))
        ).scalar_one()
    assert row_count == total_comments
    assert res.newly_processed_comment_count == total_comments

    # The gate actually fired for the gated comment, and only for it.
    decisions = {int(d.comment_id): d for d in _decisions_for_run(SessionFactory, res.run_id)}
    gated = decisions[gated_cid]
    assert gated.outcome_status == "excluded"
    assert str(gated.rejection_reason).startswith("gated_non_content:")
    assert gated.is_matched is False
    for cid, d in decisions.items():
        if cid == gated_cid:
            continue
        assert not str(d.rejection_reason or "").startswith("gated_non_content:")


def test_gate_off_lets_the_same_comment_through_to_matching(tmp_path):
    """Control for the test above: with the gate off the comment is not gate-excluded."""
    _db_path, _engine, SessionFactory = _make_file_db(tmp_path, "gate_off_control.db")
    t_id, total_comments, gated_cid = _seed_video_with_a_gated_comment(
        SessionFactory, video_id="gateOffVid1"
    )

    settings = _gate_off_settings()
    assert settings.alignment_relevance_gate_enabled is False

    orch = AlignmentOrchestrationService(
        embedding_service=_make_fake_embedding_service(),
        session_factory=SessionFactory,
        settings=settings,
    )
    res = orch.run(
        AlignmentOrchestrationRequest(
            video_id="gateOffVid1", transcript_id=t_id, raise_on_failure=True
        )
    )

    assert res.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    decisions = {int(d.comment_id): d for d in _decisions_for_run(SessionFactory, res.run_id)}
    assert len(decisions) == total_comments
    assert not str(decisions[gated_cid].rejection_reason or "").startswith("gated_non_content:")


# ---------------------------------------------------------------------------
# (b) A warm gate-ON re-run is served from cache
# ---------------------------------------------------------------------------


def test_gate_on_warm_rerun_reuses_cached_decisions(tmp_path):
    _db_path, _engine, SessionFactory = _make_file_db(tmp_path, "gate_on_warm.db")
    t_id, total_comments, _gated_cid = _seed_video_with_a_gated_comment(
        SessionFactory, video_id="gateOnVid2"
    )

    orch = AlignmentOrchestrationService(
        embedding_service=_make_fake_embedding_service(),
        session_factory=SessionFactory,
        settings=_gate_on_settings(),
    )
    req = AlignmentOrchestrationRequest(
        video_id="gateOnVid2", transcript_id=t_id, raise_on_failure=True
    )

    first = orch.run(req)
    assert first.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert first.cache_reused is False

    second = orch.run(req)
    assert second.cache_reused is True
    assert second.reused_comment_count == total_comments
    assert second.newly_processed_comment_count == 0


# ---------------------------------------------------------------------------
# (c) Decisions never cross a gate-flag boundary
# ---------------------------------------------------------------------------


def test_decisions_are_never_reused_across_gate_flag_states(tmp_path):
    _db_path, _engine, SessionFactory = _make_file_db(tmp_path, "gate_toggle.db")
    t_id, total_comments, _gated_cid = _seed_video_with_a_gated_comment(
        SessionFactory, video_id="gateTogVid"
    )
    emb = _make_fake_embedding_service()
    req = AlignmentOrchestrationRequest(
        video_id="gateTogVid", transcript_id=t_id, raise_on_failure=True
    )

    def _run(settings: Settings):
        return AlignmentOrchestrationService(
            embedding_service=emb, session_factory=SessionFactory, settings=settings
        ).run(req)

    off1 = _run(_gate_off_settings())
    on = _run(_gate_on_settings())
    off2 = _run(_gate_off_settings())

    assert off1.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert on.lifecycle_status == AlignmentLifecycleStatus.COMPLETED

    # Flipping the gate ON must not reuse any gate-OFF decision.
    assert on.cache_reused is False
    assert on.reused_comment_count == 0
    assert on.newly_processed_comment_count == total_comments
    assert on.run_id != off1.run_id

    # Flipping back OFF must be served by the gate-OFF run, never the gate-ON one.
    assert off2.cache_reused is True
    assert off2.run_id == off1.run_id

    # The two flag states carry different compatibility fingerprints, which is the
    # mechanism that keeps their decisions apart.
    fp_off = {
        str(d.alignment_compatibility_fingerprint)
        for d in _decisions_for_run(SessionFactory, off1.run_id)
    }
    fp_on = {
        str(d.alignment_compatibility_fingerprint)
        for d in _decisions_for_run(SessionFactory, on.run_id)
    }
    assert len(fp_off) == 1 and len(fp_on) == 1
    assert fp_off != fp_on
