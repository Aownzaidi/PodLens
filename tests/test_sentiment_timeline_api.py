"""Module A Phase 5 Stage 3: offline integration tests for the sentiment timeline API.

Every test runs against a disposable file database and a Settings override; nothing here
touches podlens.db, the network, or model weights.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api import comment_alignment as ca_api
from app.api import routes as api_routes
from app.config import Settings
from app.database.alignment_repository import create_pending_alignment_attempt
from app.database.connection import get_db
from app.main import app
from app.models.database_models import (
    Base,
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAlignmentRunStatus,
    CommentAlignmentSegmentMatch,
    CommentAnalysis,
    SentimentLabel,
    Transcript,
    TranscriptSegment,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
)
from app.services.alignment_compatibility import (
    compute_alignment_compatibility_fingerprint,
    compute_source_comment_snapshot_fingerprint,
    compute_transcript_segment_fingerprint,
)
from app.services.alignment_orchestration_service import (
    _IN_PROCESS_ALIGNMENT_GUARD,
    _engine_lock_key_from_session_factory,
)
from app.database.alignment_repository import load_transcript_topic_links
from app.services.comment_alignment_service import (
    load_video_comments_for_alignment,
    prepare_comment_for_alignment,
)
from app.services.comment_matching import AlignmentMatchingConfig
from app.services.embedding_service import EmbeddingService

# A pinned revision, as in the Phase 4 API tests: the currentness check resolves the
# model revision with allow_model_load=False, so a service whose revision is already
# known lets verification run end to end with no weights on disk.
_FIXED_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

# The clean-run selector fully reconstructs and audits each candidate, so a hand-seeded
# run must carry the real schema version and a complete configuration snapshot or it is
# silently rejected as corrupted.
from app.database.alignment_repository import RESULT_METADATA_SCHEMA_VERSION

_CONFIG_SNAPSHOT_JSON = json.dumps(
    AlignmentMatchingConfig.from_settings(Settings()).to_snapshot()
)

_VID = "dQw4w9WgXcQ"
_ENDPOINT = f"/api/videos/{_VID}/sentiment-timeline"


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def _make_file_db(tmp_path: Path, name: str = "timeline_api.db"):
    engine = create_engine(
        f"sqlite:///{tmp_path / name}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(engine)
    return engine, sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True
    )


def _make_fake_embedding_service(dim: int = 8) -> EmbeddingService:
    """An embedding service with a pre-resolved revision and no weights loaded.

    The timeline endpoint never encodes anything, so no encode hook is needed; what the
    currentness check wants is a resolvable immutable revision and the model identity
    fields that go into the compatibility fingerprint.
    """
    svc = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_revision=_FIXED_REV,
        expected_dim=dim,
        batch_size=4,
        max_seq_length=64,
        force_cpu=True,
        local_files_only=True,
        loader_override=lambda: (None, None, _FIXED_REV),
    )
    svc._resolved_revision = _FIXED_REV
    return svc


def _apply_real_fingerprints(
    db,
    *,
    run: CommentAlignmentRun,
    transcript: Transcript,
    video_pk: int,
    settings: Settings,
    emb: EmbeddingService,
) -> None:
    """Recompute the run's three fingerprints with the production functions.

    Mirrors ``_compute_currentness_ro`` exactly -- same inputs, same order -- so a run
    seeded this way is genuinely current and ``verify_currentness=true`` can reach
    ``current_verified`` instead of only ever proving that placeholders mismatch.
    """
    from app.database import repository as base_repository

    raw_segments = base_repository.get_transcript_segments(db, transcript.id)
    ts_available = bool(transcript.timestamp_available)
    seg_fp, cov_start, cov_end = compute_transcript_segment_fingerprint(
        transcript_id=transcript.id,
        transcript_version=transcript.version_number,
        timestamp_available=ts_available,
        segments=raw_segments,
    )
    comments = load_video_comments_for_alignment(db, video_pk)
    prepared = [
        prepare_comment_for_alignment(
            c,
            filter_spam=settings.alignment_filter_spam,
            preprocessing_version=settings.alignment_preprocessing_version,
            timestamp_available=ts_available,
            video_duration_seconds=None,
            transcript_coverage_start=cov_start,
            transcript_coverage_end=cov_end,
            max_timestamp_hours=settings.alignment_max_timestamp_hours,
            duration_tolerance_seconds=(
                settings.alignment_timestamp_duration_tolerance_seconds
            ),
        )
        for c in comments
    ]
    src_fp = compute_source_comment_snapshot_fingerprint(
        [(pc.comment_id, pc.comment_content_hash) for pc in prepared]
    )
    topic_map = load_transcript_topic_links(db, transcript.id)
    compat_fp = compute_alignment_compatibility_fingerprint(
        transcript_id=transcript.id,
        transcript_version=transcript.version_number,
        transcript_segment_fingerprint=seg_fp,
        timestamp_available=ts_available,
        coverage_start_seconds=cov_start,
        coverage_end_seconds=cov_end,
        video_duration_seconds=run.video_duration_seconds,
        max_timestamp_hours=settings.alignment_max_timestamp_hours,
        timestamp_duration_tolerance_seconds=(
            settings.alignment_timestamp_duration_tolerance_seconds
        ),
        embedding_model_name=emb.model_name,
        embedding_model_revision=_FIXED_REV,
        embedding_dimensions=emb.expected_dim,
        # The verifying path reads these off the embedding service, not off settings,
        # so the seeder must do the same or the fingerprints can never agree.
        embedding_max_seq_length=int(
            getattr(emb, "_max_seq_length", settings.embedding_max_seq_length)
        ),
        embedding_batch_size=int(
            getattr(emb, "_batch_size", settings.embedding_batch_size)
        ),
        embedding_force_cpu=bool(getattr(emb, "_force_cpu", settings.force_cpu)),
        preprocessing_version=settings.alignment_preprocessing_version,
        filter_spam=settings.alignment_filter_spam,
        matching_config=AlignmentMatchingConfig.from_settings(settings),
        topic_attribution_status=topic_map.status,
        topic_attribution_fingerprint=topic_map.fingerprint,
    )

    run.transcript_segment_fingerprint = seg_fp
    run.source_comment_snapshot_fingerprint = src_fp
    run.alignment_compatibility_fingerprint = compat_fp
    run.topic_attribution_status = topic_map.status
    run.topic_attribution_fingerprint = topic_map.fingerprint
    run.embedding_model_name = emb.model_name
    run.embedding_model_revision = _FIXED_REV
    run.embedding_dimensions = emb.expected_dim
    hash_by_cid = {int(pc.comment_id): pc.comment_content_hash for pc in prepared}
    for dec in (
        db.query(CommentAlignmentDecision)
        .filter(CommentAlignmentDecision.alignment_run_id == run.id)
        .all()
    ):
        dec.alignment_compatibility_fingerprint = compat_fp
        if int(dec.comment_id) in hash_by_cid:
            dec.comment_content_hash = hash_by_cid[int(dec.comment_id)]


def _seed(
    SessionFactory,
    *,
    video_id: str = _VID,
    timestamped: bool = True,
    n_segments: int = 3,
    segment_seconds: float = 60.0,
    video_duration_seconds: float | None = 180.0,
    run_status: CommentAlignmentRunStatus | None = CommentAlignmentRunStatus.COMPLETED,
    comments: list[tuple[str, bool, SentimentLabel | None, float | None]] | None = None,
    segment_for_comment: list[int] | None = None,
    real_fingerprints: bool = False,
    settings: Settings | None = None,
    emb: EmbeddingService | None = None,
) -> dict:
    """Seed a video, transcript, segments and (optionally) one persisted clean run.

    ``comments`` is a list of ``(outcome_status, is_matched, sentiment, confidence)``.
    ``segment_for_comment`` picks the rank-1 segment index per comment (default 0).

    With ``real_fingerprints=True`` the run's fingerprints are computed by the
    production functions instead of placeholders, so the run is genuinely current.
    """
    now = datetime.now(timezone.utc)
    if comments is None:
        comments = [
            ("matched_semantic", True, SentimentLabel.POSITIVE, 0.90),
            ("matched_semantic", True, SentimentLabel.POSITIVE, 0.80),
            ("matched_semantic", True, SentimentLabel.NEGATIVE, 0.70),
            ("excluded", False, SentimentLabel.NEUTRAL, 0.60),
            ("unmatched", False, SentimentLabel.NEUTRAL, 0.60),
        ]
    if segment_for_comment is None:
        segment_for_comment = [0] * len(comments)

    with SessionFactory() as db:
        v = Video(
            video_id=video_id,
            url=f"https://www.youtube.com/watch?v={video_id}",
            title="Test Episode",
            collected_at=now,
        )
        db.add(v)
        db.flush()
        t = Transcript(
            video_id=v.id,
            version_number=1,
            source_type=(
                TranscriptSourceType.YOUTUBE_CAPTIONS
                if timestamped
                else TranscriptSourceType.UPLOADED_TXT
            ),
            status=TranscriptStatus.AVAILABLE,
            timestamp_available=timestamped,
            language="en",
            raw_content="raw transcript content",
            created_at=now,
        )
        db.add(t)
        db.flush()

        seg_ids: list[int] = []
        for i in range(n_segments):
            s = TranscriptSegment(
                transcript_id=t.id,
                segment_index=i,
                start_seconds=(segment_seconds * i) if timestamped else None,
                end_seconds=(segment_seconds * (i + 1)) if timestamped else None,
                text=f"segment text number {i} with roughly even length",
            )
            db.add(s)
            db.flush()
            seg_ids.append(int(s.id))

        out = {
            "video_pk": int(v.id),
            "transcript_id": int(t.id),
            "segment_ids": seg_ids,
            "run_id": None,
        }

        if run_status is None:
            db.commit()
            return out

        run = CommentAlignmentRun(
            transcript_id=t.id,
            transcript_version_snapshot=1,
            video_id_snapshot=video_id,
            selection_mode="auto",
            result_metadata_schema_version=RESULT_METADATA_SCHEMA_VERSION,
            status=run_status,
            readiness_status="ready",
            semantic_status="ready",
            semantic_ready=True,
            timestamp_ready=True,
            is_degraded=False,
            cache_eligible=True,
            retry_recommended=False,
            alignment_algorithm_version="align-v1.0",
            preprocessing_version="prep-v1.0",
            embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
            embedding_dimensions=8,
            video_duration_seconds=video_duration_seconds,
            transcript_segment_fingerprint="segfp",
            topic_attribution_status="skipped",
            source_comment_snapshot_fingerprint="srcfp",
            alignment_compatibility_fingerprint="compatfp",
            configuration_snapshot_json=_CONFIG_SNAPSHOT_JSON,
            total_comments=len(comments),
            eligible_comments=len(comments) - sum(
                1 for c in comments if c[0] == "excluded"
            ),
            # The audit cross-checks every counter against the decision rows, so these
            # must be derived rather than guessed.
            matched_comments=sum(1 for c in comments if c[1]),
            unmatched_comments=sum(1 for c in comments if c[0] == "unmatched"),
            excluded_comments=sum(1 for c in comments if c[0] == "excluded"),
            failed_comments=sum(1 for c in comments if c[0] == "failed"),
            conflict_count=sum(1 for c in comments if c[0] == "unresolved_conflict"),
            semantic_match_count=sum(1 for c in comments if c[1]),
            accepted_segment_match_count=sum(1 for c in comments if c[1]),
            created_at=now,
        )
        db.add(run)
        db.flush()

        for i, (outcome, matched, label, conf) in enumerate(comments):
            c = Comment(
                video_id=v.id,
                youtube_comment_id=f"{video_id}_c_{i}",
                original_text=f"comment {i}",
                processed_text=f"comment {i}",
                like_count=i,
                is_reply=(i == 1),
                collected_at=now,
            )
            db.add(c)
            db.flush()
            db.add(
                CommentAnalysis(
                    comment_id=c.id,
                    is_spam=False,
                    spam_confidence=0.01,
                    sentiment_label=label,
                    sentiment_confidence=conf,
                )
            )
            d = CommentAlignmentDecision(
                alignment_run_id=run.id,
                transcript_id=t.id,
                comment_id=c.id,
                youtube_comment_id_snapshot=f"{video_id}_c_{i}",
                comment_content_hash="h" * 64,
                alignment_compatibility_fingerprint="compatfp",
                spam_status="not_spam",
                outcome_status=outcome,
                is_matched=matched,
                semantic_evaluated=True,
                cache_eligible=True,
                retry_recommended=False,
                expected_match_count=1 if matched else 0,
                rejection_reason=None if matched else "no_segment_above_threshold",
            )
            db.add(d)
            db.flush()
            if matched:
                sidx = segment_for_comment[i]
                db.add(
                    CommentAlignmentSegmentMatch(
                        decision_id=d.id,
                        segment_id=seg_ids[sidx],
                        segment_index_snapshot=sidx,
                        segment_start_seconds_snapshot=(
                            segment_seconds * sidx if timestamped else None
                        ),
                        segment_end_seconds_snapshot=(
                            segment_seconds * (sidx + 1) if timestamped else None
                        ),
                        rank=1,
                        similarity_score=0.9,
                        alignment_source="semantic",
                    )
                )
        db.flush()
        if real_fingerprints:
            _apply_real_fingerprints(
                db,
                run=run,
                transcript=t,
                video_pk=int(v.id),
                settings=settings or Settings(embedding_dimensions=8),
                emb=emb or _make_fake_embedding_service(),
            )
        db.commit()
        out["run_id"] = int(run.id)
        return out


@pytest.fixture()
def tl_env(tmp_path: Path, monkeypatch):
    """TestClient wired to a disposable DB, with a per-test mutable Settings holder."""
    engine, SessionFactory = _make_file_db(tmp_path)

    fake_emb = _make_fake_embedding_service()
    holder = {"settings": Settings(embedding_dimensions=8), "emb": fake_emb}

    def _override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(api_routes, "get_settings", lambda: holder["settings"])
    monkeypatch.setattr(ca_api, "get_shared_embedding_service", lambda **kw: fake_emb)
    # Prevent TestClient lifespan from touching a real podlens.db
    monkeypatch.setattr("app.main.init_db", lambda: None)
    app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app) as client:
        yield client, SessionFactory, holder, engine

    app.dependency_overrides.clear()
    engine.dispose()


def _create_pending(SessionFactory, transcript_id: int) -> int:
    """Insert the transient PENDING attempt row the real orchestrator would create."""
    return create_pending_alignment_attempt(
        SessionFactory,
        transcript_id=int(transcript_id),
        video_id=_VID,
        transcript_version=1,
        selection_mode="auto",
        alignment_algorithm_version="align-v1.0",
        preprocessing_version="prep-v1.0",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision="rev",
        embedding_dimensions=8,
        alignment_compatibility_fingerprint="compatfp",
        source_comment_snapshot_fingerprint="srcfp",
        transcript_segment_fingerprint="segfp",
    )


def _lock_key(SessionFactory, transcript_id: int) -> tuple[str, int]:
    return (_engine_lock_key_from_session_factory(SessionFactory), int(transcript_id))


# ---------------------------------------------------------------------------
# Resolution and error cases
# ---------------------------------------------------------------------------


def test_unknown_video_returns_404(tl_env):
    client, _SF, _holder, _e = tl_env
    resp = client.get(_ENDPOINT)
    assert resp.status_code == 404, resp.text
    assert "not found" in resp.json()["detail"].lower()


def test_malformed_video_id_is_rejected(tl_env):
    client, _SF, _holder, _e = tl_env
    resp = client.get("/api/videos/not a video id/sentiment-timeline")
    assert resp.status_code == 422, resp.text


def test_transcript_id_from_another_video_returns_422(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF)
    other = _seed(SF, video_id="9bZkp7q19f0", run_status=None)
    resp = client.get(_ENDPOINT, params={"transcript_id": other["transcript_id"]})
    assert resp.status_code == 422, resp.text
    assert "does not belong" in resp.json()["detail"]


def test_unsupported_position_basis_returns_422(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF)
    resp = client.get(_ENDPOINT, params={"position_basis": "vibes"})
    assert resp.status_code == 422, resp.text
    assert "position_basis" in resp.json()["detail"]


def test_segment_index_position_basis_is_accepted(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF)
    resp = client.get(_ENDPOINT, params={"position_basis": "segment_index"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["position_basis"] == "segment_index"


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------


def test_no_alignment_run_reports_unavailable_and_no_timeline(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF, run_status=None)
    resp = client.get(_ENDPOINT)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["timeline_available"] is False
    assert body["currentness_status"] == "unavailable"
    assert "no_alignment_run" in body["currentness_reasons"]
    assert body["run"]["run_id"] is None
    # Zero-filled buckets would read as "no comments here" rather than "not analysed".
    assert body["buckets"] == []
    assert body["segments"] == []
    assert body["totals"]["total_decisions"] == 0
    assert body["totals"]["aggregated_comments"] == 0


def test_no_run_returns_no_segments_even_when_requested(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF, run_status=None)
    body = client.get(_ENDPOINT, params={"include_segments": "true"}).json()
    assert body["timeline_available"] is False
    assert body["segments"] == []
    assert body["buckets"] == []


def test_timestamp_mode_happy_path_accounting(tl_env):
    client, SF, _holder, _e = tl_env
    seeded = _seed(SF)
    resp = client.get(_ENDPOINT, params={"min_sample": 1})
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["timeline_available"] is True
    assert body["timeline_mode"] == "timestamp"
    assert body["run"]["run_id"] == seeded["run_id"]
    assert body["run"]["relevance_gate_enabled"] is False

    totals = body["totals"]
    assert totals["total_decisions"] == 5
    assert totals["aggregated_comments"] == 3
    assert totals["not_aggregated"] == {"excluded": 1, "unmatched": 1}
    # Every decision is accounted for exactly once.
    assert totals["aggregated_comments"] + sum(totals["not_aggregated"].values()) == 5

    placed = sum(b["n_comments"] for b in body["buckets"])
    assert placed == 3
    first = body["buckets"][0]
    assert first["counts"]["positive"] == 2
    assert first["counts"]["negative"] == 1
    assert first["metrics"]["low_sample"] is False
    assert first["reply_count"] == 1  # comment index 1 was seeded as a reply
    assert first["like_sum"] == 0 + 1 + 2


def test_segments_are_omitted_unless_include_segments_is_requested(tl_env):
    client, SF, _holder, _e = tl_env
    seeded = _seed(SF)

    off = client.get(_ENDPOINT, params={"min_sample": 1}).json()
    assert off["include_segments"] is False
    assert off["segments"] == []
    assert off["buckets"], "buckets are always returned when a run exists"

    on = client.get(
        _ENDPOINT, params={"min_sample": 1, "include_segments": "true"}
    ).json()
    assert on["include_segments"] is True
    assert [s["segment_id"] for s in on["segments"]] == seeded["segment_ids"]
    # Including segments must not change any aggregate.
    assert on["buckets"] == off["buckets"]
    assert on["totals"] == off["totals"]


def test_estimated_mode_for_untimestamped_transcript(tl_env):
    client, SF, _holder, _e = tl_env
    # 6 segments so the requested bucket_count=4 is not clamped to the segment count:
    # this test is about mode resolution, not about the clamp.
    _seed(SF, timestamped=False, n_segments=6, video_duration_seconds=None)
    resp = client.get(_ENDPOINT, params={"bucket_count": 4})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["timeline_mode"] == "estimated_relative"
    assert body["parameters"]["applied"]["bucket_count"] == 4
    assert len(body["buckets"]) == 4
    assert body["timeline_end_seconds"] is None
    assert any("estimated_relative" in w for w in body["warnings"])


def test_no_eligible_comments_run_serves_an_empty_but_available_timeline(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(
        SF,
        run_status=CommentAlignmentRunStatus.NO_ELIGIBLE_COMMENTS,
        comments=[],
    )
    resp = client.get(_ENDPOINT)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["timeline_available"] is True
    assert "run_had_no_eligible_comments" in body["reasons"]
    assert body["totals"]["aggregated_comments"] == 0


# ---------------------------------------------------------------------------
# Currentness
# ---------------------------------------------------------------------------


def test_without_verification_status_is_current_unverified(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF)
    resp = client.get(_ENDPOINT, params={"verify_currentness": "false"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["currentness_status"] == "current_unverified"
    assert "source_currentness_not_verified" in body["currentness_reasons"]
    assert body["verification_ran"] is False


def test_default_verify_currentness_comes_from_settings(tl_env):
    client, SF, holder, _e = tl_env
    _seed(SF)
    assert holder["settings"].sentiment_timeline_verify_currentness_default is False
    body = client.get(_ENDPOINT).json()
    assert body["currentness_status"] == "current_unverified"
    assert body["verification_ran"] is False


def test_verification_on_an_untouched_run_reports_current_verified(tl_env):
    """The positive case: real fingerprints, nothing changed, verification passes."""
    client, SF, holder, _e = tl_env
    _seed(SF, real_fingerprints=True, settings=holder["settings"], emb=holder["emb"])
    resp = client.get(_ENDPOINT, params={"verify_currentness": "true"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["currentness_status"] == "current_verified", body["currentness_reasons"]
    assert body["currentness_reasons"] == []
    assert body["verification_ran"] is True
    assert body["timeline_available"] is True


def test_verification_reports_stale_after_a_comment_text_change(tl_env):
    client, SF, holder, _e = tl_env
    _seed(SF, real_fingerprints=True, settings=holder["settings"], emb=holder["emb"])
    # Sanity: the same run verifies clean before the mutation.
    assert (
        client.get(_ENDPOINT, params={"verify_currentness": "true"}).json()[
            "currentness_status"
        ]
        == "current_verified"
    )

    with SF() as db:
        c = db.query(Comment).order_by(Comment.id.asc()).first()
        c.original_text = "an entirely different comment body"
        c.processed_text = "an entirely different comment body"
        db.commit()

    body = client.get(_ENDPOINT, params={"verify_currentness": "true"}).json()
    assert body["currentness_status"] == "stale"
    assert "source_comments_or_spam_changed" in body["currentness_reasons"]
    assert body["verification_ran"] is True
    assert body["timeline_available"] is True, "a stale run is still the best answer"


def test_verification_reports_stale_for_a_run_with_foreign_fingerprints(tl_env):
    """A run persisted under a different compatibility context is never current.

    This is the placeholder-fingerprint case: it proves the mismatch is detected, not
    that a genuine run verifies clean -- that is the test above.
    """
    client, SF, _holder, _e = tl_env
    _seed(SF)  # placeholder "segfp"/"srcfp"/"compatfp"
    body = client.get(_ENDPOINT, params={"verify_currentness": "true"}).json()
    assert body["verification_ran"] is True
    assert body["currentness_status"] == "stale"
    assert "compatibility_or_transcript_or_topic_changed" in body["currentness_reasons"]


def test_clean_run_with_pending_newer_attempt_is_processing_but_available(tl_env):
    client, SF, _holder, _e = tl_env
    seeded = _seed(SF)
    _create_pending(SF, seeded["transcript_id"])
    body = client.get(_ENDPOINT).json()
    assert body["currentness_status"] == "processing"
    assert "pending_attempt_present" in body["currentness_reasons"]
    assert body["timeline_available"] is True
    assert body["totals"]["aggregated_comments"] == 3


def test_clean_run_with_newer_failed_attempt_is_stale_but_available(tl_env):
    client, SF, _holder, _e = tl_env
    seeded = _seed(SF)
    with SF() as db:
        run = db.get(CommentAlignmentRun, seeded["run_id"])
        failed = CommentAlignmentRun(
            transcript_id=run.transcript_id,
            transcript_version_snapshot=1,
            video_id_snapshot=_VID,
            selection_mode="auto",
            result_metadata_schema_version=RESULT_METADATA_SCHEMA_VERSION,
            status=CommentAlignmentRunStatus.FAILED,
            readiness_status="failed",
            semantic_ready=False,
            timestamp_ready=False,
            semantic_status="failed",
            alignment_algorithm_version="align-v1.0",
            preprocessing_version="prep-v1.0",
            embedding_model_name="m",
            embedding_dimensions=8,
            transcript_segment_fingerprint="segfp",
            topic_attribution_status="skipped",
            source_comment_snapshot_fingerprint="srcfp",
            alignment_compatibility_fingerprint="compatfp",
            configuration_snapshot_json=_CONFIG_SNAPSHOT_JSON,
            cache_eligible=False,
            retry_recommended=True,
            created_at=datetime.now(timezone.utc),
        )
        db.add(failed)
        db.commit()
    body = client.get(_ENDPOINT).json()
    assert body["currentness_status"] == "stale"
    assert "newer_attempt_failed" in body["currentness_reasons"]
    assert body["timeline_available"] is True


def test_active_in_process_guard_reports_processing(tl_env):
    client, SF, _holder, _e = tl_env
    seeded = _seed(SF)
    key = _lock_key(SF, seeded["transcript_id"])
    with _IN_PROCESS_ALIGNMENT_GUARD.acquire(key, blocking=True, timeout=5.0):
        body = client.get(_ENDPOINT).json()
    assert body["currentness_status"] == "processing"
    assert "active_processing_in_progress" in body["currentness_reasons"]
    assert body["timeline_available"] is True


@pytest.mark.parametrize("verify", ["true", "false"])
def test_neither_path_loads_embedding_model_weights(tl_env, monkeypatch, verify):
    """Fails if anything on either path tries to materialise model weights."""
    client, SF, _holder, _e = tl_env
    _seed(SF)

    def _explode(*_a, **_kw):
        raise AssertionError("the sentiment timeline must never load model weights")

    monkeypatch.setattr(
        "app.services.embedding_service.EmbeddingService.load", _explode, raising=True
    )
    monkeypatch.setattr(
        "app.services.embedding_service.EmbeddingService.encode_texts",
        _explode,
        raising=True,
    )
    resp = client.get(_ENDPOINT, params={"verify_currentness": verify})
    assert resp.status_code == 200, resp.text


# ---------------------------------------------------------------------------
# Prelude parity: the cheap path and the full path must never disagree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case", ["no_run", "pending_attempt", "newer_failed_attempt", "processing_job"]
)
def test_cheap_and_full_currentness_paths_agree_on_every_early_branch(tl_env, case):
    client, SF, holder, _e = tl_env
    from app.api.sentiment_timeline import _resolve_currentness

    seeded = _seed(SF, run_status=None if case == "no_run" else CommentAlignmentRunStatus.COMPLETED)
    tx_id = seeded["transcript_id"]
    now = datetime.now(timezone.utc)

    if case == "pending_attempt":
        _create_pending(SF, tx_id)
    elif case == "newer_failed_attempt":
        with SF() as db:
            db.add(
                CommentAlignmentRun(
                    transcript_id=tx_id,
                    transcript_version_snapshot=1,
                    video_id_snapshot=_VID,
                    selection_mode="auto",
                    result_metadata_schema_version=RESULT_METADATA_SCHEMA_VERSION,
                    status=CommentAlignmentRunStatus.FAILED,
                    readiness_status="failed",
                    semantic_ready=False,
                    timestamp_ready=False,
                    semantic_status="failed",
                    alignment_algorithm_version="align-v1.0",
                    preprocessing_version="prep-v1.0",
                    embedding_model_name="m",
                    embedding_dimensions=8,
                    transcript_segment_fingerprint="segfp",
                    topic_attribution_status="skipped",
                    source_comment_snapshot_fingerprint="srcfp",
                    alignment_compatibility_fingerprint="compatfp",
                    configuration_snapshot_json=_CONFIG_SNAPSHOT_JSON,
                    cache_eligible=False,
                    retry_recommended=True,
                    created_at=now,
                )
            )
            db.commit()

    from app.database.alignment_repository import (
        get_latest_alignment_run,
        get_latest_clean_completed_alignment_run,
    )

    key = _lock_key(SF, tx_id)
    guard = (
        _IN_PROCESS_ALIGNMENT_GUARD.acquire(key, blocking=True, timeout=5.0)
        if case == "processing_job"
        else None
    )
    if guard is not None:
        guard.__enter__()
    try:
        with SF() as db:
            tx = db.get(Transcript, tx_id)
            clean = get_latest_clean_completed_alignment_run(db, tx_id)
            latest = get_latest_alignment_run(db, tx_id)
            cheap = _resolve_currentness(
                db,
                video_pk=seeded["video_pk"],
                transcript=tx,
                clean_run=clean,
                latest_attempt=latest,
                lock_key=key,
                settings=holder["settings"],
                verify=False,
            )
            full = _resolve_currentness(
                db,
                video_pk=seeded["video_pk"],
                transcript=tx,
                clean_run=clean,
                latest_attempt=latest,
                lock_key=key,
                settings=holder["settings"],
                verify=True,
            )
            full_phase4 = ca_api._compute_currentness_ro(
                db,
                video_pk=seeded["video_pk"],
                transcript=tx,
                clean_run=clean,
                latest_attempt=latest,
                lock_key=key,
                settings=holder["settings"],
            )
    finally:
        if guard is not None:
            guard.__exit__(None, None, None)

    # Same status and reasons regardless of which path asked.
    assert cheap[0] == full[0] == full_phase4[0]
    assert cheap[1] == full[1] == list(full_phase4[1])
    # An early branch is evidence, but it is not the full source-data check.
    assert cheap[2] is True and cheap[3] is False


# ---------------------------------------------------------------------------
# Bucket parameters
# ---------------------------------------------------------------------------


def test_bucket_count_is_ignored_in_timestamp_mode_with_a_warning(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF)
    body = client.get(_ENDPOINT, params={"bucket_count": 7, "bucket_seconds": 30}).json()
    assert body["timeline_mode"] == "timestamp"
    assert body["parameters"]["applied"]["bucket_seconds"] == 30.0
    assert body["parameters"]["ignored"]["bucket_count"] == 7
    assert any("bucket_count was ignored" in w for w in body["parameters"]["warnings"])


def test_bucket_seconds_is_ignored_in_estimated_mode_with_a_warning(tl_env):
    client, SF, _holder, _e = tl_env
    # 6 segments so bucket_count=5 survives the segment-count clamp: this test is about
    # the ignored-parameter echo, not about the clamp.
    _seed(SF, timestamped=False, n_segments=6, video_duration_seconds=None)
    body = client.get(_ENDPOINT, params={"bucket_seconds": 30, "bucket_count": 5}).json()
    assert body["timeline_mode"] == "estimated_relative"
    assert body["parameters"]["applied"]["bucket_count"] == 5
    assert body["parameters"]["ignored"]["bucket_seconds"] == 30.0
    assert any(
        "bucket_seconds was ignored" in w for w in body["parameters"]["warnings"]
    )


@pytest.mark.parametrize(
    "params",
    [
        {"bucket_count": 0},  # ignored in timestamp mode, but still out of range
        {"bucket_count": 201},
    ],
)
def test_out_of_range_ignored_parameter_is_still_a_422(tl_env, params):
    client, SF, _holder, _e = tl_env
    _seed(SF)  # timestamped: bucket_count would be ignored, not applied
    resp = client.get(_ENDPOINT, params=params)
    assert resp.status_code == 422, resp.text


@pytest.mark.parametrize(
    "params",
    [
        {"bucket_seconds": 4.9},
        {"bucket_seconds": 1801},
        {"bucket_count": 0},
        {"bucket_count": 201},
        {"min_sample": 0},
        {"min_sample": 101},
    ],
)
def test_query_parameter_bounds_are_enforced(tl_env, params):
    client, SF, _holder, _e = tl_env
    _seed(SF)
    assert client.get(_ENDPOINT, params=params).status_code == 422


@pytest.mark.parametrize(
    "params",
    [
        {"bucket_seconds": 5},
        {"bucket_seconds": 1800},
        {"bucket_count": 200},
        {"min_sample": 1},
        {"min_sample": 100},
    ],
)
def test_query_parameter_bounds_accept_their_endpoints(tl_env, params):
    client, SF, _holder, _e = tl_env
    _seed(SF)
    assert client.get(_ENDPOINT, params=params).status_code == 200


def test_small_bucket_seconds_on_a_long_timeline_is_widened_to_the_cap(tl_env):
    client, SF, holder, _e = tl_env
    # A two-hour episode: bucket_seconds=5 would be 1,440 buckets.
    _seed(SF, video_duration_seconds=7200.0)
    max_buckets = holder["settings"].sentiment_timeline_max_buckets
    body = client.get(_ENDPOINT, params={"bucket_seconds": 5}).json()

    assert len(body["buckets"]) <= max_buckets
    applied = body["parameters"]["applied"]
    assert applied["requested_bucket_seconds"] == 5.0
    assert applied["bucket_seconds"] >= 7200.0 / max_buckets
    assert any("widened" in w for w in body["parameters"]["warnings"])


def test_bucket_cap_honours_a_lowered_config_value(tl_env):
    client, SF, holder, _e = tl_env
    _seed(SF, video_duration_seconds=7200.0)
    holder["settings"] = Settings(
        embedding_dimensions=8, sentiment_timeline_max_buckets=5
    )
    body = client.get(_ENDPOINT, params={"bucket_seconds": 5}).json()
    assert len(body["buckets"]) == 5
    assert body["parameters"]["applied"]["bucket_seconds"] >= 1440.0


def test_bucket_seconds_within_the_cap_is_applied_verbatim(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF, video_duration_seconds=180.0)
    body = client.get(_ENDPOINT, params={"bucket_seconds": 60}).json()
    assert body["parameters"]["applied"]["bucket_seconds"] == 60.0
    assert "requested_bucket_seconds" not in body["parameters"]["applied"]
    assert len(body["buckets"]) == 3


# ---------------------------------------------------------------------------
# Masking and serialisation
# ---------------------------------------------------------------------------


def test_low_sample_buckets_hide_percentages_but_keep_counts(tl_env):
    client, SF, holder, _e = tl_env
    _seed(SF)
    holder["settings"] = Settings(embedding_dimensions=8, sentiment_timeline_min_sample=99)
    body = client.get(_ENDPOINT).json()
    bucket = next(b for b in body["buckets"] if b["n_comments"] > 0)
    assert bucket["metrics"]["low_sample"] is True
    assert bucket["metrics"]["percent_positive"] is None
    assert bucket["metrics"]["net_sentiment"] is None
    assert bucket["metrics"]["mean_sentiment_confidence"] is None
    assert bucket["counts"]["positive"] == 2
    assert bucket["counts"]["negative"] == 1
    assert body["min_sample"] == 99


def test_min_sample_query_overrides_the_configured_value(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF)
    body = client.get(_ENDPOINT, params={"min_sample": 1}).json()
    assert body["min_sample"] == 1
    bucket = next(b for b in body["buckets"] if b["n_comments"] > 0)
    assert bucket["metrics"]["low_sample"] is False
    assert bucket["metrics"]["percent_positive"] == pytest.approx(200.0 / 3.0)


def test_raw_confidence_pool_is_never_serialised(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF)
    body = client.get(
        _ENDPOINT, params={"min_sample": 1, "include_segments": "true"}
    ).json()
    assert body["segments"], "the segment detail must actually be present to check it"
    for seg in body["segments"]:
        assert "confidence_pool" not in seg
    assert "confidence_pool" not in str(body["buckets"])


def test_bucket_confidence_pools_all_low_sample_segments(tl_env):
    """Three two-comment segments in one bucket: the bucket is not low_sample and its
    mean confidence covers all six rows, not just the unmasked segments."""
    client, SF, _holder, _e = tl_env
    comments = [
        ("matched_semantic", True, SentimentLabel.POSITIVE, 0.5),
        ("matched_semantic", True, SentimentLabel.POSITIVE, 0.7),
        ("matched_semantic", True, SentimentLabel.POSITIVE, 0.5),
        ("matched_semantic", True, SentimentLabel.POSITIVE, 0.7),
        ("matched_semantic", True, SentimentLabel.POSITIVE, 0.5),
        ("matched_semantic", True, SentimentLabel.POSITIVE, 0.7),
    ]
    _seed(
        SF,
        n_segments=3,
        segment_seconds=10.0,
        video_duration_seconds=30.0,
        comments=comments,
        segment_for_comment=[0, 0, 1, 1, 2, 2],
    )
    # One 60 s bucket covers all three 10 s segments; min_sample=3 masks each segment.
    body = client.get(
        _ENDPOINT,
        params={"bucket_seconds": 60, "min_sample": 3, "include_segments": "true"},
    ).json()
    assert all(s["metrics"]["low_sample"] for s in body["segments"] if s["n_comments"])
    bucket = next(b for b in body["buckets"] if b["n_comments"] > 0)
    assert bucket["n_comments"] == 6
    assert bucket["metrics"]["low_sample"] is False
    assert bucket["metrics"]["mean_sentiment_confidence"] == pytest.approx(0.6)


# ---------------------------------------------------------------------------
# Phase 5 settings must not touch the Phase 4 compatibility fingerprint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"sentiment_timeline_min_sample": 11},
        {"sentiment_timeline_max_buckets": 7},
        {"sentiment_timeline_verify_currentness_default": True},
        {"sentiment_timeline_default_bucket_seconds": 15.0},
        {"sentiment_timeline_default_bucket_count": 42},
    ],
)
def test_phase5_settings_never_change_the_alignment_compatibility_fingerprint(override):
    base = Settings(embedding_dimensions=8)
    changed = Settings(embedding_dimensions=8, **override)

    def _fp(settings: Settings) -> str:
        return compute_alignment_compatibility_fingerprint(
            transcript_id=1,
            transcript_version=1,
            transcript_segment_fingerprint="segfp",
            timestamp_available=True,
            coverage_start_seconds=0.0,
            coverage_end_seconds=180.0,
            video_duration_seconds=180.0,
            max_timestamp_hours=settings.alignment_max_timestamp_hours,
            timestamp_duration_tolerance_seconds=(
                settings.alignment_timestamp_duration_tolerance_seconds
            ),
            embedding_model_name=settings.embedding_model_name,
            embedding_model_revision="rev",
            embedding_dimensions=settings.embedding_dimensions,
            embedding_max_seq_length=settings.embedding_max_seq_length,
            embedding_batch_size=settings.embedding_batch_size,
            embedding_force_cpu=settings.force_cpu,
            preprocessing_version=settings.alignment_preprocessing_version,
            filter_spam=settings.alignment_filter_spam,
            matching_config=AlignmentMatchingConfig.from_settings(settings),
            topic_attribution_status="skipped",
            topic_attribution_fingerprint=None,
        )

    assert _fp(base) == _fp(changed)
    assert (
        AlignmentMatchingConfig.from_settings(base).to_snapshot()
        == AlignmentMatchingConfig.from_settings(changed).to_snapshot()
    )


@pytest.mark.parametrize(
    "override",
    [
        {"sentiment_timeline_min_sample": 0},
        {"sentiment_timeline_max_buckets": 0},
        {"sentiment_timeline_default_bucket_count": 0},
        {"sentiment_timeline_default_bucket_seconds": 0.0},
    ],
)
def test_out_of_bounds_phase5_settings_fail_at_startup(override):
    with pytest.raises(Exception) as exc:
        Settings(embedding_dimensions=8, **override)
    assert next(iter(override)) in str(exc.value)




# ---------------------------------------------------------------------------
# Estimated-mode bucket clamp (Stage 5)
# ---------------------------------------------------------------------------


def test_eight_segment_estimated_timeline_is_clamped_to_eight_buckets(tl_env):
    """The RmLj4B4xkfY shape: more default buckets than segments."""
    client, SF, holder, _e = tl_env
    _seed(SF, timestamped=False, n_segments=8, video_duration_seconds=None)
    default_count = holder["settings"].sentiment_timeline_default_bucket_count
    assert default_count > 8, "this test needs the default to exceed the segment count"

    body = client.get(_ENDPOINT, params={"min_sample": 1}).json()
    assert body["timeline_mode"] == "estimated_relative"
    assert len(body["buckets"]) == 8
    assert body["parameters"]["applied"]["bucket_count"] == 8
    assert body["parameters"]["applied"]["requested_bucket_count"] == default_count
    assert any("structurally empty" in w for w in body["parameters"]["warnings"])
    # No bucket is structurally empty any more: each one owns at least one segment.
    assert all(b["segment_ids"] for b in body["buckets"])


def test_explicit_bucket_count_above_the_segment_count_is_also_clamped(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF, timestamped=False, n_segments=3, video_duration_seconds=None)
    body = client.get(_ENDPOINT, params={"bucket_count": 50, "min_sample": 1}).json()
    assert len(body["buckets"]) == 3
    assert body["parameters"]["applied"]["requested_bucket_count"] == 50
    assert sum(b["n_comments"] for b in body["buckets"]) == body["totals"][
        "aggregated_comments"
    ]


def test_bucket_count_within_the_segment_count_is_applied_verbatim(tl_env):
    client, SF, _holder, _e = tl_env
    _seed(SF, timestamped=False, n_segments=8, video_duration_seconds=None)
    body = client.get(_ENDPOINT, params={"bucket_count": 4, "min_sample": 1}).json()
    assert len(body["buckets"]) == 4
    assert body["parameters"]["applied"]["bucket_count"] == 4
    assert "requested_bucket_count" not in body["parameters"]["applied"]


def test_timestamp_mode_keeps_buckets_with_no_segment(tl_env):
    """Timestamp mode is unchanged by the clamp: an empty minute is real information."""
    client, SF, _holder, _e = tl_env
    # Three 10 s segments on a 180 s episode: with 60 s buckets, buckets 1 and 2 hold
    # no segment at all and must still be present.
    _seed(SF, n_segments=3, segment_seconds=10.0, video_duration_seconds=180.0)
    body = client.get(_ENDPOINT, params={"bucket_seconds": 60, "min_sample": 1}).json()
    assert body["timeline_mode"] == "timestamp"
    assert len(body["buckets"]) == 3
    assert any(not b["segment_ids"] for b in body["buckets"])
    assert "requested_bucket_count" not in body["parameters"]["applied"]
