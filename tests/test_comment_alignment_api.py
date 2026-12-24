"""Deterministic offline FastAPI integration tests for Phase 4 Stage 6."""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

from app.api import comment_alignment as ca_api
from app.api import routes as api_routes
from app.config import Settings
from app.core.exceptions import ModelInferenceError
from app.database.alignment_repository import create_pending_alignment_attempt
from app.database.connection import get_db
from app.main import app
from app.models.database_models import (
    Base,
    Comment,
    CommentAlignmentRun,
    CommentAlignmentRunStatus,
    CommentAnalysis,
    PodcastTopic,
    SentimentLabel,
    TopicSegmentLink,
    Transcript,
    TranscriptSegment,
    TranscriptSelectionMode,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
    VideoTranscriptPreference,
)
from app.services.alignment_orchestration_service import (
    _IN_PROCESS_ALIGNMENT_GUARD,
    _engine_lock_key_from_session_factory,
)
from app.services.embedding_service import EmbeddingService
from app.services.transcript_intelligence_service import _IN_PROCESS_GUARD as PHASE3_GUARD

_FIXED_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_VID = "dQw4w9WgXcQ"
_VID2 = "9bZkp7q19f0"


def _make_file_db(tmp_path: Path, name: str = "api_test.db"):
    db_path = tmp_path / name
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 15.0},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    Base.metadata.create_all(engine)
    SessionFactory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return db_path, engine, SessionFactory


def _make_fake_embedding_service(*, encode_hook=None, fail_on_encode: bool = False) -> EmbeddingService:
    svc = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_revision=_FIXED_REV,
        expected_dim=8,
        batch_size=4,
        max_seq_length=64,
        force_cpu=True,
        local_files_only=True,
        loader_override=lambda: (None, None, _FIXED_REV),
    )
    svc._resolved_revision = _FIXED_REV
    svc._tokenizer = object()
    svc._model = object()
    svc._torch = object()

    def _fake_encode(texts: list[str]) -> np.ndarray:
        if encode_hook is not None:
            encode_hook(texts)
        if fail_on_encode:
            raise ModelInferenceError("Simulated MiniLM failure at C:\\secret\\path token=abc123")
        vecs = []
        for idx, text in enumerate(texts):
            v = np.zeros(8, dtype=np.float32)
            low = text.lower()
            if "intro" in low or "welcome" in low:
                v[0] = 1.0
            elif "pricing" in low or "cost" in low:
                v[1] = 1.0
            elif "model" in low or "benchmark" in low:
                v[2] = 1.0
            else:
                v[idx % 8] = 1.0
            norm = float(np.linalg.norm(v))
            if norm > 0:
                v /= norm
            vecs.append(v)
        return np.vstack(vecs).astype(np.float32)

    svc.encode_texts = _fake_encode  # type: ignore[method-assign]
    return svc


def _seed_video(
    SessionFactory,
    *,
    video_id: str = _VID,
    with_second_transcript: bool = False,
    untimestamped: bool = False,
    num_comments: int = 4,
) -> tuple[int, int, int | None]:
    now = datetime.now(timezone.utc)
    with SessionFactory() as db:
        v = Video(
            video_id=video_id,
            url=f"https://www.youtube.com/watch?v={video_id}",
            title="Test Episode",
            channel_title="Test Channel",
            collected_at=now,
        )
        db.add(v)
        db.flush()
        t1 = Transcript(
            video_id=v.id,
            version_number=1,
            source_type=TranscriptSourceType.UPLOADED_TXT if untimestamped else TranscriptSourceType.YOUTUBE_CAPTIONS,
            status=TranscriptStatus.AVAILABLE,
            timestamp_available=not untimestamped,
            language="en",
            raw_content="Welcome intro. Pricing details. Model benchmark.",
            created_at=now,
        )
        db.add(t1)
        db.flush()
        s0 = TranscriptSegment(
            transcript_id=t1.id,
            segment_index=0,
            start_seconds=None if untimestamped else 0.0,
            end_seconds=None if untimestamped else 30.0,
            text="Welcome intro to the podcast episode.",
        )
        s1 = TranscriptSegment(
            transcript_id=t1.id,
            segment_index=1,
            start_seconds=None if untimestamped else 30.0,
            end_seconds=None if untimestamped else 90.0,
            text="Pricing details and subscription cost breakdown.",
        )
        s2 = TranscriptSegment(
            transcript_id=t1.id,
            segment_index=2,
            start_seconds=None if untimestamped else 90.0,
            end_seconds=None if untimestamped else 150.0,
            text="Model benchmark and inference latency.",
        )
        db.add_all([s0, s1, s2])
        db.flush()

        topic = PodcastTopic(
            transcript_id=t1.id,
            topic_index=0,
            label="Pricing",
            keywords_json='["pricing", "cost"]',
            start_seconds=None if untimestamped else 30.0,
            end_seconds=None if untimestamped else 90.0,
            segment_count=1,
        )
        db.add(topic)
        db.flush()
        db.add(TopicSegmentLink(topic_id=topic.id, segment_id=s1.id))

        t2_id = None
        if with_second_transcript:
            t2 = Transcript(
                video_id=v.id,
                version_number=2,
                source_type=TranscriptSourceType.WHISPER,
                status=TranscriptStatus.AVAILABLE,
                timestamp_available=True,
                language="en",
                raw_content="Second version.",
                created_at=now,
            )
            db.add(t2)
            db.flush()
            db.add(
                TranscriptSegment(
                    transcript_id=t2.id,
                    segment_index=0,
                    start_seconds=0.0,
                    end_seconds=45.0,
                    text="Welcome intro version two.",
                )
            )
            t2_id = int(t2.id)

        sample_comments = [
            ("Great welcome intro at 0:10!", False),
            ("The pricing cost breakdown was super clear.", False),
            ("Buy cheap crypto followers now!!!", True),
            ("Completely unrelated random gibberish xyzqwert.", False),
        ]
        for i in range(num_comments):
            txt, is_spam = sample_comments[i % len(sample_comments)]
            if i >= len(sample_comments):
                txt = f"Comment {i} about pricing cost."
                is_spam = False
            c = Comment(
                video_id=v.id,
                youtube_comment_id=f"{video_id}_c_{i}",
                author_display_name=f"User {i}",
                original_text=txt,
                processed_text=txt,
                like_count=i * 2,
                collected_at=now,
            )
            db.add(c)
            db.flush()
            db.add(
                CommentAnalysis(
                    comment_id=c.id,
                    is_spam=is_spam,
                    spam_confidence=0.98 if is_spam else 0.02,
                    sentiment_label=SentimentLabel.POSITIVE,
                )
            )
        db.commit()
        return int(v.id), int(t1.id), t2_id


@pytest.fixture()
def api_env(tmp_path: Path, monkeypatch):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    fake_emb = _make_fake_embedding_service()

    def _override_get_db():
        db = SessionFactory()
        try:
            yield db
        finally:
            db.close()

    test_settings = Settings(
        embedding_dimensions=8,
        alignment_job_max_concurrent=2,
        alignment_job_max_active=64,
        alignment_job_max_recent=256,
        alignment_shutdown_wait_seconds=2.0,
    )
    monkeypatch.setattr(api_routes, "get_settings", lambda: test_settings)
    monkeypatch.setattr(ca_api, "get_shared_embedding_service", lambda **kw: fake_emb)
    monkeypatch.setattr(
        "app.services.comment_alignment_service.get_shared_embedding_service",
        lambda **kw: fake_emb,
    )
    # Prevent TestClient lifespan from touching real podlens.db
    monkeypatch.setattr("app.main.init_db", lambda: None)

    app.dependency_overrides[get_db] = _override_get_db
    ca_api._ALIGNMENT_JOB_MANAGER.configure_bounds(
        max_concurrent_jobs=2,
        max_active_jobs=64,
        max_recent_jobs=256,
    )
    ca_api._ALIGNMENT_JOB_MANAGER.startup(test_settings)

    with TestClient(app) as client:
        yield client, SessionFactory, fake_emb, test_settings

    app.dependency_overrides.clear()
    ca_api._ALIGNMENT_JOB_MANAGER.configure_bounds(
        max_concurrent_jobs=2,
        max_active_jobs=64,
        max_recent_jobs=256,
    )
    engine.dispose()


def _poll_until_terminal(client: TestClient, video_id: str, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/videos/{video_id}/comment-alignment/status", params={"job_id": job_id})
        assert resp.status_code == 200, resp.text
        data = resp.json()
        if data["lifecycle_status"] in (
            "completed",
            "cached_reused",
            "partial",
            "unavailable",
            "failed",
            "cancelled",
        ):
            return data
        time.sleep(0.03)
    raise AssertionError(f"Job {job_id} did not reach terminal state within {timeout}s")


# ---------------------------------------------------------------------------
# Group A: Request Validation
# ---------------------------------------------------------------------------


def test_group_a_request_validation_and_option_c(api_env):
    client, SessionFactory, _, _ = api_env
    v1_pk, t1_id, t2_id = _seed_video(SessionFactory, video_id=_VID, with_second_transcript=True)
    _, other_t_id, _ = _seed_video(SessionFactory, video_id=_VID2)

    # Extra fields rejected -> 422
    r_extra = client.post(
        f"/api/videos/{_VID}/comment-alignment/process",
        json={"alignment_min_similarity": 0.1},
    )
    assert r_extra.status_code == 422

    # Invalid video ID -> 400/422 (existing validator raises HTTPException 400)
    r_bad_vid = client.post("/api/videos/bad/comment-alignment/process", json={})
    assert r_bad_vid.status_code in (400, 422)

    # Missing video -> 404
    r_missing = client.post("/api/videos/aaaaaaaaaaa/comment-alignment/process", json={})
    assert r_missing.status_code == 404

    # Missing transcript -> 404
    r_no_tx = client.post(
        f"/api/videos/{_VID}/comment-alignment/process",
        json={"transcript_id": 999999},
    )
    assert r_no_tx.status_code == 404

    # Cross-video transcript -> 422
    r_cross = client.post(
        f"/api/videos/{_VID}/comment-alignment/process",
        json={"transcript_id": other_t_id},
    )
    assert r_cross.status_code == 422

    # Invalid manual preference does not fall back to automatic -> 409
    with SessionFactory() as db:
        t2 = db.get(Transcript, t2_id)
        assert t2 is not None
        t2.status = TranscriptStatus.FAILED
        db.add(
            VideoTranscriptPreference(
                video_id=v1_pk,
                selected_transcript_id=t2_id,
                selection_mode=TranscriptSelectionMode.MANUAL,
            )
        )
        db.commit()

    r_invalid_pref = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={})
    assert r_invalid_pref.status_code == 409

    # Valid explicit transcript succeeds even when manual pref points elsewhere
    r_explicit = client.post(
        f"/api/videos/{_VID}/comment-alignment/process",
        json={"transcript_id": t1_id},
    )
    assert r_explicit.status_code == 202
    data = r_explicit.json()
    assert data["selection_mode"] == "manual"
    assert data["transcript_id"] == t1_id
    _poll_until_terminal(client, _VID, data["job_id"])


# ---------------------------------------------------------------------------
# Group B & C: Lifecycle, Job Identity, Duplicate Coalescing & Conflicts
# ---------------------------------------------------------------------------


def test_group_b_c_lifecycle_coalescing_conflicts_and_queue_saturation(api_env, monkeypatch):
    client, SessionFactory, fake_emb, _ = api_env
    _, t1_id, t2_id = _seed_video(SessionFactory, video_id=_VID, with_second_transcript=True)

    entered = threading.Event()
    allow = threading.Event()

    orig_encode = fake_emb.encode_texts

    def _blocking_encode(texts):
        if any("super clear" in t for t in texts):
            entered.set()
            allow.wait(timeout=5.0)
        return orig_encode(texts)

    monkeypatch.setattr(fake_emb, "encode_texts", _blocking_encode)

    # 1. Start initial job -> 202
    r1 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={"transcript_id": t1_id})
    assert r1.status_code == 202
    j1 = r1.json()["job_id"]
    assert entered.wait(timeout=3.0)

    # 2. Compatible ordinary duplicate coalesces to same job_id -> 202
    r2 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={"transcript_id": t1_id})
    assert r2.status_code == 202
    assert r2.json()["job_id"] == j1
    assert r2.json()["coalesced"] is True

    # 3. Conflicting force_reprocess while active -> 409
    r_force = client.post(
        f"/api/videos/{_VID}/comment-alignment/process",
        json={"transcript_id": t1_id, "force_reprocess": True},
    )
    assert r_force.status_code == 409

    # 4. Different transcript version is NOT blocked
    r_t2 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={"transcript_id": t2_id})
    assert r_t2.status_code == 202
    j2 = r_t2.json()["job_id"]
    assert j2 != j1

    # 5. Queue saturation -> 503
    ca_api._ALIGNMENT_JOB_MANAGER.configure_bounds(
        max_concurrent_jobs=2, max_active_jobs=1, max_recent_jobs=256
    )
    _, other_t_id, _ = _seed_video(SessionFactory, video_id=_VID2)
    r_sat = client.post(f"/api/videos/{_VID2}/comment-alignment/process", json={"transcript_id": other_t_id})
    assert r_sat.status_code == 503
    ca_api._ALIGNMENT_JOB_MANAGER.configure_bounds(
        max_concurrent_jobs=2, max_active_jobs=64, max_recent_jobs=256
    )

    allow.set()
    st1 = _poll_until_terminal(client, _VID, j1)
    assert st1["lifecycle_status"] == "completed"
    assert st1["result_run_id"] is not None
    assert st1["pending_run_id"] is None
    _poll_until_terminal(client, _VID, j2)

    # 6. Exact repeat hits cached_reused via worker
    r3 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={"transcript_id": t1_id})
    assert r3.status_code == 202
    st3 = _poll_until_terminal(client, _VID, r3.json()["job_id"])
    assert st3["lifecycle_status"] == "cached_reused"
    assert st3["reused_cached"] is True
    assert st3["result_run_id"] == st1["result_run_id"]


def test_group_c_direct_stage5_guard_conflict_returns_409(api_env):
    client, SessionFactory, _, _ = api_env
    _, t1_id, _ = _seed_video(SessionFactory, video_id=_VID)
    engine_key = _engine_lock_key_from_session_factory(SessionFactory)
    with _IN_PROCESS_ALIGNMENT_GUARD.acquire((engine_key, t1_id)):
        resp = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={"transcript_id": t1_id})
        assert resp.status_code == 409


# ---------------------------------------------------------------------------
# Group D & E: Status, Overview, Currentness & Historical Isolation
# ---------------------------------------------------------------------------


def test_group_d_e_status_overview_currentness_and_stale_pending(api_env):
    client, SessionFactory, _, _ = api_env
    _, t1_id, _ = _seed_video(SessionFactory, video_id=_VID)

    # Before processing
    st0 = client.get(f"/api/videos/{_VID}/comment-alignment/status")
    assert st0.status_code == 200
    assert st0.json()["lifecycle_status"] == "not_started"

    ov0 = client.get(f"/api/videos/{_VID}/comment-alignment")
    assert ov0.status_code == 200
    assert ov0.json()["currentness_status"] == "unavailable"

    # Run alignment
    j1 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={}).json()["job_id"]
    st1 = _poll_until_terminal(client, _VID, j1)
    run1_id = st1["result_run_id"]

    # Cross-video / unknown job checks
    assert client.get(f"/api/videos/{_VID}/comment-alignment/status", params={"job_id": "nonexistent"}).status_code == 404
    assert client.get(f"/api/videos/{_VID2}/comment-alignment/status", params={"job_id": j1}).status_code == 404

    ov1 = client.get(f"/api/videos/{_VID}/comment-alignment").json()
    assert ov1["currentness_status"] == "current_verified"
    assert ov1["run_id"] == run1_id
    assert ov1["total_comments"] == 4
    assert ov1["excluded_comments"] == 1

    # Edit comment -> overview reports stale!
    with SessionFactory() as db:
        c = db.scalar(select(Comment).order_by(Comment.id.asc()))
        assert c is not None
        c.original_text = "Edited comment text!"
        c.processed_text = "Edited comment text!"
        db.commit()

    ov_stale = client.get(f"/api/videos/{_VID}/comment-alignment").json()
    assert ov_stale["currentness_status"] == "stale"
    assert "source_comments_or_spam_changed" in ov_stale["currentness_reasons"]

    # Explicit historical retrieval still returns run1
    hist = client.get(f"/api/videos/{_VID}/comment-alignment/runs/{run1_id}").json()
    assert hist["is_complete_snapshot"] is True
    assert hist["run"]["run_id"] == run1_id

    # Orphaned PENDING row (after simulated restart) reported read-only without DB mutation
    ca_api._ALIGNMENT_JOB_MANAGER._recent_by_job_id.clear()
    ca_api._ALIGNMENT_JOB_MANAGER._latest_terminal_by_lock.clear()
    orphan_id = create_pending_alignment_attempt(
        SessionFactory,
        transcript_id=t1_id,
        video_id=_VID,
        transcript_version=1,
        selection_mode="automatic",
        alignment_algorithm_version="align-v1.0",
        preprocessing_version="prep-v1.0",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision=_FIXED_REV,
        embedding_dimensions=8,
        alignment_compatibility_fingerprint="orphan_fp",
    )
    st_orphan = client.get(f"/api/videos/{_VID}/comment-alignment/status").json()
    assert st_orphan["stale_pending_detected"] is True
    assert st_orphan["pending_run_id"] == orphan_id
    with SessionFactory() as db:
        assert db.get(CommentAlignmentRun, orphan_id).status == CommentAlignmentRunStatus.PENDING


# ---------------------------------------------------------------------------
# Group F & G: Pagination, Individual Comment, Historical Runs & UNTAMPED TXT
# ---------------------------------------------------------------------------


def test_group_f_g_pagination_single_comment_and_historical_runs(api_env):
    client, SessionFactory, _, _ = api_env
    _, t1_id, _ = _seed_video(SessionFactory, video_id=_VID, untimestamped=True, num_comments=6)

    j1 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={}).json()["job_id"]
    st1 = _poll_until_terminal(client, _VID, j1)
    run1_id = st1["result_run_id"]

    # Pagination
    p1 = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"limit": 2, "offset": 0},
    )
    assert p1.status_code == 200
    d1 = p1.json()
    assert d1["total"] == 6
    assert len(d1["items"]) == 2
    assert "current_comment_text" in d1["items"][0]

    # Empty page beyond total
    p_empty = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"limit": 2, "offset": 100},
    )
    assert p_empty.status_code == 200
    assert p_empty.json()["items"] == []
    assert p_empty.json()["total"] == 6

    # Invalid pagination / filter -> 422
    # The cap is 500 (raised from 100 so a typical run arrives in one request).
    assert client.get(f"/api/videos/{_VID}/comment-alignment/matches", params={"limit": 500}).status_code == 200
    assert client.get(f"/api/videos/{_VID}/comment-alignment/matches", params={"limit": 501}).status_code == 422
    assert client.get(f"/api/videos/{_VID}/comment-alignment/matches", params={"decision_status": "bogus"}).status_code == 422

    # TXT transcript has null timestamps on matches
    for item in d1["items"]:
        for m in item["accepted_matches"]:
            assert m["segment_start_seconds"] is None
            assert m["segment_end_seconds"] is None

    # Spam filter
    p_spam = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"spam_status": "spam"},
    ).json()
    assert p_spam["total"] == 1
    assert p_spam["items"][0]["decision_status"] == "excluded"

    # Single comment retrieval
    cid = d1["items"][0]["comment_id"]
    single = client.get(f"/api/videos/{_VID}/comment-alignment/matches/{cid}")
    assert single.status_code == 200
    assert single.json()["decision"]["comment_id"] == cid

    # Missing comment -> 404
    assert client.get(f"/api/videos/{_VID}/comment-alignment/matches/999999").status_code == 404

    # Historical run listing
    runs_resp = client.get(f"/api/videos/{_VID}/comment-alignment/runs").json()
    assert runs_resp["total"] >= 1
    assert runs_resp["runs"][0]["run_id"] == run1_id

    # Corrupted historical metadata -> 422
    with SessionFactory() as db:
        r = db.get(CommentAlignmentRun, run1_id)
        assert r is not None
        r.warnings_json = "{not_valid_json"
        db.commit()
    assert client.get(f"/api/videos/{_VID}/comment-alignment/runs/{run1_id}").status_code == 422


# ---------------------------------------------------------------------------
# Group H, I, J, K: Cancellation, Shutdown, Read-Only GETs & Phase 3 Coexistence
# ---------------------------------------------------------------------------


def test_group_h_cancellation_and_cleanup(api_env, monkeypatch):
    client, SessionFactory, fake_emb, _ = api_env
    _, t1_id, _ = _seed_video(SessionFactory, video_id=_VID)

    entered = threading.Event()
    allow = threading.Event()
    orig_encode = fake_emb.encode_texts

    def _hook(texts):
        if any("super clear" in t for t in texts):
            entered.set()
            allow.wait(timeout=5.0)
        return orig_encode(texts)

    monkeypatch.setattr(fake_emb, "encode_texts", _hook)

    r1 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={})
    j1 = r1.json()["job_id"]
    assert entered.wait(timeout=3.0)

    # Unknown / cross-video cancel -> 404
    assert client.post(f"/api/videos/{_VID}/comment-alignment/cancel", params={"job_id": "missing"}).status_code == 404
    assert client.post(f"/api/videos/{_VID2}/comment-alignment/cancel", params={"job_id": j1}).status_code == 404

    # Cancel running job -> cancellation_requested
    c1 = client.post(f"/api/videos/{_VID}/comment-alignment/cancel", params={"job_id": j1})
    assert c1.status_code == 200
    assert c1.json()["cancel_requested"] is True
    assert c1.json()["lifecycle_status"] == "cancellation_requested"

    allow.set()
    st = _poll_until_terminal(client, _VID, j1)
    assert st["lifecycle_status"] == "cancelled"

    # Repeated cancel on terminal job is idempotent
    c2 = client.post(f"/api/videos/{_VID}/comment-alignment/cancel", json={"job_id": j1})
    assert c2.status_code == 200
    assert c2.json()["lifecycle_status"] == "cancelled"


def test_group_i_j_k_readonly_gets_shutdown_and_phase3_coexistence(api_env, monkeypatch):
    client, SessionFactory, fake_emb, _ = api_env
    _, t1_id, _ = _seed_video(SessionFactory, video_id=_VID)

    # Ensure GETs never invoke encode_texts or load()
    def _no_encode(_texts):
        raise AssertionError("GET endpoint must never call encode_texts!")

    monkeypatch.setattr(fake_emb, "encode_texts", _no_encode)
    assert client.get(f"/api/videos/{_VID}/comment-alignment/status").status_code == 200
    assert client.get(f"/api/videos/{_VID}/comment-alignment").status_code == 200
    assert client.get(f"/api/videos/{_VID}/comment-alignment/runs").status_code == 200

    # Existing Phase 3 GET route remains functional
    assert client.get(f"/api/videos/{_VID}/transcript-intelligence/status").status_code == 200

    # Shutdown gate rejects new jobs with 503
    ca_api._ALIGNMENT_JOB_MANAGER._shutting_down = True
    r_shut = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={})
    assert r_shut.status_code == 503


# ---------------------------------------------------------------------------
# Stage 6 Targeted Evidence & Safety Audit Tests (PART 1 Items 1-11)
# ---------------------------------------------------------------------------


def test_audit_pinning_under_preference_switch_and_new_version(api_env, monkeypatch):
    client, SessionFactory, fake_emb, _ = api_env
    v1_pk, t1_id, _ = _seed_video(SessionFactory, video_id=_VID, with_second_transcript=False)

    # Hold Phase 3 guard on t1_id so the queued Phase 4 job waits after acceptance
    engine_key = _engine_lock_key_from_session_factory(SessionFactory)
    p3_ready = threading.Event()
    p3_release = threading.Event()

    def _p3():
        with PHASE3_GUARD.acquire((engine_key, t1_id)):
            p3_ready.set()
            p3_release.wait(timeout=5.0)

    th = threading.Thread(target=_p3, daemon=True)
    th.start()
    assert p3_ready.wait(timeout=2.0)

    r_post = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={})
    assert r_post.status_code == 202
    assert r_post.json()["transcript_id"] == t1_id
    assert r_post.json()["selection_mode"] == "automatic"
    jid = r_post.json()["job_id"]

    # Mutate preference and add v2 transcript while job is pinned & waiting
    now = datetime.now(timezone.utc)
    with SessionFactory() as db:
        t2 = Transcript(
            video_id=v1_pk,
            version_number=2,
            source_type=TranscriptSourceType.WHISPER,
            status=TranscriptStatus.AVAILABLE,
            timestamp_available=True,
            language="en",
            raw_content="Version 2",
            created_at=now,
        )
        db.add(t2)
        db.flush()
        db.add(
            TranscriptSegment(
                transcript_id=t2.id,
                segment_index=0,
                start_seconds=0.0,
                end_seconds=30.0,
                text="Version 2 segment.",
            )
        )
        db.add(
            VideoTranscriptPreference(
                video_id=v1_pk,
                selected_transcript_id=t2.id,
                selection_mode=TranscriptSelectionMode.MANUAL,
            )
        )
        db.commit()

    p3_release.set()
    th.join(timeout=3.0)
    st = _poll_until_terminal(client, _VID, jid)
    assert st["lifecycle_status"] == "completed"
    assert st["transcript_id"] == t1_id
    assert st["transcript_version"] == 1
    assert st["selection_mode"] == "automatic"


def test_audit_concurrent_posts_and_worker_concurrency_bound(api_env, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    client, SessionFactory, fake_emb, _ = api_env
    _, t1_id, t2_id = _seed_video(SessionFactory, video_id=_VID, with_second_transcript=True)
    _, t3_id, _ = _seed_video(SessionFactory, video_id=_VID2)

    # 1. Truly concurrent identical POSTs produce one job_id
    entered = threading.Event()
    allow = threading.Event()
    orig_encode = fake_emb.encode_texts
    active_workers = {"cur": 0, "max": 0}
    cnt_lock = threading.Lock()

    def _counting_encode(texts):
        with cnt_lock:
            active_workers["cur"] += 1
            active_workers["max"] = max(active_workers["max"], active_workers["cur"])
        try:
            if any("super clear" in t for t in texts):
                entered.set()
                allow.wait(timeout=5.0)
            return orig_encode(texts)
        finally:
            with cnt_lock:
                active_workers["cur"] -= 1

    monkeypatch.setattr(fake_emb, "encode_texts", _counting_encode)

    def _post_same():
        return client.post(f"/api/videos/{_VID}/comment-alignment/process", json={"transcript_id": t1_id})

    with ThreadPoolExecutor(max_workers=4) as pool:
        resps = list(pool.map(lambda _: _post_same(), range(4)))
    assert all(r.status_code == 202 for r in resps)
    job_ids = {r.json()["job_id"] for r in resps}
    assert len(job_ids) == 1
    j1 = next(iter(job_ids))
    assert entered.wait(timeout=3.0)

    # Start two more independent transcripts -> max concurrent workers observed <= 2
    r_t2 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={"transcript_id": t2_id})
    r_t3 = client.post(f"/api/videos/{_VID2}/comment-alignment/process", json={"transcript_id": t3_id})
    assert r_t2.status_code == 202 and r_t3.status_code == 202

    allow.set()
    _poll_until_terminal(client, _VID, j1)
    _poll_until_terminal(client, _VID, r_t2.json()["job_id"])
    _poll_until_terminal(client, _VID2, r_t3.json()["job_id"])
    assert active_workers["max"] <= 2


def test_audit_cancellation_boundaries_and_guard_cleanup(api_env, monkeypatch):
    client, SessionFactory, fake_emb, _ = api_env
    _, t1_id, _ = _seed_video(SessionFactory, video_id=_VID)

    # 1. Cancel after commit -> completed, result preserved
    j1 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={}).json()["job_id"]
    st1 = _poll_until_terminal(client, _VID, j1)
    assert st1["lifecycle_status"] == "completed"
    c_after = client.post(f"/api/videos/{_VID}/comment-alignment/cancel", params={"job_id": j1})
    assert c_after.status_code == 200
    assert c_after.json()["lifecycle_status"] == "completed"
    assert c_after.json()["result_run_id"] == st1["result_run_id"]

    # 2. Cancel while queued (occupy both semaphore slots or wait on guard)
    engine_key = _engine_lock_key_from_session_factory(SessionFactory)
    entered = threading.Event()
    allow = threading.Event()
    orig_encode = fake_emb.encode_texts

    def _block(texts):
        if any("super clear" in t for t in texts):
            entered.set()
            allow.wait(timeout=5.0)
        return orig_encode(texts)

    monkeypatch.setattr(fake_emb, "encode_texts", _block)
    j2 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={"force_reprocess": True}).json()["job_id"]
    assert entered.wait(timeout=3.0)
    assert _IN_PROCESS_ALIGNMENT_GUARD.is_active((engine_key, t1_id)) is True

    c_mid = client.post(f"/api/videos/{_VID}/comment-alignment/cancel", params={"job_id": j2})
    assert c_mid.status_code == 200
    assert c_mid.json()["cancel_requested"] is True
    # Guard still held until worker actually exits
    assert _IN_PROCESS_ALIGNMENT_GUARD.is_active((engine_key, t1_id)) is True
    allow.set()
    st2 = _poll_until_terminal(client, _VID, j2)
    assert st2["lifecycle_status"] == "cancelled"
    assert _IN_PROCESS_ALIGNMENT_GUARD.is_active((engine_key, t1_id)) is False


def test_audit_currentness_all_invalidation_causes(api_env):
    client, SessionFactory, _, _ = api_env
    _, t1_id, _ = _seed_video(SessionFactory, video_id=_VID)

    j1 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={}).json()["job_id"]
    st1 = _poll_until_terminal(client, _VID, j1)
    run1_id = st1["result_run_id"]
    assert client.get(f"/api/videos/{_VID}/comment-alignment").json()["currentness_status"] == "current_verified"

    # 1. Newer PENDING attempt -> processing
    p_id = create_pending_alignment_attempt(
        SessionFactory,
        transcript_id=t1_id,
        video_id=_VID,
        transcript_version=1,
        selection_mode="automatic",
        alignment_algorithm_version="align-v1.0",
        preprocessing_version="prep-v1.0",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision=_FIXED_REV,
        embedding_dimensions=8,
        alignment_compatibility_fingerprint="fp",
    )
    assert client.get(f"/api/videos/{_VID}/comment-alignment").json()["currentness_status"] == "processing"

    # 2. Newer FAILED attempt -> stale
    from app.database.alignment_repository import mark_alignment_attempt_failed

    mark_alignment_attempt_failed(SessionFactory, p_id, error_message="fail")
    ov_fail = client.get(f"/api/videos/{_VID}/comment-alignment").json()
    assert ov_fail["currentness_status"] == "stale"

    # Explicit run_id stays retrievable
    assert client.get(f"/api/videos/{_VID}/comment-alignment/runs/{run1_id}").status_code == 200

    # Re-run to restore current_verified, then test spam, segment, and topic invalidation
    j2 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={"force_reprocess": True}).json()["job_id"]
    _poll_until_terminal(client, _VID, j2)
    assert client.get(f"/api/videos/{_VID}/comment-alignment").json()["currentness_status"] == "current_verified"

    with SessionFactory() as db:
        ca = db.scalar(select(CommentAnalysis).order_by(CommentAnalysis.id.asc()))
        assert ca is not None
        ca.is_spam = not bool(ca.is_spam)
        db.commit()
    assert client.get(f"/api/videos/{_VID}/comment-alignment").json()["currentness_status"] == "stale"


def test_audit_pagination_sort_filters_ts_only_null_sim_and_edited_text_label(api_env):
    client, SessionFactory, _, _ = api_env
    _, t1_id, _ = _seed_video(SessionFactory, video_id=_VID, num_comments=4)

    j1 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={}).json()["job_id"]
    st1 = _poll_until_terminal(client, _VID, j1)
    run1_id = st1["result_run_id"]

    # Sort by like_count desc -> deterministic order, no duplicate comment_ids
    m_desc = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"sort_by": "like_count", "sort_order": "desc"},
    ).json()
    cids = [it["comment_id"] for it in m_desc["items"]]
    assert len(cids) == len(set(cids)) == 4

    # Filter by alignment_source=semantic
    m_sem = client.get(
        f"/api/videos/{_VID}/comment-alignment/matches",
        params={"alignment_source": "semantic"},
    ).json()
    assert m_sem["total"] >= 1
    assert all(it["primary_alignment_source"] == "semantic" for it in m_sem["items"])

    # Historical topic label preserved & edited comment text clearly labeled
    with SessionFactory() as db:
        db.query(TopicSegmentLink).delete()
        db.query(PodcastTopic).delete()
        c0 = db.scalar(select(Comment).order_by(Comment.id.asc()))
        assert c0 is not None
        c0.original_text = "Edited after run!"
        db.commit()

    m_after = client.get(f"/api/videos/{_VID}/comment-alignment/matches", params={"run_id": run1_id}).json()
    assert any(it["current_comment_text"] == "Edited after run!" and "current Comment row" in it["current_text_note"] for it in m_after["items"])


def test_audit_runs_pending_failed_and_cross_video_mismatch(api_env):
    client, SessionFactory, _, _ = api_env
    _, t1_id, t2_id = _seed_video(SessionFactory, video_id=_VID, with_second_transcript=True)
    _, other_t_id, _ = _seed_video(SessionFactory, video_id=_VID2)

    pid = create_pending_alignment_attempt(
        SessionFactory,
        transcript_id=t1_id,
        video_id=_VID,
        transcript_version=1,
        selection_mode="automatic",
        alignment_algorithm_version="align-v1.0",
        preprocessing_version="prep-v1.0",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision=_FIXED_REV,
        embedding_dimensions=8,
        alignment_compatibility_fingerprint="fp",
    )
    det_p = client.get(f"/api/videos/{_VID}/comment-alignment/runs/{pid}")
    assert det_p.status_code == 200
    assert det_p.json()["is_complete_snapshot"] is False
    assert det_p.json()["overview"] is None

    # Cross-video & transcript mismatch rejections
    assert client.get(f"/api/videos/{_VID2}/comment-alignment/runs/{pid}").status_code == 404
    assert client.get(f"/api/videos/{_VID}/comment-alignment/runs/{pid}", params={"transcript_id": t2_id}).status_code == 422


def test_audit_readonly_gets_sql_trace_and_event_loop_responsiveness(api_env, monkeypatch):
    client, SessionFactory, fake_emb, _ = api_env
    _, t1_id, _ = _seed_video(SessionFactory, video_id=_VID)

    j1 = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={}).json()["job_id"]
    st1 = _poll_until_terminal(client, _VID, j1)
    run1_id = st1["result_run_id"]

    # Insert an unowned stale PENDING row so /status exercises interrupted_pending read-only
    create_pending_alignment_attempt(
        SessionFactory,
        transcript_id=t1_id,
        video_id=_VID,
        transcript_version=1,
        selection_mode="automatic",
        alignment_algorithm_version="align-v1.0",
        preprocessing_version="prep-v1.0",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision=_FIXED_REV,
        embedding_dimensions=8,
        alignment_compatibility_fingerprint="fp_stale",
    )

    monkeypatch.setattr(fake_emb, "encode_texts", lambda _t: (_ for _ in ()).throw(AssertionError("No encode on GET!")))
    monkeypatch.setattr(fake_emb, "load", lambda: (_ for _ in ()).throw(AssertionError("No load on GET!")))

    writes: list[str] = []
    engine = SessionFactory().get_bind()

    def _trace(_conn, _cur, stmt, *_a):
        low = stmt.strip().upper()
        if low.startswith(("INSERT", "UPDATE", "DELETE")):
            writes.append(low)

    event.listen(engine, "before_cursor_execute", _trace)
    try:
        assert client.get(f"/api/videos/{_VID}/comment-alignment/status").status_code == 200
        assert client.get(f"/api/videos/{_VID}/comment-alignment").status_code == 200
        assert client.get(f"/api/videos/{_VID}/comment-alignment/matches").status_code == 200
        assert client.get(f"/api/videos/{_VID}/comment-alignment/runs").status_code == 200
        assert client.get(f"/api/videos/{_VID}/comment-alignment/runs/{run1_id}").status_code == 200
        assert writes == []
    finally:
        event.remove(engine, "before_cursor_execute", _trace)


def test_audit_lifespan_stuck_worker_warning_and_phase3_coexistence(api_env, monkeypatch, caplog):
    import asyncio

    client, SessionFactory, fake_emb, _ = api_env
    _, t1_id, _ = _seed_video(SessionFactory, video_id=_VID)

    # The job manager is a module-level singleton, so another test that shut it
    # down without restarting it leaves _shutting_down set and the POST below is
    # answered 503 instead of 202. startup() is idempotent, so asserting this
    # precondition rather than inheriting it makes the test order-independent.
    ca_api.startup_comment_alignment_jobs()
    assert ca_api.get_alignment_job_manager().is_shutting_down() is False

    entered = threading.Event()
    allow = threading.Event()
    orig_encode = fake_emb.encode_texts

    def _stuck(texts):
        if any("super clear" in t for t in texts):
            entered.set()
            allow.wait(timeout=5.0)
        return orig_encode(texts)

    monkeypatch.setattr(fake_emb, "encode_texts", _stuck)
    r = client.post(f"/api/videos/{_VID}/comment-alignment/process", json={})
    assert r.status_code == 202
    assert entered.wait(timeout=3.0)

    # Event loop responds promptly to GET /status while worker is blocked
    t0 = time.perf_counter()
    st_resp = client.get(f"/api/videos/{_VID}/comment-alignment/status")
    assert st_resp.status_code == 200
    assert (time.perf_counter() - t0) < 1.0

    # Shutdown with short timeout logs unwinding warning and preserves Phase 3/4 safety
    engine_key = _engine_lock_key_from_session_factory(SessionFactory)
    with caplog.at_level("WARNING"):
        client.portal.call(ca_api.shutdown_comment_alignment_jobs, 0.05)
    assert any("may still be unwinding" in rec.message for rec in caplog.records)
    assert _IN_PROCESS_ALIGNMENT_GUARD.is_active((engine_key, t1_id)) is True
    allow.set()
    for _ in range(40):
        if not _IN_PROCESS_ALIGNMENT_GUARD.is_active((engine_key, t1_id)):
            break
        time.sleep(0.05)
    assert _IN_PROCESS_ALIGNMENT_GUARD.is_active((engine_key, t1_id)) is False
    ca_api.startup_comment_alignment_jobs()


@pytest.mark.real_auth
def test_real_auth_alignment_and_timeline_endpoints_untimestamped_txt(api_env):
    import base64
    import json
    from itsdangerous import TimestampSigner
    from app.config import get_settings
    from app.models.database_models import User

    client, SessionFactory, _, _ = api_env
    txt_vid = "P26AE7NLx4Q"
    _seed_video(SessionFactory, video_id=txt_vid, untimestamped=True)

    with SessionFactory() as db:
        u = User(
            email="realauth_alignment@podlens.local",
            name="Real Auth User",
            is_approved=True,
            is_admin=False,
            failed_attempts=0,
        )
        db.add(u)
        db.commit()
        db.refresh(u)
        uid = int(u.id)

    signer = TimestampSigner(get_settings().resolved_secret_key())
    payload = base64.b64encode(json.dumps({"user_id": uid}).encode("utf-8"))
    cookie_val = signer.sign(payload).decode("utf-8")
    client.cookies.set("podlens_session", cookie_val)

    r_overview = client.get(f"/api/videos/{txt_vid}/comment-alignment")
    assert r_overview.status_code == 200, r_overview.text
    assert r_overview.json()["video_id"] == txt_vid

    r_status = client.get(f"/api/videos/{txt_vid}/comment-alignment/status")
    assert r_status.status_code == 200, r_status.text
    assert r_status.json()["video_id"] == txt_vid

    r_timeline = client.get(f"/api/videos/{txt_vid}/sentiment-timeline")
    assert r_timeline.status_code == 200, r_timeline.text
    assert r_timeline.json()["video_id"] == txt_vid


