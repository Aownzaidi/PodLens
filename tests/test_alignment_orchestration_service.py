"""Offline deterministic tests for Phase 4 Stage 5: AlignmentOrchestrationService."""
from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import anyio
import numpy as np
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.core.exceptions import (
    AlignmentBusyError,
    ConcurrentAlignmentError,
    InvalidTranscriptSelectionError,
    ModelInferenceError,
    StaleAlignmentSnapshotError,
    TranscriptUnavailableError,
    VideoNotFoundError,
)
from app.database.alignment_repository import (
    create_pending_alignment_attempt,
    get_latest_alignment_run,
)
from app.models.database_models import (
    Base,
    Comment,
    CommentAlignmentRun,
    CommentAlignmentRunStatus,
    CommentAnalysis,
    SentimentLabel,
    Transcript,
    TranscriptSegment,
    TranscriptSelectionMode,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
    VideoTranscriptPreference,
)
from app.services.alignment_orchestration_service import (
    AlignmentExecutionStage,
    AlignmentLifecycleStatus,
    AlignmentOrchestrationRequest,
    AlignmentOrchestrationService,
    _IN_PROCESS_ALIGNMENT_GUARD,
    _engine_lock_key_from_session_factory,
    _sanitize_error_message,
    get_shared_alignment_orchestration_service,
)
from app.services.comment_alignment_service import CommentAlignmentService
from app.services.embedding_service import EmbeddingService
from app.services.transcript_intelligence_service import _IN_PROCESS_GUARD as PHASE3_GUARD

_FIXED_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def _make_file_db(tmp_path: Path, name: str = "orch_test.db"):
    db_path = tmp_path / name
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 15.0},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    Base.metadata.create_all(engine)
    SessionFactory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return db_path, engine, SessionFactory


def _make_fake_embedding_service(
    *,
    encode_hook=None,
    fail_on_encode: bool = False,
) -> EmbeddingService:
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
            # Deterministic semantic direction based on keywords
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


def _seed_video_transcript_and_comments(
    SessionFactory,
    *,
    video_id: str = "vid_orch_1",
    num_comments: int = 3,
    with_second_transcript: bool = False,
) -> tuple[int, int | None]:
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
        t1 = Transcript(
            video_id=v.id,
            version_number=1,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            status=TranscriptStatus.AVAILABLE,
            timestamp_available=True,
            language="en",
            raw_content="Welcome intro. Pricing details. Model benchmark.",
            created_at=now,
        )
        db.add(t1)
        db.flush()
        db.add_all(
            [
                TranscriptSegment(
                    transcript_id=t1.id,
                    segment_index=0,
                    start_seconds=0.0,
                    end_seconds=30.0,
                    text="Welcome intro to the podcast episode.",
                ),
                TranscriptSegment(
                    transcript_id=t1.id,
                    segment_index=1,
                    start_seconds=30.0,
                    end_seconds=90.0,
                    text="Pricing details and subscription cost breakdown.",
                ),
                TranscriptSegment(
                    transcript_id=t1.id,
                    segment_index=2,
                    start_seconds=90.0,
                    end_seconds=150.0,
                    text="Model benchmark and inference latency.",
                ),
            ]
        )

        t2_id = None
        if with_second_transcript:
            t2 = Transcript(
                video_id=v.id,
                version_number=2,
                source_type=TranscriptSourceType.WHISPER,
                status=TranscriptStatus.AVAILABLE,
                timestamp_available=True,
                language="en",
                raw_content="Second transcript intro.",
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
                    text="Second transcript intro segment.",
                )
            )
            t2_id = int(t2.id)

        texts = [
            "Great welcome intro at 0:10!",
            "The pricing cost breakdown was super clear.",
            "Loved the model benchmark comparison.",
        ]
        for i in range(num_comments):
            txt = texts[i % len(texts)]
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
        db.commit()
        return int(t1.id), t2_id


# ---------------------------------------------------------------------------
# Group A: Option C Resolution & Error Validation
# ---------------------------------------------------------------------------


def test_group_a_invalid_inputs_raise_without_pending_row(tmp_path: Path):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)
    emb = _make_fake_embedding_service()
    orch = AlignmentOrchestrationService(embedding_service=emb, session_factory=SessionFactory)

    with pytest.raises(VideoNotFoundError):
        orch.run(AlignmentOrchestrationRequest(video_id="missing_vid"))

    with pytest.raises(InvalidTranscriptSelectionError):
        orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=999999))

    with SessionFactory() as db:
        runs = db.scalars(select(CommentAlignmentRun)).all()
        assert runs == []
    engine.dispose()


def test_group_a_concurrent_automatic_selection_change_reacquires_guard(tmp_path: Path):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, t2_id = _seed_video_transcript_and_comments(SessionFactory, with_second_transcript=True)
    assert t2_id is not None
    emb = _make_fake_embedding_service()
    orch = AlignmentOrchestrationService(embedding_service=emb, session_factory=SessionFactory)

    # Simulate Phase 3 active on t1, and while waiting, user/preference switches active transcript to t2
    engine_key = _engine_lock_key_from_session_factory(SessionFactory)
    ready = threading.Event()
    release_phase3 = threading.Event()

    def _phase3_holder():
        with PHASE3_GUARD.acquire((engine_key, t1_id)):
            ready.set()
            release_phase3.wait(timeout=5.0)

    th = threading.Thread(target=_phase3_holder, daemon=True)
    th.start()
    assert ready.wait(timeout=2.0)

    def _flip_selection():
        time.sleep(0.05)
        with SessionFactory() as db:
            v_row = db.scalar(select(Video).where(Video.video_id == "vid_orch_1"))
            assert v_row is not None
            db.add(
                VideoTranscriptPreference(
                    video_id=v_row.id,
                    selected_transcript_id=t2_id,
                    selection_mode=TranscriptSelectionMode.MANUAL,
                )
            )
            db.commit()
        release_phase3.set()

    flipper = threading.Thread(target=_flip_selection, daemon=True)
    flipper.start()

    res = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=None))
    th.join(timeout=2.0)
    flipper.join(timeout=2.0)

    assert res.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert res.transcript_id == t2_id
    engine.dispose()


# ---------------------------------------------------------------------------
# Group B: Single-Flight Guard & Conflict Policies
# ---------------------------------------------------------------------------


def test_group_b_single_flight_reject_return_conflict_and_wait(tmp_path: Path):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, t2_id = _seed_video_transcript_and_comments(SessionFactory, with_second_transcript=True)
    assert t2_id is not None

    entered_encode = threading.Event()
    allow_finish = threading.Event()

    def _blocking_hook(texts):
        if any("super clear" in t for t in texts):
            entered_encode.set()
            allow_finish.wait(timeout=5.0)

    emb_slow = _make_fake_embedding_service(encode_hook=_blocking_hook)
    emb_fast = _make_fake_embedding_service()
    orch_slow = AlignmentOrchestrationService(embedding_service=emb_slow, session_factory=SessionFactory)
    orch_fast = AlignmentOrchestrationService(embedding_service=emb_fast, session_factory=SessionFactory)

    holder_result: list = []

    def _worker1():
        holder_result.append(
            orch_slow.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
        )

    th1 = threading.Thread(target=_worker1, daemon=True)
    th1.start()
    assert entered_encode.wait(timeout=3.0)

    # 1. Default conflict_policy="raise" -> ConcurrentAlignmentError
    with pytest.raises(ConcurrentAlignmentError):
        orch_fast.run(
            AlignmentOrchestrationRequest(
                video_id="vid_orch_1",
                transcript_id=t1_id,
                conflict_policy="raise",
            )
        )

    # 2. conflict_policy="return_conflict" -> BUSY_CONFLICT
    conflict_res = orch_fast.run(
        AlignmentOrchestrationRequest(
            video_id="vid_orch_1",
            transcript_id=t1_id,
            conflict_policy="return_conflict",
        )
    )
    assert conflict_res.lifecycle_status == AlignmentLifecycleStatus.BUSY_CONFLICT

    # 3. Different transcript (t2_id) is NOT blocked by t1_id!
    t2_res = orch_fast.run(
        AlignmentOrchestrationRequest(
            video_id="vid_orch_1",
            transcript_id=t2_id,
        )
    )
    assert t2_res.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert t2_res.transcript_id == t2_id

    # 4. conflict_policy="wait" waits and then coalesces to CACHED_REUSED!
    wait_res_holder: list = []
    th_wait = threading.Thread(
        target=lambda: wait_res_holder.append(
            orch_fast.run(
                AlignmentOrchestrationRequest(
                    video_id="vid_orch_1",
                    transcript_id=t1_id,
                    conflict_policy="wait",
                    conflict_wait_timeout_seconds=5.0,
                )
            )
        ),
        daemon=True,
    )
    th_wait.start()
    time.sleep(0.05)
    allow_finish.set()
    th1.join(timeout=3.0)
    th_wait.join(timeout=3.0)

    assert holder_result[0].lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert wait_res_holder[0].lifecycle_status == AlignmentLifecycleStatus.CACHED_REUSED
    assert wait_res_holder[0].run_id == holder_result[0].run_id
    engine.dispose()


# ---------------------------------------------------------------------------
# Group C: Exact-Repeat Fast Path (Zero PENDING row, Zero MiniLM encoding)
# ---------------------------------------------------------------------------


def test_group_c_exact_repeat_fast_path(tmp_path: Path):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)
    encode_calls = 0

    def _count_hook(_texts):
        nonlocal encode_calls
        encode_calls += 1

    emb = _make_fake_embedding_service(encode_hook=_count_hook)
    orch = AlignmentOrchestrationService(embedding_service=emb, session_factory=SessionFactory)

    r1 = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert r1.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert r1.cache_reused is False
    assert encode_calls > 0
    calls_after_first = encode_calls

    r2 = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert r2.lifecycle_status == AlignmentLifecycleStatus.CACHED_REUSED
    assert r2.cache_reused is True
    assert r2.run_id == r1.run_id
    assert r2.newly_processed_comment_count == 0
    assert encode_calls == calls_after_first

    with SessionFactory() as db:
        all_runs = db.scalars(select(CommentAlignmentRun)).all()
        assert len(all_runs) == 1
        assert all_runs[0].status == CommentAlignmentRunStatus.COMPLETED
    engine.dispose()


# ---------------------------------------------------------------------------
# Group D: Transient PENDING Attempt Lifecycle & Atomic Retirement
# ---------------------------------------------------------------------------


def test_group_d_pending_attempt_visible_during_run_and_atomically_retired(tmp_path: Path):
    db_path, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)

    entered_encode = threading.Event()
    allow_finish = threading.Event()
    observed_pending_rows: list[tuple[int, str]] = []

    def _hook(_texts):
        entered_encode.set()
        allow_finish.wait(timeout=5.0)

    emb = _make_fake_embedding_service(encode_hook=_hook)
    orch = AlignmentOrchestrationService(embedding_service=emb, session_factory=SessionFactory)

    result_box: list = []
    th = threading.Thread(
        target=lambda: result_box.append(
            orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
        ),
        daemon=True,
    )
    th.start()
    assert entered_encode.wait(timeout=3.0)

    # Independent SQLite observer checks that a PENDING attempt row is visible while worker runs
    obs_conn = sqlite3.connect(str(db_path))
    try:
        rows = obs_conn.execute(
            "SELECT id, status, cache_eligible FROM comment_alignment_runs WHERE transcript_id = ?",
            (t1_id,),
        ).fetchall()
        observed_pending_rows.extend((r[0], r[1]) for r in rows)
        assert any(r[1] == "pending" and r[2] == 0 for r in rows)
    finally:
        obs_conn.close()

    allow_finish.set()
    th.join(timeout=3.0)
    res = result_box[0]
    assert res.lifecycle_status == AlignmentLifecycleStatus.COMPLETED

    # After atomic commit, the transient PENDING row was retired cleanly in the same commit
    with SessionFactory() as db:
        runs = db.scalars(select(CommentAlignmentRun)).all()
        assert len(runs) == 1
        assert runs[0].id == res.run_id
        assert runs[0].status == CommentAlignmentRunStatus.COMPLETED
    engine.dispose()


# ---------------------------------------------------------------------------
# Group E: Stale Unowned PENDING Run Recovery
# ---------------------------------------------------------------------------


def test_group_e_stale_pending_run_recovery(tmp_path: Path):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)

    stale_id = create_pending_alignment_attempt(
        SessionFactory,
        transcript_id=t1_id,
        video_id="vid_orch_1",
        transcript_version=1,
        selection_mode="automatic",
        alignment_algorithm_version="align-v1.0",
        preprocessing_version="prep-v1.0",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision=_FIXED_REV,
        embedding_dimensions=8,
        alignment_compatibility_fingerprint="stale_fp",
    )
    # Age the row so it is older than stale_run_recovery_seconds
    with SessionFactory() as db:
        row = db.get(CommentAlignmentRun, stale_id)
        assert row is not None
        old_ts = datetime.now(timezone.utc) - timedelta(seconds=1200)
        row.created_at = old_ts
        row.updated_at = old_ts
        db.commit()

    emb = _make_fake_embedding_service()
    orch = AlignmentOrchestrationService(
        embedding_service=emb,
        session_factory=SessionFactory,
        stale_run_recovery_seconds=60.0,
        recover_stale_runs=True,
    )
    res = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert res.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert stale_id in res.recovered_stale_run_ids

    with SessionFactory() as db:
        stale_row = db.get(CommentAlignmentRun, stale_id)
        assert stale_row is not None
        assert stale_row.status == CommentAlignmentRunStatus.FAILED
        assert "Recovered stale interrupted pending alignment attempt" in (stale_row.error_message or "")
    engine.dispose()


# ---------------------------------------------------------------------------
# Group F & G: Bounded StaleSnapshot & Busy Retries
# ---------------------------------------------------------------------------


def test_group_f_stale_snapshot_retry_succeeds_then_exhausts(tmp_path: Path, monkeypatch):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)
    emb = _make_fake_embedding_service()

    import app.services.alignment_orchestration_service as orch_mod

    orig_save = orch_mod.save_comment_alignment_result
    calls = {"n": 0}

    def _flaky_save(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise StaleAlignmentSnapshotError("Concurrent topic update changed snapshot")
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(orch_mod, "save_comment_alignment_result", _flaky_save)

    orch = AlignmentOrchestrationService(
        embedding_service=emb,
        session_factory=SessionFactory,
        stale_snapshot_max_retries=1,
    )
    res = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert res.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert res.stale_snapshot_retries == 1

    # Now test exhaustion with raise_on_failure=False
    monkeypatch.setattr(
        orch_mod,
        "save_comment_alignment_result",
        lambda *a, **kw: (_ for _ in ()).throw(StaleAlignmentSnapshotError("Always stale")),
    )
    orch_exhaust = AlignmentOrchestrationService(
        embedding_service=emb,
        session_factory=SessionFactory,
        stale_snapshot_max_retries=0,
    )
    fail_res = orch_exhaust.run(
        AlignmentOrchestrationRequest(
            video_id="vid_orch_1",
            transcript_id=t1_id,
            force_reprocess=True,
            raise_on_failure=False,
        )
    )
    assert fail_res.lifecycle_status == AlignmentLifecycleStatus.FAILED
    assert fail_res.run_status == "failed"
    assert "[stale_snapshot]" in (fail_res.error_message or "")
    engine.dispose()


def test_group_g_busy_retry_succeeds(tmp_path: Path, monkeypatch):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)
    emb = _make_fake_embedding_service()

    import app.services.alignment_orchestration_service as orch_mod

    orig_save = orch_mod.save_comment_alignment_result
    calls = {"n": 0}

    def _busy_then_ok(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise AlignmentBusyError("database is locked")
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(orch_mod, "save_comment_alignment_result", _busy_then_ok)

    orch = AlignmentOrchestrationService(
        embedding_service=emb,
        session_factory=SessionFactory,
        busy_max_retries=3,
        busy_retry_delay_seconds=0.01,
    )
    res = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert res.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert res.busy_retries == 2
    engine.dispose()


# ---------------------------------------------------------------------------
# Group H: Cooperative Cancellation
# ---------------------------------------------------------------------------


def test_group_h_cooperative_cancellation_before_and_mid_run(tmp_path: Path):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)

    # 1. Cancel before start
    emb = _make_fake_embedding_service()
    orch = AlignmentOrchestrationService(embedding_service=emb, session_factory=SessionFactory)
    ev_before = threading.Event()
    ev_before.set()
    r_before = orch.run(
        AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id),
        cancel_event=ev_before,
    )
    assert r_before.lifecycle_status == AlignmentLifecycleStatus.CANCELLED
    assert r_before.run_id is None

    # 2. Cancel mid-run during MiniLM encoding -> PENDING marked FAILED with [cancelled]
    ev_mid = threading.Event()
    emb_mid = _make_fake_embedding_service(encode_hook=lambda _texts: ev_mid.set())
    orch_mid = AlignmentOrchestrationService(embedding_service=emb_mid, session_factory=SessionFactory)
    r_mid = orch_mid.run(
        AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id),
        cancel_event=ev_mid,
    )
    assert r_mid.lifecycle_status == AlignmentLifecycleStatus.CANCELLED
    assert r_mid.run_id is not None
    assert r_mid.run_status == "failed"

    with SessionFactory() as db:
        row = db.get(CommentAlignmentRun, r_mid.run_id)
        assert row is not None
        assert row.status == CommentAlignmentRunStatus.FAILED
        assert "[cancelled]" in (row.error_message or "")

    # Guard is released so subsequent run succeeds
    r_after = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert r_after.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    engine.dispose()


# ---------------------------------------------------------------------------
# Group I: Sanitized Failure Recording
# ---------------------------------------------------------------------------


def test_group_i_sanitized_failure_recording(tmp_path: Path, monkeypatch):
    msg = _sanitize_error_message("Failed at C:\\Users\\ST\\secret.txt\nwith token=xyz123")
    assert "C:\\Users" not in msg
    assert "xyz123" not in msg
    assert "\n" not in msg
    assert "[PATH]" in msg
    assert "[REDACTED]" in msg

    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)
    emb = _make_fake_embedding_service()

    import app.services.alignment_orchestration_service as orch_mod

    def _boom(*_args, **_kwargs):
        raise RuntimeError("Simulated crash at C:\\secret\\path\ntoken=abc123")

    monkeypatch.setattr(orch_mod, "match_prepared_inputs", _boom)

    orch = AlignmentOrchestrationService(embedding_service=emb, session_factory=SessionFactory)

    res = orch.run(
        AlignmentOrchestrationRequest(
            video_id="vid_orch_1",
            transcript_id=t1_id,
            raise_on_failure=False,
        )
    )
    assert res.lifecycle_status == AlignmentLifecycleStatus.FAILED
    assert res.run_id is not None
    assert res.run_status == "failed"
    with SessionFactory() as db:
        latest = get_latest_alignment_run(db, t1_id)
        assert latest is not None
        assert latest.status == CommentAlignmentRunStatus.FAILED
        assert "abc123" not in (latest.error_message or "")
        assert "C:\\secret" not in (latest.error_message or "")
        assert "[REDACTED]" in (latest.error_message or "")
        assert "[PATH]" in (latest.error_message or "")
    engine.dispose()


# ---------------------------------------------------------------------------
# Group J: Async Worker Execution, Shared Factory & Config Validation
# ---------------------------------------------------------------------------


def test_group_j_async_run_shared_factory_and_settings(tmp_path: Path):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)
    emb = _make_fake_embedding_service()

    s1 = get_shared_alignment_orchestration_service(session_factory=SessionFactory, embedding_service=emb)
    s2 = get_shared_alignment_orchestration_service(session_factory=SessionFactory, embedding_service=emb)
    assert s1 is s2

    async def _go():
        return await s1.run_async(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))

    res = anyio.run(_go)
    assert res.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert res.run_id is not None

    with pytest.raises(ValueError):
        Settings(alignment_stale_snapshot_max_retries=-1)
    with pytest.raises(ValueError):
        Settings(alignment_busy_retry_delay_seconds=0.0)
    with pytest.raises(ValueError):
        Settings(alignment_stale_run_recovery_seconds=float("nan"))

    engine.dispose()


# ---------------------------------------------------------------------------
# Stage 5 Final Safety Audit Tests
# ---------------------------------------------------------------------------


def test_audit_sec1_pending_attempt_and_incremental_cache_and_blocking(tmp_path: Path):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)
    encoded_batches: list[list[str]] = []
    emb = _make_fake_embedding_service(encode_hook=lambda texts: encoded_batches.append(list(texts)))
    orch = AlignmentOrchestrationService(embedding_service=emb, session_factory=SessionFactory)

    # 1. Initial run
    r1 = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert r1.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert r1.newly_processed_comment_count == 3
    batches_after_r1 = len(encoded_batches)

    # 2. Exact repeat -> same run_id, 0 encoding
    r2 = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert r2.lifecycle_status == AlignmentLifecycleStatus.CACHED_REUSED
    assert r2.run_id == r1.run_id
    assert len(encoded_batches) == batches_after_r1

    # 3. Append 1 comment -> only 1 new comment encoded
    now = datetime.now(timezone.utc)
    with SessionFactory() as db:
        v_row = db.scalar(select(Video).where(Video.video_id == "vid_orch_1"))
        assert v_row is not None
        c_new = Comment(
            video_id=v_row.id,
            youtube_comment_id="vid_orch_1_c_new",
            author_display_name="New User",
            original_text="New pricing question!",
            processed_text="New pricing question!",
            like_count=1,
            collected_at=now,
        )
        db.add(c_new)
        db.flush()
        db.add(
            CommentAnalysis(
                comment_id=c_new.id,
                is_spam=False,
                spam_confidence=0.01,
                sentiment_label=SentimentLabel.POSITIVE,
            )
        )
        db.commit()

    encoded_batches.clear()
    r3 = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert r3.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert r3.reused_comment_count == 3
    assert r3.newly_processed_comment_count == 1
    assert encoded_batches == [["New pricing question!"]]

    # 4. Edit 1 existing comment -> only edited comment encoded
    with SessionFactory() as db:
        c_edit = db.scalar(select(Comment).where(Comment.youtube_comment_id == "vid_orch_1_c_new"))
        assert c_edit is not None
        c_edit.original_text = "Edited model benchmark praise!"
        c_edit.processed_text = "Edited model benchmark praise!"
        db.commit()

    encoded_batches.clear()
    r4 = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert r4.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert r4.reused_comment_count == 3
    assert r4.newly_processed_comment_count == 1
    assert encoded_batches == [["Edited model benchmark praise!"]]

    # 5. Newer relevant FAILED attempt blocks exact-repeat reuse (latest-outcome policy)
    from app.database.alignment_repository import mark_alignment_attempt_failed

    assert r4.persisted_record is not None
    failed_id = create_pending_alignment_attempt(
        SessionFactory,
        transcript_id=t1_id,
        video_id="vid_orch_1",
        transcript_version=1,
        selection_mode="automatic",
        alignment_algorithm_version="align-v1.0",
        preprocessing_version="prep-v1.0",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_revision=_FIXED_REV,
        embedding_dimensions=8,
        alignment_compatibility_fingerprint=r4.persisted_record.alignment_compatibility_fingerprint,
        source_comment_snapshot_fingerprint=r4.persisted_record.source_comment_snapshot_fingerprint,
    )
    assert mark_alignment_attempt_failed(SessionFactory, failed_id, error_message="Simulated fail")

    r5 = orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert r5.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert r5.cache_reused is False
    assert r5.run_id != r4.run_id

    # 6. Force reprocess bypasses compatible reuse
    encoded_batches.clear()
    r6 = orch.run(
        AlignmentOrchestrationRequest(
            video_id="vid_orch_1",
            transcript_id=t1_id,
            force_reprocess=True,
        )
    )
    assert r6.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert r6.reused_comment_count == 0
    assert r6.newly_processed_comment_count == 4
    engine.dispose()


def test_audit_sec2_phase3_and_phase4_both_orders_and_topic_race(tmp_path: Path):
    from app.models.database_models import PodcastTopic, TopicSegmentLink

    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)
    engine_key = _engine_lock_key_from_session_factory(SessionFactory)

    # Order A: Phase 3 active before Phase 4 starts -> Phase 4 waits outside DB locks
    p3_entered = threading.Event()
    p3_release = threading.Event()

    def _phase3_job():
        with PHASE3_GUARD.acquire((engine_key, t1_id)):
            p3_entered.set()
            p3_release.wait(timeout=5.0)
            with SessionFactory() as db:
                seg_id = db.scalar(
                    select(TranscriptSegment.id)
                    .where(TranscriptSegment.transcript_id == t1_id)
                    .order_by(TranscriptSegment.segment_index.asc())
                )
                assert seg_id is not None
                topic = PodcastTopic(
                    transcript_id=t1_id,
                    topic_index=0,
                    label="Phase 3 Topic",
                    keywords_json='["intro", "welcome"]',
                    start_seconds=0.0,
                    end_seconds=30.0,
                    segment_count=1,
                )
                db.add(topic)
                db.flush()
                db.add(TopicSegmentLink(topic_id=topic.id, segment_id=seg_id))
                db.commit()

    th_p3 = threading.Thread(target=_phase3_job, daemon=True)
    th_p3.start()
    assert p3_entered.wait(timeout=2.0)

    emb = _make_fake_embedding_service()
    orch = AlignmentOrchestrationService(embedding_service=emb, session_factory=SessionFactory)

    res_box: list = []
    th_p4 = threading.Thread(
        target=lambda: res_box.append(
            orch.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
        ),
        daemon=True,
    )
    th_p4.start()
    time.sleep(0.05)
    p3_release.set()
    th_p3.join(timeout=3.0)
    th_p4.join(timeout=3.0)

    assert res_box[0].lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert res_box[0].persisted_record is not None
    assert res_box[0].persisted_record.topic_attribution_status == "loaded"

    # Order B: Phase 4 starts first, Phase 3 regenerates topics during Phase 4 inference ->
    # Stage 4B BEGIN IMMEDIATE revalidation raises StaleAlignmentSnapshotError, Phase 4 retries!
    mutated = {"done": False}

    def _regen_topics_during_inference(texts):
        if not mutated["done"] and any("super clear" in t for t in texts):
            mutated["done"] = True
            with SessionFactory() as db:
                db.query(TopicSegmentLink).delete()
                db.query(PodcastTopic).delete()
                seg_id = db.scalar(
                    select(TranscriptSegment.id)
                    .where(TranscriptSegment.transcript_id == t1_id)
                    .order_by(TranscriptSegment.segment_index.asc())
                )
                assert seg_id is not None
                topic2 = PodcastTopic(
                    transcript_id=t1_id,
                    topic_index=0,
                    label="Regenerated Topic",
                    keywords_json='["regenerated"]',
                    start_seconds=0.0,
                    end_seconds=30.0,
                    segment_count=1,
                )
                db.add(topic2)
                db.flush()
                db.add(TopicSegmentLink(topic_id=topic2.id, segment_id=seg_id))
                db.commit()

    emb_race = _make_fake_embedding_service(encode_hook=_regen_topics_during_inference)
    orch_race = AlignmentOrchestrationService(
        embedding_service=emb_race,
        session_factory=SessionFactory,
        stale_snapshot_max_retries=1,
    )
    r_race = orch_race.run(
        AlignmentOrchestrationRequest(
            video_id="vid_orch_1",
            transcript_id=t1_id,
            force_reprocess=True,
        )
    )
    assert r_race.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    assert r_race.stale_snapshot_retries == 1
    engine.dispose()


def test_audit_sec3_physical_read_snapshot_and_concurrent_mutations(tmp_path: Path):
    from app.services.alignment_orchestration_service import _begin_consistent_deferred_read_tx

    _, engine, SessionFactory = _make_file_db(tmp_path)
    _seed_video_transcript_and_comments(SessionFactory)

    with SessionFactory() as ro_db:
        _begin_consistent_deferred_read_tx(ro_db)
        conn = ro_db.connection()
        raw = getattr(conn.connection, "driver_connection", None) or conn.connection
        assert getattr(raw, "in_transaction", False) is True
        ro_db.rollback()
    engine.dispose()


def test_audit_sec5_sec6_canonical_engine_key_active_attempt_and_wait_cancel(tmp_path: Path):
    from app.database.alignment_repository import recover_stale_pending_alignment_runs

    db_path, engine1, SF1 = _make_file_db(tmp_path, "shared_canonical.db")
    t1_id, _ = _seed_video_transcript_and_comments(SF1)

    engine2 = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 15.0},
        future=True,
    )
    SF2 = sessionmaker(bind=engine2, autoflush=False, autocommit=False, future=True)

    # Separate SQLAlchemy engines pointing to same SQLite file share canonical lock key
    assert _engine_lock_key_from_session_factory(SF1) == _engine_lock_key_from_session_factory(SF2)

    # Distinct in-memory DBs have distinct lock keys
    mem1 = sessionmaker(bind=create_engine("sqlite:///:memory:", future=True))
    mem2 = sessionmaker(bind=create_engine("sqlite:///:memory:", future=True))
    assert _engine_lock_key_from_session_factory(mem1) != _engine_lock_key_from_session_factory(mem2)

    # Active slow PENDING attempt is NOT recovered while guard owns it
    entered = threading.Event()
    release = threading.Event()

    def _slow_hook(texts):
        if any("super clear" in t for t in texts):
            entered.set()
            release.wait(timeout=5.0)

    emb1 = _make_fake_embedding_service(encode_hook=_slow_hook)
    orch1 = AlignmentOrchestrationService(embedding_service=emb1, session_factory=SF1)
    orch2 = AlignmentOrchestrationService(
        embedding_service=_make_fake_embedding_service(),
        session_factory=SF2,
    )

    res1_box: list = []
    th1 = threading.Thread(
        target=lambda: res1_box.append(
            orch1.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
        ),
        daemon=True,
    )
    th1.start()
    assert entered.wait(timeout=3.0)

    # Even with stale_after_seconds=0.0, active owned attempt is protected!
    recovered = recover_stale_pending_alignment_runs(
        SF2,
        transcript_id=t1_id,
        stale_after_seconds=0.0,
        active_attempt_ids=_IN_PROCESS_ALIGNMENT_GUARD.active_attempt_ids(),
    )
    assert recovered == []

    # Cancel while waiting on guard with conflict_policy="wait"
    cancel_wait = threading.Event()
    wait_box: list = []
    th_wait = threading.Thread(
        target=lambda: wait_box.append(
            orch2.run(
                AlignmentOrchestrationRequest(
                    video_id="vid_orch_1",
                    transcript_id=t1_id,
                    conflict_policy="wait",
                ),
                cancel_event=cancel_wait,
            )
        ),
        daemon=True,
    )
    th_wait.start()
    time.sleep(0.08)
    cancel_wait.set()
    th_wait.join(timeout=3.0)
    assert wait_box[0].lifecycle_status == AlignmentLifecycleStatus.CANCELLED

    release.set()
    th1.join(timeout=3.0)
    assert res1_box[0].lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    engine1.dispose()
    engine2.dispose()


def test_audit_sec7_sec8_async_abandonment_and_post_commit_boundary(tmp_path: Path):
    _, engine, SessionFactory = _make_file_db(tmp_path)
    t1_id, _ = _seed_video_transcript_and_comments(SessionFactory)

    entered = threading.Event()
    allow_worker_exit = threading.Event()

    def _hook(texts):
        if any("super clear" in t for t in texts):
            entered.set()
            allow_worker_exit.wait(timeout=5.0)

    emb = _make_fake_embedding_service(encode_hook=_hook)
    orch = AlignmentOrchestrationService(embedding_service=emb, session_factory=SessionFactory)

    async def _cancel_async_caller():
        async with anyio.create_task_group() as tg:
            async def _runner():
                await orch.run_async(
                    AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id)
                )

            tg.start_soon(_runner)
            await anyio.to_thread.run_sync(lambda: entered.wait(timeout=3.0))
            tg.cancel_scope.cancel()

    anyio.run(_cancel_async_caller)

    # While worker has not yet exited, guard MUST still be held!
    engine_key = _engine_lock_key_from_session_factory(SessionFactory)
    assert _IN_PROCESS_ALIGNMENT_GUARD.is_active((engine_key, t1_id)) is True

    allow_worker_exit.set()
    # Wait briefly for worker thread cleanup and guard release
    for _ in range(40):
        if not _IN_PROCESS_ALIGNMENT_GUARD.is_active((engine_key, t1_id)):
            break
        time.sleep(0.05)
    assert _IN_PROCESS_ALIGNMENT_GUARD.is_active((engine_key, t1_id)) is False

    # Subsequent run succeeds cleanly
    emb_ok = _make_fake_embedding_service()
    orch_ok = AlignmentOrchestrationService(embedding_service=emb_ok, session_factory=SessionFactory)
    res_after = orch_ok.run(AlignmentOrchestrationRequest(video_id="vid_orch_1", transcript_id=t1_id))
    assert res_after.lifecycle_status == AlignmentLifecycleStatus.COMPLETED
    engine.dispose()


def test_audit_sec9_shared_embedding_lock_concurrency_and_release():
    active_counter = {"cur": 0, "max": 0}
    counter_lock = threading.Lock()

    class _FakeTorch:
        @staticmethod
        def inference_mode():
            class _CM:
                def __enter__(self): return None
                def __exit__(self, *a): return False
            return _CM()

    class _FakeTensor:
        def __init__(self, arr): self._arr = arr
        def to(self, _dev): return self
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return self._arr

    def _fake_tokenizer(batch, **_kw):
        return {"attention_mask": _FakeTensor(np.ones((len(batch), 2), dtype=np.float32))}

    def _fake_model(**encoded):
        with counter_lock:
            active_counter["cur"] += 1
            active_counter["max"] = max(active_counter["max"], active_counter["cur"])
        time.sleep(0.05)
        with counter_lock:
            active_counter["cur"] -= 1
        n = encoded["attention_mask"]._arr.shape[0]
        return SimpleNamespace(last_hidden_state=_FakeTensor(np.ones((n, 2, 8), dtype=np.float32)))

    import app.services.embedding_service as emb_mod

    orig_pool = emb_mod.mean_pool_and_normalize
    emb_mod.mean_pool_and_normalize = lambda tok, _mask: _FakeTensor(tok._arr[:, 0, :])
    try:
        svc = EmbeddingService(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_revision=_FIXED_REV,
            expected_dim=8,
            batch_size=4,
            max_seq_length=32,
            force_cpu=True,
            local_files_only=True,
        )
        svc._resolved_revision = _FIXED_REV
        svc._tokenizer = _fake_tokenizer
        svc._model = _fake_model
        svc._torch = _FakeTorch()

        t1 = threading.Thread(target=lambda: svc.encode_texts(["hello"]))
        t2 = threading.Thread(target=lambda: svc.encode_texts(["world"]))
        t1.start()
        t2.start()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        assert active_counter["max"] == 1

        # Verify lock releases cleanly on exception
        def _boom_model(**_kw):
            raise RuntimeError("boom")

        svc._model = _boom_model
        with pytest.raises(ModelInferenceError):
            svc.encode_texts(["fail"])
        assert svc._encode_lock.acquire(blocking=False) is True
        svc._encode_lock.release()
    finally:
        emb_mod.mean_pool_and_normalize = orig_pool

