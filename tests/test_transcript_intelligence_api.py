"""Stage 7 tests: FastAPI Transcript Intelligence endpoints, async job lifecycle, retrieval & safety."""
from __future__ import annotations

import json
import re
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.api import routes, transcript_intelligence as ti_api
from app.config import Settings
from app.database import repository
from app.database.connection import get_db
from app.main import app
from app.models.database_models import (
    Base,
    Transcript,
    TranscriptProcessingRun,
    TranscriptProcessingStatus,
    TranscriptSourceType,
    TranscriptStatus,
    TranscriptSummaryStatus,
)
from app.services.embedding_service import EmbeddingService
from app.services.summarization_service import TranscriptSummarizationService
from app.services.topic_service import TopicExtractionService
from app.services.transcript_intelligence_service import TranscriptIntelligenceService
from app.services.youtube_service import VideoMetadata


class _SemanticFakeTokenizer:
    """Offline deterministic 384-d encoder preserving topic structure for Stage 7 API tests."""

    def __call__(
        self,
        texts: list[str],
        *,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ):
        vecs = np.zeros((len(texts), 384), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = txt.lower()
            matched = False
            if any(k in low for k in ("consensus", "raft", "distributed", "quorum")):
                vecs[i, 0:64] += 1.0
                matched = True
            if any(k in low for k in ("audio", "microphone", "studio", "acoustics")):
                vecs[i, 64:128] += 1.0
                matched = True
            if not matched:
                slot = 180 + (zlib.crc32(low.encode("utf-8")) % 190)
                vecs[i, slot] = 1.0
            vecs[i, 376 + (i % 6)] += 0.02
            norm = float(np.linalg.norm(vecs[i]))
            if norm > 0:
                vecs[i] /= norm

        seq = torch.from_numpy(vecs).unsqueeze(1)
        return {
            "embeddings": seq,
            "attention_mask": torch.ones((len(texts), 1), dtype=torch.long),
        }


class _SemanticFakeModel:
    def __init__(self):
        self.config = SimpleNamespace(hidden_size=384, _commit_hash=None)
        self.calls = 0

    def eval(self):
        return self

    def __call__(self, embeddings=None, attention_mask=None, **_kwargs):
        self.calls += 1
        return SimpleNamespace(last_hidden_state=embeddings)


def _fake_embedding_service(model: _SemanticFakeModel | None = None) -> EmbeddingService:
    mdl = model or _SemanticFakeModel()
    return EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        expected_dim=384,
        batch_size=16,
        loader_override=lambda: (_SemanticFakeTokenizer(), mdl, "f" * 40),
    )


def _make_llm_client(handler):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=handler))
    )


def _llm_msg(payload: dict, prompt_tokens: int = 120, completion_tokens: int = 40):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
    )


def _seed_transcript(
    db,
    vid: str,
    specs: list[tuple[float | None, float | None, str]],
    *,
    timestamp_available: bool = True,
):
    video = repository.get_video_by_video_id(db, vid)
    if video is None:
        meta = VideoMetadata(
            video_id=vid,
            title=f"Podcast {vid}",
            channel_title="PodChannel",
            channel_id=f"ch_{vid}",
            description="Podcast episode",
            published_at=None,
            thumbnail_url=None,
            view_count=100,
            like_count=10,
            comment_count=0,
            comments_disabled=False,
        )
        video = repository.get_or_create_video(
            db, meta, f"https://www.youtube.com/watch?v={vid}"
        )

    if specs:
        segs = [
            {"segment_index": idx, "start_seconds": s, "end_seconds": e, "text": txt}
            for idx, (s, e, txt) in enumerate(specs)
        ]
        t, seg_rows = repository.create_transcript_with_segments(
            db,
            video,
            source_type=(
                TranscriptSourceType.UPLOADED_SRT
                if timestamp_available
                else TranscriptSourceType.UPLOADED_TXT
            ),
            raw_content="\n".join(txt for _, _, txt in specs),
            segments=segs,
            language="en",
            timestamp_available=timestamp_available,
        )
    else:
        t = repository.create_transcript_version(
            db,
            video,
            source_type=TranscriptSourceType.UPLOADED_TXT,
            raw_content="",
            timestamp_available=False,
        )
        seg_rows = []
    db.commit()
    return video, t, seg_rows


def _poll_until_terminal(
    client: TestClient,
    vid: str,
    *,
    transcript_id: int | None = None,
    timeout: float = 10.0,
) -> dict:
    deadline = time.monotonic() + timeout
    q = f"?transcript_id={transcript_id}" if transcript_id is not None else ""
    last: dict = {}
    while time.monotonic() < deadline:
        r = client.get(f"/api/videos/{vid}/transcript-intelligence/status{q}")
        assert r.status_code == 200
        last = r.json()
        if not last["active"] and last["status"] in ("completed", "partial", "failed"):
            return last
        time.sleep(0.02)
    raise AssertionError(f"Timed out polling status for {vid}; last={last}")


@pytest.fixture()
def api_env(tmp_path: Path, monkeypatch):
    # Prevent TestClient lifespan from touching a real podlens.db
    monkeypatch.setattr("app.main.init_db", lambda: None)
    db_file = tmp_path / "stage7_api.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True
    )

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    test_settings = Settings(
        _env_file=None,
        youtube_api_key="fake-yt-key",
        llm_api_key="gsk_test_key_should_not_leak",
        embedding_local_files_only=True,
        topic_bertopic_min_segments=15,
        topic_min_cluster_size=2,
        topic_span_merge_gap_seconds=60.0,
        topic_llm_refine_labels=False,
        summary_tpm_budget=100_000,
    )
    monkeypatch.setattr(routes, "get_settings", lambda: test_settings)

    state = {
        "llm_calls": 0,
        "fail_topics": False,
        "api_key_override": None,
        "llm_gate_entered": None,
        "llm_gate_release": None,
        "model": _SemanticFakeModel(),
    }

    def _default_llm(**kw):
        state["llm_calls"] += 1
        if state["llm_gate_entered"] is not None:
            state["llm_gate_entered"].set()
        if state["llm_gate_release"] is not None:
            assert state["llm_gate_release"].wait(timeout=8.0)

        prompt = kw["messages"][1]["content"]
        if "Summarize Chunk" in prompt:
            idxs = [int(x) for x in re.findall(r"\[seg=(\d+)\b", prompt)]
            return _llm_msg(
                {
                    "chunk_summary": "Concise Map chunk note.",
                    "key_points": [
                        {
                            "point": "Chunk key insight",
                            "supporting_segment_indices": idxs[:1] if idxs else [],
                        }
                    ],
                }
            )
        if "Combine these consecutive" in prompt:
            return _llm_msg({"chunk_summary": "Combined batch.", "key_points": []})

        avail = re.findall(r"\[seg=(\d+)\b", prompt)
        chosen = [int(avail[0])] if avail else [0]
        return _llm_msg(
            {
                "summary": "Synthesized episode intelligence overview.",
                "key_points": [
                    {
                        "point": "Primary grounded takeaway",
                        "supporting_segment_indices": chosen,
                    }
                ],
            }
        )

    def _build_orch(cfg, *, session_factory, continue_on_topic_failure=True):
        emb_svc = _fake_embedding_service(state["model"])

        def _extract_wrapper(*args, **kwargs):
            if state["fail_topics"]:
                raise RuntimeError("Simulated clustering failure gsk_secret_hidden_abc")
            return TopicExtractionService.extract_topics_for_transcript(
                topic_svc, *args, **kwargs
            )

        topic_svc = TopicExtractionService(
            embedding_service=emb_svc,
            bertopic_min_segments=cfg.topic_bertopic_min_segments,
            min_cluster_size=cfg.topic_min_cluster_size,
            small_agglomerative_distance_threshold=0.50,
            span_merge_gap_seconds=cfg.topic_span_merge_gap_seconds,
            llm_refine_labels=False,
        )
        if state["fail_topics"]:
            topic_svc.extract_topics_for_transcript = _extract_wrapper  # type: ignore[method-assign]

        api_k = (
            cfg.llm_api_key
            if state["api_key_override"] is None
            else state["api_key_override"]
        )
        sum_svc = TranscriptSummarizationService(
            api_key=api_k,
            model=cfg.resolved_summary_model(),
            prompt_version=cfg.summary_prompt_version,
            short_transcript_max_tokens=cfg.summary_short_transcript_max_tokens,
            chunk_max_input_tokens=cfg.summary_chunk_max_input_tokens,
            chunk_max_output_tokens=cfg.summary_chunk_max_output_tokens,
            reduce_max_output_tokens=cfg.summary_reduce_max_output_tokens,
            reasoning_effort=cfg.summary_reasoning_effort,
            tpm_budget=cfg.summary_tpm_budget,
            span_merge_gap_seconds=cfg.topic_span_merge_gap_seconds,
            client_override=(None if api_k == "" else _make_llm_client(_default_llm)),
        )
        return TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=session_factory,
            span_merge_gap_seconds=cfg.topic_span_merge_gap_seconds,
            continue_on_topic_failure=continue_on_topic_failure,
        )

    monkeypatch.setattr(ti_api, "build_transcript_intelligence_service", _build_orch)
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield client, TestingSessionLocal, state, test_settings
    app.dependency_overrides.clear()
    engine.dispose()


def test_processing_initiation_selection_validation_and_caching(api_env):
    client, SessionLocal, state, _ = api_env
    vid_a = "api11111111"
    vid_other = "oth22222222"

    specs_v1 = [
        (0.0, 20.0, "Distributed consensus raft quorum design podcast opening."),
        (21.0, 42.0, "Raft leader election and log replication protocols."),
        (160.0, 185.0, "Studio microphone acoustics and vocal treatment."),
        (186.0, 210.0, "Dynamic vs ribbon microphone gain staging in studios."),
    ]
    specs_v2 = [
        (0.0, 30.0, "Updated transcript version two discussing raft consensus."),
        (31.0, 60.0, "Updated consensus quorum fault recovery notes."),
    ]
    with SessionLocal() as db:
        _, t1, _ = _seed_transcript(db, vid_a, specs_v1, timestamp_available=True)
        _, t2, _ = _seed_transcript(db, vid_a, specs_v2, timestamp_available=True)
        _, t_other, _ = _seed_transcript(db, vid_other, specs_v2, timestamp_available=True)
        t1_id, t2_id, t_other_id = t1.id, t2.id, t_other.id

    # Invalid video_id / missing video / nonexistent transcript / cross-video ownership / forbidden overrides
    assert client.post("/api/videos/short/transcript-intelligence/process").status_code == 422
    assert client.post("/api/videos/mis11111111/transcript-intelligence/process").status_code == 404
    assert (
        client.post(
            f"/api/videos/{vid_a}/transcript-intelligence/process",
            json={"transcript_id": 999999},
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/videos/{vid_a}/transcript-intelligence/process",
            json={"transcript_id": t_other_id},
        ).status_code
        == 422
    )
    for forbidden_body in (
        {"model": "gpt-4o"},
        {"api_key": "gsk_bad"},
        {"llm_api_base": "https://evil.example"},
        {"tpm_budget": 999999},
        {"transcript_id": 0},
    ):
        r_forbid = client.post(
            f"/api/videos/{vid_a}/transcript-intelligence/process",
            json=forbidden_body,
        )
        assert r_forbid.status_code == 422

    # Video with no transcripts -> 404
    with SessionLocal() as db:
        meta = VideoMetadata(
            video_id="notr1111111",
            title="No Transcript",
            channel_title="Ch",
            channel_id="ch_nt",
            description="",
            published_at=None,
            thumbnail_url=None,
            view_count=0,
            like_count=0,
            comment_count=0,
            comments_disabled=False,
        )
        repository.get_or_create_video(db, meta, "https://www.youtube.com/watch?v=notr1111111")
        db.commit()
    assert client.post("/api/videos/notr1111111/transcript-intelligence/process").status_code == 404

    # Automatic mode resolves t2 (latest v2) -> 202 Accepted
    r_auto = client.post(f"/api/videos/{vid_a}/transcript-intelligence/process")
    assert r_auto.status_code == 202
    d_auto = r_auto.json()
    assert d_auto["transcript_id"] == t2_id
    assert d_auto["transcript_version"] == 2
    assert d_auto["selection_mode"] == "automatic"
    assert d_auto["status"] == "accepted"
    assert d_auto["processing_run_id"] is None
    assert d_auto["job_id"]
    st_auto = _poll_until_terminal(client, vid_a)
    assert st_auto["status"] == "completed"
    run1_id = st_auto["processing_run_id"]

    # Repeated unchanged request -> 200 OK cached immediately with ZERO extra model or LLM calls
    prev_llm = state["llm_calls"]
    prev_mdl = state["model"].calls
    r_cached = client.post(f"/api/videos/{vid_a}/transcript-intelligence/process")
    assert r_cached.status_code == 200
    dc = r_cached.json()
    assert dc["reused_cached"] is True
    assert dc["processing_run_id"] == run1_id
    assert dc["active"] is False
    assert state["llm_calls"] == prev_llm
    assert state["model"].calls == prev_mdl

    # Force reprocess -> 202 Accepted, new run & preserved summary history
    r_force = client.post(
        f"/api/videos/{vid_a}/transcript-intelligence/process",
        json={"force_reprocess": True},
    )
    assert r_force.status_code == 202
    st_force = _poll_until_terminal(client, vid_a)
    assert st_force["processing_run_id"] > run1_id

    # Explicit valid transcript selection (t1 while automatic prefers t2) -> processes t1 cleanly
    r_exp = client.post(
        f"/api/videos/{vid_a}/transcript-intelligence/process",
        json={"transcript_id": t1_id},
    )
    assert r_exp.status_code == 202
    assert r_exp.json()["transcript_id"] == t1_id
    assert r_exp.json()["selection_mode"] == "explicit"
    st_exp = _poll_until_terminal(client, vid_a, transcript_id=t1_id)
    assert st_exp["status"] == "completed"
    assert st_exp["transcript_version"] == 1

    # Manual Option C selection -> respects manual version; broken manual -> 409 without fallback
    assert (
        client.post(
            f"/api/videos/{vid_a}/transcript/select",
            json={"mode": "manual", "transcript_id": t1_id},
        ).status_code
        == 200
    )
    r_man = client.post(f"/api/videos/{vid_a}/transcript-intelligence/process")
    assert r_man.status_code == 200
    assert r_man.json()["transcript_id"] == t1_id
    assert r_man.json()["selection_mode"] == "manual"

    with SessionLocal() as db:
        row = db.get(Transcript, t1_id)
        row.status = TranscriptStatus.UNAVAILABLE
        db.commit()
    assert client.post(f"/api/videos/{vid_a}/transcript-intelligence/process").status_code == 409


def test_background_async_dedup_shutdown_and_stale_recovery(api_env):
    client, SessionLocal, state, _ = api_env
    vid1 = "bgk11111111"
    vid2 = "bgk22222222"
    specs = [
        (0.0, 20.0, "Distributed consensus raft logs segment zero."),
        (21.0, 42.0, "Consensus quorum state machine segment one."),
        (160.0, 185.0, "Audio studio acoustics microphone segment two."),
    ]
    with SessionLocal() as db:
        _, t1, _ = _seed_transcript(db, vid1, specs)
        _, t2, _ = _seed_transcript(db, vid2, specs)
        t1_id, t2_id = t1.id, t2.id

    entered = threading.Event()
    release = threading.Event()
    state["llm_gate_entered"] = entered
    state["llm_gate_release"] = release

    # 1) POST returns 202 immediately without blocking on LLM; GET /status shows active worker cleanly
    t0 = time.monotonic()
    r1 = client.post(f"/api/videos/{vid1}/transcript-intelligence/process")
    elapsed = time.monotonic() - t0
    assert r1.status_code == 202
    assert elapsed < 1.5
    job_id = r1.json()["job_id"]
    assert entered.wait(timeout=4.0)

    st_mid = client.get(f"/api/videos/{vid1}/transcript-intelligence/status").json()
    assert st_mid["active"] is True
    assert st_mid["is_stale"] is False
    assert st_mid["processing_run_id"] is not None

    # 2) Duplicate compatible POST reuses active job_id (202); conflicting force_reprocess / options -> 409
    r_dup = client.post(f"/api/videos/{vid1}/transcript-intelligence/process")
    assert r_dup.status_code == 202
    assert r_dup.json()["duplicate_request"] is True
    assert r_dup.json()["job_id"] == job_id

    assert (
        client.post(
            f"/api/videos/{vid1}/transcript-intelligence/process",
            json={"force_reprocess": True},
        ).status_code
        == 409
    )
    assert (
        client.post(
            f"/api/videos/{vid1}/transcript-intelligence/process",
            json={"include_topics": False},
        ).status_code
        == 409
    )

    # 3) Release gated worker -> finishes cleanly & clears manager bookkeeping
    release.set()
    st_done = _poll_until_terminal(client, vid1)
    assert st_done["status"] == "completed"
    assert st_done["active"] is False
    assert state["llm_calls"] == 1
    assert ti_api.get_job_manager().active_count() == 0

    # 3b) Accepted-but-not-yet-started worker reports status='accepted' and processing_run_id=None
    import asyncio as _asyncio

    with SessionLocal() as db:
        _seed_transcript(db, "acc11111111", specs)
    pre_entered = _asyncio.Event() if False else threading.Event()
    pre_release = threading.Event()
    orig_async = TranscriptIntelligenceService.process_transcript_async

    async def _pre_gated_async(self, tid, **kw):
        pre_entered.set()
        while not pre_release.is_set():
            await _asyncio.sleep(0.01)
        return await orig_async(self, tid, **kw)

    TranscriptIntelligenceService.process_transcript_async = _pre_gated_async  # type: ignore[method-assign]
    try:
        r_acc = client.post("/api/videos/acc11111111/transcript-intelligence/process")
        assert r_acc.status_code == 202
        assert pre_entered.wait(timeout=3.0)
        st_acc = client.get("/api/videos/acc11111111/transcript-intelligence/status").json()
        assert st_acc["status"] == "accepted"
        assert st_acc["persisted_status"] is None
        assert st_acc["processing_run_id"] is None
        assert st_acc["active"] is True
        assert st_acc["topics_status"] == "pending"
        assert st_acc["summary_status"] == "pending"
        pre_release.set()
        assert _poll_until_terminal(client, "acc11111111")["status"] == "completed"
    finally:
        pre_release.set()
        TranscriptIntelligenceService.process_transcript_async = orig_async  # type: ignore[method-assign]

    # 4) Stale interrupted persisted run with NO active worker reports is_stale=True, then recovers cleanly
    state["llm_gate_entered"] = None
    state["llm_gate_release"] = None
    with SessionLocal() as db:
        stale_run = repository.create_transcript_processing_run(
            db,
            t2_id,
            content_hash="stalehash",
            algorithm_version="topic-v1.0",
            config_snapshot={"stale": True},
        )
        repository.update_transcript_processing_run(
            db, stale_run, status=TranscriptProcessingStatus.SUMMARIZING
        )
        db.commit()
        stale_id = stale_run.id

    st_stale = client.get(f"/api/videos/{vid2}/transcript-intelligence/status").json()
    assert st_stale["active"] is False
    assert st_stale["is_stale"] is True
    assert st_stale["status"] == "summarizing"
    assert st_stale["persisted_status"] == "summarizing"

    r_rec = client.post(f"/api/videos/{vid2}/transcript-intelligence/process")
    assert r_rec.status_code == 202
    st_rec = _poll_until_terminal(client, vid2)
    assert st_rec["status"] == "completed"
    with SessionLocal() as db:
        old_stale = db.get(TranscriptProcessingRun, stale_id)
        assert old_stale is not None
        assert old_stale.status == TranscriptProcessingStatus.FAILED


def test_lifespan_shutdown_and_queue_saturation_and_500_sanitization(
    tmp_path: Path, monkeypatch
):
    # Prevent TestClient lifespan from touching a real podlens.db
    monkeypatch.setattr("app.main.init_db", lambda: None)
    db_file = tmp_path / "stage7_shutdown.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    SL = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    def override_get_db():
        db = SL()
        try:
            yield db
        finally:
            db.close()

    with SL() as db:
        _seed_transcript(
            db,
            "sht11111111",
            [
                (0.0, 20.0, "Consensus raft quorum protocols segment zero."),
                (20.0, 40.0, "Audio studio acoustics microphone segment one."),
                (40.0, 60.0, "Consensus recovery verification segment two."),
            ],
        )

    entered = threading.Event()
    release = threading.Event()

    def _gated(**_kw):
        entered.set()
        release.wait(timeout=3.0)
        return _llm_msg({"summary": "Done.", "key_points": []})

    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: Settings(_env_file=None, llm_api_key="mock", summary_tpm_budget=100_000),
    )

    def _build_orch(cfg, *, session_factory, continue_on_topic_failure=True):
        emb = _fake_embedding_service()
        return TranscriptIntelligenceService(
            embedding_service=emb,
            topic_service=TopicExtractionService(
                embedding_service=emb, min_cluster_size=2, llm_refine_labels=False
            ),
            summarization_service=TranscriptSummarizationService(
                api_key="mock",
                tpm_budget=100_000,
                client_override=_make_llm_client(_gated),
            ),
            session_factory=session_factory,
        )

    monkeypatch.setattr(ti_api, "build_transcript_intelligence_service", _build_orch)
    app.dependency_overrides[get_db] = override_get_db
    try:
        # 1) Closing TestClient triggers FastAPI lifespan shutdown -> cancels & cleans up tasks cleanly
        with TestClient(app) as c:
            assert (
                c.post("/api/videos/sht11111111/transcript-intelligence/process").status_code
                == 202
            )
            assert entered.wait(timeout=4.0)
            # Queue cap saturation returns 503 cleanly
            mgr = ti_api.get_job_manager()
            old_cap = mgr._max_active_jobs
            mgr._max_active_jobs = 1
            try:
                with SL() as db:
                    _seed_transcript(
                        db,
                        "sht22222222",
                        [(0.0, 20.0, "Second video segment for queue cap check.")],
                    )
                assert (
                    c.post("/api/videos/sht22222222/transcript-intelligence/process").status_code
                    == 503
                )
            finally:
                mgr._max_active_jobs = old_cap
            release.set()

        assert ti_api.get_job_manager().tracked_task_count() == 0

        # 2) Unexpected internal error never exposes secret tokens or local Windows paths
        def _boom(*_a, **_kw):
            raise RuntimeError(r"DB fault C:\Users\secret\db.sqlite key=gsk_supersecretkey999")

        monkeypatch.setattr(ti_api, "_resolve_video_and_transcript", _boom)
        with TestClient(app) as c2:
            r500 = c2.get("/api/videos/sht11111111/transcript-intelligence/status")
            assert r500.status_code == 500
            body = json.dumps(r500.json())
            assert "gsk_" not in body
            assert "Users\\secret" not in body
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_results_topics_spans_summary_versions_untimestamped_partial_failed_and_readonly(
    api_env, monkeypatch
):
    client, SessionLocal, state, _ = api_env
    vid_timed = "res11111111"
    vid_txt = "txt11111111"
    vid_empty = "emp11111111"
    vid_other = "oth99999999"

    # Non-contiguous consensus segments (0..42s AND 240..265s separated by >60s gap -> 2 distinct spans!)
    timed_specs = [
        (0.0, 20.0, "Host discusses distributed consensus and raft quorum design."),
        (21.0, 42.0, "Leader election and raft quorum log replication."),
        (100.0, 125.0, "Audio engineering studio microphone placement clarity."),
        (126.0, 150.0, "Studio acoustics treatment reduces microphone room echo."),
        (240.0, 265.0, "Returning later to distributed consensus and quorum recovery."),
    ]
    txt_specs = [
        (None, None, "Untimed notes about distributed consensus and raft logs."),
        (None, None, "Untimed notes about microphone acoustics and studio craft."),
        (None, None, "Untimed closing reflection on consensus stability."),
    ]
    with SessionLocal() as db:
        _, t_timed, _ = _seed_transcript(db, vid_timed, timed_specs, timestamp_available=True)
        _, t_txt, _ = _seed_transcript(db, vid_txt, txt_specs, timestamp_available=False)
        _, t_empty, _ = _seed_transcript(db, vid_empty, [(0.0, 5.0, "[music]")], timestamp_available=True)
        _, t_oth, _ = _seed_transcript(db, vid_other, timed_specs, timestamp_available=True)
        t_timed_id = t_timed.id

    # 1) Before any processing: all GET endpoints return clean non-started states & zero DB writes
    for ep in (
        f"/api/videos/{vid_timed}/transcript-intelligence/status",
        f"/api/videos/{vid_timed}/transcript-intelligence",
        f"/api/videos/{vid_timed}/transcript-intelligence/topics",
        f"/api/videos/{vid_timed}/transcript-intelligence/summary",
        f"/api/videos/{vid_timed}/transcript-intelligence/runs",
    ):
        r0 = client.get(ep)
        assert r0.status_code == 200
    assert client.get(f"/api/videos/{vid_timed}/transcript-intelligence").json()["results_available"] is False
    assert client.get(f"/api/videos/{vid_timed}/transcript-intelligence/topics").json()["topics_status"] == "not_generated"
    assert client.get(f"/api/videos/{vid_timed}/transcript-intelligence/summary").json()["summary_status"] == "not_generated"
    assert state["llm_calls"] == 0
    assert state["model"].calls == 0

    # 2) Complete timed pipeline -> check combined result, non-contiguous topic spans, summary v1
    assert client.post(f"/api/videos/{vid_timed}/transcript-intelligence/process").status_code == 202
    assert _poll_until_terminal(client, vid_timed)["status"] == "completed"

    res_combined = client.get(f"/api/videos/{vid_timed}/transcript-intelligence").json()
    assert res_combined["results_available"] is True
    assert res_combined["is_partial"] is False
    assert res_combined["embedding"]["cache_complete"] is True
    assert "vector_blob" not in json.dumps(res_combined)
    assert "structural" in res_combined["citation_verification_note"].lower()

    topics_body = client.get(f"/api/videos/{vid_timed}/transcript-intelligence/topics").json()
    assert topics_body["topics_status"] == "completed"
    assert topics_body["topic_count"] == 2
    consensus_topic = next(t for t in topics_body["topics"] if 0 in t["segment_indices"])
    assert len(consensus_topic["discussion_spans"]) == 2
    assert consensus_topic["discussion_spans"][0]["end_seconds"] == pytest.approx(42.0)
    assert consensus_topic["discussion_spans"][1]["start_seconds"] == pytest.approx(240.0)

    # 3) Force reprocess -> historical summary v1 preserved, accessible via ?summary_version=1
    assert (
        client.post(
            f"/api/videos/{vid_timed}/transcript-intelligence/process",
            json={"force_reprocess": True},
        ).status_code
        == 202
    )
    assert _poll_until_terminal(client, vid_timed)["status"] == "completed"
    sum_latest = client.get(f"/api/videos/{vid_timed}/transcript-intelligence/summary").json()
    assert sum_latest["summary"]["summary_version"] == 2
    assert len(sum_latest["available_versions"]) == 2
    sum_v1 = client.get(
        f"/api/videos/{vid_timed}/transcript-intelligence/summary?summary_version=1"
    ).json()
    assert sum_v1["summary"]["summary_version"] == 1
    assert sum_v1["summary"]["is_historical"] is True
    assert (
        client.get(
            f"/api/videos/{vid_timed}/transcript-intelligence/summary?summary_version=99"
        ).status_code
        == 404
    )

    # Upload v2 for vid_timed -> version isolation ensures v2 has ZERO leaked topics/summary from v1!
    with SessionLocal() as db:
        _seed_transcript(db, vid_timed, [(0.0, 20.0, "Brand new version two transcript.")], timestamp_available=True)
    r_v2_res = client.get(f"/api/videos/{vid_timed}/transcript-intelligence").json()
    assert r_v2_res["transcript_version"] == 2
    assert r_v2_res["results_available"] is False
    assert r_v2_res["topics"] == []
    assert r_v2_res["summary"] is None
    # Explicit ?transcript_id=t_timed_id still retrieves v1 cleanly!
    r_v1_res = client.get(
        f"/api/videos/{vid_timed}/transcript-intelligence?transcript_id={t_timed_id}"
    ).json()
    assert r_v1_res["transcript_version"] == 1
    assert r_v1_res["results_available"] is True

    # 4) Untimestamped TXT -> all timestamps null, discussion_spans == []
    assert client.post(f"/api/videos/{vid_txt}/transcript-intelligence/process").status_code == 202
    assert _poll_until_terminal(client, vid_txt)["status"] == "completed"
    txt_res = client.get(f"/api/videos/{vid_txt}/transcript-intelligence").json()
    assert txt_res["timestamp_available"] is False
    for tp in txt_res["topics"]:
        assert tp["start_seconds"] is None
        assert tp["end_seconds"] is None
        assert tp["discussion_spans"] == []
    for kp in txt_res["summary"]["key_points"]:
        assert kp["start_seconds"] is None
        assert kp["end_seconds"] is None
        assert kp["discussion_spans"] == []

    # 5) Partial result (topic extraction failure with secret redacted)
    state["fail_topics"] = True
    t_part_vid = "prt11111111"
    with SessionLocal() as db:
        _, t_part, _ = _seed_transcript(db, t_part_vid, timed_specs)
    assert client.post(f"/api/videos/{t_part_vid}/transcript-intelligence/process").status_code == 202
    assert _poll_until_terminal(client, t_part_vid)["status"] == "partial"
    part_res = client.get(f"/api/videos/{t_part_vid}/transcript-intelligence").json()
    assert part_res["is_partial"] is True
    assert part_res["results_available"] is True
    assert part_res["failure_stage"] == "clustering"
    assert "gsk_" not in json.dumps(part_res)
    assert "[REDACTED_KEY]" in json.dumps(part_res)
    state["fail_topics"] = False

    # 5b) Successful no_topics outcome (unrelated segments stay unclustered while summary completes)
    with SessionLocal() as db:
        _seed_transcript(
            db,
            "ntp11111111",
            [
                (0.0, 15.0, "Quantum chromodynamics lattice collider particle beam."),
                (20.0, 35.0, "Sourdough artisanal starter wild yeast hydration schedule."),
                (40.0, 55.0, "Baroque harpsichord temperament counterpoint ornaments."),
            ],
        )
    assert client.post("/api/videos/ntp11111111/transcript-intelligence/process").status_code == 202
    st_ntp = _poll_until_terminal(client, "ntp11111111")
    assert st_ntp["status"] == "completed"
    tp_ntp = client.get("/api/videos/ntp11111111/transcript-intelligence/topics").json()
    assert tp_ntp["topics_status"] == "no_topics"
    assert tp_ntp["topic_count"] == 0
    assert tp_ntp["topics"] == []
    assert len(tp_ntp["outlier_segment_indices"]) == 3

    # 6) Empty/noise-only transcript -> FAILED retrieved via GET 200 & run history pagination
    assert client.post(f"/api/videos/{vid_empty}/transcript-intelligence/process").status_code == 202
    assert _poll_until_terminal(client, vid_empty)["status"] == "failed"
    runs_empty = client.get(f"/api/videos/{vid_empty}/transcript-intelligence/runs").json()
    assert runs_empty["total"] == 1
    assert runs_empty["runs"][0]["status"] == "failed"
    runs_paged = client.get(
        f"/api/videos/{vid_timed}/transcript-intelligence/runs?limit=1&offset=1"
    ).json()
    assert runs_paged["total"] == 2
    assert len(runs_paged["runs"]) == 1
    assert runs_paged["runs"][0]["run_id"] < (
        client.get(f"/api/videos/{vid_timed}/transcript-intelligence/runs?limit=1").json()["runs"][0]["run_id"]
    )

    # 7) Incompatible legacy checkpoint not exposed & GET performs ZERO model/LLM calls
    with SessionLocal() as db:
        t_row = repository.get_transcript_by_id(db, t_timed_id)
        legacy_s = repository.create_transcript_summary_record(
            db,
            t_row.id,
            content_hash="old_hash",
            model_name="old-model",
            prompt_version="v1",
            status=TranscriptSummaryStatus.IN_PROGRESS,
            chunk_summaries=[{"chunk_index": 0, "segment_indices": [0], "chunk_summary": "x", "key_points": []}],
        )
        db.commit()
        legacy_ver = legacy_s.summary_version
    assert (
        client.get(
            f"/api/videos/{vid_timed}/transcript-intelligence/summary?transcript_id={t_timed_id}&summary_version={legacy_ver}"
        ).status_code
        == 409
    )

    llm_before = state["llm_calls"]
    mdl_before = state["model"].calls
    flushes: list[str] = []

    def _on_flush(sess, _flush_ctx, _instances):
        if sess.new or sess.dirty or sess.deleted:
            flushes.append("mutated")

    event.listen(SessionLocal, "before_flush", _on_flush)
    try:
        _ = client.get(f"/api/videos/{vid_timed}/transcript-intelligence?transcript_id={t_timed_id}")
        _ = client.get(f"/api/videos/{vid_timed}/transcript-intelligence/topics?transcript_id={t_timed_id}")
        _ = client.get(f"/api/videos/{vid_timed}/transcript-intelligence/summary?transcript_id={t_timed_id}")
        _ = client.get(f"/api/videos/{vid_timed}/transcript-intelligence/status?transcript_id={t_timed_id}")
        _ = client.get(f"/api/videos/{vid_timed}/transcript-intelligence/runs")
    finally:
        event.remove(SessionLocal, "before_flush", _on_flush)

    assert flushes == []
    assert state["llm_calls"] == llm_before
    assert state["model"].calls == mdl_before


def test_openapi_and_existing_podlens_endpoints_remain_intact(api_env):
    client, _, _, _ = api_env
    spec = client.get("/openapi.json").json()
    expected = {
        "/api/videos/{video_id}/transcript-intelligence/process",
        "/api/videos/{video_id}/transcript-intelligence/status",
        "/api/videos/{video_id}/transcript-intelligence",
        "/api/videos/{video_id}/transcript-intelligence/topics",
        "/api/videos/{video_id}/transcript-intelligence/summary",
        "/api/videos/{video_id}/transcript-intelligence/runs",
    }
    assert expected.issubset(set(spec["paths"].keys()))
    assert client.get("/api/history").status_code == 200
    assert client.get("/api/videos/api11111111/transcript/status").status_code == 200


def test_end_to_end_api_smoke_real_orchestrator_with_temp_db(tmp_path: Path, monkeypatch):
    """End-to-end API smoke test using real TranscriptIntelligenceService + temp SQLite DB."""
    # Prevent TestClient lifespan from touching a real podlens.db
    monkeypatch.setattr("app.main.init_db", lambda: None)
    db_file = tmp_path / "stage7_e2e_smoke.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SL = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    def override_get_db():
        db = SL()
        try:
            yield db
        finally:
            db.close()

    vid = "smk7api1111"
    specs = []
    for i in range(16):
        if i % 2 == 0:
            specs.append(
                (
                    float(i * 40),
                    float(i * 40 + 30),
                    f"Segment {i}: Distributed consensus raft quorum log replication phrase "
                    + " ".join(f"consensus{j}" for j in range(12)),
                )
            )
        else:
            specs.append(
                (
                    float(i * 40),
                    float(i * 40 + 30),
                    f"Segment {i}: Audio engineering studio acoustics microphone vocal clarity "
                    + " ".join(f"acoustics{j}" for j in range(12)),
                )
            )
    with SL() as db:
        _seed_transcript(db, vid, specs, timestamp_available=True)

    mdl = _SemanticFakeModel()
    emb_svc = _fake_embedding_service(mdl)
    llm_calls = [0]

    def _e2e_llm(**kw):
        llm_calls[0] += 1
        p = kw["messages"][1]["content"]
        if "Summarize Chunk" in p:
            idxs = [int(x) for x in re.findall(r"\[seg=(\d+)\b", p)]
            return _llm_msg(
                {
                    "chunk_summary": "Concise smoke Map note.",
                    "key_points": [{"point": "Map insight", "supporting_segment_indices": idxs[:1]}],
                },
                200,
                50,
            )
        if "Combine these consecutive" in p:
            return _llm_msg({"chunk_summary": "Combined note.", "key_points": []}, 140, 30)
        return _llm_msg(
            {
                "summary": "Full smoke Map-Reduce podcast summary.",
                "key_points": [
                    {"point": "Consensus", "supporting_segment_indices": [0]},
                    {"point": "Acoustics", "supporting_segment_indices": [1]},
                ],
            },
            220,
            70,
        )

    cfg = Settings(
        _env_file=None,
        llm_api_key="mock-smoke-key",
        embedding_local_files_only=True,
        topic_bertopic_min_segments=15,
        topic_min_cluster_size=2,
        topic_llm_refine_labels=False,
        summary_short_transcript_max_tokens=350,
        summary_chunk_max_input_tokens=750,
        summary_chunk_max_output_tokens=150,
        summary_reduce_max_output_tokens=200,
        summary_tpm_budget=100_000,
    )
    monkeypatch.setattr(routes, "get_settings", lambda: cfg)

    # Use real Stage 4 + Stage 5 + Stage 6 classes directly (injected deterministic tokenizer/LLM only)
    def _build_real_orch(s, *, session_factory, continue_on_topic_failure=True):
        topic_svc = TopicExtractionService(
            embedding_service=emb_svc,
            bertopic_min_segments=s.topic_bertopic_min_segments,
            min_cluster_size=s.topic_min_cluster_size,
            span_merge_gap_seconds=s.topic_span_merge_gap_seconds,
            llm_refine_labels=False,
        )
        sum_svc = TranscriptSummarizationService(
            api_key=s.llm_api_key,
            model=s.resolved_summary_model(),
            prompt_version=s.summary_prompt_version,
            short_transcript_max_tokens=s.summary_short_transcript_max_tokens,
            chunk_max_input_tokens=s.summary_chunk_max_input_tokens,
            chunk_max_output_tokens=s.summary_chunk_max_output_tokens,
            reduce_max_output_tokens=s.summary_reduce_max_output_tokens,
            reasoning_effort=s.summary_reasoning_effort,
            tpm_budget=s.summary_tpm_budget,
            client_override=_make_llm_client(_e2e_llm),
        )
        return TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=session_factory,
            continue_on_topic_failure=continue_on_topic_failure,
        )

    monkeypatch.setattr(ti_api, "build_transcript_intelligence_service", _build_real_orch)
    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            r_start = client.post(f"/api/videos/{vid}/transcript-intelligence/process")
            assert r_start.status_code == 202
            st = _poll_until_terminal(client, vid, timeout=45.0)
            assert st["status"] == "completed"
            run_id = st["processing_run_id"]

            combined = client.get(f"/api/videos/{vid}/transcript-intelligence").json()
            assert combined["results_available"] is True
            assert combined["summary"]["token_usage"]["mode"] == "map_reduce"
            assert combined["summary"]["chunks_total"] >= 3
            assert all(kp["citation_verified"] for kp in combined["summary"]["key_points"])

            topics = client.get(f"/api/videos/{vid}/transcript-intelligence/topics").json()
            assert topics["topics_status"] == "completed"
            assert topics["topic_count"] >= 2

            summary = client.get(f"/api/videos/{vid}/transcript-intelligence/summary").json()
            assert summary["summary_status"] == "completed"

            # Repeated request returns 200 cached immediately without extra LLM/model calls
            calls_after_run1 = llm_calls[0]
            mdl_after_run1 = mdl.calls
            r_repeat = client.post(f"/api/videos/{vid}/transcript-intelligence/process")
            assert r_repeat.status_code == 200
            rep = r_repeat.json()
            assert rep["reused_cached"] is True
            assert rep["processing_run_id"] == run_id
            assert llm_calls[0] == calls_after_run1
            assert mdl.calls == mdl_after_run1
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_audit_job_identity_selection_switch_and_queued_cache_reuse(api_env, monkeypatch):
    client, SessionLocal, state, _ = api_env
    vid = "audid111111"
    other_vid = "audid222222"
    specs_v1 = [
        (0.0, 20.0, "Distributed consensus raft quorum podcast opening."),
        (21.0, 42.0, "Consensus leader election and replication design."),
        (45.0, 70.0, "Studio microphone acoustics and vocal recording craft."),
    ]
    with SessionLocal() as db:
        _, t1, _ = _seed_transcript(db, vid, specs_v1, timestamp_available=True)
        _, t_other, _ = _seed_transcript(db, other_vid, specs_v1, timestamp_available=True)
        t1_id, t_other_id = t1.id, t_other.id

    entered = threading.Event()
    release = threading.Event()
    state["llm_gate_entered"] = entered
    state["llm_gate_release"] = release

    # 1) Accept automatic job bound to v1; upload v2 mid-flight so automatic mode switches to v2
    r_start = client.post(f"/api/videos/{vid}/transcript-intelligence/process")
    assert r_start.status_code == 202
    job1_id = r_start.json()["job_id"]
    assert r_start.json()["transcript_id"] == t1_id
    assert entered.wait(timeout=4.0)

    with SessionLocal() as db:
        _, t2, _ = _seed_transcript(
            db,
            vid,
            [(0.0, 20.0, "Version two uploaded concurrently during v1 processing.")],
            timestamp_available=True,
        )
        t2_id = t2.id

    # Cross-video / cross-transcript / unknown job_id validation
    assert (
        client.get(
            f"/api/videos/{vid}/transcript-intelligence/status?transcript_id={t1_id}&job_id=nonexistent123"
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/api/videos/{vid}/transcript-intelligence/status?transcript_id={t2_id}&job_id={job1_id}"
        ).status_code
        == 422
    )
    assert (
        client.get(
            f"/api/videos/{other_vid}/transcript-intelligence/status?transcript_id={t_other_id}&job_id={job1_id}"
        ).status_code
        == 422
    )

    # Release v1 worker -> polls pinned to v1 & job1_id remain bound to v1 (never redirected to v2!)
    release.set()
    st_v1 = _poll_until_terminal(client, vid, transcript_id=t1_id)
    assert st_v1["transcript_id"] == t1_id
    assert st_v1["transcript_version"] == 1
    assert st_v1["status"] == "completed"
    run1_id = st_v1["processing_run_id"]

    st_by_job = client.get(
        f"/api/videos/{vid}/transcript-intelligence/status?transcript_id={t1_id}&job_id={job1_id}"
    )
    assert st_by_job.status_code == 200
    assert st_by_job.json()["processing_run_id"] == run1_id
    assert st_by_job.json()["transcript_id"] == t1_id
    assert client.get(f"/api/videos/{vid}/transcript-intelligence/status").json()["status"] == "not_started"

    # 2) Queued operation that reuses existing cached run without creating a newer DB run
    state["llm_gate_entered"] = None
    state["llm_gate_release"] = None
    monkeypatch.setattr(ti_api, "_has_nonblocking_revision", lambda _emb: False)
    r_queued_cache = client.post(
        f"/api/videos/{vid}/transcript-intelligence/process",
        json={"transcript_id": t1_id},
    )
    assert r_queued_cache.status_code == 202
    job2_id = r_queued_cache.json()["job_id"]
    deadline = time.monotonic() + 8.0
    st_j2: dict = {}
    while time.monotonic() < deadline:
        res_j2 = client.get(
            f"/api/videos/{vid}/transcript-intelligence/status?transcript_id={t1_id}&job_id={job2_id}"
        )
        assert res_j2.status_code == 200
        st_j2 = res_j2.json()
        if not st_j2["active"] and st_j2["status"] == "completed":
            break
        time.sleep(0.02)
    assert st_j2["status"] == "completed"
    assert st_j2["processing_run_id"] == run1_id
    assert st_j2["reused_cached"] is True


def test_audit_artifact_compatibility_include_topics_false_and_non_masking(api_env):
    client, SessionLocal, state, _ = api_env
    vid = "audcp111111"
    specs = [
        (0.0, 20.0, "Consensus algorithms raft quorum design episode segment zero."),
        (21.0, 42.0, "Distributed systems fault recovery consensus segment one."),
        (100.0, 125.0, "Audio engineering studio acoustics clarity segment two."),
    ]
    with SessionLocal() as db:
        _seed_transcript(db, vid, specs, timestamp_available=True)

    # 1) include_topics=False summary retrieves cleanly as current compatible
    assert (
        client.post(
            f"/api/videos/{vid}/transcript-intelligence/process",
            json={"include_topics": False},
        ).status_code
        == 202
    )
    assert _poll_until_terminal(client, vid)["status"] == "completed"
    res1 = client.get(f"/api/videos/{vid}/transcript-intelligence").json()
    sum1 = client.get(f"/api/videos/{vid}/transcript-intelligence/summary").json()
    assert res1["summary"]["is_compatible_with_current_config"] is True
    assert res1["summary"]["is_historical"] is False
    assert sum1["summary_status"] == "completed"
    assert sum1["summary"]["summary_version"] == 1

    # 2) During active force_reprocess, older v1 is NOT returned as newly completed current summary
    entered = threading.Event()
    release = threading.Event()
    state["llm_gate_entered"] = entered
    state["llm_gate_release"] = release
    assert (
        client.post(
            f"/api/videos/{vid}/transcript-intelligence/process",
            json={"force_reprocess": True, "include_topics": True},
        ).status_code
        == 202
    )
    assert entered.wait(timeout=4.0)
    sum_mid = client.get(f"/api/videos/{vid}/transcript-intelligence/summary").json()
    res_mid = client.get(f"/api/videos/{vid}/transcript-intelligence").json()
    assert sum_mid["summary"] is None
    assert sum_mid["summary_status"] == "pending"
    assert len([v for v in sum_mid["available_versions"] if v["status"] == "completed"]) == 1
    assert res_mid["summary"] is None
    assert len(res_mid["historical_summaries"]) == 1
    release.set()
    assert _poll_until_terminal(client, vid)["status"] == "completed"

    # 3) Partial run with summary_status='unavailable' (api_key='') must NOT mask behind older v1/v2
    state["llm_gate_entered"] = None
    state["llm_gate_release"] = None
    state["api_key_override"] = ""
    assert (
        client.post(
            f"/api/videos/{vid}/transcript-intelligence/process",
            json={"force_reprocess": True},
        ).status_code
        == 202
    )
    st_part = _poll_until_terminal(client, vid)
    assert st_part["status"] == "partial"

    sum_part = client.get(f"/api/videos/{vid}/transcript-intelligence/summary").json()
    res_part = client.get(f"/api/videos/{vid}/transcript-intelligence").json()
    assert sum_part["summary"] is None
    assert sum_part["summary_status"] == "unavailable"
    assert res_part["is_partial"] is True
    assert res_part["summary"] is None
    assert res_part["summary_status"] == "unavailable"
    assert len(res_part["historical_summaries"]) == 2
    # Explicit historical retrieval still works cleanly
    v1_hist = client.get(
        f"/api/videos/{vid}/transcript-intelligence/summary?summary_version=1"
    ).json()
    assert v1_hist["summary"]["summary_version"] == 1
    assert v1_hist["summary"]["is_historical"] is True


def test_audit_failure_before_run_creation_shutdown_worker_guard_and_lifespan_reuse(
    tmp_path: Path, monkeypatch
):
    # Prevent TestClient lifespan from touching a real podlens.db
    monkeypatch.setattr("app.main.init_db", lambda: None)
    import asyncio as _asyncio

    db_file = tmp_path / "stage7_audit_life.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SL = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    def override_get_db():
        db = SL()
        try:
            yield db
        finally:
            db.close()

    with SL() as db:
        _, t1, _ = _seed_transcript(
            db,
            "fbr11111111",
            [
                (0.0, 20.0, "Consensus raft quorum protocols segment zero."),
                (21.0, 40.0, "Audio studio acoustics clarity segment one."),
            ],
        )
        _, t2, _ = _seed_transcript(
            db,
            "fbr22222222",
            [(0.0, 20.0, "Second podcast episode discusses reliable orchestration restarts, cooperative shutdown safety, and durable checkpoints in detail.")],
        )
        t1_id, t2_id = t1.id, t2.id

    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: Settings(_env_file=None, llm_api_key="gsk_mock_secret", summary_tpm_budget=100_000),
    )

    crash_once = [True]
    orig_async = TranscriptIntelligenceService.process_transcript_async

    async def _crash_before_run(self, tid, **kw):
        if crash_once[0]:
            crash_once[0] = False
            raise RuntimeError(r"Pre-run init fault C:\Users\priv\x.db key=gsk_supersecret999")
        return await orig_async(self, tid, **kw)

    def _build_orch(cfg, *, session_factory, continue_on_topic_failure=True):
        emb = _fake_embedding_service()
        return TranscriptIntelligenceService(
            embedding_service=emb,
            topic_service=TopicExtractionService(
                embedding_service=emb, min_cluster_size=2, llm_refine_labels=False
            ),
            summarization_service=TranscriptSummarizationService(
                api_key="gsk_mock_secret",
                tpm_budget=100_000,
                client_override=_make_llm_client(lambda **_kw: _llm_msg({"summary": "Recovered ok.", "key_points": []})),
            ),
            session_factory=session_factory,
        )

    monkeypatch.setattr(ti_api, "build_transcript_intelligence_service", _build_orch)
    app.dependency_overrides[get_db] = override_get_db
    try:
        # 1) Accepted job failing BEFORE TranscriptProcessingRun row creation is observable (never 'not_started')
        monkeypatch.setattr(
            TranscriptIntelligenceService, "process_transcript_async", _crash_before_run
        )
        with TestClient(app) as client:
            r1 = client.post("/api/videos/fbr11111111/transcript-intelligence/process")
            assert r1.status_code == 202
            job_crash_id = r1.json()["job_id"]

            deadline = time.monotonic() + 5.0
            st_fail: dict = {}
            while time.monotonic() < deadline:
                st_fail = client.get("/api/videos/fbr11111111/transcript-intelligence/status").json()
                if not st_fail["active"] and st_fail["status"] == "failed":
                    break
                time.sleep(0.02)

            assert st_fail["status"] == "failed"
            assert st_fail["processing_run_id"] is None
            assert st_fail["failure_stage"] == "initialization"
            assert "gsk_" not in (st_fail["error_message"] or "")
            assert "[REDACTED_KEY]" in (st_fail["error_message"] or "")
            st_by_jid = client.get(
                f"/api/videos/fbr11111111/transcript-intelligence/status?job_id={job_crash_id}"
            ).json()
            assert st_by_jid["status"] == "failed"
            assert st_by_jid["processing_run_id"] is None
            assert ti_api.get_job_manager().active_count() == 0

            # Retry after pre-run failure recovers cleanly without leaked capacity
            r2 = client.post("/api/videos/fbr11111111/transcript-intelligence/process")
            assert r2.status_code == 202
            assert _poll_until_terminal(client, "fbr11111111")["status"] == "completed"

        monkeypatch.setattr(
            TranscriptIntelligenceService, "process_transcript_async", orig_async
        )

        # 2) Shutdown prevents new jobs, cancels queued jobs cleanly, & leaves abandoned worker guard intact until thread exits
        with SL() as db:
            _, t_shut, _ = _seed_transcript(
                db,
                "fbr33333333",
                [
                    (
                        float(i * 25),
                        float(i * 25 + 20),
                        f"Segment {i}: " + " ".join(f"shutdown checkpoint phrase {j}" for j in range(18)),
                    )
                    for i in range(6)
                ],
            )
            t_shut_id = t_shut.id

        entered = threading.Event()
        release = threading.Event()
        queued_ran = [False]

        def _slow_llm(**kw):
            p = kw["messages"][1]["content"]
            m = re.search(r"Summarize Chunk (\d+) of (\d+)", p)
            if m:
                c_num = int(m.group(1))
                idxs = [int(x) for x in re.findall(r"\[seg=(\d+)\b", p)]
                if c_num == 2:
                    entered.set()
                    release.wait(timeout=5.0)
                return _llm_msg(
                    {
                        "chunk_summary": f"Chunk {c_num} durable checkpoint.",
                        "key_points": [{"point": f"P{c_num}", "supporting_segment_indices": idxs[:1]}],
                    }
                )
            return _llm_msg({"summary": "Abandoned worker done.", "key_points": []})

        def _queued_llm(**_kw):
            queued_ran[0] = True
            return _llm_msg({"summary": "Should not start.", "key_points": []})

        mgr = ti_api.TranscriptIntelligenceJobManager(max_concurrent_jobs=1, max_active_jobs=8)
        mgr.startup()
        emb = _fake_embedding_service()
        orch1 = TranscriptIntelligenceService(
            embedding_service=emb,
            topic_service=TopicExtractionService(embedding_service=emb, min_cluster_size=2, llm_refine_labels=False),
            summarization_service=TranscriptSummarizationService(
                api_key="mock",
                short_transcript_max_tokens=250,
                chunk_max_input_tokens=620,
                chunk_max_output_tokens=150,
                reduce_max_output_tokens=200,
                tpm_budget=100_000,
                client_override=_make_llm_client(_slow_llm),
            ),
            session_factory=SL,
        )
        orch2 = TranscriptIntelligenceService(
            embedding_service=emb,
            topic_service=TopicExtractionService(embedding_service=emb, min_cluster_size=2, llm_refine_labels=False),
            summarization_service=TranscriptSummarizationService(api_key="mock", tpm_budget=100_000, client_override=_make_llm_client(_queued_llm)),
            session_factory=SL,
        )

        async def _exercise_shutdown():
            with SL() as db:
                lk1 = TranscriptIntelligenceService._engine_lock_key(db, t_shut_id)
                lk2 = TranscriptIntelligenceService._engine_lock_key(db, t2_id)

            _, _ = mgr.schedule_or_reuse(
                lock_key=lk1,
                video_id="fbr33333333",
                transcript_id=t_shut_id,
                transcript_version=1,
                baseline_run_id=None,
                payload=ti_api.TranscriptIntelligenceProcessRequest(force_reprocess=True),
                orchestrator=orch1,
            )
            e2, _ = mgr.schedule_or_reuse(
                lock_key=lk2,
                video_id="fbr22222222",
                transcript_id=t2_id,
                transcript_version=1,
                baseline_run_id=None,
                payload=ti_api.TranscriptIntelligenceProcessRequest(),
                orchestrator=orch2,
            )
            while not entered.is_set():
                await _asyncio.sleep(0.01)

            await mgr.shutdown(timeout=0.05)

            # New scheduling rejected during shutdown
            with pytest.raises(ti_api.HTTPException) as exc_info:
                mgr.schedule_or_reuse(
                    lock_key=lk2,
                    video_id="fbr22222222",
                    transcript_id=t2_id,
                    transcript_version=1,
                    baseline_run_id=None,
                    payload=ti_api.TranscriptIntelligenceProcessRequest(),
                    orchestrator=orch2,
                )
            assert exc_info.value.status_code == 503
            assert queued_ran[0] is False
            assert mgr.get_recent_job_by_id(e2.job_id).outcome_status == "cancelled"
            # Worker 1 thread is still unwinding -> Stage 6 processing guard stays held!
            assert ti_api._is_guard_held(lk1) is True

            # Release Worker 1 thread and verify guard releases & run becomes FAILED cleanly
            release.set()
            wait_end = time.monotonic() + 3.0
            while ti_api._is_guard_held(lk1) and time.monotonic() < wait_end:
                await _asyncio.sleep(0.01)
            assert ti_api._is_guard_held(lk1) is False

        _asyncio.run(_exercise_shutdown())

        with SL() as db:
            last_shut = repository.get_latest_transcript_processing_run(db, t_shut_id)
            assert last_shut is not None
            assert last_shut.status == TranscriptProcessingStatus.FAILED
            sum_rows = repository.list_transcript_summaries(db, t_shut_id)
            assert len(sum_rows) == 1
            assert len(json.loads(sum_rows[0].chunk_summaries_json or "[]")) >= 1

        # 3) Repeated TestClient lifespan startup/shutdown resets shutdown gate & creates usable loop semaphore
        with TestClient(app) as client_restarted:
            r3 = client_restarted.post(
                "/api/videos/fbr22222222/transcript-intelligence/process"
            )
            assert r3.status_code == 202
            assert _poll_until_terminal(client_restarted, "fbr22222222")["status"] == "completed"
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
