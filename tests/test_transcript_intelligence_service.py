"""Stage 6 tests: Transcript Intelligence Pipeline Orchestration Service."""
from __future__ import annotations

import asyncio
import json
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.core.exceptions import (
    InvalidTranscriptSelectionError,
    ModelNotAvailableError,
    TranscriptUnavailableError,
    VideoNotFoundError,
)
from app.database import repository
from app.models.database_models import (
    Base,
    PodcastTopic,
    TranscriptProcessingRun,
    TranscriptProcessingStatus,
    TranscriptSourceType,
    TranscriptStatus,
    TranscriptSummary,
)
from app.services.embedding_service import EmbeddingService
from app.services.summarization_service import TranscriptSummarizationService
from app.services.topic_service import TopicExtractionError, TopicExtractionService
from app.services.transcript_intelligence_service import (
    ConcurrentProcessingError,
    TranscriptIntelligenceService,
    _ProcessingCancelledError,
    get_shared_summarization_service,
)
from app.services.youtube_service import VideoMetadata


def _make_db(tmp_path: Path, name: str = "stage6_orch.db"):
    engine = create_engine(
        f"sqlite:///{tmp_path / name}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return engine, SessionLocal


def _seed_transcript(
    db,
    vid: str,
    segment_specs: list[tuple[float | None, float | None, str]],
    *,
    timestamp_available: bool = True,
):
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
    video = repository.get_or_create_video(db, meta, f"https://www.youtube.com/watch?v={vid}")
    if segment_specs:
        segs = [
            {
                "segment_index": idx,
                "start_seconds": s,
                "end_seconds": e,
                "text": txt,
            }
            for idx, (s, e, txt) in enumerate(segment_specs)
        ]
        t, seg_rows = repository.create_transcript_with_segments(
            db,
            video,
            source_type=(
                TranscriptSourceType.UPLOADED_SRT
                if timestamp_available
                else TranscriptSourceType.UPLOADED_TXT
            ),
            raw_content="\n".join(txt for _, _, txt in segment_specs),
            segments=segs,
            language="en",
            timestamp_available=timestamp_available,
        )
    else:
        t = repository.create_transcript_version(
            db,
            video,
            source_type=TranscriptSourceType.UPLOADED_TXT,
            raw_content="Empty transcript placeholder",
            timestamp_available=False,
        )
        seg_rows = []
    db.commit()
    return video, t, seg_rows


class _SemanticFakeTokenizer:
    """Encodes domain cues into deterministic 384-d orthogonal subspaces without network access."""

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
            if any(k in low for k in ("sponsorship", "monetization", "creator", "revenue")):
                vecs[i, 128:192] += 1.0
                matched = True
            if not matched:
                slot = 200 + (zlib.crc32(low.encode("utf-8")) % 175)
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
    def __init__(self, *, fail_on_call: int | None = None):
        self.config = SimpleNamespace(hidden_size=384, _commit_hash=None)
        self.calls = 0
        self._fail_on_call = fail_on_call

    def eval(self):
        return self

    def __call__(self, embeddings=None, attention_mask=None, **_kwargs):
        self.calls += 1
        if self._fail_on_call is not None and self.calls == self._fail_on_call:
            raise RuntimeError("Simulated GPU/CPU batch inference fault")
        return SimpleNamespace(last_hidden_state=embeddings)


def _fake_embedding_service(
    model_obj: _SemanticFakeModel | None = None, *, batch_size: int = 16
) -> EmbeddingService:
    mdl = model_obj or _SemanticFakeModel()
    return EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        expected_dim=384,
        batch_size=batch_size,
        loader_override=lambda: (_SemanticFakeTokenizer(), mdl, "f" * 40),
    )


def _make_llm_client(handler):
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=handler),
        )
    )


def _llm_msg(payload: dict, prompt_tokens: int = 120, completion_tokens: int = 40):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
    )


def test_complete_pipeline_execution_order_status_transitions_and_spans(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        specs = [
            (0.0, 20.0, "Host opens on distributed consensus and raft quorum design."),
            (20.0, 42.0, "Deep dive into raft leader election and distributed logs."),
            (60.0, 85.0, "Audio engineering choices including studio microphone placement."),
            (86.0, 110.0, "Studio acoustics treatment improves microphone vocal clarity."),
            (300.0, 325.0, "Returning later to distributed consensus and quorum recovery."),
        ]
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "ord11111111", specs, timestamp_available=True)
            t1_id = t1.id

        emb_mdl = _SemanticFakeModel()
        emb_svc = _fake_embedding_service(emb_mdl)
        base_topic_svc = TopicExtractionService(
            embedding_service=emb_svc,
            bertopic_min_segments=15,
            min_cluster_size=2,
            small_agglomerative_distance_threshold=0.50,
            span_merge_gap_seconds=60.0,
            llm_refine_labels=False,
        )

        observed_order: list[str] = []
        observed_db_statuses: list[str] = []
        seen_prompts: list[str] = []

        orig_embed = emb_svc.embed_transcript_segments
        orig_extract = base_topic_svc.extract_topics_for_transcript

        def _spy_embed(db_sess, tid, **kwargs):
            run = repository.get_latest_transcript_processing_run(db_sess, tid)
            observed_db_statuses.append(run.status.value)
            observed_order.append("embedding")
            return orig_embed(db_sess, tid, **kwargs)

        def _spy_extract(db_sess, tid, **kwargs):
            run = repository.get_latest_transcript_processing_run(db_sess, tid)
            observed_db_statuses.append(run.status.value)
            observed_order.append("clustering")
            return orig_extract(db_sess, tid, **kwargs)

        emb_svc.embed_transcript_segments = _spy_embed  # type: ignore[method-assign]
        base_topic_svc.extract_topics_for_transcript = _spy_extract  # type: ignore[method-assign]

        def _llm_handler(**kwargs):
            seen_prompts.append(kwargs["messages"][1]["content"])
            observed_order.append("summarization")
            return _llm_msg(
                {
                    "summary": "Podcast covers distributed consensus protocols and studio audio setup.",
                    "key_points": [
                        {"point": "Distributed consensus revisited across episode.", "supporting_segment_indices": [0, 4]},
                        {"point": "Studio acoustics and microphone clarity.", "supporting_segment_indices": [2, 3]},
                    ],
                }
            )

        sum_svc = TranscriptSummarizationService(
            api_key="gsk_fake_test_key_should_never_leak",
            short_transcript_max_tokens=3000,
            chunk_max_input_tokens=2000,
            span_merge_gap_seconds=60.0,
            tpm_budget=100_000,
            client_override=_make_llm_client(_llm_handler),
        )
        orig_sum = sum_svc.summarize_transcript

        def _spy_sum(db_sess, tid, **kwargs):
            if db_sess is not None:
                run = repository.get_latest_transcript_processing_run(db_sess, tid)
                observed_db_statuses.append(run.status.value)
            else:
                with SessionLocal() as spy_db:
                    run = repository.get_latest_transcript_processing_run(spy_db, tid)
                    observed_db_statuses.append(run.status.value)
            return orig_sum(db_sess, tid, **kwargs)

        sum_svc.summarize_transcript = _spy_sum  # type: ignore[method-assign]

        orch = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=base_topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )
        res = orch.process_video("ord11111111")

        assert res.status == "completed"
        assert res.current_stage == "completed"
        assert res.failure_stage is None
        assert res.video_id == "ord11111111"
        assert res.transcript_id == t1_id
        assert res.processing_run_id is not None
        assert observed_order[0] == "embedding"
        assert observed_order[1] == "clustering"
        assert observed_order[-1] == "summarization"
        assert emb_mdl.calls == 1  # Stage 4 hit Stage 3 cache without re-encoding!
        assert observed_db_statuses == [
            "embedding",
            "clustering",
            "clustering",
            "summarizing",
        ]

        # Verify embedding & topic outcomes without raw numpy blobs
        assert res.embedding is not None and res.embedding.status == "completed"
        assert res.embedding.newly_embedded == 5
        assert res.topics is not None and res.topics.topic_count == 2
        consensus_topic = next(t for t in res.topics.topics if 0 in t.segment_indices and 4 in t.segment_indices)
        assert len(consensus_topic.discussion_spans) == 2
        assert "[spans: 00:00-00:42, 05:00-05:25]" in seen_prompts[0]

        # Verify summary citations and structural validation flag
        assert res.summarization is not None and res.summarization.status == "completed"
        assert res.summarization.key_points[0]["citation_verified"] is True
        assert len(res.summarization.key_points[0]["discussion_spans"]) == 2

        with SessionLocal() as db:
            run_row = repository.get_transcript_processing_run(db, res.processing_run_id)
            assert run_row is not None
            assert run_row.status == TranscriptProcessingStatus.COMPLETED
            assert run_row.started_at is not None
            assert run_row.completed_at is not None
            assert run_row.topics_status == "completed"
            assert run_row.summary_status == "completed"
    finally:
        engine.dispose()


def test_transcript_resolution_option_c_auto_manual_invalid_and_missing(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        emb_svc = _fake_embedding_service()
        topic_svc = TopicExtractionService(
            embedding_service=emb_svc, min_cluster_size=2, llm_refine_labels=False
        )
        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            tpm_budget=100_000,
            client_override=_make_llm_client(
                lambda **_kw: _llm_msg({"summary": "Version specific summary.", "key_points": []})
            ),
        )
        orch = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )

        with SessionLocal() as db:
            # 1) Missing video / missing transcript cleanly returns unavailable without acquisition
            r_no_vid = orch.process_video("missing1111", db=db)
            assert r_no_vid.status == "unavailable"
            assert r_no_vid.processing_run_id is None

            orch_strict = TranscriptIntelligenceService(
                embedding_service=emb_svc,
                topic_service=topic_svc,
                summarization_service=sum_svc,
                session_factory=SessionLocal,
                raise_on_unavailable=True,
            )
            with pytest.raises(VideoNotFoundError):
                orch_strict.process_video("missing1111", db=db)

            video, t1, _ = _seed_transcript(
                db,
                "optc1111111",
                [
                    (
                        0.0,
                        20.0,
                        "Version one distributed consensus podcast transcript content segment zero with enough words for summarization.",
                    )
                ],
            )
            t2, _ = repository.create_transcript_with_segments(
                db,
                video,
                source_type=TranscriptSourceType.UPLOADED_SRT,
                raw_content="Version two content",
                segments=[
                    {
                        "segment_index": 0,
                        "start_seconds": 0.0,
                        "end_seconds": 25.0,
                        "text": "Version two studio audio engineering podcast transcript content segment zero with plenty of words.",
                    }
                ],
                language="en",
                timestamp_available=True,
            )
            # Failed v3 must NOT override automatic selection of v2!
            repository.create_transcript_version(
                db,
                video,
                source_type=TranscriptSourceType.WHISPER,
                raw_content="",
                status=TranscriptStatus.FAILED,
                error_message="failed upload",
            )
            db.commit()

            # 2) Automatic picks v2 (ignores failed v3)
            r_auto = orch.process_video("optc1111111", db=db)
            assert r_auto.status == "completed"
            assert r_auto.transcript_id == t2.id
            assert r_auto.transcript_version == 2
            assert r_auto.selection_mode == "automatic"

            # 3) Option C manual preference pins v1 instead of v2
            repository.set_transcript_preference_manual(db, video.id, t1.id)
            db.commit()
            r_manual = orch.process_video("optc1111111", db=db)
            assert r_manual.status == "completed"
            assert r_manual.transcript_id == t1.id
            assert r_manual.transcript_version == 1
            assert r_manual.selection_mode == "manual"

            # 4) Explicit invalid transcript_id (wrong video or non-existent) raises without fallback
            _, other_t, _ = _seed_transcript(
                db, "othv1111111", [(0.0, 10.0, "Other video words enough for test podcast episode.")]
            )
            with pytest.raises(InvalidTranscriptSelectionError):
                orch.process_video("optc1111111", db=db, transcript_id=other_t.id)

            # 5) Manual preference pointing to unavailable transcript raises without falling back to v2
            t1.status = TranscriptStatus.FAILED
            db.commit()
            with pytest.raises(InvalidTranscriptSelectionError):
                orch.process_video("optc1111111", db=db)

            # 6) Video with only failed transcript -> automatic mode returns unavailable cleanly
            repository.set_transcript_preference_automatic(db, video.id)
            t2.status = TranscriptStatus.UNAVAILABLE
            db.commit()
            r_none_avail = orch.process_video("optc1111111", db=db)
            assert r_none_avail.status == "unavailable"
            assert r_none_avail.processing_run_id is None
            with pytest.raises(TranscriptUnavailableError):
                orch_strict.process_video("optc1111111", db=db)
    finally:
        engine.dispose()


def test_empty_and_noise_only_transcripts_fail_cleanly_without_model_or_llm(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        mdl = _SemanticFakeModel()
        emb_svc = _fake_embedding_service(mdl)
        topic_svc = TopicExtractionService(embedding_service=emb_svc, llm_refine_labels=False)
        llm_calls = [0]
        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            tpm_budget=100_000,
            client_override=_make_llm_client(lambda **_kw: llm_calls.__setitem__(0, llm_calls[0] + 1)),
        )
        orch = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )

        with SessionLocal() as db:
            # 0 segments
            _seed_transcript(db, "emp01111111", [], timestamp_available=False)
            r0 = orch.process_video("emp01111111", db=db)
            assert r0.status == "failed"
            assert r0.failure_stage == "transcript_validation"
            assert r0.embedding is not None and r0.embedding.status == "skipped"
            assert r0.topics is not None and r0.topics.status == "insufficient_data"
            assert r0.summarization is not None and r0.summarization.status == "unavailable"

            # Noise-only segments ("[music]", whitespace)
            _seed_transcript(
                db,
                "emp11111111",
                [(0.0, 5.0, "[music]"), (5.0, 10.0, "   [applause]  ")],
                timestamp_available=True,
            )
            r1 = orch.process_video("emp11111111", db=db)
            assert r1.status == "failed"
            assert mdl.calls == 0
            assert llm_calls[0] == 0
            assert not emb_svc.is_ready()
    finally:
        engine.dispose()


def test_successful_pipeline_without_meaningful_topics_insufficient_and_no_topics(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        emb_svc = _fake_embedding_service()
        topic_svc = TopicExtractionService(
            embedding_service=emb_svc,
            bertopic_min_segments=15,
            min_cluster_size=2,
            small_agglomerative_distance_threshold=0.25,
            llm_refine_labels=False,
        )
        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            tpm_budget=100_000,
            client_override=_make_llm_client(
                lambda **_kw: _llm_msg(
                    {"summary": "Clean topicless podcast summary.", "key_points": [{"point": "P0", "supporting_segment_indices": [0]}]}
                )
            ),
        )
        orch = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )

        with SessionLocal() as db:
            # 1) N=2 segments -> insufficient_data for topics, still summarizes cleanly -> COMPLETED
            _seed_transcript(
                db,
                "insuf111111",
                [
                    (0.0, 20.0, "Two segment transcript discussing database indexing strategies in depth."),
                    (20.0, 40.0, "Continuing with query optimizer trade offs and storage latency details."),
                ],
            )
            r_insuf = orch.process_video("insuf111111", db=db)
            assert r_insuf.status == "completed"
            assert r_insuf.topics is not None and r_insuf.topics.status == "insufficient_data"
            assert r_insuf.summarization is not None and r_insuf.summarization.status == "completed"

            # 2) N=4 orthogonal segments -> no_topics (clusters < 2), still summarizes cleanly -> COMPLETED
            _seed_transcript(
                db,
                "notop111111",
                [
                    (0.0, 15.0, "Segment about astrophysics telescopes and exoplanets today."),
                    (15.0, 30.0, "Segment about sourdough fermentation bakery ovens tomorrow."),
                    (30.0, 45.0, "Segment about baroque harpsichord tuning temperament methods."),
                    (45.0, 60.0, "Segment about glacial geomorphology fjords in Norway."),
                ],
            )
            r_no_top = orch.process_video("notop111111", db=db)
            assert r_no_top.status == "completed"
            assert r_no_top.topics is not None and r_no_top.topics.status == "no_topics"
            assert r_no_top.topics.topic_count == 0
            assert r_no_top.summarization is not None and r_no_top.summarization.status == "completed"
    finally:
        engine.dispose()


def test_embedding_failure_prevents_dependent_stages_and_supports_incremental_retry(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (float(i * 15), float(i * 15 + 12), f"Distributed consensus raft segment number {i}.")
                for i in range(6)
            ]
            _, t1, _ = _seed_transcript(db, "embf1111111", specs)

        # Batch size = 3 -> batch 0 (3 segs) succeeds, batch 1 (fail on 2nd model call) fails
        mdl_fail = _SemanticFakeModel(fail_on_call=2)
        emb_fail = _fake_embedding_service(mdl_fail, batch_size=3)
        topic_calls = [0]
        llm_calls = [0]

        topic_svc = TopicExtractionService(embedding_service=emb_fail, min_cluster_size=2, llm_refine_labels=False)
        orig_extract = topic_svc.extract_topics_for_transcript

        def _count_extract(d, tid, **kw):
            topic_calls[0] += 1
            return orig_extract(d, tid, **kw)

        topic_svc.extract_topics_for_transcript = _count_extract  # type: ignore[method-assign]
        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            tpm_budget=100_000,
            client_override=_make_llm_client(lambda **_kw: llm_calls.__setitem__(0, llm_calls[0] + 1) or _llm_msg({"summary": "ok", "key_points": []})),
        )
        orch_fail = TranscriptIntelligenceService(
            embedding_service=emb_fail,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )
        r_fail = orch_fail.process_video("embf1111111")
        assert r_fail.status == "failed"
        assert r_fail.failure_stage == "embedding"
        assert r_fail.embedding is not None
        assert r_fail.embedding.newly_embedded == 3
        assert len(r_fail.embedding.failed_segment_ids) == 3
        assert r_fail.topics is not None and r_fail.topics.status == "skipped"
        assert r_fail.summarization is not None and r_fail.summarization.status == "skipped"
        assert topic_calls[0] == 0
        assert llm_calls[0] == 0

        # Retry with healthy model -> reuses 3 cached batch-0 embeddings & only computes remaining 3!
        mdl_ok = _SemanticFakeModel()
        emb_ok = _fake_embedding_service(mdl_ok, batch_size=3)
        topic_ok = TopicExtractionService(embedding_service=emb_ok, min_cluster_size=2, llm_refine_labels=False)
        orch_ok = TranscriptIntelligenceService(
            embedding_service=emb_ok,
            topic_service=topic_ok,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )
        r_ok = orch_ok.process_video("embf1111111")
        assert r_ok.status == "completed"
        assert r_ok.embedding is not None
        assert r_ok.embedding.cached_hits == 3
        assert r_ok.embedding.newly_embedded == 3
        assert mdl_ok.calls == 1

        # Also verify ModelNotAvailableError during model load prevents dependent stages
        emb_unavailable = EmbeddingService(
            model_name="unavailable/model",
            loader_override=lambda: (_ for _ in ()).throw(ModelNotAvailableError("No weights")),
        )
        with SessionLocal() as db:
            _seed_transcript(db, "embu1111111", specs[:3])
        orch_unavail = TranscriptIntelligenceService(
            embedding_service=emb_unavailable,
            topic_service=TopicExtractionService(embedding_service=emb_unavailable),
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )
        r_unavail = orch_unavail.process_video("embu1111111")
        assert r_unavail.status == "failed"
        assert r_unavail.failure_stage == "embedding"
    finally:
        engine.dispose()


def test_topic_extraction_failure_continues_topicless_and_recovers_on_retry(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        specs = [
            (0.0, 15.0, "Distributed consensus raft discussion segment zero."),
            (15.0, 30.0, "Distributed quorum leader election segment one."),
            (30.0, 45.0, "Audio studio microphone setup segment two."),
            (45.0, 60.0, "Audio acoustics clarity testing segment three."),
        ]
        with SessionLocal() as db:
            _seed_transcript(db, "topf1111111", specs)

        emb_svc = _fake_embedding_service()
        topic_svc = TopicExtractionService(
            embedding_service=emb_svc,
            bertopic_min_segments=2,
            min_cluster_size=2,
            llm_refine_labels=False,
        )

        # Force Stage 4 failure on run 1 (even Agglomerative fallback wrapped via service method)
        def _boom(*_a, **_kw):
            raise TopicExtractionError("Simulated clustering failure")

        orig_extract = topic_svc.extract_topics_for_transcript
        topic_svc.extract_topics_for_transcript = _boom  # type: ignore[method-assign]

        prompts_seen: list[str] = []
        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            tpm_budget=100_000,
            client_override=_make_llm_client(
                lambda **kw: prompts_seen.append(kw["messages"][1]["content"])
                or _llm_msg({"summary": f"Summary pass {len(prompts_seen)}.", "key_points": []})
            ),
        )

        # 1) continue_on_topic_failure=False halts before summarization
        orch_halt = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
            continue_on_topic_failure=False,
        )
        r_halt = orch_halt.process_video("topf1111111")
        assert r_halt.status == "failed"
        assert r_halt.failure_stage == "clustering"
        assert r_halt.summarization is not None and r_halt.summarization.status == "skipped"
        assert len(prompts_seen) == 0

        # 2) continue_on_topic_failure=True proceeds topicless -> PARTIAL (not COMPLETED!)
        orch_cont = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
            continue_on_topic_failure=True,
        )
        r_partial = orch_cont.process_video("topf1111111")
        assert r_partial.status == "partial"
        assert r_partial.failure_stage == "clustering"
        assert r_partial.topics is not None and r_partial.topics.status == "failed"
        assert r_partial.summarization is not None and r_partial.summarization.summary_version == 1
        assert "Detected Episode Topics" not in prompts_seen[0]

        # 3) Recover Stage 4 and retry -> Stage 4 runs, Stage 5 detects new topics & creates summary v2!
        topic_svc.extract_topics_for_transcript = orig_extract  # type: ignore[method-assign]
        r_recovered = orch_cont.process_video("topf1111111")
        assert r_recovered.status == "completed"
        assert r_recovered.embedding is not None and r_recovered.embedding.reused_cached is True
        assert r_recovered.topics is not None and r_recovered.topics.topic_count >= 1
        assert r_recovered.summarization is not None and r_recovered.summarization.summary_version == 2
        assert "Detected Episode Topics" in prompts_seen[1]
    finally:
        engine.dispose()


def test_summarization_unavailable_and_interrupted_map_reduce_resume(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        specs = [
            (
                float(i * 25),
                float(i * 25 + 20),
                f"Segment {i} on consensus raft systems: " + " ".join(f"term{j}" for j in range(14)),
            )
            for i in range(10)
        ]
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "sumr1111111", specs)

        emb_svc = _fake_embedding_service()
        topic_svc = TopicExtractionService(
            embedding_service=emb_svc,
            bertopic_min_segments=50,
            min_cluster_size=2,
            llm_refine_labels=False,
        )

        # 1) Groq unconfigured -> preserves embeddings & topics -> PARTIAL
        sum_no_key = TranscriptSummarizationService(api_key=None, tpm_budget=100_000)
        orch_no_key = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_no_key,
            session_factory=SessionLocal,
        )
        r_unavail = orch_no_key.process_video("sumr1111111")
        assert r_unavail.status == "partial"
        assert r_unavail.failure_stage == "summarization"
        assert r_unavail.embedding is not None and r_unavail.embedding.status == "completed"
        assert r_unavail.topics is not None and r_unavail.topics.topic_count >= 1
        assert r_unavail.summarization is not None and r_unavail.summarization.status == "unavailable"

        # 2) Interrupted Map-Reduce at chunk 2 -> preserves partial chunks & cached topics -> PARTIAL
        run2_calls = [0]

        def _drop_on_third(**_kw):
            run2_calls[0] += 1
            if run2_calls[0] == 3:
                raise TimeoutError("Simulated connection drop")
            return _llm_msg({"chunk_summary": f"Chunk {run2_calls[0]} summary.", "key_points": []})

        sum_drop = TranscriptSummarizationService(
            api_key="mock-key",
            short_transcript_max_tokens=300,
            chunk_max_input_tokens=700,
            tpm_budget=100_000,
            max_retries=0,
            client_override=_make_llm_client(_drop_on_third),
        )
        r_drop = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_drop,
            session_factory=SessionLocal,
        ).process_video("sumr1111111")
        assert r_drop.status == "partial"
        assert r_drop.summarization is not None and r_drop.summarization.chunks_completed == 2
        assert r_drop.topics is not None and r_drop.topics.reused_cached is True  # Reused from no-key run!

        # 2b) Incompatible config (different chunk_max_input_tokens) rejects prior checkpoint cleanly
        with SessionLocal() as db:
            _seed_transcript(db, "sumi1111111", specs)
        run2_calls[0] = 0
        r_drop_incompat = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=300,
                chunk_max_input_tokens=700,
                tpm_budget=100_000,
                max_retries=0,
                client_override=_make_llm_client(_drop_on_third),
            ),
            session_factory=SessionLocal,
        ).process_video("sumi1111111")
        assert r_drop_incompat.status == "partial"

        incompat_prompts: list[str] = []

        def _finish_incompat(**kw):
            p = kw["messages"][1]["content"]
            incompat_prompts.append(p)
            if "Summarize Chunk" in p:
                return _llm_msg({"chunk_summary": "Fresh layout chunk.", "key_points": []})
            if "Combine these consecutive" in p:
                return _llm_msg({"chunk_summary": "Sub.", "key_points": []})
            return _llm_msg({"summary": "Incompatible checkpoint rebuilt.", "key_points": []})

        r_rebuilt = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=300,
                chunk_max_input_tokens=620,
                tpm_budget=100_000,
                client_override=_make_llm_client(_finish_incompat),
            ),
            session_factory=SessionLocal,
        ).process_video("sumi1111111")
        assert r_rebuilt.status == "completed"
        assert r_rebuilt.summarization is not None
        assert r_rebuilt.summarization.resumed_from_checkpoint is False
        assert r_rebuilt.summarization.summary_version == 2
        assert len(incompat_prompts) >= r_rebuilt.summarization.chunks_total + 1

        # 3) Resume without repeating chunks 0..1, embeddings, or topic clustering
        resumed_prompts: list[str] = []

        def _finish_resume(**kw):
            p = kw["messages"][1]["content"]
            resumed_prompts.append(p)
            if "Summarize Chunk" in p:
                return _llm_msg({"chunk_summary": "Remaining chunk.", "key_points": []})
            return _llm_msg({"summary": "Resumed complete summary.", "key_points": [{"point": "KP", "supporting_segment_indices": [0]}]})

        sum_ok = TranscriptSummarizationService(
            api_key="mock-key",
            short_transcript_max_tokens=300,
            chunk_max_input_tokens=700,
            tpm_budget=100_000,
            client_override=_make_llm_client(_finish_resume),
        )
        r_ok = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_ok,
            session_factory=SessionLocal,
        ).process_video("sumr1111111")
        assert r_ok.status == "completed"
        assert r_ok.embedding is not None and r_ok.embedding.reused_cached is True
        assert r_ok.topics is not None and r_ok.topics.reused_cached is True
        assert r_ok.summarization is not None and r_ok.summarization.resumed_from_checkpoint is True
        assert len(resumed_prompts) == (r_ok.summarization.chunks_total - 2) + 1
    finally:
        engine.dispose()


def test_complete_cache_reuse_force_reprocess_and_version_isolation(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        specs_v1 = [
            (0.0, 20.0, "Consensus raft quorum protocols in distributed clusters segment one."),
            (20.0, 40.0, "Consensus state replication and durable logs segment two."),
            (200.0, 220.0, "Distributed consensus failure recovery late in the show."),
            (220.0, 240.0, "Studio microphone and audio acoustics checklist segment four."),
        ]
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "cach1111111", specs_v1)
            t1_id = t1.id

        mdl = _SemanticFakeModel()
        emb_svc = _fake_embedding_service(mdl)
        topic_svc = TopicExtractionService(
            embedding_service=emb_svc,
            bertopic_min_segments=50,
            min_cluster_size=2,
            span_merge_gap_seconds=45.0,
            llm_refine_labels=False,
        )
        llm_calls = [0]

        def _llm(**_kw):
            llm_calls[0] += 1
            return _llm_msg({"summary": f"Synthesis {llm_calls[0]}.", "key_points": []})

        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            span_merge_gap_seconds=45.0,
            tpm_budget=100_000,
            client_override=_make_llm_client(_llm),
        )
        orch = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )

        r1 = orch.process_video("cach1111111")
        assert r1.status == "completed"
        assert r1.reused_cached is False
        assert llm_calls[0] == 1
        assert mdl.calls == 1

        # Unchanged repeat -> full cache hit with zero extra DB runs, encodings, or LLM calls
        r2 = orch.process_video("cach1111111")
        assert r2.status == "completed"
        assert r2.reused_cached is True
        assert r2.processing_run_id == r1.processing_run_id
        assert llm_calls[0] == 1
        assert mdl.calls == 1
        assert r2.topics is not None and r2.topics.reused_cached is True
        assert any(len(t.discussion_spans) == 2 for t in r2.topics.topics)

        # Force reprocess creates new run & summary v2 while keeping historical v1 intact!
        r3 = orch.process_video("cach1111111", force_reprocess=True)
        assert r3.status == "completed"
        assert r3.force_reprocess is True
        assert r3.reused_cached is False
        assert r3.processing_run_id != r1.processing_run_id
        assert r3.summarization is not None and r3.summarization.summary_version == 2
        assert llm_calls[0] == 2

        with SessionLocal() as db:
            assert len(repository.list_transcript_summaries(db, t1_id)) == 2
            video = repository.get_video_by_video_id(db, "cach1111111")
            assert video is not None
            # Transcript version isolation: v2 gets independent processing & zero cross-version cache leakage
            t2, _ = repository.create_transcript_with_segments(
                db,
                video,
                source_type=TranscriptSourceType.UPLOADED_SRT,
                raw_content="Version 2 isolated",
                segments=[
                    {
                        "segment_index": 0,
                        "start_seconds": 0.0,
                        "end_seconds": 25.0,
                        "text": "Audio studio microphone setup in version two episode with sufficient length for summarization.",
                    }
                ],
                language="en",
                timestamp_available=True,
            )
            db.commit()
            t2_id = t2.id

        r_v2 = orch.process_video("cach1111111")
        assert r_v2.status == "completed"
        assert r_v2.transcript_id == t2_id
        assert r_v2.reused_cached is False
        assert llm_calls[0] == 3
        with SessionLocal() as db:
            assert len(repository.list_transcript_summaries(db, t1_id)) == 2
            assert len(repository.list_transcript_summaries(db, t2_id)) == 1
    finally:
        engine.dispose()


def test_unexpected_exception_rollback_stale_run_recovery_and_secret_redaction(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        specs = [
            (0.0, 15.0, "Distributed consensus segment zero."),
            (15.0, 30.0, "Consensus state replication segment one."),
            (30.0, 45.0, "Quorum recovery mechanisms segment two."),
        ]
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "rbk11111111", specs)
            t1_id = t1.id
            # Pre-seed an orphaned stale SUMMARIZING run to test automatic stale recovery
            stale_run = repository.create_transcript_processing_run(
                db,
                t1_id,
                content_hash="old_hash",
                algorithm_version="topic-v1.0",
                config_snapshot={},
            )
            repository.update_transcript_processing_run(
                db, stale_run, status=TranscriptProcessingStatus.SUMMARIZING
            )
            db.commit()
            stale_id = stale_run.id

        emb_svc = _fake_embedding_service()
        topic_svc = TopicExtractionService(embedding_service=emb_svc, min_cluster_size=2, llm_refine_labels=False)

        # Force unexpected crash mid-Stage-4 AFTER writing an uncommitted PodcastTopic flush!
        def _dirty_crash_extract(db_sess, tid, **_kw):
            db_sess.add(
                PodcastTopic(
                    transcript_id=tid,
                    topic_index=99,
                    label="ShouldBeRolledBack",
                    keywords_json="[]",
                    segment_count=0,
                )
            )
            db_sess.flush()
            raise RuntimeError("Unexpected clustering failure with gsk_secret_value_99999")

        topic_svc.extract_topics_for_transcript = _dirty_crash_extract  # type: ignore[method-assign]
        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            tpm_budget=100_000,
            client_override=_make_llm_client(lambda **_kw: _llm_msg({"summary": "Topicless", "key_points": []})),
        )
        orch = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
            continue_on_topic_failure=False,
        )
        res = orch.process_video("rbk11111111")

        assert stale_id in res.recovered_stale_run_ids
        assert res.status == "failed"
        assert res.failure_stage == "clustering"
        assert "gsk_secret" not in (res.error_message or "")
        assert "[REDACTED_KEY]" in (res.error_message or "")

        with SessionLocal() as db:
            recovered_row = repository.get_transcript_processing_run(db, stale_id)
            assert recovered_row is not None
            assert recovered_row.status == TranscriptProcessingStatus.FAILED
            assert recovered_row.completed_at is not None

            # Dirty Stage 4 uncommitted row rolled back while committed Stage 3 embeddings survived!
            from app.models.database_models import TranscriptSegmentEmbedding
            assert len(repository.get_topics_for_transcript(db, t1_id)) == 0
            assert db.query(TranscriptSegmentEmbedding).filter_by(transcript_id=t1_id).count() == 3
    finally:
        engine.dispose()


def test_untimestamped_txt_preserves_null_timestamps_end_to_end(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        specs = [
            (None, None, "Untimed TXT opening paragraph on distributed consensus and raft."),
            (None, None, "Untimed TXT follow up paragraph on consensus leader election."),
            (None, None, "Untimed TXT segment on creator monetization and sponsorship revenue."),
            (None, None, "Untimed TXT closing paragraph on sponsorship growth and creator income."),
        ]
        with SessionLocal() as db:
            _seed_transcript(db, "txt11111111", specs, timestamp_available=False)

        emb_svc = _fake_embedding_service()
        topic_svc = TopicExtractionService(
            embedding_service=emb_svc,
            bertopic_min_segments=50,
            min_cluster_size=2,
            llm_refine_labels=False,
        )
        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            tpm_budget=100_000,
            client_override=_make_llm_client(
                lambda **_kw: _llm_msg(
                    {
                        "summary": "TXT summary with zero fabricated timestamps.",
                        "key_points": [{"point": "Consensus & monetization", "supporting_segment_indices": [0, 2]}],
                    }
                )
            ),
        )
        res = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        ).process_video("txt11111111")

        assert res.status == "completed"
        assert res.topics is not None and res.topics.topic_count == 2
        for topic in res.topics.topics:
            assert topic.start_seconds is None
            assert topic.end_seconds is None
            assert topic.discussion_spans == []
        assert res.summarization is not None
        kp = res.summarization.key_points[0]
        assert kp["start_seconds"] is None
        assert kp["end_seconds"] is None
        assert kp["discussion_spans"] == []
    finally:
        engine.dispose()


def test_concurrent_duplicate_protection_async_nonblocking_cancellation_and_shared_pacer(tmp_path):
    engine, SessionLocal = _make_db(tmp_path, "stage6_concurrent.db")
    try:
        specs = [
            (0.0, 20.0, "Distributed consensus raft logs in concurrent podcast segment zero."),
            (20.0, 40.0, "Consensus quorum state machines in concurrent podcast segment one."),
            (40.0, 60.0, "Audio studio acoustics and microphone clarity segment two."),
        ]
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "con11111111", specs)
            _, t2, _ = _seed_transcript(db, "con22222222", specs)
            t2_id = t2.id

        started_gate = threading.Event()
        release_gate = threading.Event()
        llm_calls = [0]
        calls_lock = threading.Lock()

        def _gated_llm(**_kw):
            with calls_lock:
                llm_calls[0] += 1
            started_gate.set()
            release_gate.wait(timeout=5.0)
            return _llm_msg({"summary": "Concurrent guarded summary.", "key_points": []})

        emb_svc = _fake_embedding_service()
        topic_svc = TopicExtractionService(
            embedding_service=emb_svc, min_cluster_size=2, llm_refine_labels=False
        )
        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            tpm_budget=100_000,
            client_override=_make_llm_client(_gated_llm),
        )
        orch = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )

        # 1) Same transcript: wait_for_active=False rejects overlapping execution; wait_for_active=True serializes & caches
        with ThreadPoolExecutor(max_workers=3) as pool:
            fut1 = pool.submit(orch.process_video, "con11111111")
            assert started_gate.wait(timeout=3.0)

            with pytest.raises(ConcurrentProcessingError):
                orch.process_video("con11111111", wait_for_active=False)

            fut2 = pool.submit(orch.process_video, "con11111111", wait_for_active=True)
            release_gate.set()
            r1 = fut1.result(timeout=5.0)
            r2 = fut2.result(timeout=5.0)

        assert r1.status == "completed"
        assert r2.status == "completed"
        assert r2.reused_cached is True
        assert r2.processing_run_id == r1.processing_run_id
        assert llm_calls[0] == 1  # Zero duplicate LLM work!

        # 2) Async non-blocking execution & cooperative cancellation cleanup
        async def _async_checks():
            # Heartbeat proves event loop is never blocked during synchronous worker sleep
            ticks = [0]
            sleep_ev = threading.Event()

            def _slow_llm(**_kw):
                time.sleep(0.12)
                return _llm_msg({"summary": "Async summary.", "key_points": []})

            async_sum = TranscriptSummarizationService(
                api_key="mock-key",
                tpm_budget=100_000,
                client_override=_make_llm_client(_slow_llm),
            )
            async_orch = TranscriptIntelligenceService(
                embedding_service=emb_svc,
                topic_service=topic_svc,
                summarization_service=async_sum,
                session_factory=SessionLocal,
            )

            async def _heartbeat():
                while not sleep_ev.is_set():
                    ticks[0] += 1
                    await asyncio.sleep(0.015)

            hb_task = asyncio.create_task(_heartbeat())
            try:
                res_async = await async_orch.process_video_async("con22222222")
            finally:
                sleep_ev.set()
                await hb_task

            assert res_async.status == "completed"
            assert ticks[0] >= 3

            # Mid-pipeline cancellation after CLUSTERING leaves DB run FAILED (never COMPLETED)
            cancel_ev = threading.Event()
            orig_extract = topic_svc.extract_topics_for_transcript

            def _cancelling_extract(db_sess, tid, **kw):
                out = orig_extract(db_sess, tid, **kw)
                cancel_ev.set()
                return out

            topic_svc.extract_topics_for_transcript = _cancelling_extract  # type: ignore[method-assign]
            try:
                with pytest.raises(_ProcessingCancelledError):
                    await async_orch.process_transcript_async(
                        t2_id, force_reprocess=True, cancel_event=cancel_ev
                    )
            finally:
                topic_svc.extract_topics_for_transcript = orig_extract  # type: ignore[method-assign]

        asyncio.run(_async_checks())

        with SessionLocal() as db:
            latest_t2_run = repository.get_latest_transcript_processing_run(db, t2_id)
            assert latest_t2_run is not None
            assert latest_t2_run.status == TranscriptProcessingStatus.FAILED
            assert latest_t2_run.completed_at is not None

        # 3) Shared factory + concurrent different transcripts reuse TranscriptSummarizationService & SlidingWindowTPMPacer
        cfg = Settings(llm_api_key="mock-shared-key", summary_tpm_budget=6800)
        s_a = get_shared_summarization_service(cfg)
        s_b = get_shared_summarization_service(cfg)
        assert s_a is s_b
        assert s_a._pacer is s_b._pacer

        pacer_sleeps: list[float] = []
        clock_now = [0.0]
        clock_lock = threading.Lock()

        def _clk():
            with clock_lock:
                return clock_now[0]

        def _slp(sec: float):
            with clock_lock:
                pacer_sleeps.append(sec)
                clock_now[0] += sec

        shared_tpm_sum = TranscriptSummarizationService(
            api_key="mock-key",
            chunk_max_output_tokens=150,
            reduce_max_output_tokens=200,
            tpm_budget=600,
            clock_fn=_clk,
            sleep_fn=_slp,
            client_override=_make_llm_client(
                lambda **_kw: _llm_msg({"summary": "Shared paced summary.", "key_points": []}, 200, 60)
            ),
        )
        shared_orch = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=shared_tpm_sum,
            session_factory=SessionLocal,
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_a = pool.submit(shared_orch.process_video, "con11111111", force_reprocess=True)
            f_b = pool.submit(shared_orch.process_video, "con22222222", force_reprocess=True)
            res_a = f_a.result(timeout=5.0)
            res_b = f_b.result(timeout=5.0)
        assert res_a.status == "completed" and res_b.status == "completed"
        assert len(pacer_sleeps) >= 1  # Shared pacer enforced budget across both concurrent transcripts!
    finally:
        engine.dispose()


def test_end_to_end_real_services_map_reduce_with_temp_db(tmp_path):
    engine, SessionLocal = _make_db(tmp_path, "stage6_e2e.db")
    try:
        # 16 segments spanning 2 interleaved themes -> triggers BERTopic (if >=15) or fallback + Map-Reduce (>=3 chunks)
        specs = []
        for i in range(16):
            if i % 2 == 0:
                txt = (
                    f"Segment {i}: "
                    + " ".join(
                        f"distributed consensus raft quorum protocol detail {j}"
                        for j in range(10)
                    )
                )
            else:
                txt = (
                    f"Segment {i}: "
                    + " ".join(
                        f"audio microphone studio acoustics recording detail {j}"
                        for j in range(10)
                    )
                )
            specs.append((float(i * 40), float(i * 40 + 35), txt))

        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "e2e11111111", specs, timestamp_available=True)

        emb_svc = _fake_embedding_service()
        topic_svc = TopicExtractionService(
            embedding_service=emb_svc,
            bertopic_min_segments=50,  # Exercises real Agglomerative + c-TF-IDF deterministically offline
            min_cluster_size=2,
            small_agglomerative_distance_threshold=0.50,
            span_merge_gap_seconds=60.0,
            llm_refine_labels=False,
        )

        map_reduce_prompts: list[str] = []

        def _e2e_llm(**kw):
            p = kw["messages"][1]["content"]
            map_reduce_prompts.append(p)
            if "Summarize Chunk" in p:
                return _llm_msg(
                    {
                        "chunk_summary": f"Concise Map note #{len(map_reduce_prompts)}.",
                        "key_points": [
                            {"point": "Map key finding", "supporting_segment_indices": [0, 1, 14, 15]}
                        ],
                    },
                    prompt_tokens=200,
                    completion_tokens=45,
                )
            if "Combine these consecutive" in p:
                return _llm_msg(
                    {"chunk_summary": "Combined hierarchical note.", "key_points": []},
                    prompt_tokens=150,
                    completion_tokens=30,
                )
            return _llm_msg(
                {
                    "summary": "Full Map-Reduce episode synthesis uniting consensus and studio acoustics.",
                    "key_points": [
                        {"point": "Distributed consensus deep dive", "supporting_segment_indices": [0, 14]},
                        {"point": "Audio studio microphone craft", "supporting_segment_indices": [1, 15]},
                    ],
                },
                prompt_tokens=220,
                completion_tokens=70,
            )

        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            short_transcript_max_tokens=350,
            chunk_max_input_tokens=750,
            chunk_max_output_tokens=150,
            reduce_max_output_tokens=200,
            span_merge_gap_seconds=60.0,
            tpm_budget=100_000,
            client_override=_make_llm_client(_e2e_llm),
        )
        orch = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )
        res = orch.process_video("e2e11111111")

        assert res.status == "completed"
        assert res.embedding is not None and res.embedding.newly_embedded == 16
        assert res.topics is not None and res.topics.topic_count == 2
        assert res.summarization is not None
        assert res.summarization.token_usage.get("mode") == "map_reduce"
        assert res.summarization.chunks_total >= 3
        assert res.summarization.chunks_completed == res.summarization.chunks_total
        assert all(kp["citation_verified"] for kp in res.summarization.key_points)
    finally:
        engine.dispose()


def test_audit_dirty_session_guard_and_runtime_vs_output_cache_keys(tmp_path):
    from app.services.transcript_intelligence_service import DirtySessionError

    engine, SessionLocal = _make_db(tmp_path, "stage6_audit_dirty_cache.db")
    try:
        specs = [
            (0.0, 20.0, "Distributed consensus raft quorum design podcast episode opening."),
            (20.0, 42.0, "Microphone placement and acoustic dampening in podcast studios."),
            (60.0, 85.0, "Sponsorship economics and monetization benchmarks for creators."),
        ]
        with SessionLocal() as db:
            vid, t1, _ = _seed_transcript(db, "auddc111111", specs)

            # 1) Dirty caller session raises DirtySessionError and neither commits nor rolls back pending changes
            vid.title = "Caller Uncommitted Title Edit"
            emb_svc = _fake_embedding_service()
            topic_svc = TopicExtractionService(embedding_service=emb_svc, min_cluster_size=2, llm_refine_labels=False)
            sum_svc = TranscriptSummarizationService(
                api_key="mock-key",
                tpm_budget=100_000,
                client_override=_make_llm_client(lambda **_kw: _llm_msg({"summary": "Clean.", "key_points": []})),
            )
            orch = TranscriptIntelligenceService(
                embedding_service=emb_svc,
                topic_service=topic_svc,
                summarization_service=sum_svc,
                session_factory=SessionLocal,
            )
            with pytest.raises(DirtySessionError):
                orch.process_video("auddc111111", db=db)
            assert vid in db.dirty
            assert vid.title == "Caller Uncommitted Title Edit"
            with SessionLocal() as fresh:
                row = repository.get_video_by_video_id(fresh, "auddc111111")
                assert row is not None and row.title == "Podcast auddc111111"
            db.rollback()

        # 2) Fast-path cache reuses across timeout_seconds change, invalidates on reasoning_effort / output token change
        llm_calls = [0]

        def _count_llm(**_kw):
            llm_calls[0] += 1
            return _llm_msg({"summary": f"Summary call #{llm_calls[0]}.", "key_points": [{"point": "P0", "supporting_segment_indices": [0]}]})

        sum_low = TranscriptSummarizationService(
            api_key="mock-key",
            reasoning_effort="low",
            chunk_max_output_tokens=900,
            reduce_max_output_tokens=1400,
            timeout_seconds=30.0,
            tpm_budget=100_000,
            client_override=_make_llm_client(_count_llm),
        )
        orch_low = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_low,
            session_factory=SessionLocal,
        )
        r1 = orch_low.process_video("auddc111111")
        assert r1.status == "completed"
        assert llm_calls[0] == 1

        sum_runtime_diff = TranscriptSummarizationService(
            api_key="mock-key",
            reasoning_effort="low",
            chunk_max_output_tokens=900,
            reduce_max_output_tokens=1400,
            timeout_seconds=12.0,
            max_retries=1,
            tpm_budget=120_000,
            client_override=_make_llm_client(_count_llm),
        )
        orch_runtime_diff = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_runtime_diff,
            session_factory=SessionLocal,
        )
        r_cached = orch_runtime_diff.process_video("auddc111111")
        assert r_cached.reused_cached is True
        assert r_cached.processing_run_id == r1.processing_run_id
        assert llm_calls[0] == 1

        sum_med = TranscriptSummarizationService(
            api_key="mock-key",
            reasoning_effort="medium",
            chunk_max_output_tokens=900,
            reduce_max_output_tokens=1400,
            tpm_budget=100_000,
            client_override=_make_llm_client(_count_llm),
        )
        orch_med = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_med,
            session_factory=SessionLocal,
        )
        r_med = orch_med.process_video("auddc111111")
        assert r_med.reused_cached is False
        assert llm_calls[0] == 2

        # 3) Latest PARTIAL run never masked by older COMPLETED run on fast path
        sum_fail = TranscriptSummarizationService(
            api_key="",
            reasoning_effort="medium",
            chunk_max_output_tokens=900,
            reduce_max_output_tokens=1400,
        )
        orch_fail = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_fail,
            session_factory=SessionLocal,
        )
        r_partial = orch_fail.process_video("auddc111111", force_reprocess=True)
        assert r_partial.status == "partial"

        r_after_partial = orch_med.process_video("auddc111111")
        assert r_after_partial.status == "completed"
        assert r_after_partial.processing_run_id > r_partial.processing_run_id
        assert r_after_partial.processing_run_id != r_med.processing_run_id
    finally:
        engine.dispose()


def test_audit_canonical_file_sqlite_lock_across_distinct_engines_and_services(tmp_path):
    db_file = tmp_path / "shared_canonical.db"
    eng_a = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    eng_b = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    try:
        for eng in (eng_a, eng_b):
            @event.listens_for(eng, "connect")
            def _fk(c, _):
                cur = c.cursor()
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()

        Base.metadata.create_all(bind=eng_a)
        SL_A = sessionmaker(bind=eng_a, autoflush=False, autocommit=False, future=True)
        SL_B = sessionmaker(bind=eng_b, autoflush=False, autocommit=False, future=True)

        specs = [
            (0.0, 20.0, "Consensus algorithms and distributed systems design part one."),
            (20.0, 40.0, "Consensus algorithms and fault tolerance protocols part two."),
        ]
        with SL_A() as db:
            _seed_transcript(db, "canon111111", specs)

        entered = threading.Event()
        release = threading.Event()
        calls = [0]

        def _slow_handler(**_kw):
            calls[0] += 1
            entered.set()
            assert release.wait(timeout=5.0)
            return _llm_msg({"summary": "Canonical locked summary.", "key_points": [{"point": "Consensus", "supporting_segment_indices": [0]}]})

        emb_a = _fake_embedding_service()
        emb_b = _fake_embedding_service()
        orch_a = TranscriptIntelligenceService(
            embedding_service=emb_a,
            topic_service=TopicExtractionService(embedding_service=emb_a, min_cluster_size=2, llm_refine_labels=False),
            summarization_service=TranscriptSummarizationService(api_key="mock-key", tpm_budget=100_000, client_override=_make_llm_client(_slow_handler)),
            session_factory=SL_A,
        )
        orch_b = TranscriptIntelligenceService(
            embedding_service=emb_b,
            topic_service=TopicExtractionService(embedding_service=emb_b, min_cluster_size=2, llm_refine_labels=False),
            summarization_service=TranscriptSummarizationService(api_key="mock-key", tpm_budget=100_000, client_override=_make_llm_client(_slow_handler)),
            session_factory=SL_B,
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_a = pool.submit(orch_a.process_video, "canon111111")
            assert entered.wait(timeout=4.0)

            with pytest.raises(ConcurrentProcessingError):
                orch_b.process_video("canon111111", wait_for_active=False)

            f_b = pool.submit(orch_b.process_video, "canon111111", wait_for_active=True)
            time.sleep(0.1)
            release.set()
            res_a = f_a.result(timeout=5.0)
            res_b = f_b.result(timeout=5.0)

        assert res_a.status == "completed"
        assert res_b.status == "completed"
        assert res_b.reused_cached is True
        assert res_b.recovered_stale_run_ids == []
        assert res_b.processing_run_id == res_a.processing_run_id
        assert calls[0] == 1
    finally:
        eng_a.dispose()
        eng_b.dispose()


def test_audit_abandoned_async_worker_retains_lock_and_cleans_up_durably(tmp_path):
    import re

    engine, SessionLocal = _make_db(tmp_path, "stage6_abandoned.db")
    try:
        specs = [
            (float(i * 25), float(i * 25 + 20), f"Segment {i}: " + " ".join(f"cancellation durability phrase {j}" for j in range(18)))
            for i in range(6)
        ]
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "aband111111", specs)
            t1_id = t1.id

        chunk2_entered = threading.Event()
        chunk2_release = threading.Event()
        chunk1_calls = [0]

        def _handler(**kw):
            p = kw["messages"][1]["content"]
            m = re.search(r"Summarize Chunk (\d+) of (\d+)", p)
            if m:
                c_num = int(m.group(1))
                idxs = [int(x) for x in re.findall(r"\[seg=(\d+)\b", p)]
                if c_num == 1:
                    chunk1_calls[0] += 1
                    return _llm_msg({"chunk_summary": "Chunk 1 saved.", "key_points": [{"point": "P1", "supporting_segment_indices": [idxs[0]]}]})
                if c_num == 2:
                    chunk2_entered.set()
                    chunk2_release.wait(timeout=5.0)
                return _llm_msg({"chunk_summary": f"Chunk {c_num} saved.", "key_points": [{"point": f"P{c_num}", "supporting_segment_indices": [idxs[0]]}]})
            return _llm_msg({"summary": "Resumed after abandonment.", "key_points": [{"point": "Final", "supporting_segment_indices": [0, 4]}]})

        emb_svc = _fake_embedding_service()
        topic_svc = TopicExtractionService(embedding_service=emb_svc, min_cluster_size=2, llm_refine_labels=False)
        sum_svc = TranscriptSummarizationService(
            api_key="mock-key",
            short_transcript_max_tokens=250,
            chunk_max_input_tokens=620,
            chunk_max_output_tokens=150,
            reduce_max_output_tokens=200,
            tpm_budget=100_000,
            client_override=_make_llm_client(_handler),
        )
        orch = TranscriptIntelligenceService(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=SessionLocal,
        )

        async def _run_abandoned():
            task = asyncio.create_task(orch.process_video_async("aband111111"))
            while not chunk2_entered.is_set():
                await asyncio.sleep(0.01)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(task, timeout=0.05)

            # While abandoned worker is still exiting, lock MUST still be held!
            with pytest.raises(ConcurrentProcessingError):
                orch.process_video("aband111111", wait_for_active=False)

            chunk2_release.set()

        asyncio.run(_run_abandoned())

        # Blocking follow-up waits until worker finishes cleanup, then resumes cleanly from Chunk 1 checkpoint!
        res_after = orch.process_video("aband111111", wait_for_active=True, active_wait_timeout=5.0)
        assert res_after.status == "completed"
        assert res_after.summarization is not None
        assert res_after.summarization.resumed_from_checkpoint is True
        assert chunk1_calls[0] == 1  # Chunk 1 checkpoint from abandoned run was preserved cleanly!

        with SessionLocal() as db:
            runs = (
                db.query(TranscriptProcessingRun)
                .filter(TranscriptProcessingRun.transcript_id == t1_id)
                .order_by(TranscriptProcessingRun.id.asc())
                .all()
            )
            assert len(runs) == 2
            assert runs[0].status == TranscriptProcessingStatus.FAILED
            assert runs[1].status == TranscriptProcessingStatus.COMPLETED
    finally:
        engine.dispose()
