"""Stage 5 tests: Token-aware Map-Reduce summarization, citations, TPM pacing, caching & checkpoints."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.database import repository
from app.models.database_models import (
    Base,
    TranscriptSourceType,
    TranscriptSummary,
    TranscriptSummaryStatus,
)
from app.services.summarization_service import (
    SlidingWindowTPMPacer,
    TranscriptSummarizationService,
    build_transcript_chunks,
    estimate_token_count,
)
from app.services.youtube_service import VideoMetadata


def _make_db(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'stage5_sum.db'}",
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
    with_topics: bool = False,
):
    meta = VideoMetadata(
        video_id=vid,
        title=f"Podcast {vid}",
        channel_title="PodChannel",
        channel_id="ch_1",
        description="",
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
        if with_topics and len(seg_rows) >= 2:
            repository.replace_topics_for_transcript(
                db,
                t,
                [
                    {
                        "topic_index": 0,
                        "label": "AI Safety & Alignment",
                        "keywords": ["alignment", "safety", "evaluation"],
                        "start_seconds": seg_rows[0].start_seconds,
                        "end_seconds": seg_rows[1].end_seconds,
                    }
                ],
                topic_segment_map={0: [0, 1]},
            )
    else:
        t = repository.create_transcript_version(
            db,
            video,
            source_type=TranscriptSourceType.UPLOADED_TXT,
            raw_content="Empty placeholder",
            timestamp_available=False,
        )
        seg_rows = []
    db.commit()
    return video, t, seg_rows


class _RateLimit429(Exception):
    def __init__(self, msg: str = "Rate limit exceeded", retry_after: str | None = None):
        super().__init__(msg)
        self.status_code = 429
        self.response = SimpleNamespace(headers={"retry-after": retry_after} if retry_after else {})


def _make_llm_client(handler):
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=handler)
        )
    )


def _llm_msg(payload: dict, *, prompt_tokens: int = 100, completion_tokens: int = 40):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
    )


def test_build_transcript_chunks_respects_token_limits_and_splits_oversized_segment_on_sentences(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            long_seg = " ".join(f"Sentence number {i} discusses neural architectures." for i in range(45))
            _, _, segs = _seed_transcript(
                db,
                "chk11111111",
                [
                    (0.0, 20.0, long_seg),
                    (25.0, 40.0, "Short closing segment about audio workflows."),
                ],
            )
            chunks = build_transcript_chunks(segs, timestamp_available=True, max_input_tokens=500)
            assert len(chunks) >= 3
            assert all(ch.estimated_tokens <= 500 for ch in chunks)
            assert chunks[0].segment_indices == [0]
            assert chunks[-1].segment_indices == [1]
    finally:
        engine.dispose()


def test_short_transcript_direct_summarization_with_topics_and_timestamps(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(
                db,
                "sht11111111",
                [
                    (0.0, 12.0, "Welcome back to our deep dive on AI safety and model alignment."),
                    (13.0, 28.0, "We evaluate robustness benchmarks and red teaming workflows today."),
                ],
                timestamp_available=True,
                with_topics=True,
            )

            seen_prompts: list[str] = []

            def _handler(**kwargs):
                seen_prompts.append(kwargs["messages"][1]["content"])
                return _llm_msg(
                    {
                        "summary": "The host introduces AI safety alignment and red teaming benchmarks.",
                        "key_points": [
                            {
                                "point": "Introduction to AI safety alignment",
                                "supporting_segment_indices": [0, 999],  # 999 hallucinated -> dropped!
                            },
                            {
                                "point": "Benchmarks and red teaming coverage",
                                "supporting_segment_indices": [1],
                            },
                        ],
                    }
                )

            svc = TranscriptSummarizationService(
                api_key="mock-key",
                client_override=_make_llm_client(_handler),
            )
            res = svc.summarize_transcript(db, t1.id, include_topics=True)
            db.commit()

            assert res.status == "completed"
            assert res.summary_version == 1
            assert res.token_usage["mode"] == "direct"
            assert "Detected Episode Topics" in seen_prompts[0]
            assert "AI Safety & Alignment" in seen_prompts[0]
            assert "[seg=0 | 00:00-00:12]" in seen_prompts[0]
            # Hallucinated segment index 999 stripped; real timestamps preserved
            assert res.key_points[0]["supporting_segment_indices"] == [0]
            assert res.key_points[0]["start_seconds"] == pytest.approx(0.0)
            assert res.key_points[0]["end_seconds"] == pytest.approx(12.0)
            assert res.key_points[1]["start_seconds"] == pytest.approx(13.0)
            assert res.key_points[1]["end_seconds"] == pytest.approx(28.0)
    finally:
        engine.dispose()


def test_long_transcript_map_reduce_without_topics_and_tpm_pacing(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (
                    float(i * 30),
                    float(i * 30 + 25),
                    f"Segment {i}: " + " ".join(f"detailed podcast commentary phrase {j}" for j in range(25)),
                )
                for i in range(6)
            ]
            _, t1, _ = _seed_transcript(db, "lng11111111", specs, timestamp_available=True)

            # Virtual monotonic clock + sleep recorder verifies TPM pacing triggers cleanly
            clock_now = [0.0]
            sleeps: list[float] = []

            def _fake_clock():
                return clock_now[0]

            def _fake_sleep(secs: float):
                sleeps.append(secs)
                clock_now[0] += secs

            calls: list[str] = []

            def _handler(**kwargs):
                prompt = kwargs["messages"][1]["content"]
                calls.append(prompt)
                if "Summarize Chunk" in prompt:
                    return _llm_msg(
                        {
                            "chunk_summary": f"Concise summary of call {len(calls)}.",
                            "key_points": [
                                {"point": f"Point from call {len(calls)}", "supporting_segment_indices": [0, 1, 2, 3, 4, 5]}
                            ],
                        },
                        prompt_tokens=300,
                        completion_tokens=60,
                    )
                return _llm_msg(
                    {
                        "summary": "Coherent synthesized full podcast episode summary.",
                        "key_points": [
                            {"point": "Synthesized key theme", "supporting_segment_indices": [0, 5]}
                        ],
                    },
                    prompt_tokens=400,
                    completion_tokens=90,
                )

            svc = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=300,
                chunk_max_input_tokens=700,
                chunk_max_output_tokens=150,
                reduce_max_output_tokens=200,
                tpm_budget=1200,
                client_override=_make_llm_client(_handler),
                clock_fn=_fake_clock,
                sleep_fn=_fake_sleep,
            )
            res = svc.summarize_transcript(db, t1.id, include_topics=False)
            db.commit()

            assert res.status == "completed"
            assert res.token_usage["mode"] == "map_reduce"
            assert res.chunks_total >= 3
            assert res.chunks_completed == res.chunks_total
            assert len(calls) == res.chunks_total + 1  # Map chunks + Reduce
            assert all("Detected Episode Topics" not in c for c in calls)
            assert len(sleeps) >= 1  # TPM pacer enforced window waits cleanly
    finally:
        engine.dispose()


def test_untimestamped_transcript_preserves_null_timestamps(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(
                db,
                "unt11111111",
                [
                    (None, None, "First untimestamped segment discussing podcast history."),
                    (None, None, "Second untimestamped segment covering audience Q&A."),
                ],
                timestamp_available=False,
            )
            prompts: list[str] = []

            def _handler(**kwargs):
                prompts.append(kwargs["messages"][1]["content"])
                return _llm_msg(
                    {
                        "summary": "Covers podcast history and audience Q&A.",
                        "key_points": [
                            {"point": "Podcast history", "supporting_segment_indices": [0, 42]},
                        ],
                    }
                )

            svc = TranscriptSummarizationService(
                api_key="mock-key",
                client_override=_make_llm_client(_handler),
            )
            res = svc.summarize_transcript(db, t1.id)
            db.commit()

            assert "DO NOT invent any timestamps" in prompts[0]
            assert res.status == "completed"
            assert res.key_points[0]["supporting_segment_indices"] == [0]
            assert res.key_points[0]["start_seconds"] is None
            assert res.key_points[0]["end_seconds"] is None
    finally:
        engine.dispose()


def test_empty_insufficient_and_unconfigured_api_key_return_unavailable(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            _, t_empty, _ = _seed_transcript(db, "emp11111111", [], timestamp_available=False)
            _, t_short, _ = _seed_transcript(
                db, "sho11111111", [(None, None, "Too short.")], timestamp_available=False
            )
            _, t_valid, _ = _seed_transcript(
                db,
                "nok11111111",
                [(0.0, 10.0, "This segment definitely has well over ten distinct podcast words in total.")],
                timestamp_available=True,
            )

            called = [0]
            svc_with_client = TranscriptSummarizationService(
                api_key="mock-key",
                client_override=_make_llm_client(lambda **kw: called.__setitem__(0, called[0] + 1)),
            )
            r0 = svc_with_client.summarize_transcript(db, t_empty.id)
            r1 = svc_with_client.summarize_transcript(db, t_short.id)
            db.commit()
            assert r0.status == "unavailable"
            assert r1.status == "unavailable"
            assert called[0] == 0

            svc_nokey = TranscriptSummarizationService(api_key=None)
            r_nokey = svc_nokey.summarize_transcript(db, t_valid.id)
            db.commit()
            assert r_nokey.status == "unavailable"
            assert "not configured" in (r_nokey.error_message or "").lower()
    finally:
        engine.dispose()


def test_groq_rate_limit_malformed_json_retries_and_persistent_failure(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(
                db,
                "ret11111111",
                [(0.0, 20.0, "Podcast episode transcript containing more than ten meaningful English words.")],
            )
            sleeps: list[float] = []
            attempt = [0]

            def _flaky_handler(**_kwargs):
                attempt[0] += 1
                if attempt[0] == 1:
                    raise _RateLimit429("Slow down", retry_after="0.25")
                if attempt[0] == 2:
                    # Malformed JSON triggers clean retry
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content="{not valid json"))],
                        usage=None,
                    )
                return _llm_msg({"summary": "Recovered cleanly after retries.", "key_points": []})

            svc_ok = TranscriptSummarizationService(
                api_key="mock-key",
                max_retries=3,
                sleep_fn=lambda s: sleeps.append(s),
                client_override=_make_llm_client(_flaky_handler),
            )
            res = svc_ok.summarize_transcript(db, t1.id)
            db.commit()
            assert res.status == "completed"
            assert res.summary_text == "Recovered cleanly after retries."
            assert len(sleeps) >= 2
            assert sleeps[0] == pytest.approx(0.25)

            # Exhausted retries -> records FAILED with useful error_message
            _, t2, _ = _seed_transcript(
                db,
                "err11111111",
                [(0.0, 20.0, "Another podcast transcript containing more than enough meaningful English words for summarization testing.")],
            )
            svc_fail = TranscriptSummarizationService(
                api_key="mock-key",
                max_retries=1,
                sleep_fn=lambda _s: None,
                client_override=_make_llm_client(lambda **_kw: (_ for _ in ()).throw(_RateLimit429("Quota gone"))),
            )
            res_fail = svc_fail.summarize_transcript(db, t2.id)
            db.commit()
            assert res_fail.status == "failed"
            assert "rate limit" in (res_fail.error_message or "").lower()
            db_row = db.get(TranscriptSummary, res_fail.summary_id)
            assert db_row is not None and db_row.status == TranscriptSummaryStatus.FAILED
    finally:
        engine.dispose()


def test_completed_cache_reuse_and_force_reprocess_preserves_history(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(
                db,
                "his11111111",
                [(0.0, 20.0, "Podcast episode transcript thoroughly discussing machine learning reliability, evaluation benchmarks, and governance.")],
            )
            call_count = [0]

            def _handler(**_kwargs):
                call_count[0] += 1
                return _llm_msg({"summary": f"Summary output v{call_count[0]}.", "key_points": []})

            svc = TranscriptSummarizationService(
                api_key="mock-key",
                client_override=_make_llm_client(_handler),
            )

            r1 = svc.summarize_transcript(db, t1.id)
            db.commit()
            assert r1.summary_version == 1
            assert r1.reused_cached is False
            assert call_count[0] == 1

            # Second call hits completed cache -> 0 new LLM calls
            r2 = svc.summarize_transcript(db, t1.id, force_reprocess=False)
            assert r2.summary_version == 1
            assert r2.reused_cached is True
            assert call_count[0] == 1

            # force_reprocess=True creates v2 while keeping v1 immutable in history!
            r3 = svc.summarize_transcript(db, t1.id, force_reprocess=True)
            db.commit()
            assert r3.summary_version == 2
            assert r3.summary_text == "Summary output v2."
            assert call_count[0] == 2

            history = repository.list_transcript_summaries(db, t1.id)
            assert [(h.summary_version, h.summary_text) for h in history] == [
                (2, "Summary output v2."),
                (1, "Summary output v1."),
            ]
    finally:
        engine.dispose()


def test_interrupted_map_reduce_resumes_from_sqlite_checkpoint(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (
                    float(i * 20),
                    float(i * 20 + 18),
                    f"Segment {i}: " + " ".join(f"checkpoint verification word {j}" for j in range(25)),
                )
                for i in range(6)
            ]
            _, t1, _ = _seed_transcript(db, "res11111111", specs, timestamp_available=True)

            # Fail on 3rd map call (after chunks 0 and 1 persisted!)
            calls_run1 = [0]

            def _fail_on_third(**_kwargs):
                calls_run1[0] += 1
                if calls_run1[0] == 3:
                    raise TimeoutError("Simulated network drop at chunk 2")
                return _llm_msg(
                    {
                        "chunk_summary": f"Chunk note {calls_run1[0]}.",
                        "key_points": [{"point": "Checkpoint point", "supporting_segment_indices": [0, 1, 2, 3, 4, 5]}],
                    }
                )

            svc1 = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=500,
                chunk_max_input_tokens=900,
                tpm_budget=100_000,
                max_retries=0,
                client_override=_make_llm_client(_fail_on_third),
            )
            r_fail = svc1.summarize_transcript(db, t1.id)
            db.commit()
            assert r_fail.status == "failed"
            assert r_fail.chunks_completed == 2

            # Resume without repeating chunks 0 and 1
            calls_run2: list[str] = []

            def _resume_handler(**kwargs):
                prompt = kwargs["messages"][1]["content"]
                calls_run2.append(prompt)
                if "Summarize Chunk" in prompt:
                    return _llm_msg({"chunk_summary": "Remaining chunk note.", "key_points": []})
                return _llm_msg({"summary": "Complete resumed episode summary.", "key_points": []})

            svc2 = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=500,
                chunk_max_input_tokens=900,
                tpm_budget=100_000,
                client_override=_make_llm_client(_resume_handler),
            )
            r_resumed = svc2.summarize_transcript(db, t1.id, force_reprocess=False)
            db.commit()

            assert r_resumed.status == "completed"
            assert r_resumed.resumed_from_checkpoint is True
            assert r_resumed.summary_version == 1  # Resumed on same version cleanly
            assert r_resumed.chunks_completed == r_resumed.chunks_total
            # Only remaining chunks (total - 2) + 1 Reduce call were invoked!
            assert len(calls_run2) == (r_resumed.chunks_total - 2) + 1
            assert not any("Summarize Chunk 1 of" in c or "Summarize Chunk 2 of" in c for c in calls_run2)
    finally:
        engine.dispose()


def test_hierarchical_reduce_compresses_many_chunks(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (
                    float(i * 20),
                    float(i * 20 + 15),
                    f"Segment {i}: " + " ".join(f"section discussion term {j}" for j in range(30)),
                )
                for i in range(8)
            ]
            _, t1, _ = _seed_transcript(db, "hie11111111", specs)

            seen_reduce_calls = [0]

            def _handler(**kwargs):
                prompt = kwargs["messages"][1]["content"]
                if "Summarize Chunk" in prompt:
                    return _llm_msg(
                        {
                            "chunk_summary": " ".join(f"Verbose chunk detail {k}." for k in range(35)),
                            "key_points": [],
                        }
                    )
                seen_reduce_calls[0] += 1
                if "Combine these consecutive section notes" in prompt:
                    return _llm_msg({"chunk_summary": "Compressed section synthesis.", "key_points": []})
                return _llm_msg({"summary": "Final hierarchical summary.", "key_points": []})

            svc = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=500,
                chunk_max_input_tokens=650,
                tpm_budget=100_000,
                sleep_fn=lambda _s: None,
                client_override=_make_llm_client(_handler),
            )
            res = svc.summarize_transcript(db, t1.id)
            db.commit()

            assert res.status == "completed"
            assert res.summary_text == "Final hierarchical summary."
            assert seen_reduce_calls[0] >= 2  # Sub-reduce + final reduce ran
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# Stage 5 Final Safety Audit Tests
# ---------------------------------------------------------------------------


def _audit_seed_topic(
    db,
    *,
    transcript_id: int,
    topic_index: int,
    label: str,
    segs: list,
    keywords: list[str] | None = None,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
):
    from app.models.database_models import PodcastTopic, TopicSegmentLink

    timed = [s for s in segs if s.start_seconds is not None and s.end_seconds is not None]
    s_min = start_seconds if start_seconds is not None else (min(s.start_seconds for s in timed) if timed else None)
    e_max = end_seconds if end_seconds is not None else (max(s.end_seconds for s in timed) if timed else None)
    topic = PodcastTopic(
        transcript_id=transcript_id,
        topic_index=topic_index,
        label=label,
        keywords_json=json.dumps(keywords or [label.lower()]),
        representative_excerpt=segs[0].text[:120] if segs else "",
        start_seconds=s_min,
        end_seconds=e_max,
        segment_count=len(segs),
    )
    db.add(topic)
    db.flush()
    for seg in segs:
        db.add(TopicSegmentLink(topic_id=topic.id, segment_id=seg.id))
    db.flush()
    return topic


def test_audit_unpunctuated_mega_token_and_topic_context_cap(tmp_path):
    from app.models.database_models import TranscriptSegment
    from app.services.summarization_service import (
        _build_topic_context_block,
        build_transcript_chunks,
        estimate_token_count,
    )

    mega_text = "A" * 2400
    seg = TranscriptSegment(
        transcript_id=1,
        segment_index=0,
        start_seconds=5.0,
        end_seconds=35.0,
        text=mega_text,
    )
    chunks = build_transcript_chunks(
        [seg],
        timestamp_available=True,
        max_input_tokens=600,
    )
    assert len(chunks) >= 4
    reconstructed = ""
    for c in chunks:
        assert c.segment_indices == [0]
        assert c.estimated_tokens <= 250
        assert "[seg=0 | 00:05-00:35]" in c.prompt_text
        body = c.prompt_text.split("] ", 1)[1]
        reconstructed += body
    assert reconstructed == mega_text

    # Topic context hard-capped well within budget even with many verbose topics
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            _, t1, segs = _seed_transcript(
                db,
                "audtop11111",
                [(float(i * 60), float(i * 60 + 20), f"Topic seed segment {i}.") for i in range(6)],
            )
            topics = [
                _audit_seed_topic(
                    db,
                    transcript_id=t1.id,
                    topic_index=i,
                    label=f"Detailed Topic Number {i} With Extensive Explanatory Title",
                    segs=[segs[i % len(segs)]],
                    keywords=[f"keyword_{i}_{j}" for j in range(5)],
                )
                for i in range(15)
            ]
            ctx = _build_topic_context_block(
                db,
                topics,
                timestamp_available=True,
                span_merge_gap_seconds=90.0,
                max_tokens=150,
            )
            assert ctx
            assert estimate_token_count(ctx) <= 150
    finally:
        engine.dispose()


def test_audit_summary_cache_invalidation_matrix(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (0.0, 20.0, "Host opens with machine learning infrastructure notes."),
                (20.0, 45.0, "Discussion covers latency, batching, and quantization."),
                (200.0, 230.0, "Second block discusses GPU memory and caching tradeoffs."),
            ]
            _, t1, segs = _seed_transcript(db, "audcache111", specs)

            llm_calls = [0]

            def _handler(**_kwargs):
                llm_calls[0] += 1
                return _llm_msg(
                    {
                        "summary": f"Summary run #{llm_calls[0]}.",
                        "key_points": [{"point": "Key insight", "supporting_segment_indices": [0, 2]}],
                    }
                )

            svc = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=3000,
                chunk_max_input_tokens=2000,
                tpm_budget=100_000,
                client_override=_make_llm_client(_handler),
            )

            # 1) include_topics=True BEFORE topics exist
            r1 = svc.summarize_transcript(db, t1.id, include_topics=True)
            db.commit()
            assert r1.summary_version == 1
            assert r1.reused_cached is False

            # Same inputs -> hits cache cleanly
            r1_cached = svc.summarize_transcript(db, t1.id, include_topics=True)
            assert r1_cached.summary_version == 1
            assert r1_cached.reused_cached is True
            assert llm_calls[0] == 1

            # 2) Seed topic -> include_topics=True MUST NOT reuse topic-less v1
            topic = _audit_seed_topic(
                db,
                transcript_id=t1.id,
                topic_index=0,
                label="Quantization & Caching",
                segs=[segs[0], segs[2]],
            )
            r2 = svc.summarize_transcript(db, t1.id, include_topics=True)
            db.commit()
            assert r2.summary_version == 2
            assert r2.reused_cached is False
            assert llm_calls[0] == 2

            # 3) include_topics=False MUST NOT reuse include_topics=True v2
            r3 = svc.summarize_transcript(db, t1.id, include_topics=False)
            db.commit()
            assert r3.summary_version == 3
            assert r3.reused_cached is False
            assert llm_calls[0] == 3

            # 4) Regenerate/rename topic -> include_topics=True creates v4
            topic.label = "Updated Infrastructure Topic"
            db.flush()
            r4 = svc.summarize_transcript(db, t1.id, include_topics=True)
            db.commit()
            assert r4.summary_version == 4
            assert r4.reused_cached is False
            assert llm_calls[0] == 4

            # 5) Changed chunk_max_input_tokens -> creates v5 instead of hitting cache
            svc_other_cfg = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=3000,
                chunk_max_input_tokens=1500,
                tpm_budget=100_000,
                client_override=_make_llm_client(_handler),
            )
            r5 = svc_other_cfg.summarize_transcript(db, t1.id, include_topics=True)
            db.commit()
            assert r5.summary_version == 5
            assert r5.reused_cached is False
            assert llm_calls[0] == 5
    finally:
        engine.dispose()


def test_audit_checkpoint_invalidation_and_corrupted_json_recovery(tmp_path):
    from app.database import repository
    from app.models.database_models import TranscriptSummaryStatus

    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (
                    float(i * 30),
                    float(i * 30 + 25),
                    f"Segment {i}: " + " ".join(f"checkpoint layout token {j}" for j in range(25)),
                )
                for i in range(6)
            ]
            _, t1, segs = _seed_transcript(db, "audckpt1111", specs)

            run1_calls = [0]

            def _fail_at_chunk_2(**_kwargs):
                run1_calls[0] += 1
                if run1_calls[0] == 3:
                    raise TimeoutError("Drop at chunk 2")
                return _llm_msg({"chunk_summary": f"Chunk {run1_calls[0]} ok.", "key_points": []})

            svc1 = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=400,
                chunk_max_input_tokens=900,
                tpm_budget=100_000,
                max_retries=0,
                client_override=_make_llm_client(_fail_at_chunk_2),
            )
            r_fail = svc1.summarize_transcript(db, t1.id, include_topics=False)
            db.commit()
            assert r_fail.status == "failed"
            assert r_fail.summary_version == 1
            assert r_fail.chunks_completed == 2

            # Case A: Resume with DIFFERENT chunk_max_input_tokens -> starts v2 cleanly, keeps v1 history
            run2_calls: list[str] = []

            def _ok_handler(**kwargs):
                p = kwargs["messages"][1]["content"]
                run2_calls.append(p)
                if "Summarize Chunk" in p:
                    return _llm_msg({"chunk_summary": "Fresh note.", "key_points": []})
                if "Combine these consecutive" in p:
                    return _llm_msg({"chunk_summary": "Sub note.", "key_points": []})
                return _llm_msg({"summary": "Done fresh.", "key_points": []})

            svc_diff = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=400,
                chunk_max_input_tokens=800,
                tpm_budget=100_000,
                client_override=_make_llm_client(_ok_handler),
            )
            r_diff = svc_diff.summarize_transcript(db, t1.id, include_topics=False)
            db.commit()
            assert r_diff.status == "completed"
            assert r_diff.resumed_from_checkpoint is False
            assert r_diff.summary_version == 2
            assert len(run2_calls) == r_diff.chunks_total + 1

            # Case B: Corrupt chunk_summaries_json on an IN_PROGRESS checkpoint -> rejected cleanly
            real_hash = repository.list_transcript_summaries(db, t1.id)[0].content_hash
            bad_row = repository.create_transcript_summary_record(
                db,
                transcript_id=t1.id,
                content_hash=real_hash,
                model_name="openai/gpt-oss-120b",
                prompt_version="v1",
                status=TranscriptSummaryStatus.IN_PROGRESS,
                chunk_summaries=[{"bad_key": "missing_fields"}],
                token_usage={"input_signature": "force-mismatch"},
            )
            bad_row.chunk_summaries_json = "{not-valid-json"
            db.flush()

            _audit_seed_topic(db, transcript_id=t1.id, topic_index=0, label="New Topic", segs=[segs[0]])
            r_clean = svc1.__class__(
                api_key="mock-key",
                short_transcript_max_tokens=400,
                chunk_max_input_tokens=900,
                tpm_budget=100_000,
                client_override=_make_llm_client(_ok_handler),
            ).summarize_transcript(db, t1.id, include_topics=True)
            db.commit()
            assert r_clean.status == "completed"
            assert r_clean.resumed_from_checkpoint is False
            assert r_clean.summary_version == 4
    finally:
        engine.dispose()


def test_audit_hierarchical_reduce_non_shrinking_fails_cleanly_bounded(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (
                    float(i * 20),
                    float(i * 20 + 15),
                    f"Segment {i}: " + " ".join(f"non shrinking input word {j}" for j in range(30)),
                )
                for i in range(6)
            ]
            _, t1, _ = _seed_transcript(db, "audnonshr11", specs)

            reduce_calls = [0]

            def _bloated_reduce(**kwargs):
                p = kwargs["messages"][1]["content"]
                if "Summarize Chunk" in p:
                    return _llm_msg(
                        {
                            "chunk_summary": " ".join(f"Verbose map detail word {k}." for k in range(45)),
                            "key_points": [],
                        }
                    )
                reduce_calls[0] += 1
                # Always returns inflated output strictly exceeding budget (non-shrinking!)
                return _llm_msg(
                    {
                        "chunk_summary": " ".join(f"Bloated non shrinking reduce output {k}." for k in range(65)),
                        "key_points": [],
                    }
                )

            svc = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=400,
                chunk_max_input_tokens=650,
                tpm_budget=100_000,
                client_override=_make_llm_client(_bloated_reduce),
            )
            res = svc.summarize_transcript(db, t1.id, include_topics=False, fail_on_error=False)
            db.commit()

            assert res.status == "failed"
            assert res.error_message is not None
            assert "token budget" in res.error_message.lower() or "compress" in res.error_message.lower()
            assert 1 <= reduce_calls[0] <= 20  # Bounded termination, no runaway loop
    finally:
        engine.dispose()


def test_audit_tpm_pacer_rejects_oversized_shares_instance_and_clamps_retry_after(tmp_path):
    import types
    from app.services.summarization_service import SlidingWindowTPMPacer
    from app.core.exceptions import LLMRequestError

    # 1) Single request exceeding tpm_budget raises LLMRequestError instead of silently clamping
    pacer = SlidingWindowTPMPacer(tpm_budget=500, sleep_fn=lambda _s: None)
    with pytest.raises(LLMRequestError, match="TPM budget"):
        pacer.acquire(501)

    # 2) Shared pacer on service instance + bounded Retry-After sleep cap (<= 60s)
    sleeps: list[float] = []
    clock_now = [0.0]

    def _clock():
        return clock_now[0]

    def _sleep(sec: float):
        sleeps.append(sec)
        clock_now[0] += sec

    attempt = [0]

    class _RateLimitErr(Exception):
        status_code = 429

        def __init__(self):
            super().__init__("Too many requests")
            self.response = types.SimpleNamespace(headers={"retry-after": "999999"})

    def _handler(**_kwargs):
        attempt[0] += 1
        if attempt[0] == 1:
            raise _RateLimitErr()
        return _llm_msg(
            {"summary": "Recovered cleanly.", "key_points": [{"point": "P1", "supporting_segment_indices": [0]}]},
            prompt_tokens=200,
            completion_tokens=50,
        )

    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(
                db,
                "audtpm11111",
                [(0.0, 15.0, "Host speaks in detail on reliable sliding-window TPM pacing, backoff handling, and retry clamps.")],
            )
            svc = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=3000,
                chunk_max_input_tokens=2000,
                chunk_max_output_tokens=100,
                reduce_max_output_tokens=100,
                tpm_budget=500,
                max_retries=2,
                clock_fn=_clock,
                sleep_fn=_sleep,
                client_override=_make_llm_client(_handler),
            )
            pacer_ref = svc._pacer
            r1 = svc.summarize_transcript(db, t1.id, include_topics=False)
            assert r1.status == "completed"
            assert any(s == 60.0 for s in sleeps), f"Expected 60s clamp, got {sleeps}"
            assert all(s <= 60.1 for s in sleeps)

            # Second call shares the same pacer instance and triggers TPM pacing wait (<= 60.1s)
            sleeps.clear()
            r2 = svc.summarize_transcript(db, t1.id, force_reprocess=True, include_topics=False)
            assert r2.status == "completed"
            assert svc._pacer is pacer_ref
            assert any(0.0 < s <= 60.1 for s in sleeps), f"Expected shared TPM wait, got {sleeps}"
    finally:
        engine.dispose()


def test_audit_mixed_timestamps_citation_verified_and_discussion_spans(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (0.0, 15.0, "Opening timed segment zero."),
                (None, None, "Untimed middle segment one without timestamps."),
                (40.0, 55.0, "Third segment twenty five seconds later."),
                (300.0, 320.0, "Late segment three hundred seconds in."),
            ]
            _, t1, _ = _seed_transcript(db, "audspan1111", specs, timestamp_available=True)

            def _handler(**_kwargs):
                return _llm_msg(
                    {
                        "summary": "Mixed timestamp verification.",
                        "key_points": [
                            {
                                "point": "Non-contiguous cited segments with junk filtered",
                                "supporting_segment_indices": [3, 0, True, "bad", 999, 2],
                            },
                            {
                                "point": "Point grounded only in untimed segment",
                                "supporting_segment_indices": [1],
                            },
                            {
                                "point": "Point with only invalid citations",
                                "supporting_segment_indices": [999, False],
                            },
                        ],
                    }
                )

            svc = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=3000,
                chunk_max_input_tokens=2000,
                span_merge_gap_seconds=10.0,
                tpm_budget=100_000,
                client_override=_make_llm_client(_handler),
            )
            res = svc.summarize_transcript(db, t1.id, include_topics=False)
            assert res.status == "completed"
            kp0, kp1, kp2 = res.key_points

            assert kp0["supporting_segment_indices"] == [3, 0, 2]
            assert kp0["citation_verified"] is True
            assert kp0["start_seconds"] == 0.0
            assert kp0["end_seconds"] == 320.0
            assert len(kp0["discussion_spans"]) == 3
            assert kp0["discussion_spans"][0]["segment_indices"] == [0]
            assert kp0["discussion_spans"][1]["segment_indices"] == [2]
            assert kp0["discussion_spans"][2]["segment_indices"] == [3]

            # Untimed segment never fabricates timestamps
            assert kp1["supporting_segment_indices"] == [1]
            assert kp1["citation_verified"] is True
            assert kp1["start_seconds"] is None
            assert kp1["end_seconds"] is None
            assert kp1["discussion_spans"] == []

            # Empty verified citations flagged explicitly as unverified
            assert kp2["supporting_segment_indices"] == []
            assert kp2["citation_verified"] is False
            assert kp2["start_seconds"] is None
            assert kp2["end_seconds"] is None
    finally:
        engine.dispose()


def test_audit_stage4_topic_discussion_spans_in_prompt(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (0.0, 20.0, "First mention of distributed consensus early in episode."),
                (50.0, 80.0, "Unrelated tangent one."),
                (100.0, 140.0, "Unrelated tangent two."),
                (200.0, 240.0, "Unrelated sponsor read."),
                (300.0, 350.0, "Unrelated Q and A."),
                (480.0, 500.0, "Return to distributed consensus near episode end."),
            ]
            _, t1, segs = _seed_transcript(db, "audst411111", specs, timestamp_available=True)

            # PodcastTopic intentionally has broad start=0, end=500, while ONLY seg 0 & seg 5 are linked!
            _audit_seed_topic(
                db,
                transcript_id=t1.id,
                topic_index=0,
                label="Distributed Consensus",
                segs=[segs[0], segs[5]],
                keywords=["consensus", "raft", "quorum"],
                start_seconds=0.0,
                end_seconds=500.0,
            )

            seen_prompts: list[str] = []

            def _handler(**kwargs):
                seen_prompts.append(kwargs["messages"][1]["content"])
                return _llm_msg(
                    {
                        "summary": "Revisited consensus at start and end.",
                        "key_points": [{"point": "Consensus", "supporting_segment_indices": [0, 5]}],
                    }
                )

            svc = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=3000,
                chunk_max_input_tokens=2000,
                span_merge_gap_seconds=45.0,
                tpm_budget=100_000,
                client_override=_make_llm_client(_handler),
            )
            res = svc.summarize_transcript(db, t1.id, include_topics=True)
            assert res.status == "completed"
            assert len(seen_prompts) == 1
            assert "[spans: 00:00-00:20, 08:00-08:20]" in seen_prompts[0]
            assert "00:00-08:20" not in seen_prompts[0]
    finally:
        engine.dispose()


def test_audit_reasoning_effort_budget_reservation_and_http400_handling(tmp_path):
    from app.config import Settings
    from app.core.exceptions import LLMRequestError

    # Reasoning effort validation on Settings & Service
    assert Settings(summary_reasoning_effort="").summary_reasoning_effort is None
    assert Settings(summary_reasoning_effort="HIGH").summary_reasoning_effort == "high"
    with pytest.raises(ValueError):
        Settings(summary_reasoning_effort="invalid-tier")
    with pytest.raises(ValueError):
        TranscriptSummarizationService(api_key="mock-key", reasoning_effort="extreme")

    # Effective chunk input budget automatically reserves completion + TPM headroom
    svc_budget = TranscriptSummarizationService(
        api_key="mock-key",
        chunk_max_input_tokens=3000,
        chunk_max_output_tokens=900,
        reduce_max_output_tokens=1400,
        tpm_budget=2500,
        client_override=_make_llm_client(lambda **_kw: _llm_msg({"summary": "ok", "key_points": []})),
    )
    assert svc_budget._effective_chunk_input_tokens() == 2500 - 1400 - 32

    engine, SessionLocal = _make_db(tmp_path, "reasoning.db") if "name" in _make_db.__code__.co_varnames else _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            _, t_oss, _ = _seed_transcript(
                db,
                "audre111111",
                [(0.0, 20.0, "Deep technical podcast discussion on distributed consensus protocols and fault recovery.")],
            )
            seen_kwargs: list[dict] = []

            class _JsonTrunc400(Exception):
                status_code = 400

                def __init__(self):
                    super().__init__(
                        "Error code: 400 - {'error': {'message': 'Failed to generate JSON: "
                        "max completion tokens reached before generating a valid document', "
                        "'code': 'json_validate_failed'}}"
                    )

            class _BadRequest400(Exception):
                status_code = 400

                def __init__(self):
                    super().__init__("Error code: 400 - {'error': {'code': 'model_decommissioned'}}")

            class _Auth401(Exception):
                status_code = 401

                def __init__(self):
                    super().__init__("Invalid API key gsk_secret_value_should_never_leak")

            # 1) Reasoning model gets reasoning_effort='low' and performs single bounded retry on json_validate_failed
            attempts = [0]

            def _trunc_then_ok(**kw):
                attempts[0] += 1
                seen_kwargs.append(dict(kw))
                if attempts[0] == 1:
                    raise _JsonTrunc400()
                return _llm_msg(
                    {"summary": "Recovered after truncation expansion.", "key_points": [{"point": "Consensus", "supporting_segment_indices": [0]}]}
                )

            svc_oss = TranscriptSummarizationService(
                api_key="mock-key",
                model="openai/gpt-oss-120b",
                reasoning_effort="low",
                chunk_max_output_tokens=900,
                reduce_max_output_tokens=1400,
                tpm_budget=6800,
                max_retries=2,
                sleep_fn=lambda _s: None,
                client_override=_make_llm_client(_trunc_then_ok),
            )
            r1 = svc_oss.summarize_transcript(db, t_oss.id, include_topics=False)
            assert r1.status == "completed"
            assert attempts[0] == 2
            assert seen_kwargs[0]["reasoning_effort"] == "low"
            assert seen_kwargs[0]["max_completion_tokens"] == 1400
            assert seen_kwargs[1]["max_completion_tokens"] > seen_kwargs[0]["max_completion_tokens"]

            # 2) Non-reasoning model omits reasoning_effort
            non_reason_kw: list[dict] = []
            svc_4o = TranscriptSummarizationService(
                api_key="mock-key",
                model="gpt-4o-mini",
                reasoning_effort="low",
                tpm_budget=6800,
                client_override=_make_llm_client(
                    lambda **kw: (non_reason_kw.append(dict(kw)), _llm_msg({"summary": "4o-mini ok", "key_points": []}))[1]
                ),
            )
            r2 = svc_4o.summarize_transcript(db, t_oss.id, force_reprocess=True, include_topics=False)
            assert r2.status == "completed"
            assert "reasoning_effort" not in non_reason_kw[0]

            # 3) Non-truncation 400 and 401 fail immediately with zero retries
            bad_calls = [0]
            svc_bad = TranscriptSummarizationService(
                api_key="mock-key",
                max_retries=3,
                tpm_budget=6800,
                sleep_fn=lambda _s: None,
                client_override=_make_llm_client(lambda **_kw: (bad_calls.__setitem__(0, bad_calls[0] + 1), (_ for _ in ()).throw(_BadRequest400()))),
            )
            with pytest.raises(LLMRequestError):
                svc_bad.summarize_transcript(db, t_oss.id, force_reprocess=True, include_topics=False, fail_on_error=True)
            assert bad_calls[0] == 1

            auth_calls = [0]
            svc_auth = TranscriptSummarizationService(
                api_key="mock-key",
                max_retries=3,
                tpm_budget=6800,
                sleep_fn=lambda _s: None,
                client_override=_make_llm_client(lambda **_kw: (auth_calls.__setitem__(0, auth_calls[0] + 1), (_ for _ in ()).throw(_Auth401()))),
            )
            r_auth = svc_auth.summarize_transcript(db, t_oss.id, force_reprocess=True, include_topics=False)
            assert r_auth.status == "failed"
            assert auth_calls[0] == 1
    finally:
        engine.dispose()


def test_audit_durable_map_checkpoints_separate_session_and_subprocess_crash_recovery(tmp_path):
    import re
    import subprocess
    import sys

    engine, SessionLocal = _make_db(tmp_path)
    try:
        specs = [
            (
                float(i * 30),
                float(i * 30 + 25),
                f"Segment {i}: " + " ".join(f"architecture checkpoint detail word {j}" for j in range(18)),
            )
            for i in range(6)
        ]
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "dur11111111", specs, timestamp_available=True)
            t1_id = t1.id

        # 1) Separate independent session observes Chunks 0 and 1 ALREADY committed mid-run before Chunk 2 completes
        observed_mid_run: list[tuple[str, int]] = []

        def _mid_run_spy(**kw):
            prompt = kw["messages"][1]["content"]
            m = re.search(r"Summarize Chunk (\d+) of (\d+)", prompt)
            if m:
                c_num = int(m.group(1))
                if c_num == 3:
                    with SessionLocal() as obs_db:
                        latest = (
                            obs_db.query(TranscriptSummary)
                            .filter(TranscriptSummary.transcript_id == t1_id)
                            .order_by(TranscriptSummary.id.desc())
                            .first()
                        )
                        assert latest is not None
                        observed_mid_run.append((latest.status.value, len(json.loads(latest.chunk_summaries_json or "[]"))))
                idx_nums = [int(x) for x in re.findall(r"\[seg=(\d+)\b", prompt)]
                return _llm_msg(
                    {
                        "chunk_summary": f"Chunk {c_num} durable summary.",
                        "key_points": [{"point": f"Point {c_num}", "supporting_segment_indices": [idx_nums[0]]}],
                    },
                    prompt_tokens=150,
                    completion_tokens=40,
                )
            return _llm_msg(
                {
                    "summary": "Merged durable podcast synthesis.",
                    "key_points": [{"point": "Merged point", "supporting_segment_indices": [0, 4]}],
                },
                prompt_tokens=200,
                completion_tokens=60,
            )

        svc = TranscriptSummarizationService(
            api_key="mock-key",
            short_transcript_max_tokens=250,
            chunk_max_input_tokens=620,
            chunk_max_output_tokens=150,
            reduce_max_output_tokens=200,
            tpm_budget=100_000,
            client_override=_make_llm_client(_mid_run_spy),
        )
        r1 = svc.summarize_transcript(None, t1_id, session_factory=SessionLocal, include_topics=False)
        assert r1.status == "completed"
        assert observed_mid_run == [("in_progress", 2)]

        # 2) Real subprocess termination (os._exit) after Chunk 2 preserves committed checkpoints on disk
        sub_db_path = tmp_path / "subproc_ckpt.db"
        sub_code = f"""
import json, re, os
from types import SimpleNamespace
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from app.models.database_models import Base
from app.services.summarization_service import TranscriptSummarizationService
from tests.test_summarization_service import _seed_transcript, _make_llm_client, _llm_msg

eng = create_engine("sqlite:///{sub_db_path.as_posix()}", connect_args={{"check_same_thread": False}})
@event.listens_for(eng, "connect")
def _fk(c, _):
    cur = c.cursor(); cur.execute("PRAGMA foreign_keys=ON"); cur.close()
Base.metadata.create_all(bind=eng)
SL = sessionmaker(bind=eng, autoflush=False, autocommit=False, future=True)
specs = [
    (float(i * 30), float(i * 30 + 25), f"Segment {{i}}: " + " ".join(f"durable recovery phrase {{j}}" for j in range(18)))
    for i in range(6)
]
with SL() as db:
    _, t, _ = _seed_transcript(db, "sub11111111", specs, timestamp_available=True)
    tid = t.id

def _handler(**kw):
    p = kw["messages"][1]["content"]
    m = re.search(r"Summarize Chunk (\\d+) of (\\d+)", p)
    c_num = int(m.group(1))
    if c_num == 3:
        os._exit(2)
    idxs = [int(x) for x in re.findall(r"\\[seg=(\\d+)\\b", p)]
    return _llm_msg({{"chunk_summary": f"Child chunk {{c_num}}", "key_points": [{{"point": f"Child pt {{c_num}}", "supporting_segment_indices": [idxs[0]]}}]}}, prompt_tokens=150, completion_tokens=40)

svc = TranscriptSummarizationService(
    api_key="mock-key",
    short_transcript_max_tokens=250,
    chunk_max_input_tokens=620,
    chunk_max_output_tokens=150,
    reduce_max_output_tokens=200,
    tpm_budget=100_000,
    client_override=_make_llm_client(_handler),
)
svc.summarize_transcript(None, tid, session_factory=SL, include_topics=False)
"""
        proc = subprocess.run(
            [sys.executable, "-c", sub_code],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        assert proc.returncode == 2, f"Unexpected child status: {proc.returncode} {proc.stderr}"

        eng2 = create_engine(f"sqlite:///{sub_db_path.as_posix()}", connect_args={"check_same_thread": False})
        try:
            from app.models.database_models import Transcript

            SL2 = sessionmaker(bind=eng2, autoflush=False, autocommit=False, future=True)
            with SL2() as check_db:
                t_sub = check_db.query(Transcript).order_by(Transcript.id.desc()).first()
                assert t_sub is not None
                row_mid = (
                    check_db.query(TranscriptSummary)
                    .filter(TranscriptSummary.transcript_id == t_sub.id)
                    .order_by(TranscriptSummary.id.desc())
                    .first()
                )
                assert row_mid is not None
                assert row_mid.status == TranscriptSummaryStatus.IN_PROGRESS
                assert len(json.loads(row_mid.chunk_summaries_json or "[]")) == 2
                sub_tid = t_sub.id

            resumed_prompts: list[str] = []

            def _resume_handler(**kw):
                p = kw["messages"][1]["content"]
                resumed_prompts.append(p)
                m = re.search(r"Summarize Chunk (\d+) of (\d+)", p)
                if m:
                    idxs = [int(x) for x in re.findall(r"\[seg=(\d+)\b", p)]
                    return _llm_msg(
                        {"chunk_summary": f"Parent chunk {m.group(1)}", "key_points": [{"point": "Parent pt", "supporting_segment_indices": [idxs[0]]}]},
                        prompt_tokens=150,
                        completion_tokens=40,
                    )
                return _llm_msg(
                    {"summary": "Completed after child crash.", "key_points": [{"point": "Recovered", "supporting_segment_indices": [0, 4]}]},
                    prompt_tokens=200,
                    completion_tokens=60,
                )

            svc2 = TranscriptSummarizationService(
                api_key="mock-key",
                short_transcript_max_tokens=250,
                chunk_max_input_tokens=620,
                chunk_max_output_tokens=150,
                reduce_max_output_tokens=200,
                tpm_budget=100_000,
                client_override=_make_llm_client(_resume_handler),
            )
            r_resumed = svc2.summarize_transcript(None, sub_tid, session_factory=SL2, include_topics=False, fail_on_error=True)
            assert r_resumed.status == "completed"
            assert r_resumed.resumed_from_checkpoint is True
            assert not any("Summarize Chunk 1 of " in p or "Summarize Chunk 2 of " in p for p in resumed_prompts)
            assert any("Summarize Chunk 3 of " in p for p in resumed_prompts)
        finally:
            eng2.dispose()
    finally:
        engine.dispose()


def test_audit_strict_provenance_matrix_and_runtime_vs_output_cache_keys(tmp_path):
    import re
    from app.services.summarization_service import _PROVENANCE_VALIDATION_VERSION

    engine, SessionLocal = _make_db(tmp_path)
    try:
        specs = [
            (float(i * 30), float(i * 30 + 20), f"Segment {i}: " + " ".join(f"provenance token item {j}" for j in range(18)))
            for i in range(6)
        ]
        with SessionLocal() as db:
            _, t1, _ = _seed_transcript(db, "prv11111111", specs, timestamp_available=True)
            t1_id = t1.id

        # 1) Map strips out-of-chunk indices & non-int/bool/float/str IDs; mixed valid+invalid retains valid only
        def _prov_handler(**kw):
            p = kw["messages"][1]["content"]
            m = re.search(r"Summarize Chunk (\d+) of (\d+)", p)
            if m:
                c_num = int(m.group(1))
                chunk_idxs = sorted({int(x) for x in re.findall(r"\[seg=(\d+)\b", p)})
                if c_num == 1:
                    # Valid index in chunk + bool + float + str + valid global index from another chunk!
                    other = 5 if 5 not in chunk_idxs else 0
                    return _llm_msg(
                        {
                            "chunk_summary": "Chunk 1 note.",
                            "key_points": [
                                {"point": "Mixed provenance", "supporting_segment_indices": [chunk_idxs[0], other, True, False, 1.0, str(chunk_idxs[0])]},
                                {"point": "Bool only", "supporting_segment_indices": [True, False]},
                            ],
                        }
                    )
                if c_num == 2:
                    # Chunk-local [0] confusion when chunk holds higher indices!
                    bad_local = [0] if 0 not in chunk_idxs else [99]
                    return _llm_msg(
                        {
                            "chunk_summary": "Chunk 2 note.",
                            "key_points": [{"point": "Local index error", "supporting_segment_indices": bad_local}],
                        }
                    )
                return _llm_msg(
                    {"chunk_summary": f"Chunk {c_num} note.", "key_points": [{"point": f"Chunk {c_num}", "supporting_segment_indices": [chunk_idxs[0]]}]}
                )
            # Final Reduce returns hallucinated 99 + bool + valid segment from chunk 0
            return _llm_msg(
                {
                    "summary": "Strictly validated provenance summary.",
                    "key_points": [
                        {"point": "Valid + bad", "supporting_segment_indices": [0, 99, True, 0.0, "0"]},
                        {"point": "Only hallucinated", "supporting_segment_indices": [99, False]},
                    ],
                }
            )

        svc = TranscriptSummarizationService(
            api_key="mock-key",
            short_transcript_max_tokens=250,
            chunk_max_input_tokens=620,
            chunk_max_output_tokens=150,
            reduce_max_output_tokens=200,
            tpm_budget=100_000,
            client_override=_make_llm_client(_prov_handler),
        )
        res = svc.summarize_transcript(None, t1_id, session_factory=SessionLocal, include_topics=False)
        assert res.status == "completed"
        assert res.key_points[0]["supporting_segment_indices"] == [0]
        assert res.key_points[0]["citation_verified"] is True
        assert res.key_points[1]["supporting_segment_indices"] == []
        assert res.key_points[1]["citation_verified"] is False

        # Verify persisted Chunk 0..2 notes had out-of-chunk and bool IDs stripped at Map time
        with SessionLocal() as db:
            s_row = (
                db.query(TranscriptSummary)
                .filter(TranscriptSummary.transcript_id == t1_id)
                .order_by(TranscriptSummary.id.desc())
                .first()
            )
            assert s_row is not None
            saved_chunks = json.loads(s_row.chunk_summaries_json or "[]")
            c1 = saved_chunks[0]
            assert c1["key_points"][0]["supporting_segment_indices"] == [c1["segment_indices"][0]]
            assert c1["key_points"][1]["supporting_segment_indices"] == []
            assert c1["key_points"][1]["citation_verified"] is False
            c2 = saved_chunks[1]
            assert c2["key_points"][0]["supporting_segment_indices"] == []
            assert c2["key_points"][0]["citation_verified"] is False

            # Legacy pre-audit checkpoint (missing citation_verified or containing out-of-chunk indices) must be rejected
            real_chunks = svc.prepare_summary_context(db, t1_id, include_topics=False)["chunks"]
            legacy_bad = [
                {"chunk_index": 0, "segment_indices": c1["segment_indices"], "chunk_summary": "Legacy", "key_points": [{"point": "P", "supporting_segment_indices": [99]}]}
            ]
            assert svc._parse_compatible_checkpoints(json.dumps(legacy_bad), real_chunks) is None
            assert _PROVENANCE_VALIDATION_VERSION == "strict_map_v2"

        # 2) Runtime-only config reuses completed cache; output-affecting config invalidates it
        runtime_calls = [0]
        svc_runtime_diff = TranscriptSummarizationService(
            api_key="mock-key",
            short_transcript_max_tokens=250,
            chunk_max_input_tokens=620,
            chunk_max_output_tokens=150,
            reduce_max_output_tokens=200,
            timeout_seconds=12.0,
            max_retries=1,
            tpm_budget=150_000,
            client_override=_make_llm_client(lambda **_kw: (runtime_calls.__setitem__(0, runtime_calls[0] + 1), _prov_handler(**_kw))[1]),
        )
        r_reuse = svc_runtime_diff.summarize_transcript(None, t1_id, session_factory=SessionLocal, include_topics=False)
        assert r_reuse.reused_cached is True
        assert r_reuse.summary_version == res.summary_version
        assert runtime_calls[0] == 0

        svc_effort_diff = TranscriptSummarizationService(
            api_key="mock-key",
            short_transcript_max_tokens=250,
            chunk_max_input_tokens=620,
            chunk_max_output_tokens=150,
            reduce_max_output_tokens=200,
            reasoning_effort="medium",
            tpm_budget=100_000,
            client_override=_make_llm_client(_prov_handler),
        )
        r_inv = svc_effort_diff.summarize_transcript(None, t1_id, session_factory=SessionLocal, include_topics=False)
        assert r_inv.reused_cached is False
        assert r_inv.summary_version == res.summary_version + 1
    finally:
        engine.dispose()


def test_audit_hierarchical_intermediate_batch_rejects_cross_batch_segment_ids():
    batch_calls = [0]

    def _batch_handler(**kw):
        p = kw["messages"][1]["content"]
        batch_calls[0] += 1
        if "Combine these consecutive" in p:
            # Batch 1 only owns segments [0, 1]; emit [0, 9] -> 9 must be stripped!
            return _llm_msg(
                {
                    "chunk_summary": "Combined batch summary.",
                    "key_points": [{"point": "Cross-batch cite", "supporting_segment_indices": [0, 9]}],
                }
            )
        return _llm_msg({"summary": "Final summary.", "key_points": [{"point": "Final pt", "supporting_segment_indices": [0]}]})

    svc = TranscriptSummarizationService(
        api_key="mock-key",
        chunk_max_input_tokens=450,
        chunk_max_output_tokens=100,
        reduce_max_output_tokens=150,
        tpm_budget=100_000,
        client_override=_make_llm_client(_batch_handler),
    )
    notes = [
        {"chunk_index": i, "segment_indices": [i], "chunk_summary": " ".join(["detailed"] * 45), "key_points": [{"point": f"Pt {i}", "supporting_segment_indices": [i], "citation_verified": True}]}
        for i in range(10)
    ]
    parsed, _, _, eligible = svc._run_hierarchical_reduce(
        ordered_chunks=notes,
        topic_context="",
        ts_instruction="Use segments.",
        pacer=svc._pacer,
    )
    assert parsed["summary"] == "Final summary."
    assert eligible == set(range(10))
    assert batch_calls[0] >= 2
