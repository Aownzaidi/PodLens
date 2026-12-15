"""Stage 4 tests: Topic extraction, BERTopic, small-transcript fallback, spans, M2M & caching."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
import torch

from app.database import repository
from app.models.database_models import (
    Base,
    PodcastTopic,
    TopicSegmentLink,
    TranscriptProcessingRun,
    TranscriptProcessingStatus,
    TranscriptSegmentEmbedding,
    TranscriptSourceType,
)
from app.services.embedding_service import EmbeddingService
from app.services.topic_service import (
    TopicExtractionError,
    TopicExtractionService,
    build_topic_discussion_spans,
    preprocess_segment_for_nlp,
)
from app.services.youtube_service import VideoMetadata


def _make_db(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'stage4_topic.db'}",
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
        channel_id="ch_1",
        description="",
        published_at=None,
        thumbnail_url=None,
        view_count=50,
        like_count=5,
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
            raw_content="Empty placeholder",
            timestamp_available=False,
        )
        seg_rows = []
    db.commit()
    return video, t, seg_rows


class _SemanticFakeTokenizer:
    """Encodes text topic cues into deterministic unit basis directions across 384 dims."""

    def __call__(self, texts: list[str], *, padding=True, truncation=True, max_length=256, return_tensors="pt"):
        vecs = np.zeros((len(texts), 384), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = txt.lower()
            matched = False
            if any(k in low for k in ("alignment", "neural", "safety", "model")):
                vecs[i, 0:64] += 1.0
                matched = True
            if any(k in low for k in ("microphone", "audio", "studio", "recording")):
                vecs[i, 64:128] += 1.0
                matched = True
            if any(k in low for k in ("sponsorship", "monetization", "creator", "revenue")):
                vecs[i, 128:192] += 1.0
                matched = True
            if not matched:
                # Orthogonal distinct slot per unique outlier text
                slot = 200 + (abs(hash(low)) % 180)
                vecs[i, slot] = 1.0
            # Deterministic small variation per text so UMAP sees realistic distinct points
            vecs[i, 380 + (i % 4)] += 0.03 * ((sum(ord(c) for c in low) % 7) + 1)
            norm = float(np.linalg.norm(vecs[i]))
            if norm > 0:
                vecs[i] /= norm

        # Pack into token tensor (B, 1, 384) via attention_mask=1 so EmbeddingService runs full path
        seq = torch.from_numpy(vecs).unsqueeze(1)
        return {"embeddings": seq, "attention_mask": torch.ones((len(texts), 1), dtype=torch.long)}


class _SemanticFakeModel:
    def __init__(self):
        self.config = SimpleNamespace(hidden_size=384, _commit_hash=None)
        self.calls = 0

    def eval(self):
        return self

    def __call__(self, embeddings=None, attention_mask=None, **_kwargs):
        self.calls += 1
        return SimpleNamespace(last_hidden_state=embeddings)


def _fake_embedding_service(model_obj=None) -> EmbeddingService:
    mdl = model_obj or _SemanticFakeModel()
    return EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        expected_dim=384,
        batch_size=16,
        loader_override=lambda: (_SemanticFakeTokenizer(), mdl, "f" * 40),
    )


def test_preprocess_segment_for_nlp_cleans_artifacts_preserving_semantics():
    raw = "[00:12] Host: <c>Welcome back</c> to the AI and and safety podcast [Music] (laughter)!"
    cleaned = preprocess_segment_for_nlp(raw)
    assert cleaned == "Welcome back to the AI and safety podcast !"
    assert "[Music]" not in cleaned
    assert "<c>" not in cleaned
    assert "Host:" not in cleaned


def test_bertopic_clustering_keywords_outliers_and_reproducibility(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        specs: list[tuple[float, float, str]] = []
        t_cur = 0.0
        for i in range(8):
            specs.append((t_cur, t_cur + 8.0, f"Deep dive {i} on neural alignment and AI model safety governance."))
            t_cur += 10.0
        for i in range(8):
            specs.append((t_cur, t_cur + 8.0, f"Episode audio studio {i} with microphone acoustics and recording levels."))
            t_cur += 10.0
        for i in range(8):
            specs.append((t_cur, t_cur + 8.0, f"Creator revenue {i} via podcast monetization and direct sponsorship deals."))
            t_cur += 10.0
        # 2 genuine outlier banter lines (orthogonal vectors)
        specs.append((t_cur, t_cur + 5.0, "Random weather banter about coffee mugs and umbrellas."))
        specs.append((t_cur + 10.0, t_cur + 15.0, "Unrelated vacation postcard from Lisbon tramways."))

        with SessionLocal() as db:
            _, t1, segs = _seed_transcript(db, "ber11111111", specs)
            svc = TopicExtractionService(
                embedding_service=_fake_embedding_service(),
                bertopic_min_segments=15,
                min_cluster_size=3,
                llm_refine_labels=False,
            )
            res = svc.extract_topics_for_transcript(db, t1.id)
            db.commit()

            assert res.status == "completed"
            assert res.clustering_method == "bertopic"
            assert len(res.topics) == 3
            all_kws = " ".join(" ".join(tp.keywords) for tp in res.topics).lower()
            assert "alignment" in all_kws or "safety" in all_kws
            assert "microphone" in all_kws or "audio" in all_kws
            assert "monetization" in all_kws or "creator" in all_kws
            assert all(tp.representative_excerpt for tp in res.topics)
            # Outliers remain unlinked in topic_segment_links
            assert set(res.outlier_segment_indices) == {24, 25}
            assert db.query(PodcastTopic).filter_by(transcript_id=t1.id).count() == 3
            assert db.query(TopicSegmentLink).count() == 24
            # Stored segment text preserved untouched
            assert segs[0].text.startswith("Deep dive 0")

            # Seeded reproducibility on force_reprocess=True produces identical topics
            res_re = svc.extract_topics_for_transcript(db, t1.id, force_reprocess=True)
            db.commit()
            assert [t.label for t in res_re.topics] == [t.label for t in res.topics]
            assert [t.segment_indices for t in res_re.topics] == [t.segment_indices for t in res.topics]
    finally:
        engine.dispose()


def test_small_transcript_agglomerative_fallback_and_singleton_rejection(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            # 1. N = 6 coherent small transcript (< 15 -> agglomerative fallback)
            specs_ok = [
                (0.0, 5.0, "Neural alignment and safety evaluation methods."),
                (6.0, 11.0, "AI model alignment benchmarks and safety red teaming."),
                (12.0, 17.0, "More neural safety tests for frontier models."),
                (30.0, 35.0, "Studio microphone gain staging for podcast audio."),
                (36.0, 41.0, "Audio room treatment and dynamic microphone placement."),
                (42.0, 47.0, "Recording clean podcast audio without echo."),
            ]
            _, t_ok, _ = _seed_transcript(db, "sml11111111", specs_ok)
            svc = TopicExtractionService(
                embedding_service=_fake_embedding_service(),
                bertopic_min_segments=15,
                llm_refine_labels=False,
            )
            res_ok = svc.extract_topics_for_transcript(db, t_ok.id)
            db.commit()
            assert res_ok.status == "completed"
            assert res_ok.clustering_method == "agglomerative_fallback"
            assert len(res_ok.topics) == 2

            # 2. N = 4 completely unrelated singleton segments -> NO forced artificial topic!
            specs_singletons = [
                (0.0, 4.0, "Apples bananas citrus fruits."),
                (10.0, 14.0, "Quantum submarines underwater."),
                (20.0, 24.0, "Victorian porcelain teapots."),
                (30.0, 34.0, "Alpine snowboarding helmets."),
            ]
            _, t_none, _ = _seed_transcript(db, "sng11111111", specs_singletons)
            res_none = svc.extract_topics_for_transcript(db, t_none.id)
            db.commit()
            assert res_none.status == "no_topics"
            assert res_none.topics == []
            assert db.query(PodcastTopic).filter_by(transcript_id=t_none.id).count() == 0
    finally:
        engine.dispose()


@pytest.mark.parametrize("seg_count", [0, 1, 2])
def test_empty_and_insufficient_segments_return_insufficient_data(tmp_path, seg_count):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [(float(i * 5), float(i * 5 + 4), f"Short line {i}") for i in range(seg_count)]
            _, t_row, _ = _seed_transcript(db, f"ins0000000{seg_count}", specs, timestamp_available=bool(seg_count))

            mdl = _SemanticFakeModel()
            svc = TopicExtractionService(
                embedding_service=_fake_embedding_service(mdl),
                llm_refine_labels=False,
            )
            res = svc.extract_topics_for_transcript(db, t_row.id)
            db.commit()
            assert res.status == "insufficient_data"
            assert res.topics == []
            assert mdl.calls == 0  # Does not waste embedding inference on < 3 segments
            assert db.query(PodcastTopic).filter_by(transcript_id=t_row.id).count() == 0
    finally:
        engine.dispose()


def test_non_contiguous_discussion_spans_and_untimestamped_safety(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (0.0, 15.0, "Segment 0"),
                (20.0, 35.0, "Segment 1"),    # gap = 5s <= 90s -> merged span 1 [0..35]
                (300.0, 330.0, "Segment 2"),  # gap = 265s > 90s -> separate span 2 [300..330]
            ]
            _, _, segs = _seed_transcript(db, "spn11111111", specs, timestamp_available=True)

            s90, e90, spans90 = build_topic_discussion_spans(
                segs, timestamp_available=True, merge_gap_seconds=90.0
            )
            assert s90 == pytest.approx(0.0)
            assert e90 == pytest.approx(330.0)
            assert len(spans90) == 2
            assert spans90[0] == {"start_seconds": 0.0, "end_seconds": 35.0, "segment_indices": [0, 1]}
            assert spans90[1] == {"start_seconds": 300.0, "end_seconds": 330.0, "segment_indices": [2]}

            # Larger threshold merges both into 1 span
            _, _, spans400 = build_topic_discussion_spans(
                segs, timestamp_available=True, merge_gap_seconds=400.0
            )
            assert len(spans400) == 1

            # Untimestamped transcript preserves NULL timestamps and empty spans
            _, _, untimed_segs = _seed_transcript(
                db, "unt11111111", [(None, None, "Plain note")], timestamp_available=False
            )
            sn, en, spans_none = build_topic_discussion_spans(
                untimed_segs, timestamp_available=False, merge_gap_seconds=90.0
            )
            assert sn is None and en is None and spans_none == []
    finally:
        engine.dispose()


def test_multi_topic_segment_assignment_and_m2m_links(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (0.0, 5.0, "Neural alignment and safety evaluation."),
                (6.0, 11.0, "AI model alignment and safety testing."),
                (12.0, 17.0, "Neural safety governance frameworks."),
                (20.0, 25.0, "Studio microphone audio recording setup."),
                (26.0, 31.0, "Podcast studio microphone acoustic treatment."),
                (32.0, 37.0, "Recording clear audio with condenser microphone."),
                # Cross-cutting bridge segment combining AI safety AND studio microphone audio:
                (40.0, 48.0, "Using studio microphone audio logs for AI model safety checks."),
            ]
            _, t1, segs = _seed_transcript(db, "m2m11111111", specs)
            svc = TopicExtractionService(
                embedding_service=_fake_embedding_service(),
                bertopic_min_segments=15,
                multi_assign_min_similarity=0.45,
                multi_assign_ratio_threshold=0.80,
                multi_assign_max_per_segment=2,
                llm_refine_labels=False,
            )
            res = svc.extract_topics_for_transcript(db, t1.id)
            db.commit()
            assert len(res.topics) == 2

            bridge_topics = repository.get_topics_for_segment(db, segs[6].id)
            assert len(bridge_topics) == 2
            # Both topics include bridge segment -> counts increment accordingly
            assert sum(tp.segment_count for tp in res.topics) == 8
    finally:
        engine.dispose()


def test_optional_groq_refinement_and_graceful_failure_fallback(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (0.0, 5.0, "Neural alignment safety research."),
                (6.0, 11.0, "AI model alignment safety."),
                (12.0, 17.0, "Neural safety alignment tests."),
                (20.0, 25.0, "Microphone studio audio recording."),
                (26.0, 31.0, "Podcast microphone studio sound."),
                (32.0, 37.0, "Audio recording with studio microphone."),
            ]
            _, t_ok, _ = _seed_transcript(db, "llm11111111", specs)

            # 1. Success refinement updates labels cleanly
            svc_ok = TopicExtractionService(
                embedding_service=_fake_embedding_service(),
                bertopic_min_segments=15,
                llm_refine_labels=True,
                label_refiner_override=lambda draft: {0: "AI Safety Research", 1: "Podcast Audio Gear"},
            )
            res_ok = svc_ok.extract_topics_for_transcript(db, t_ok.id)
            db.commit()
            assert res_ok.llm_refined is True
            assert [t.label for t in res_ok.topics] == ["AI Safety Research", "Podcast Audio Gear"]

            # 2. Failed Groq refinement STILL persists valid local keyword labels & completes cleanly
            svc_fail = TopicExtractionService(
                embedding_service=_fake_embedding_service(),
                bertopic_min_segments=15,
                llm_refine_labels=True,
                label_refiner_override=lambda _draft: (_ for _ in ()).throw(RuntimeError("429 Rate Limit")),
            )
            res_fail = svc_fail.extract_topics_for_transcript(db, t_ok.id, force_reprocess=True)
            db.commit()
            assert res_fail.status == "completed"
            assert res_fail.llm_refined is False
            assert len(res_fail.topics) == 2
            assert any("refinement failed" in w.lower() for w in res_fail.warnings)
    finally:
        engine.dispose()


def test_cached_embedding_reuse_incremental_processing_and_force_reprocess(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (0.0, 5.0, "Neural alignment safety research."),
                (6.0, 11.0, "AI model alignment safety."),
                (12.0, 17.0, "Neural safety alignment tests."),
                (20.0, 25.0, "Microphone studio audio recording."),
                (26.0, 31.0, "Podcast microphone studio sound."),
                (32.0, 37.0, "Audio recording with studio microphone."),
            ]
            _, t1, _ = _seed_transcript(db, "csh11111111", specs)

            mdl = _SemanticFakeModel()
            svc = TopicExtractionService(
                embedding_service=_fake_embedding_service(mdl),
                bertopic_min_segments=15,
                llm_refine_labels=False,
            )

            r1 = svc.extract_topics_for_transcript(db, t1.id)
            db.commit()
            assert r1.reused_cached is False
            calls_after_first = mdl.calls
            assert calls_after_first >= 1

            # Second run reuses cached topics & embeddings with ZERO model inference calls
            r2 = svc.extract_topics_for_transcript(db, t1.id, force_reprocess=False)
            assert r2.reused_cached is True
            assert r2.clustering_method == "cached"
            assert mdl.calls == calls_after_first
            assert len(r2.topics) == len(r1.topics)

            # force_reprocess=True re-runs clustering while still reusing cached embeddings!
            r3 = svc.extract_topics_for_transcript(db, t1.id, force_reprocess=True)
            db.commit()
            assert r3.reused_cached is False
            assert mdl.calls == calls_after_first
            assert db.query(TranscriptSegmentEmbedding).filter_by(transcript_id=t1.id).count() == 6
            assert db.query(TranscriptProcessingRun).filter_by(transcript_id=t1.id).count() == 2
    finally:
        engine.dispose()


def test_db_persistence_failure_marks_run_failed_and_preserves_prior_topics(tmp_path, monkeypatch):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            specs = [
                (0.0, 5.0, "Neural alignment safety research."),
                (6.0, 11.0, "AI model alignment safety."),
                (12.0, 17.0, "Neural safety alignment tests."),
                (20.0, 25.0, "Microphone studio audio recording."),
                (26.0, 31.0, "Podcast microphone studio sound."),
                (32.0, 37.0, "Audio recording with studio microphone."),
            ]
            _, t1, _ = _seed_transcript(db, "dbf11111111", specs)

            svc = TopicExtractionService(
                embedding_service=_fake_embedding_service(),
                bertopic_min_segments=15,
                llm_refine_labels=False,
            )
            r_good = svc.extract_topics_for_transcript(db, t1.id)
            db.commit()
            assert len(r_good.topics) == 2

            # Simulate unexpected DB save failure during force reprocess
            monkeypatch.setattr(
                repository,
                "replace_topics_for_transcript",
                lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Simulated disk full")),
            )
            with pytest.raises(TopicExtractionError, match="Simulated disk full"):
                svc.extract_topics_for_transcript(db, t1.id, force_reprocess=True)
            db.commit()

            latest_run = repository.get_latest_transcript_processing_run(db, t1.id)
            assert latest_run is not None
            assert latest_run.status == TranscriptProcessingStatus.FAILED
            assert "Simulated disk full" in (latest_run.error_message or "")
            assert db.query(PodcastTopic).filter_by(transcript_id=t1.id).count() == 2
    finally:
        engine.dispose()
