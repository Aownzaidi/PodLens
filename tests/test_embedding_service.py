"""Stage 3 tests: EmbeddingService, mean pooling, L2 norm, caching, batching, and failure recovery."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
import torch

from app.core.exceptions import ModelInferenceError, ModelNotAvailableError
from app.database import repository
from app.models.database_models import (
    Base,
    TranscriptSegmentEmbedding,
    TranscriptSourceType,
)
from app.services.embedding_service import (
    EmbeddingService,
    compute_segment_text_hash,
    get_shared_embedding_service,
    mean_pool_and_normalize,
)
from app.services.youtube_service import VideoMetadata


def _make_db(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'stage3_emb.db'}",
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


def _seed_segments(db, vid: str, texts: list[str]):
    meta = VideoMetadata(
        video_id=vid,
        title=f"Podcast {vid}",
        channel_title="Channel",
        channel_id="ch_1",
        description="",
        published_at=None,
        thumbnail_url=None,
        view_count=10,
        like_count=1,
        comment_count=0,
        comments_disabled=False,
    )
    video = repository.get_or_create_video(db, meta, f"https://www.youtube.com/watch?v={vid}")
    t, segs = repository.create_transcript_with_segments(
        db,
        video,
        source_type=TranscriptSourceType.UPLOADED_TXT,
        raw_content="\n".join(texts),
        segments=[
            {"segment_index": i, "start_seconds": None, "end_seconds": None, "text": txt}
            for i, txt in enumerate(texts)
        ],
        language="en",
        timestamp_available=False,
    )
    db.commit()
    return video, t, segs


class _FakeEncodedBatch(dict):
    def to(self, _device):
        return self


class _FakeMiniLMModel:
    def __init__(self, hidden_size: int = 384, *, fail_on_call: int | None = None, produce_nan: bool = False):
        self.config = SimpleNamespace(hidden_size=hidden_size, _commit_hash=None)
        self._hidden_size = hidden_size
        self._fail_on_call = fail_on_call
        self._produce_nan = produce_nan
        self.calls = 0

    def to(self, _device):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids=None, attention_mask=None, **_kwargs):
        self.calls += 1
        if self._fail_on_call is not None and self.calls == self._fail_on_call:
            raise RuntimeError("Simulated inference crash")
        bsz, seq_len = input_ids.shape
        hidden = torch.zeros((bsz, seq_len, self._hidden_size), dtype=torch.float32)
        for i in range(bsz):
            seed_val = float((input_ids[i, 0].item() % 13) + 1)
            for j in range(self._hidden_size):
                hidden[i, :, j] = seed_val + (j * 0.01)
        if self._produce_nan:
            hidden[0, 0, 0] = float("nan")
        return SimpleNamespace(last_hidden_state=hidden)


class _FakeTokenizer:
    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, texts: list[str], *, padding=True, truncation=True, max_length=256, return_tensors="pt"):
        self.calls.append({"count": len(texts), "max_length": max_length})
        seq_len = 6
        ids = torch.zeros((len(texts), seq_len), dtype=torch.long)
        mask = torch.zeros((len(texts), seq_len), dtype=torch.long)
        for idx, text in enumerate(texts):
            n_tokens = min(seq_len, max(1, len(text.split())))
            for t in range(n_tokens):
                ids[idx, t] = (sum(ord(ch) for ch in text) + t) % 100 + 1
                mask[idx, t] = 1
        return _FakeEncodedBatch({"input_ids": ids, "attention_mask": mask})


def test_mean_pooling_masks_padding_and_l2_normalizes():
    # Two tokens active ([3, 0, 0] and [3, 6, 0]) + one masked pad ([999, 999, 999])
    token_emb = torch.tensor(
        [[[3.0, 0.0, 0.0], [3.0, 6.0, 0.0], [999.0, 999.0, 999.0]]],
        dtype=torch.float32,
    )
    attn_mask = torch.tensor([[1, 1, 0]], dtype=torch.long)
    out = mean_pool_and_normalize(token_emb, attn_mask)
    # Mean of active tokens = [3.0, 3.0, 0.0] -> unit norm = [1/sqrt(2), 1/sqrt(2), 0]
    expected = torch.tensor([[1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0]], dtype=torch.float32)
    assert torch.allclose(out, expected, atol=1e-6)
    assert float(out.norm(dim=1).item()) == pytest.approx(1.0, abs=1e-6)


def test_lazy_loading_batching_dimensions_empty_single_and_cpu():
    load_count = 0
    tok = _FakeTokenizer()
    mdl = _FakeMiniLMModel(hidden_size=384)

    def _loader():
        nonlocal load_count
        load_count += 1
        return tok, mdl, "a" * 40

    svc = EmbeddingService(
        expected_dim=384,
        max_seq_length=256,
        batch_size=2,
        force_cpu=True,
        loader_override=_loader,
    )
    assert svc.is_ready() is False

    # Empty input does not trigger model loading
    empty_vec = svc.encode_texts([])
    assert empty_vec.shape == (0, 384)
    assert empty_vec.dtype == np.float32
    assert load_count == 0

    # Single segment
    single_vec = svc.encode_texts(["Podcast host introduces topic."])
    assert load_count == 1
    assert svc._device == "cpu"
    assert single_vec.shape == (1, 384)
    assert single_vec.dtype == np.float32
    assert np.linalg.norm(single_vec[0]) == pytest.approx(1.0, abs=1e-5)

    # Multi-batch (5 texts with batch_size=2 -> 3 batches, model reused)
    batch_vecs = svc.encode_texts(["One", "Two", "Three", "Four", "Five"])
    assert load_count == 1
    assert batch_vecs.shape == (5, 384)
    assert [c["count"] for c in tok.calls] == [1, 2, 2, 1]
    assert all(c["max_length"] == 256 for c in tok.calls)


def test_shared_service_singleton_reuses_instance():
    s1 = get_shared_embedding_service(model_name="unit/test-model", model_revision="rev1")
    s2 = get_shared_embedding_service(model_name="unit/test-model", model_revision="rev1")
    s3 = get_shared_embedding_service(model_name="unit/test-model", model_revision="rev2")
    assert s1 is s2
    assert s1 is not s3


def test_dimension_mismatch_and_invalid_values_rejected():
    # Wrong hidden size rejected at load
    svc_bad_dim = EmbeddingService(
        expected_dim=384,
        loader_override=lambda: (_FakeTokenizer(), _FakeMiniLMModel(hidden_size=768), "b" * 40),
    )
    with pytest.raises(ModelNotAvailableError, match="hidden_size=768"):
        svc_bad_dim.load()

    # Non-finite NaN output rejected during inference
    svc_nan = EmbeddingService(
        expected_dim=384,
        loader_override=lambda: (_FakeTokenizer(), _FakeMiniLMModel(produce_nan=True), "b" * 40),
    )
    with pytest.raises(ModelInferenceError, match="non-finite"):
        svc_nan.encode_texts(["Triggers NaN"])


def test_download_failure_handled_gracefully_and_offline_cache_fallback(monkeypatch, tmp_path):
    # Non-existent local model raises ModelNotAvailableError
    svc_missing = EmbeddingService(
        model_name=str(tmp_path / "does_not_exist"),
        local_files_only=True,
    )
    with pytest.raises(ModelNotAvailableError):
        svc_missing.load()

    # If online download fails but local_files_only=True succeeds, falls back cleanly
    from transformers import AutoModel, AutoTokenizer

    fake_tok = _FakeTokenizer()
    fake_mdl = _FakeMiniLMModel(hidden_size=384)
    rev_sha = "c" * 40

    def _fake_tok_load(name, **kwargs):
        if not kwargs.get("local_files_only"):
            raise ConnectionError("Offline network down")
        return fake_tok

    def _fake_mdl_load(name, **kwargs):
        if not kwargs.get("local_files_only"):
            raise ConnectionError("Offline network down")
        fake_mdl.config._commit_hash = rev_sha
        return fake_mdl

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", staticmethod(_fake_tok_load))
    monkeypatch.setattr(AutoModel, "from_pretrained", staticmethod(_fake_mdl_load))

    svc_fallback = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_revision=rev_sha,
        local_files_only=False,
    )
    out = svc_fallback.encode_texts(["Offline fallback test"])
    assert out.shape == (1, 384)
    assert svc_fallback.resolve_revision() == rev_sha


def test_incremental_cache_reuse_changed_text_hash_and_changed_revision(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            _, t1, segs = _seed_segments(
                db,
                "inc11111111",
                ["AI alignment discussion", "Podcast monetization segment", "Outro remarks"],
            )

            mdl_v1 = _FakeMiniLMModel(hidden_size=384)
            svc_v1 = EmbeddingService(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="main",
                batch_size=2,
                loader_override=lambda: (_FakeTokenizer(), mdl_v1, "1" * 40),
            )

            # First run embeds all 3 segments
            r1 = svc_v1.embed_transcript_segments(db, t1.id)
            db.commit()
            assert r1.complete is True
            assert r1.total_segments == 3
            assert r1.cached_hits == 0
            assert r1.newly_embedded == 3
            assert r1.model_revision == "1" * 40
            assert r1.as_matrix().shape == (3, 384)

            # Second run hits cache 100% (no new model calls)
            calls_before = mdl_v1.calls
            r2 = svc_v1.embed_transcript_segments(db, t1.id)
            assert r2.complete is True
            assert r2.cached_hits == 3
            assert r2.newly_embedded == 0
            assert mdl_v1.calls == calls_before
            assert np.allclose(r2.as_matrix(), r1.as_matrix(), atol=1e-6)

            # Changed derived/text hash on segment 1 regenerates ONLY segment 1 without duplicate rows
            modified_texts = {
                segs[1].id: "Updated AI safety topic text",
            }
            r3 = svc_v1.embed_transcript_segments(db, t1.id, texts_by_segment_id=modified_texts)
            db.commit()
            assert r3.cached_hits == 2
            assert r3.newly_embedded == 1
            assert (
                db.query(TranscriptSegmentEmbedding)
                .filter_by(transcript_id=t1.id, model_revision="1" * 40)
                .count()
                == 3
            )
            updated_row = (
                db.query(TranscriptSegmentEmbedding)
                .filter_by(segment_id=segs[1].id, model_revision="1" * 40)
                .one()
            )
            assert updated_row.text_hash == compute_segment_text_hash("Updated AI safety topic text")

            # Changed immutable model revision triggers full re-embedding under rev2
            svc_v2 = EmbeddingService(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="main",
                batch_size=2,
                loader_override=lambda: (_FakeTokenizer(), _FakeMiniLMModel(hidden_size=384), "2" * 40),
            )
            r4 = svc_v2.embed_transcript_segments(db, t1.id)
            db.commit()
            assert r4.cached_hits == 0
            assert r4.newly_embedded == 3
            assert r4.model_revision == "2" * 40
            assert db.query(TranscriptSegmentEmbedding).filter_by(transcript_id=t1.id).count() == 6
    finally:
        engine.dispose()


def test_partial_batch_failure_preserves_cache_and_resumes(tmp_path):
    engine, SessionLocal = _make_db(tmp_path)
    try:
        with SessionLocal() as db:
            _, t1, segs = _seed_segments(
                db,
                "bat11111111",
                ["Seg 0", "Seg 1", "Seg 2", "Seg 3"],
            )

            # Batch size 2 -> call 1 succeeds (Seg 0, Seg 1), call 2 fails (Seg 2, Seg 3)
            failing_mdl = _FakeMiniLMModel(hidden_size=384, fail_on_call=2)
            svc_fail = EmbeddingService(
                batch_size=2,
                loader_override=lambda: (_FakeTokenizer(), failing_mdl, "3" * 40),
            )
            r_partial = svc_fail.embed_transcript_segments(db, t1.id, fail_on_batch_error=False)
            db.commit()
            assert r_partial.complete is False
            assert r_partial.newly_embedded == 2
            assert r_partial.failed_segment_ids == [segs[2].id, segs[3].id]
            assert len(r_partial.errors) == 1
            assert db.query(TranscriptSegmentEmbedding).filter_by(transcript_id=t1.id).count() == 2

            # Resume with healthy model: reuses Seg 0 & 1 from cache, embeds ONLY Seg 2 & 3
            svc_resume = EmbeddingService(
                batch_size=2,
                loader_override=lambda: (_FakeTokenizer(), _FakeMiniLMModel(hidden_size=384), "3" * 40),
            )
            r_resumed = svc_resume.embed_transcript_segments(db, t1.id)
            db.commit()
            assert r_resumed.complete is True
            assert r_resumed.cached_hits == 2
            assert r_resumed.newly_embedded == 2
            assert r_resumed.failed_segment_ids == []
            assert r_resumed.as_matrix().shape == (4, 384)
    finally:
        engine.dispose()
