"""Semantic text embedding service using Hugging Face AutoTokenizer + AutoModel.

Uses sentence-transformers/all-MiniLM-L6-v2 with attention-mask-aware mean
pooling, L2 normalization, immutable revision validation, and Stage 2 SQLite
float32 caching. Reusable across Phase 3 topic modeling and Phase 4 alignment.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Callable

import numpy as np
from sqlalchemy.orm import Session

from app.core.exceptions import ModelInferenceError, ModelNotAvailableError
from app.database import repository
from app.models.model_loader import _resolve_device

logger = logging.getLogger(__name__)

_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SHARED_SERVICE_LOCK = Lock()
_SHARED_SERVICES: dict[tuple, "EmbeddingService"] = {}


def compute_segment_text_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hash of segment text for cache validation."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def mean_pool_and_normalize(token_embeddings, attention_mask):
    """Apply attention-mask-aware mean pooling over token states followed by L2 normalization."""
    import torch
    import torch.nn.functional as F

    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).to(
        dtype=token_embeddings.dtype
    )
    summed = torch.sum(token_embeddings * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    pooled = summed / counts
    return F.normalize(pooled, p=2, dim=1)


def _hf_cache_root() -> Path:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE)
    except Exception:
        return Path.home() / ".cache" / "huggingface" / "hub"


def _resolve_hf_cached_commit(model_name: str, revision: str) -> str | None:
    """Inspect local Hugging Face cache to resolve branch/tag (e.g. 'main') to immutable SHA."""
    if _HEX_SHA_RE.fullmatch(revision or ""):
        return revision.lower()

    model_path = Path(model_name)
    if model_path.is_dir():
        cfg = model_path / "config.json"
        if cfg.is_file():
            digest = hashlib.sha256(cfg.read_bytes()).hexdigest()[:16]
            return f"local:{digest}"
        return f"local:{revision}"

    repo_dir = _hf_cache_root() / f"models--{model_name.replace('/', '--')}"
    ref_file = repo_dir / "refs" / revision
    if ref_file.is_file():
        sha = ref_file.read_text(encoding="utf-8").strip()
        if _HEX_SHA_RE.fullmatch(sha):
            return sha.lower()

    snapshots_dir = repo_dir / "snapshots"
    if snapshots_dir.is_dir():
        candidates = sorted(
            [p.name for p in snapshots_dir.iterdir() if p.is_dir() and _HEX_SHA_RE.fullmatch(p.name)]
        )
        if len(candidates) == 1:
            return candidates[0].lower()
    return None


@dataclass(frozen=True)
class TranscriptEmbeddingResult:
    transcript_id: int
    model_name: str
    model_revision: str
    embedding_dim: int
    total_segments: int
    cached_hits: int
    newly_embedded: int
    failed_segment_ids: list[int] = field(default_factory=list)
    ordered_segment_ids: list[int] = field(default_factory=list)
    vectors_by_segment_id: dict[int, np.ndarray] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return len(self.failed_segment_ids) == 0 and (
            len(self.vectors_by_segment_id) == self.total_segments
        )

    def as_matrix(self) -> np.ndarray:
        """Return dense float32 matrix aligned with ordered_segment_ids."""
        if not self.ordered_segment_ids or not self.vectors_by_segment_id:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        rows = [
            self.vectors_by_segment_id[sid]
            for sid in self.ordered_segment_ids
            if sid in self.vectors_by_segment_id
        ]
        if not rows:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        return np.vstack(rows).astype(np.float32, copy=False)


class EmbeddingService:
    """Lazy, thread-safe embedding encoder + SQLite cache orchestrator."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        model_revision: str = "main",
        expected_dim: int = 384,
        max_seq_length: int = 256,
        batch_size: int = 32,
        force_cpu: bool = True,
        local_files_only: bool = False,
        loader_override: Callable[[], tuple[object, object, str | None]] | None = None,
    ) -> None:
        self._model_name = model_name
        self._requested_revision = (model_revision or "main").strip()
        self._expected_dim = int(expected_dim)
        self._max_seq_length = max(1, int(max_seq_length))
        self._batch_size = max(1, int(batch_size))
        self._force_cpu = force_cpu
        self._local_files_only = local_files_only
        self._loader_override = loader_override

        self._lock = Lock()
        self._encode_lock = Lock()
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._resolved_revision: str | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def expected_dim(self) -> int:
        return self._expected_dim

    def is_ready(self) -> bool:
        return self._tokenizer is not None and self._model is not None

    def resolve_revision(self) -> str:
        """Return the immutable revision identifier, loading the model if needed."""
        if self._resolved_revision:
            return self._resolved_revision
        if self._loader_override is None:
            cached_rev = _resolve_hf_cached_commit(
                self._model_name, self._requested_revision
            )
            if cached_rev:
                self._resolved_revision = cached_rev
                return cached_rev
        self.load()
        assert self._resolved_revision is not None
        return self._resolved_revision

    def _validate_loaded_revision(self, model, explicit_rev: str | None) -> str:
        commit_hash = explicit_rev or getattr(getattr(model, "config", None), "_commit_hash", None)
        if not commit_hash:
            commit_hash = _resolve_hf_cached_commit(self._model_name, self._requested_revision)
        if not commit_hash:
            if _HEX_SHA_RE.fullmatch(self._requested_revision):
                commit_hash = self._requested_revision.lower()
            else:
                raise ModelNotAvailableError(
                    f"Could not determine immutable model revision for '{self._model_name}' "
                    f"(requested '{self._requested_revision}')."
                )
        if _HEX_SHA_RE.fullmatch(self._requested_revision) and (
            commit_hash.lower() != self._requested_revision.lower()
        ):
            raise ModelNotAvailableError(
                f"Loaded revision '{commit_hash}' does not match requested immutable "
                f"revision '{self._requested_revision}'."
            )
        return str(commit_hash)

    def _validate_model_dimensions(self, model) -> None:
        hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
        if hidden_size is not None and int(hidden_size) != self._expected_dim:
            raise ModelNotAvailableError(
                f"Model '{self._model_name}' hidden_size={hidden_size} does not match "
                f"expected_dim={self._expected_dim}."
            )

    def load(self) -> None:
        """Lazily load tokenizer + AutoModel once and reuse across requests."""
        with self._lock:
            if self.is_ready():
                return

            if self._loader_override is not None:
                try:
                    import torch

                    tok, mdl, rev = self._loader_override()
                    self._validate_model_dimensions(mdl)
                    resolved_rev = self._validate_loaded_revision(mdl, rev)
                    if hasattr(mdl, "eval"):
                        mdl.eval()
                    self._tokenizer = tok
                    self._model = mdl
                    self._torch = torch
                    self._device = "cpu" if self._force_cpu else _resolve_device(False)
                    self._resolved_revision = resolved_rev
                    return
                except ModelNotAvailableError:
                    raise
                except Exception as exc:
                    raise ModelNotAvailableError(
                        f"Failed to load embedding model '{self._model_name}': {exc}"
                    ) from exc

            try:
                import torch
                from transformers import AutoModel, AutoTokenizer

                device = _resolve_device(self._force_cpu)
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

                load_kwargs = {"revision": self._requested_revision}
                if self._local_files_only:
                    load_kwargs["local_files_only"] = True

                try:
                    tokenizer = AutoTokenizer.from_pretrained(self._model_name, **load_kwargs)
                    model = AutoModel.from_pretrained(self._model_name, **load_kwargs)
                except Exception as primary_exc:
                    if self._local_files_only:
                        raise
                    # Offline/download failure fallback: use locally cached artifacts if present
                    try:
                        offline_kwargs = {
                            "revision": self._requested_revision,
                            "local_files_only": True,
                        }
                        tokenizer = AutoTokenizer.from_pretrained(self._model_name, **offline_kwargs)
                        model = AutoModel.from_pretrained(self._model_name, **offline_kwargs)
                        logger.warning(
                            "HF download failed for '%s'; fell back to local cache: %s",
                            self._model_name,
                            primary_exc,
                        )
                    except Exception:
                        raise primary_exc

                self._validate_model_dimensions(model)
                resolved_rev = self._validate_loaded_revision(model, None)
                model.to(device)
                model.eval()

                self._tokenizer = tokenizer
                self._model = model
                self._torch = torch
                self._device = device
                self._resolved_revision = resolved_rev
                logger.info(
                    "Loaded embedding model '%s' (rev=%s, dim=%s, device=%s)",
                    self._model_name,
                    resolved_rev,
                    self._expected_dim,
                    device,
                )
            except ModelNotAvailableError:
                raise
            except Exception as exc:
                raise ModelNotAvailableError(
                    f"Embedding model '{self._model_name}' (revision '{self._requested_revision}') "
                    f"is unavailable: {exc}"
                ) from exc

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into L2-normalized float32 embeddings of shape (N, expected_dim)."""
        if not texts:
            return np.empty((0, self._expected_dim), dtype=np.float32)

        if not self.is_ready():
            self.load()
        if not self.is_ready():
            raise ModelNotAvailableError(
                f"Embedding model '{self._model_name}' failed to initialize."
            )

        torch = self._torch
        chunks: list[np.ndarray] = []
        try:
            with self._encode_lock:
                with torch.inference_mode():
                    for start in range(0, len(texts), self._batch_size):
                        batch = texts[start : start + self._batch_size]
                        encoded = self._tokenizer(
                            batch,
                            padding=True,
                            truncation=True,
                            max_length=self._max_seq_length,
                            return_tensors="pt",
                        )
                        if hasattr(encoded, "to"):
                            encoded = encoded.to(self._device)
                        elif isinstance(encoded, dict):
                            encoded = {
                                k: (v.to(self._device) if hasattr(v, "to") else v)
                                for k, v in encoded.items()
                            }

                        outputs = self._model(**encoded)
                        token_emb = (
                            outputs.last_hidden_state
                            if hasattr(outputs, "last_hidden_state")
                            else outputs[0]
                        )
                        attn_mask = encoded["attention_mask"]
                        normalized = mean_pool_and_normalize(token_emb, attn_mask)
                        arr = normalized.detach().cpu().numpy().astype(np.float32, copy=False)

                        if arr.ndim != 2 or arr.shape != (len(batch), self._expected_dim):
                            raise ModelInferenceError(
                                f"Unexpected embedding shape {arr.shape}; expected ({len(batch)}, {self._expected_dim})."
                            )
                        if not np.isfinite(arr).all():
                            raise ModelInferenceError(
                                "Embedding model produced non-finite values (NaN/Inf)."
                            )
                        chunks.append(arr)
                return np.vstack(chunks).astype(np.float32, copy=False)
        except (ModelNotAvailableError, ModelInferenceError):
            raise
        except Exception as exc:
            raise ModelInferenceError(
                f"Embedding inference failed for '{self._model_name}': {exc}"
            ) from exc

    def embed_transcript_segments(
        self,
        db: Session,
        transcript_id: int,
        *,
        texts_by_segment_id: dict[int, str] | None = None,
        fail_on_batch_error: bool = False,
    ) -> TranscriptEmbeddingResult:
        """Return embeddings for all segments of transcript_id, reusing valid cache entries.

        Only missing or outdated segments (changed text hash, model name, revision,
        or dimensions) are encoded and persisted per batch so interrupted runs
        can resume cleanly.
        """
        transcript = repository.get_transcript_by_id(db, transcript_id)
        if transcript is None:
            raise ValueError(f"Transcript '{transcript_id}' does not exist.")

        segments = repository.get_transcript_segments(db, transcript_id)
        ordered_ids = [seg.id for seg in segments]
        if not segments:
            rev = self._resolved_revision or _resolve_hf_cached_commit(
                self._model_name, self._requested_revision
            ) or self._requested_revision
            return TranscriptEmbeddingResult(
                transcript_id=transcript_id,
                model_name=self._model_name,
                model_revision=rev,
                embedding_dim=self._expected_dim,
                total_segments=0,
                cached_hits=0,
                newly_embedded=0,
            )

        effective_texts: dict[int, str] = {}
        expected_hashes: dict[int, str] = {}
        for seg in segments:
            txt = (
                texts_by_segment_id[seg.id]
                if texts_by_segment_id is not None and seg.id in texts_by_segment_id
                else seg.text
            )
            effective_texts[seg.id] = txt
            expected_hashes[seg.id] = compute_segment_text_hash(txt)

        # Resolve immutable model revision before cache lookup
        revision = self.resolve_revision()
        cached_rows = repository.get_cached_embeddings_for_transcript(
            db,
            transcript_id,
            model_name=self._model_name,
            model_revision=revision,
            embedding_dim=self._expected_dim,
            expected_hashes=expected_hashes,
        )

        vectors_by_seg: dict[int, np.ndarray] = {}
        for seg_id, row in cached_rows.items():
            vec = np.frombuffer(row.vector_blob, dtype="<f4").astype(
                np.float32, copy=True
            )
            if vec.shape != (self._expected_dim,) or not np.isfinite(vec).all():
                continue
            vectors_by_seg[seg_id] = vec

        missing_segments = [seg for seg in segments if seg.id not in vectors_by_seg]
        cached_hits = len(vectors_by_seg)
        newly_embedded = 0
        failed_ids: list[int] = []
        errors: list[str] = []

        if missing_segments:
            self.load()
            revision = self.resolve_revision()

        for start in range(0, len(missing_segments), self._batch_size):
            batch_segs = missing_segments[start : start + self._batch_size]
            batch_texts = [effective_texts[s.id] for s in batch_segs]
            try:
                matrix = self.encode_texts(batch_texts)
                items = [
                    {
                        "segment_id": seg.id,
                        "text_hash": expected_hashes[seg.id],
                        "vector": matrix[idx].tolist(),
                    }
                    for idx, seg in enumerate(batch_segs)
                ]
                repository.upsert_transcript_segment_embeddings(
                    db,
                    transcript_id,
                    model_name=self._model_name,
                    model_revision=revision,
                    embedding_dim=self._expected_dim,
                    items=items,
                )
                db.flush()
                for idx, seg in enumerate(batch_segs):
                    vectors_by_seg[seg.id] = matrix[idx]
                newly_embedded += len(batch_segs)
            except Exception as exc:
                msg = f"Embedding batch starting at index {start} failed: {exc}"
                logger.warning(msg)
                errors.append(msg)
                failed_ids.extend(seg.id for seg in batch_segs)
                if fail_on_batch_error:
                    raise

        return TranscriptEmbeddingResult(
            transcript_id=transcript_id,
            model_name=self._model_name,
            model_revision=revision,
            embedding_dim=self._expected_dim,
            total_segments=len(segments),
            cached_hits=cached_hits,
            newly_embedded=newly_embedded,
            failed_segment_ids=failed_ids,
            ordered_segment_ids=ordered_ids,
            vectors_by_segment_id=vectors_by_seg,
            errors=errors,
        )


def get_shared_embedding_service(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    *,
    model_revision: str = "main",
    expected_dim: int = 384,
    max_seq_length: int = 256,
    batch_size: int = 32,
    force_cpu: bool = True,
    local_files_only: bool = False,
) -> EmbeddingService:
    """Return a shared, thread-safe EmbeddingService instance reused across requests."""
    key = (
        model_name,
        model_revision,
        int(expected_dim),
        int(max_seq_length),
        int(batch_size),
        bool(force_cpu),
        bool(local_files_only),
    )
    with _SHARED_SERVICE_LOCK:
        svc = _SHARED_SERVICES.get(key)
        if svc is None:
            svc = EmbeddingService(
                model_name=model_name,
                model_revision=model_revision,
                expected_dim=expected_dim,
                max_seq_length=max_seq_length,
                batch_size=batch_size,
                force_cpu=force_cpu,
                local_files_only=local_files_only,
            )
            _SHARED_SERVICES[key] = svc
        return svc


def start_embedding_model_preload(settings) -> bool:
    """Warm the shared embedding model on a background thread at server start.

    The first topic extraction after a restart spends about 25 seconds loading
    this model. Doing it while nobody is waiting removes that from the reader's
    first episode. It never delays startup (daemon thread), never brings the app
    down if the model cannot be loaded (the next real call reports that itself),
    and never runs under pytest -- a test must not download or load a model.

    Returns True when a thread was started.
    """
    import sys
    from threading import Thread

    if "pytest" in sys.modules:
        return False

    def _warm() -> None:
        try:
            svc = get_shared_embedding_service(
                model_name=settings.embedding_model_name,
                model_revision=settings.embedding_model_revision,
                expected_dim=settings.embedding_dimensions,
                max_seq_length=settings.embedding_max_seq_length,
                batch_size=settings.embedding_batch_size,
                force_cpu=settings.force_cpu,
                local_files_only=settings.embedding_local_files_only,
            )
            svc.load()
            logger.info("Embedding model preloaded and ready.")
        except Exception as exc:  # never fatal: this is a head start, not a dependency
            logger.warning("Embedding model preload skipped: %s", exc)

    Thread(target=_warm, name="embedding-preload", daemon=True).start()
    return True
