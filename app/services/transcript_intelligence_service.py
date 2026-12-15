"""Transcript Intelligence Pipeline Orchestration Service (Module A, Phase 3 Stage 6).

Coordinates the existing approved Phase 2 / Phase 3 services end-to-end without
duplicating their algorithms or modifying underlying database schemas:
  1. Option C transcript resolution & ownership validation (Phase 2).
  2. Shared dense float32 segment embedding preparation & SQLite cache (Stage 3).
  3. Incremental topic extraction, clustering, M2M links, & spans (Stage 4).
  4. Token-aware Map-Reduce summarization with TPM pacing & checkpoints (Stage 5).
  5. Single TranscriptProcessingRun lifecycle tracking & recovery (Stage 2).

Concurrency guarantees:
  Per-transcript overlap protection is enforced strictly within a single Python
  process via reference-counted threading locks keyed by (engine identity,
  transcript_id). Multi-process or distributed worker locking is outside Stage 6
  scope; async callers offload blocking CPU/LLM work to worker threads with
  dedicated thread-local SQLAlchemy sessions while sharing the thread-safe TPM
  pacer on the shared TranscriptSummarizationService instance.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock
from typing import Callable, Iterator

import anyio
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.exceptions import (
    InvalidTranscriptSelectionError,
    PodLensError,
    TranscriptUnavailableError,
    VideoNotFoundError,
)
from app.database import repository
from app.database.connection import SessionLocal
from app.models.database_models import (
    Transcript,
    TranscriptProcessingRun,
    TranscriptProcessingStatus,
    TranscriptSegment,
    TranscriptSelectionMode,
    TranscriptStatus,
    TranscriptSummaryStatus,
)
from app.services.embedding_service import (
    EmbeddingService,
    TranscriptEmbeddingResult,
    compute_segment_text_hash,
    get_shared_embedding_service,
)
from app.services.summarization_service import (
    SummarizationCancelledError,
    SummarizationResult,
    TranscriptSummarizationService,
)
from app.services.topic_service import (
    ExtractedTopicItem,
    TopicExtractionResult,
    TopicExtractionService,
    compute_transcript_content_hash,
    preprocess_segment_for_nlp,
)

logger = logging.getLogger(__name__)

_SECRET_REDACTION_PATTERNS = (
    re.compile(r"\bgsk_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{8,}", re.IGNORECASE),
)

_ACTIVE_RUN_STATUSES = (
    TranscriptProcessingStatus.PENDING,
    TranscriptProcessingStatus.EMBEDDING,
    TranscriptProcessingStatus.CLUSTERING,
    TranscriptProcessingStatus.SUMMARIZING,
)


def _sanitize_error_message(message: str | None) -> str | None:
    if not message:
        return None
    sanitized = str(message)
    sanitized = _SECRET_REDACTION_PATTERNS[0].sub("[REDACTED_KEY]", sanitized)
    sanitized = _SECRET_REDACTION_PATTERNS[1].sub("[REDACTED_KEY]", sanitized)
    sanitized = _SECRET_REDACTION_PATTERNS[2].sub(r"\1[REDACTED_TOKEN]", sanitized)
    return sanitized[:1500]


class ConcurrentProcessingError(PodLensError):
    """Raised when an overlapping execution targets an already active transcript."""


class DirtySessionError(PodLensError, RuntimeError):
    """Raised when a caller passes a Session containing uncommitted pending ORM changes."""


class _ProcessingCancelledError(PodLensError):
    """Internal sentinel for cooperative async/thread cancellation."""


class _InProcessTranscriptGuard:
    """Single-process reference-counted mutex table keyed by (engine_key, transcript_id)."""

    def __init__(self) -> None:
        self._table_lock = Lock()
        self._entries: dict[tuple[str, int], list] = {}  # key -> [Lock, ref_count]

    @contextmanager
    def acquire(
        self,
        key: tuple[str, int],
        *,
        blocking: bool = True,
        timeout: float | None = None,
    ) -> Iterator[None]:
        with self._table_lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = [Lock(), 0]
                self._entries[key] = entry
            entry[1] += 1
            lock: Lock = entry[0]

        acquired = False
        try:
            if not blocking:
                acquired = lock.acquire(blocking=False)
            elif timeout is not None:
                acquired = lock.acquire(timeout=max(0.0, float(timeout)))
            else:
                acquired = lock.acquire()

            if not acquired:
                raise ConcurrentProcessingError(
                    f"Transcript '{key[1]}' is already being processed concurrently in this process."
                )
            yield
        finally:
            if acquired:
                lock.release()
            with self._table_lock:
                cur = self._entries.get(key)
                if cur is not None:
                    cur[1] -= 1
                    if cur[1] <= 0:
                        self._entries.pop(key, None)

    def is_active(self, key: tuple[str, int]) -> bool:
        """Return True if an in-process worker currently holds the mutex for *key*."""
        with self._table_lock:
            entry = self._entries.get(key)
            return bool(entry is not None and entry[0].locked())

    def wait_until_idle(
        self,
        key: tuple[str, int],
        *,
        timeout: float | None = None,
    ) -> bool:
        """Wait until *key* is idle in this process (without holding DB locks).

        Returns True if idle (or already idle), False if *timeout* elapsed.
        """
        with self._table_lock:
            entry = self._entries.get(key)
            if entry is None or not entry[0].locked():
                return True
            entry[1] += 1
            lock: Lock = entry[0]

        acquired = False
        try:
            if timeout is not None:
                acquired = lock.acquire(timeout=max(0.0, float(timeout)))
            else:
                acquired = lock.acquire()
            return acquired
        finally:
            if acquired:
                lock.release()
            with self._table_lock:
                cur = self._entries.get(key)
                if cur is not None:
                    cur[1] -= 1
                    if cur[1] <= 0:
                        self._entries.pop(key, None)


_IN_PROCESS_GUARD = _InProcessTranscriptGuard()


def is_transcript_intelligence_active(engine_key: str, transcript_id: int) -> bool:
    """Return True if Phase 3 transcript intelligence holds the guard for (engine_key, transcript_id)."""
    return _IN_PROCESS_GUARD.is_active((engine_key, int(transcript_id)))


def wait_for_transcript_intelligence_idle(
    engine_key: str,
    transcript_id: int,
    *,
    timeout: float | None = None,
) -> bool:
    """Wait outside DB transactions until Phase 3 finishes for (engine_key, transcript_id)."""
    return _IN_PROCESS_GUARD.wait_until_idle((engine_key, int(transcript_id)), timeout=timeout)

_SHARED_SUM_LOCK = Lock()
_SHARED_SUM_SERVICES: dict[tuple, TranscriptSummarizationService] = {}

_SHARED_ORCH_LOCK = Lock()
_SHARED_ORCH_SERVICES: dict[tuple, "TranscriptIntelligenceService"] = {}


def _summarization_settings_key(cfg: Settings) -> tuple:
    return (
        cfg.llm_api_key or "",
        cfg.resolved_summary_model(),
        cfg.llm_api_base or "",
        cfg.summary_prompt_version,
        int(cfg.summary_short_transcript_max_tokens),
        int(cfg.summary_chunk_max_input_tokens),
        int(cfg.summary_chunk_max_output_tokens),
        int(cfg.summary_reduce_max_output_tokens),
        cfg.summary_reasoning_effort or "",
        int(cfg.summary_tpm_budget),
        float(cfg.summary_timeout_seconds),
        int(cfg.summary_max_retries),
        float(cfg.topic_span_merge_gap_seconds),
    )


def get_shared_summarization_service(
    settings: Settings | None = None,
) -> TranscriptSummarizationService:
    """Return a shared, thread-safe TranscriptSummarizationService preserving TPM pacing."""
    cfg = settings or get_settings()
    key = _summarization_settings_key(cfg)
    with _SHARED_SUM_LOCK:
        svc = _SHARED_SUM_SERVICES.get(key)
        if svc is None:
            svc = TranscriptSummarizationService(
                api_key=cfg.llm_api_key,
                model=cfg.resolved_summary_model(),
                api_base=cfg.llm_api_base,
                prompt_version=cfg.summary_prompt_version,
                short_transcript_max_tokens=cfg.summary_short_transcript_max_tokens,
                chunk_max_input_tokens=cfg.summary_chunk_max_input_tokens,
                chunk_max_output_tokens=cfg.summary_chunk_max_output_tokens,
                reduce_max_output_tokens=cfg.summary_reduce_max_output_tokens,
                reasoning_effort=cfg.summary_reasoning_effort,
                tpm_budget=cfg.summary_tpm_budget,
                timeout_seconds=cfg.summary_timeout_seconds,
                max_retries=cfg.summary_max_retries,
                span_merge_gap_seconds=cfg.topic_span_merge_gap_seconds,
            )
            _SHARED_SUM_SERVICES[key] = svc
        return svc


def get_shared_transcript_intelligence_service(
    settings: Settings | None = None,
    *,
    session_factory: Callable[[], Session] | None = SessionLocal,
) -> "TranscriptIntelligenceService":
    """Return a shared, thread-safe TranscriptIntelligenceService reusing shared sub-services."""
    cfg = settings or get_settings()
    key = (
        _summarization_settings_key(cfg),
        cfg.embedding_model_name,
        cfg.embedding_model_revision,
        int(cfg.embedding_dimensions),
        int(cfg.embedding_max_seq_length),
        int(cfg.embedding_batch_size),
        bool(cfg.embedding_local_files_only),
        int(cfg.topic_bertopic_min_segments),
        cfg.topic_clustering_algorithm_version,
        int(cfg.topic_random_state),
        int(cfg.topic_min_cluster_size),
        float(cfg.topic_span_merge_gap_seconds),
        bool(cfg.topic_llm_refine_labels),
        id(session_factory) if session_factory is not None else 0,
    )
    with _SHARED_ORCH_LOCK:
        svc = _SHARED_ORCH_SERVICES.get(key)
        if svc is None:
            svc = TranscriptIntelligenceService.from_settings(
                cfg, session_factory=session_factory
            )
            _SHARED_ORCH_SERVICES[key] = svc
        return svc


@dataclass(frozen=True)
class EmbeddingStageOutcome:
    status: str  # "completed" | "failed" | "skipped"
    model_name: str
    model_revision: str | None
    embedding_dim: int
    total_segments: int
    usable_segments: int
    cached_hits: int
    newly_embedded: int
    failed_segment_ids: list[int] = field(default_factory=list)
    reused_cached: bool = False
    error_message: str | None = None


@dataclass(frozen=True)
class TopicStageOutcome:
    status: str  # "completed" | "no_topics" | "insufficient_data" | "failed" | "skipped"
    clustering_method: str | None
    algorithm_version: str
    topic_count: int
    topics: list[ExtractedTopicItem] = field(default_factory=list)
    outlier_segment_indices: list[int] = field(default_factory=list)
    reused_cached: bool = False
    llm_refined: bool = False
    error_message: str | None = None


@dataclass(frozen=True)
class SummarizationStageOutcome:
    status: str  # "completed" | "failed" | "unavailable" | "skipped"
    summary_id: int | None = None
    summary_version: int | None = None
    summary_text: str | None = None
    key_points: list[dict] = field(default_factory=list)
    token_usage: dict = field(default_factory=dict)
    chunks_total: int = 0
    chunks_completed: int = 0
    reused_cached: bool = False
    resumed_from_checkpoint: bool = False
    error_message: str | None = None


@dataclass(frozen=True)
class TranscriptIntelligenceResult:
    video_id: str
    transcript_id: int | None
    transcript_version: int | None
    selection_mode: str | None
    processing_run_id: int | None
    status: str  # "completed" | "partial" | "failed" | "unavailable"
    current_stage: str
    failure_stage: str | None = None
    error_message: str | None = None
    warnings: list[str] = field(default_factory=list)
    reused_cached: bool = False
    force_reprocess: bool = False
    recovered_stale_run_ids: list[int] = field(default_factory=list)
    embedding: EmbeddingStageOutcome | None = None
    topics: TopicStageOutcome | None = None
    summarization: SummarizationStageOutcome | None = None


@dataclass(frozen=True)
class _ResolvedTranscriptTarget:
    video_id: str
    transcript: Transcript
    selection_mode: str


class TranscriptIntelligenceService:
    """Orchestrates Option C transcript resolution -> embeddings -> topics -> summarization."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService,
        topic_service: TopicExtractionService,
        summarization_service: TranscriptSummarizationService,
        session_factory: Callable[[], Session] | None = SessionLocal,
        span_merge_gap_seconds: float | None = None,
        continue_on_topic_failure: bool = True,
        raise_on_unavailable: bool = False,
        recover_stale_runs: bool = True,
    ) -> None:
        self._embedding_service = embedding_service
        self._topic_service = topic_service
        self._summarization_service = summarization_service
        self._session_factory = session_factory
        self._span_merge_gap_seconds = float(
            span_merge_gap_seconds
            if span_merge_gap_seconds is not None
            else getattr(summarization_service, "_span_merge_gap_seconds", 90.0)
        )
        self._continue_on_topic_failure = bool(continue_on_topic_failure)
        self._raise_on_unavailable = bool(raise_on_unavailable)
        self._recover_stale_runs_enabled = bool(recover_stale_runs)

    @property
    def embedding_service(self) -> EmbeddingService:
        return self._embedding_service

    @property
    def topic_service(self) -> TopicExtractionService:
        return self._topic_service

    @property
    def summarization_service(self) -> TranscriptSummarizationService:
        return self._summarization_service

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        session_factory: Callable[[], Session] | None = SessionLocal,
        continue_on_topic_failure: bool = True,
        raise_on_unavailable: bool = False,
    ) -> "TranscriptIntelligenceService":
        cfg = settings or get_settings()
        emb_svc = get_shared_embedding_service(
            model_name=cfg.embedding_model_name,
            model_revision=cfg.embedding_model_revision,
            expected_dim=cfg.embedding_dimensions,
            max_seq_length=cfg.embedding_max_seq_length,
            batch_size=cfg.embedding_batch_size,
            force_cpu=cfg.force_cpu,
            local_files_only=cfg.embedding_local_files_only,
        )
        sum_svc = get_shared_summarization_service(cfg)
        topic_svc = TopicExtractionService(
            embedding_service=emb_svc,
            bertopic_min_segments=cfg.topic_bertopic_min_segments,
            clustering_algorithm_version=cfg.topic_clustering_algorithm_version,
            random_state=cfg.topic_random_state,
            min_cluster_size=cfg.topic_min_cluster_size,
            multi_assign_min_similarity=cfg.topic_multi_assign_min_similarity,
            multi_assign_ratio_threshold=cfg.topic_multi_assign_ratio_threshold,
            multi_assign_max_per_segment=cfg.topic_multi_assign_max_per_segment,
            outlier_recovery_min_similarity=cfg.topic_outlier_recovery_min_similarity,
            span_merge_gap_seconds=cfg.topic_span_merge_gap_seconds,
            max_keywords=cfg.topic_max_keywords,
            llm_refine_labels=cfg.topic_llm_refine_labels,
            llm_api_key=cfg.llm_api_key,
            llm_model=cfg.resolved_summary_model(),
            llm_api_base=cfg.llm_api_base,
            llm_timeout_seconds=min(30.0, float(cfg.summary_timeout_seconds)),
        )
        return cls(
            embedding_service=emb_svc,
            topic_service=topic_svc,
            summarization_service=sum_svc,
            session_factory=session_factory,
            span_merge_gap_seconds=cfg.topic_span_merge_gap_seconds,
            continue_on_topic_failure=continue_on_topic_failure,
            raise_on_unavailable=raise_on_unavailable,
        )

    @staticmethod
    def _is_in_memory_bind(db: Session) -> bool:
        bind = db.get_bind()
        url = getattr(bind, "url", None)
        if url is None:
            return True
        driver = (getattr(url, "drivername", "") or "").lower()
        db_name = getattr(url, "database", None)
        query = getattr(url, "query", {}) or {}
        return driver.startswith("sqlite") and (
            db_name in (None, "", ":memory:") or query.get("mode") == "memory"
        )

    @classmethod
    def _engine_lock_key(cls, db: Session, transcript_id: int) -> tuple[str, int]:
        bind = db.get_bind()
        url = getattr(bind, "url", None)
        if url is None:
            return (f"unknown@{id(bind)}", int(transcript_id))
        driver = (getattr(url, "drivername", "") or "").lower()
        db_name = getattr(url, "database", None)
        if driver.startswith("sqlite"):
            if cls._is_in_memory_bind(db):
                return (f"{url}@{id(bind)}", int(transcript_id))
            resolved_path = os.path.normcase(str(Path(str(db_name)).resolve()))
            return (f"sqlite_file:{resolved_path}", int(transcript_id))
        return (str(url), int(transcript_id))

    @staticmethod
    def _assert_clean_caller_session(db: Session) -> None:
        if db.new or db.dirty or db.deleted:
            raise DirtySessionError(
                "Caller-owned Session has pending uncommitted ORM changes; commit/rollback or isolate "
                "before invoking TranscriptIntelligenceService, or omit db to use session_factory."
            )

    def _unavailable_result(
        self,
        *,
        video_id: str,
        transcript_id: int | None,
        selection_mode: str | None,
        message: str,
    ) -> TranscriptIntelligenceResult:
        return TranscriptIntelligenceResult(
            video_id=video_id,
            transcript_id=transcript_id,
            transcript_version=None,
            selection_mode=selection_mode,
            processing_run_id=None,
            status="unavailable",
            current_stage="transcript_resolution",
            failure_stage="transcript_resolution",
            error_message=message,
            warnings=[message],
        )

    def _resolve_for_video(
        self,
        db: Session,
        video_id: str,
        *,
        transcript_id: int | None = None,
    ) -> _ResolvedTranscriptTarget | TranscriptIntelligenceResult:
        video = repository.get_video_by_video_id(db, video_id)
        if video is None:
            if transcript_id is not None:
                raise InvalidTranscriptSelectionError(
                    f"Video '{video_id}' does not exist; cannot bind manually requested transcript '{transcript_id}'."
                )
            msg = f"Video '{video_id}' was not found."
            if self._raise_on_unavailable:
                raise VideoNotFoundError(msg)
            return self._unavailable_result(
                video_id=video_id,
                transcript_id=None,
                selection_mode=None,
                message=msg,
            )

        if transcript_id is not None:
            candidate = repository.get_transcript_by_id(db, transcript_id)
            if candidate is None or candidate.video_id != video.id:
                raise InvalidTranscriptSelectionError(
                    f"Selected transcript '{transcript_id}' does not exist for video '{video_id}'."
                )
            if candidate.status != TranscriptStatus.AVAILABLE:
                raise InvalidTranscriptSelectionError(
                    f"Selected transcript '{candidate.id}' (version {candidate.version_number}) "
                    f"is unavailable (status: '{candidate.status.value}')."
                )
            return _ResolvedTranscriptTarget(
                video_id=video_id,
                transcript=candidate,
                selection_mode=TranscriptSelectionMode.MANUAL.value,
            )

        pref = repository.get_transcript_preference(db, video.id)
        mode = (
            pref.selection_mode.value
            if pref is not None
            else TranscriptSelectionMode.AUTOMATIC.value
        )
        resolved = repository.resolve_selected_transcript(db, video.id)
        if resolved is None:
            msg = f"No available transcript found for video '{video_id}'."
            if self._raise_on_unavailable:
                raise TranscriptUnavailableError(msg)
            return self._unavailable_result(
                video_id=video_id,
                transcript_id=None,
                selection_mode=mode,
                message=msg,
            )
        return _ResolvedTranscriptTarget(
            video_id=video_id,
            transcript=resolved,
            selection_mode=mode,
        )

    def _resolve_by_transcript_id(
        self, db: Session, transcript_id: int
    ) -> _ResolvedTranscriptTarget | TranscriptIntelligenceResult:
        candidate = repository.get_transcript_by_id(db, transcript_id)
        if candidate is None:
            msg = f"Transcript '{transcript_id}' was not found."
            if self._raise_on_unavailable:
                raise TranscriptUnavailableError(msg)
            return self._unavailable_result(
                video_id="",
                transcript_id=transcript_id,
                selection_mode=None,
                message=msg,
            )
        if candidate.status != TranscriptStatus.AVAILABLE:
            raise InvalidTranscriptSelectionError(
                f"Transcript '{candidate.id}' (version {candidate.version_number}) "
                f"is unavailable (status: '{candidate.status.value}')."
            )
        return _ResolvedTranscriptTarget(
            video_id=candidate.video.video_id,
            transcript=candidate,
            selection_mode=TranscriptSelectionMode.MANUAL.value,
        )

    @staticmethod
    def _build_derived_nlp_texts(
        segments: list[TranscriptSegment],
    ) -> tuple[list[int], dict[int, str]]:
        non_empty_indices: list[int] = []
        derived_by_id: dict[int, str] = {}
        for i, seg in enumerate(segments):
            cleaned = preprocess_segment_for_nlp(seg.text)
            if cleaned:
                non_empty_indices.append(i)
                derived_by_id[seg.id] = cleaned
        return non_empty_indices, derived_by_id

    def _recover_stale_runs(self, db: Session, transcript_id: int) -> list[int]:
        """Mark leftover active DB runs as FAILED once the single-process lock is held."""
        if not self._recover_stale_runs_enabled:
            return []
        runs = (
            db.query(TranscriptProcessingRun)
            .filter(
                TranscriptProcessingRun.transcript_id == transcript_id,
                TranscriptProcessingRun.status.in_(_ACTIVE_RUN_STATUSES),
            )
            .order_by(TranscriptProcessingRun.id.asc())
            .all()
        )
        recovered_ids: list[int] = []
        now = datetime.now(timezone.utc)
        for row in runs:
            prev_stage = row.status.value
            row.status = TranscriptProcessingStatus.FAILED
            if row.topics_status in ("pending", None):
                row.topics_status = "failed"
            if row.summary_status in ("pending", None):
                row.summary_status = "failed"
            row.error_message = (
                row.error_message
                or f"[{prev_stage}] Recovered stale or interrupted processing run."
            )
            row.completed_at = now
            recovered_ids.append(int(row.id))
        if recovered_ids:
            db.commit()
            logger.warning(
                "Recovered %d stale processing run(s) for transcript %d: %s",
                len(recovered_ids),
                transcript_id,
                recovered_ids,
            )
        return recovered_ids

    @staticmethod
    def _embedding_outcome_from_result(
        res: TranscriptEmbeddingResult, *, usable_segments: int, reused_cached: bool
    ) -> EmbeddingStageOutcome:
        return EmbeddingStageOutcome(
            status="completed" if res.complete else "failed",
            model_name=res.model_name,
            model_revision=res.model_revision,
            embedding_dim=res.embedding_dim,
            total_segments=res.total_segments,
            usable_segments=usable_segments,
            cached_hits=res.cached_hits,
            newly_embedded=res.newly_embedded,
            failed_segment_ids=list(res.failed_segment_ids),
            reused_cached=reused_cached,
            error_message=_sanitize_error_message("; ".join(res.errors))
            if res.errors
            else None,
        )

    @staticmethod
    def _topic_outcome_from_result(res: TopicExtractionResult) -> TopicStageOutcome:
        return TopicStageOutcome(
            status=res.status,
            clustering_method=res.clustering_method,
            algorithm_version=res.algorithm_version,
            topic_count=len(res.topics),
            topics=list(res.topics),
            outlier_segment_indices=list(res.outlier_segment_indices),
            reused_cached=res.reused_cached,
            llm_refined=res.llm_refined,
            error_message=None,
        )

    @staticmethod
    def _summary_outcome_from_result(
        res: SummarizationResult,
    ) -> SummarizationStageOutcome:
        return SummarizationStageOutcome(
            status=res.status,
            summary_id=res.summary_id,
            summary_version=res.summary_version,
            summary_text=res.summary_text,
            key_points=list(res.key_points),
            token_usage=dict(res.token_usage),
            chunks_total=res.chunks_total,
            chunks_completed=res.chunks_completed,
            reused_cached=res.reused_cached,
            resumed_from_checkpoint=res.resumed_from_checkpoint,
            error_message=_sanitize_error_message(res.error_message),
        )

    def _try_fast_cached_result(
        self,
        db: Session,
        *,
        target: _ResolvedTranscriptTarget,
        segments: list[TranscriptSegment],
        non_empty_indices: list[int],
        derived_by_id: dict[int, str],
        content_hash: str,
        include_topics: bool,
        recovered_stale_ids: list[int],
    ) -> TranscriptIntelligenceResult | None:
        if len(non_empty_indices) == 0:
            return None

        transcript = target.transcript
        algo_id = self._topic_service._algorithm_identifier()
        latest_run = repository.get_latest_successful_processing_run(
            db,
            transcript.id,
            content_hash=content_hash,
            algorithm_version=algo_id,
        )
        if (
            latest_run is None
            or latest_run.status != TranscriptProcessingStatus.COMPLETED
            or latest_run.summary_status != "completed"
        ):
            return None

        try:
            rev = self._embedding_service.resolve_revision()
        except Exception:
            return None

        expected_hashes = {
            seg.id: compute_segment_text_hash(derived_by_id.get(seg.id, seg.text))
            for seg in segments
        }
        if not repository.is_embedding_cache_valid(
            db,
            transcript.id,
            model_name=self._embedding_service.model_name,
            model_revision=rev,
            embedding_dim=self._embedding_service.expected_dim,
            expected_hashes=expected_hashes,
        ):
            return None

        stored_topics = repository.get_topics_for_transcript(db, transcript.id)
        if len(non_empty_indices) < 3:
            if latest_run.topics_status != "insufficient_data" or len(stored_topics) != 0:
                return None
        else:
            if latest_run.topics_status not in ("completed", "no_topics"):
                return None
            try:
                prev_snap = json.loads(latest_run.config_snapshot_json or "{}")
            except json.JSONDecodeError:
                return None
            if prev_snap != self._topic_service._config_snapshot(rev):
                return None
            if latest_run.topics_status == "no_topics" and len(stored_topics) != 0:
                return None
            if latest_run.topics_status == "completed" and len(stored_topics) == 0:
                return None

        # Reuse Stage 5 canonical cache compatibility check rather than duplicating signature logic
        cached_sum = self._summarization_service.find_cached_summary(
            db,
            transcript.id,
            include_topics=include_topics,
            expected_content_hash=content_hash,
        )
        if cached_sum is None:
            return None

        topic_res = self._topic_service.extract_topics_for_transcript(
            db, transcript.id, force_reprocess=False, manage_run_record=False
        )
        sum_res = self._summarization_service.summarize_transcript(
            db,
            transcript.id,
            force_reprocess=False,
            include_topics=include_topics,
            fail_on_error=False,
        )
        if not (topic_res.reused_cached and sum_res.reused_cached):
            return None

        emb_outcome = EmbeddingStageOutcome(
            status="completed",
            model_name=self._embedding_service.model_name,
            model_revision=rev,
            embedding_dim=self._embedding_service.expected_dim,
            total_segments=len(segments),
            usable_segments=len(non_empty_indices),
            cached_hits=len(segments),
            newly_embedded=0,
            failed_segment_ids=[],
            reused_cached=True,
        )
        topic_outcome = self._topic_outcome_from_result(topic_res)
        sum_outcome = self._summary_outcome_from_result(sum_res)
        warnings = list(dict.fromkeys([*topic_res.warnings, *sum_res.warnings]))
        return TranscriptIntelligenceResult(
            video_id=target.video_id,
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            selection_mode=target.selection_mode,
            processing_run_id=latest_run.id,
            status="completed",
            current_stage="completed",
            failure_stage=None,
            error_message=None,
            warnings=warnings,
            reused_cached=True,
            force_reprocess=False,
            recovered_stale_run_ids=recovered_stale_ids,
            embedding=emb_outcome,
            topics=topic_outcome,
            summarization=sum_outcome,
        )

    @staticmethod
    def _check_cancelled(cancel_event: Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise _ProcessingCancelledError("Processing cancelled before stage execution.")

    def _fail_empty_transcript(
        self,
        db: Session,
        *,
        target: _ResolvedTranscriptTarget,
        run_id: int,
        algo_id: str,
        raw_segment_count: int,
        force_reprocess: bool,
        recovered_stale_ids: list[int],
    ) -> TranscriptIntelligenceResult:
        msg = (
            f"Transcript '{target.transcript.id}' contains no usable segments "
            f"({raw_segment_count} raw segments)."
        )
        run_row = repository.get_transcript_processing_run(db, run_id)
        assert run_row is not None
        repository.update_transcript_processing_run(
            db,
            run_row,
            status=TranscriptProcessingStatus.FAILED,
            topic_count=0,
            topics_status="insufficient_data",
            summary_status="unavailable",
            warnings=[msg],
            error_message=msg,
        )
        db.commit()
        return TranscriptIntelligenceResult(
            video_id=target.video_id,
            transcript_id=target.transcript.id,
            transcript_version=target.transcript.version_number,
            selection_mode=target.selection_mode,
            processing_run_id=run_id,
            status="failed",
            current_stage="transcript_validation",
            failure_stage="transcript_validation",
            error_message=msg,
            warnings=[msg],
            reused_cached=False,
            force_reprocess=force_reprocess,
            recovered_stale_run_ids=recovered_stale_ids,
            embedding=EmbeddingStageOutcome(
                status="skipped",
                model_name=self._embedding_service.model_name,
                model_revision=None,
                embedding_dim=self._embedding_service.expected_dim,
                total_segments=raw_segment_count,
                usable_segments=0,
                cached_hits=0,
                newly_embedded=0,
                error_message=msg,
            ),
            topics=TopicStageOutcome(
                status="insufficient_data",
                clustering_method="insufficient_data",
                algorithm_version=algo_id,
                topic_count=0,
            ),
            summarization=SummarizationStageOutcome(
                status="unavailable",
                error_message=msg,
            ),
        )

    def _run_embedding_stage(
        self,
        db: Session,
        *,
        transcript_id: int,
        run_id: int,
        derived_by_id: dict[int, str],
        usable_segments: int,
    ) -> tuple[TranscriptEmbeddingResult, EmbeddingStageOutcome]:
        run_row = repository.get_transcript_processing_run(db, run_id)
        assert run_row is not None
        repository.update_transcript_processing_run(
            db, run_row, status=TranscriptProcessingStatus.EMBEDDING
        )
        db.commit()

        emb_result = self._embedding_service.embed_transcript_segments(
            db,
            transcript_id,
            texts_by_segment_id=derived_by_id,
            fail_on_batch_error=False,
        )
        emb_reused = (
            emb_result.complete
            and emb_result.cached_hits == emb_result.total_segments
            and emb_result.newly_embedded == 0
        )
        emb_outcome = self._embedding_outcome_from_result(
            emb_result,
            usable_segments=usable_segments,
            reused_cached=emb_reused,
        )
        if emb_result.complete:
            run_row = repository.get_transcript_processing_run(db, run_id)
            assert run_row is not None
            run_row.config_snapshot_json = json.dumps(
                self._topic_service._config_snapshot(emb_result.model_revision),
                sort_keys=True,
            )
            db.commit()
        else:
            # Persist any completed earlier batches so retry resumes incrementally
            db.commit()
        return emb_result, emb_outcome

    def _run_topic_stage(
        self,
        db: Session,
        *,
        transcript_id: int,
        run_id: int,
        algo_id: str,
        force_reprocess: bool,
        warnings: list[str],
    ) -> tuple[TopicStageOutcome, bool, str | None]:
        run_row = repository.get_transcript_processing_run(db, run_id)
        assert run_row is not None
        repository.update_transcript_processing_run(
            db, run_row, status=TranscriptProcessingStatus.CLUSTERING
        )
        db.commit()

        try:
            topic_res = self._topic_service.extract_topics_for_transcript(
                db,
                transcript_id,
                force_reprocess=force_reprocess,
                manage_run_record=False,
            )
            warnings.extend(topic_res.warnings)
            topic_outcome = self._topic_outcome_from_result(topic_res)
            run_row = repository.get_transcript_processing_run(db, run_id)
            assert run_row is not None
            repository.update_transcript_processing_run(
                db,
                run_row,
                topic_count=len(topic_res.topics),
                topics_status=topic_res.status,
                warnings=list(dict.fromkeys(warnings)),
            )
            db.commit()
            return topic_outcome, False, None
        except Exception as exc:
            db.rollback()
            topic_err = (
                _sanitize_error_message(f"[clustering] {exc}")
                or "[clustering] Topic extraction failed."
            )
            warnings.append(topic_err)
            outcome = TopicStageOutcome(
                status="failed",
                clustering_method=None,
                algorithm_version=algo_id,
                topic_count=0,
                error_message=topic_err,
            )
            return outcome, True, topic_err

    def _run_summarization_stage(
        self,
        db: Session,
        *,
        transcript_id: int,
        run_id: int,
        force_reprocess: bool,
        include_topics: bool,
        warnings: list[str],
        checkpoint_session_factory: Callable[[], Session] | None = None,
        cancel_event: Event | None = None,
    ) -> SummarizationStageOutcome:
        run_row = repository.get_transcript_processing_run(db, run_id)
        assert run_row is not None
        repository.update_transcript_processing_run(
            db, run_row, status=TranscriptProcessingStatus.SUMMARIZING
        )
        db.commit()

        try:
            if checkpoint_session_factory is not None:
                sum_res = self._summarization_service.summarize_transcript(
                    None,
                    transcript_id,
                    force_reprocess=force_reprocess,
                    include_topics=include_topics,
                    fail_on_error=False,
                    session_factory=checkpoint_session_factory,
                    cancel_event=cancel_event,
                )
            else:
                sum_res = self._summarization_service.summarize_transcript(
                    db,
                    transcript_id,
                    force_reprocess=force_reprocess,
                    include_topics=include_topics,
                    fail_on_error=False,
                    commit_checkpoints=True,
                    cancel_event=cancel_event,
                )
                db.commit()
            warnings.extend(sum_res.warnings)
            return self._summary_outcome_from_result(sum_res)
        except SummarizationCancelledError:
            raise
        except Exception as exc:
            db.rollback()
            err_sum = (
                _sanitize_error_message(f"[summarization] {exc}")
                or "[summarization] Unexpected failure."
            )
            warnings.append(err_sum)
            return SummarizationStageOutcome(status="failed", error_message=err_sum)

    def _execute_on_session(
        self,
        db: Session,
        *,
        target: _ResolvedTranscriptTarget,
        force_reprocess: bool,
        include_topics: bool,
        cancel_event: Event | None,
        wait_for_active: bool,
        active_wait_timeout: float | None,
        caller_owned: bool = False,
    ) -> TranscriptIntelligenceResult:
        transcript = target.transcript
        transcript_id = int(transcript.id)
        transcript_version = int(transcript.version_number)
        video_id_str = target.video_id
        selection_mode_str = target.selection_mode
        lock_key = self._engine_lock_key(db, transcript_id)
        ckpt_factory = (
            self._session_factory
            if (not caller_owned and self._session_factory is not None and not self._is_in_memory_bind(db))
            else None
        )

        with _IN_PROCESS_GUARD.acquire(
            lock_key,
            blocking=wait_for_active,
            timeout=active_wait_timeout,
        ):
            self._check_cancelled(cancel_event)
            recovered_stale_ids = self._recover_stale_runs(db, transcript.id)

            segments = repository.get_transcript_segments(db, transcript.id)
            content_hash = compute_transcript_content_hash(
                segments, transcript.timestamp_available
            )
            non_empty_indices, derived_by_id = self._build_derived_nlp_texts(segments)

            if not force_reprocess:
                cached = self._try_fast_cached_result(
                    db,
                    target=target,
                    segments=segments,
                    non_empty_indices=non_empty_indices,
                    derived_by_id=derived_by_id,
                    content_hash=content_hash,
                    include_topics=include_topics,
                    recovered_stale_ids=recovered_stale_ids,
                )
                if cached is not None:
                    return cached

            algo_id = self._topic_service._algorithm_identifier()
            run_row = repository.create_transcript_processing_run(
                db,
                transcript.id,
                content_hash=content_hash,
                algorithm_version=algo_id,
                config_snapshot=self._topic_service._config_snapshot("pending"),
                force_reprocess=force_reprocess,
            )
            db.commit()
            run_id = run_row.id

            warnings: list[str] = []
            current_stage = "transcript_validation"
            emb_outcome: EmbeddingStageOutcome | None = None
            topic_outcome: TopicStageOutcome | None = None
            sum_outcome: SummarizationStageOutcome | None = None

            try:
                if not segments or not non_empty_indices:
                    return self._fail_empty_transcript(
                        db,
                        target=target,
                        run_id=run_id,
                        algo_id=algo_id,
                        raw_segment_count=len(segments),
                        force_reprocess=force_reprocess,
                        recovered_stale_ids=recovered_stale_ids,
                    )

                self._check_cancelled(cancel_event)
                current_stage = "embedding"
                emb_result, emb_outcome = self._run_embedding_stage(
                    db,
                    transcript_id=transcript.id,
                    run_id=run_id,
                    derived_by_id=derived_by_id,
                    usable_segments=len(non_empty_indices),
                )
                if not emb_result.complete:
                    err_msg = "[embedding] " + (
                        emb_outcome.error_message
                        or f"Incomplete embeddings for transcript {transcript.id}."
                    )
                    warnings.append(err_msg)
                    run_row = repository.get_transcript_processing_run(db, run_id)
                    assert run_row is not None
                    repository.update_transcript_processing_run(
                        db,
                        run_row,
                        status=TranscriptProcessingStatus.FAILED,
                        topic_count=0,
                        topics_status="skipped",
                        summary_status="skipped",
                        warnings=warnings,
                        error_message=err_msg,
                    )
                    db.commit()
                    return TranscriptIntelligenceResult(
                        video_id=target.video_id,
                        transcript_id=transcript.id,
                        transcript_version=transcript.version_number,
                        selection_mode=target.selection_mode,
                        processing_run_id=run_id,
                        status="failed",
                        current_stage="embedding",
                        failure_stage="embedding",
                        error_message=err_msg,
                        warnings=warnings,
                        reused_cached=False,
                        force_reprocess=force_reprocess,
                        recovered_stale_run_ids=recovered_stale_ids,
                        embedding=emb_outcome,
                        topics=TopicStageOutcome(
                            status="skipped",
                            clustering_method=None,
                            algorithm_version=algo_id,
                            topic_count=0,
                        ),
                        summarization=SummarizationStageOutcome(status="skipped"),
                    )

                self._check_cancelled(cancel_event)
                current_stage = "clustering"
                topic_outcome, topic_failed, topic_err = self._run_topic_stage(
                    db,
                    transcript_id=transcript.id,
                    run_id=run_id,
                    algo_id=algo_id,
                    force_reprocess=force_reprocess,
                    warnings=warnings,
                )
                if topic_failed:
                    run_row = repository.get_transcript_processing_run(db, run_id)
                    assert run_row is not None
                    if not self._continue_on_topic_failure:
                        repository.update_transcript_processing_run(
                            db,
                            run_row,
                            status=TranscriptProcessingStatus.FAILED,
                            topic_count=0,
                            topics_status="failed",
                            summary_status="skipped",
                            warnings=list(dict.fromkeys(warnings)),
                            error_message=topic_err,
                        )
                        db.commit()
                        return TranscriptIntelligenceResult(
                            video_id=target.video_id,
                            transcript_id=transcript.id,
                            transcript_version=transcript.version_number,
                            selection_mode=target.selection_mode,
                            processing_run_id=run_id,
                            status="failed",
                            current_stage="clustering",
                            failure_stage="clustering",
                            error_message=topic_err,
                            warnings=list(dict.fromkeys(warnings)),
                            reused_cached=False,
                            force_reprocess=force_reprocess,
                            recovered_stale_run_ids=recovered_stale_ids,
                            embedding=emb_outcome,
                            topics=topic_outcome,
                            summarization=SummarizationStageOutcome(status="skipped"),
                        )
                    repository.update_transcript_processing_run(
                        db,
                        run_row,
                        topic_count=0,
                        topics_status="failed",
                        warnings=list(dict.fromkeys(warnings)),
                        error_message=topic_err,
                    )
                    db.commit()

                self._check_cancelled(cancel_event)
                current_stage = "summarization"
                sum_outcome = self._run_summarization_stage(
                    db,
                    transcript_id=transcript_id,
                    run_id=run_id,
                    force_reprocess=force_reprocess,
                    include_topics=bool(include_topics and not topic_failed),
                    warnings=warnings,
                    checkpoint_session_factory=ckpt_factory,
                    cancel_event=cancel_event,
                )

                dedup_warnings = list(dict.fromkeys(warnings))
                if topic_failed and sum_outcome.status == "completed":
                    terminal_enum = TranscriptProcessingStatus.PARTIAL
                    failure_stage = "clustering"
                    final_err = topic_err
                elif topic_failed:
                    terminal_enum = TranscriptProcessingStatus.FAILED
                    failure_stage = "clustering"
                    parts = [p for p in (topic_err, sum_outcome.error_message) if p]
                    final_err = "; ".join(parts)
                elif sum_outcome.status == "completed":
                    terminal_enum = TranscriptProcessingStatus.COMPLETED
                    failure_stage = None
                    final_err = None
                else:
                    terminal_enum = TranscriptProcessingStatus.PARTIAL
                    failure_stage = "summarization"
                    raw_sum_err = (
                        sum_outcome.error_message
                        or f"Summarization ended with status '{sum_outcome.status}'."
                    )
                    final_err = (
                        raw_sum_err
                        if raw_sum_err.startswith("[summarization]")
                        else _sanitize_error_message(f"[summarization] {raw_sum_err}")
                    )

                run_row = repository.get_transcript_processing_run(db, run_id)
                assert run_row is not None
                repository.update_transcript_processing_run(
                    db,
                    run_row,
                    status=terminal_enum,
                    summary_status=sum_outcome.status,
                    warnings=dedup_warnings,
                    error_message=final_err,
                )
                db.commit()

                overall_cached = (
                    not force_reprocess
                    and terminal_enum == TranscriptProcessingStatus.COMPLETED
                    and emb_outcome.reused_cached
                    and topic_outcome.reused_cached
                    and sum_outcome.reused_cached
                )
                return TranscriptIntelligenceResult(
                    video_id=target.video_id,
                    transcript_id=transcript.id,
                    transcript_version=transcript.version_number,
                    selection_mode=target.selection_mode,
                    processing_run_id=run_id,
                    status=terminal_enum.value,
                    current_stage=(
                        "completed"
                        if terminal_enum == TranscriptProcessingStatus.COMPLETED
                        else (failure_stage or current_stage)
                    ),
                    failure_stage=failure_stage,
                    error_message=final_err,
                    warnings=dedup_warnings,
                    reused_cached=overall_cached,
                    force_reprocess=force_reprocess,
                    recovered_stale_run_ids=recovered_stale_ids,
                    embedding=emb_outcome,
                    topics=topic_outcome,
                    summarization=sum_outcome,
                )

            except BaseException as exc:
                # Roll back only the uncommitted failing transaction; committed stages stay durable
                db.rollback()
                sanitized = _sanitize_error_message(f"[{current_stage}] {exc}")
                try:
                    run_row = repository.get_transcript_processing_run(db, run_id)
                    if run_row is not None and run_row.status in _ACTIVE_RUN_STATUSES:
                        topics_st = (
                            topic_outcome.status
                            if topic_outcome is not None
                            else ("skipped" if current_stage == "embedding" else "failed")
                        )
                        sum_st = (
                            sum_outcome.status
                            if sum_outcome is not None
                            else (
                                "skipped"
                                if current_stage in ("embedding", "clustering")
                                else "failed"
                            )
                        )
                        repository.update_transcript_processing_run(
                            db,
                            run_row,
                            status=TranscriptProcessingStatus.FAILED,
                            topics_status=topics_st,
                            summary_status=sum_st,
                            warnings=list(
                                dict.fromkeys(warnings + ([sanitized] if sanitized else []))
                            ),
                            error_message=sanitized,
                        )
                        db.commit()
                except Exception:
                    db.rollback()

                if isinstance(
                    exc,
                    (
                        _ProcessingCancelledError,
                        SummarizationCancelledError,
                        KeyboardInterrupt,
                        asyncio.CancelledError,
                    ),
                ):
                    raise

                dedup_warnings = list(
                    dict.fromkeys(warnings + ([sanitized] if sanitized else []))
                )
                return TranscriptIntelligenceResult(
                    video_id=video_id_str,
                    transcript_id=transcript_id,
                    transcript_version=transcript_version,
                    selection_mode=selection_mode_str,
                    processing_run_id=run_id,
                    status="failed",
                    current_stage=current_stage,
                    failure_stage=current_stage,
                    error_message=sanitized,
                    warnings=dedup_warnings,
                    reused_cached=False,
                    force_reprocess=force_reprocess,
                    recovered_stale_run_ids=recovered_stale_ids,
                    embedding=emb_outcome
                    or EmbeddingStageOutcome(
                        status="failed" if current_stage == "embedding" else "completed",
                        model_name=self._embedding_service.model_name,
                        model_revision=None,
                        embedding_dim=self._embedding_service.expected_dim,
                        total_segments=len(segments),
                        usable_segments=len(non_empty_indices),
                        cached_hits=0,
                        newly_embedded=0,
                        error_message=sanitized if current_stage == "embedding" else None,
                    ),
                    topics=topic_outcome
                    or TopicStageOutcome(
                        status="skipped",
                        clustering_method=None,
                        algorithm_version=algo_id,
                        topic_count=0,
                    ),
                    summarization=sum_outcome or SummarizationStageOutcome(status="skipped"),
                )

    def _run_with_session_policy(
        self,
        db: Session | None,
        fn: Callable[[Session, bool], TranscriptIntelligenceResult],
    ) -> TranscriptIntelligenceResult:
        if db is not None:
            self._assert_clean_caller_session(db)
            return fn(db, True)
        if self._session_factory is None:
            raise RuntimeError(
                "No SQLAlchemy session or session_factory was supplied to TranscriptIntelligenceService."
            )
        owned_db = self._session_factory()
        try:
            return fn(owned_db, False)
        finally:
            owned_db.close()

    def process_video(
        self,
        video_id: str,
        *,
        db: Session | None = None,
        transcript_id: int | None = None,
        force_reprocess: bool = False,
        include_topics: bool = True,
        wait_for_active: bool = True,
        active_wait_timeout: float | None = None,
        cancel_event: Event | None = None,
    ) -> TranscriptIntelligenceResult:
        """Resolve Option C transcript for video_id and run the Phase 3 pipeline synchronously."""

        def _exec(session: Session, caller_owned: bool) -> TranscriptIntelligenceResult:
            resolved = self._resolve_for_video(
                session, video_id, transcript_id=transcript_id
            )
            if isinstance(resolved, TranscriptIntelligenceResult):
                return resolved
            return self._execute_on_session(
                session,
                target=resolved,
                force_reprocess=force_reprocess,
                include_topics=include_topics,
                cancel_event=cancel_event,
                wait_for_active=wait_for_active,
                active_wait_timeout=active_wait_timeout,
                caller_owned=caller_owned,
            )

        return self._run_with_session_policy(db, _exec)

    def process_transcript(
        self,
        transcript_id: int,
        *,
        db: Session | None = None,
        force_reprocess: bool = False,
        include_topics: bool = True,
        wait_for_active: bool = True,
        active_wait_timeout: float | None = None,
        cancel_event: Event | None = None,
    ) -> TranscriptIntelligenceResult:
        """Run the Phase 3 pipeline synchronously for an explicit transcript_id."""

        def _exec(session: Session, caller_owned: bool) -> TranscriptIntelligenceResult:
            resolved = self._resolve_by_transcript_id(session, transcript_id)
            if isinstance(resolved, TranscriptIntelligenceResult):
                return resolved
            return self._execute_on_session(
                session,
                target=resolved,
                force_reprocess=force_reprocess,
                include_topics=include_topics,
                cancel_event=cancel_event,
                wait_for_active=wait_for_active,
                active_wait_timeout=active_wait_timeout,
                caller_owned=caller_owned,
            )

        return self._run_with_session_policy(db, _exec)

    async def process_video_async(
        self,
        video_id: str,
        *,
        transcript_id: int | None = None,
        force_reprocess: bool = False,
        include_topics: bool = True,
        wait_for_active: bool = True,
        active_wait_timeout: float | None = None,
        cancel_event: Event | None = None,
    ) -> TranscriptIntelligenceResult:
        """Run process_video off the asyncio event loop with a dedicated thread-local Session."""
        if self._session_factory is None:
            raise RuntimeError(
                "Async pipeline execution requires a session_factory so SQLAlchemy Sessions "
                "are never shared across threads."
            )
        local_cancel = cancel_event or Event()

        def _worker() -> TranscriptIntelligenceResult:
            owned_db = self._session_factory()  # type: ignore[misc]
            try:
                resolved = self._resolve_for_video(
                    owned_db, video_id, transcript_id=transcript_id
                )
                if isinstance(resolved, TranscriptIntelligenceResult):
                    return resolved
                return self._execute_on_session(
                    owned_db,
                    target=resolved,
                    force_reprocess=force_reprocess,
                    include_topics=include_topics,
                    cancel_event=local_cancel,
                    wait_for_active=wait_for_active,
                    active_wait_timeout=active_wait_timeout,
                )
            finally:
                owned_db.close()

        try:
            return await anyio.to_thread.run_sync(_worker, abandon_on_cancel=True)
        except BaseException:
            local_cancel.set()
            raise

    async def process_transcript_async(
        self,
        transcript_id: int,
        *,
        force_reprocess: bool = False,
        include_topics: bool = True,
        wait_for_active: bool = True,
        active_wait_timeout: float | None = None,
        cancel_event: Event | None = None,
    ) -> TranscriptIntelligenceResult:
        """Run process_transcript off the asyncio event loop with a dedicated thread-local Session."""
        if self._session_factory is None:
            raise RuntimeError(
                "Async pipeline execution requires a session_factory so SQLAlchemy Sessions "
                "are never shared across threads."
            )
        local_cancel = cancel_event or Event()

        def _worker() -> TranscriptIntelligenceResult:
            owned_db = self._session_factory()  # type: ignore[misc]
            try:
                resolved = self._resolve_by_transcript_id(owned_db, transcript_id)
                if isinstance(resolved, TranscriptIntelligenceResult):
                    return resolved
                return self._execute_on_session(
                    owned_db,
                    target=resolved,
                    force_reprocess=force_reprocess,
                    include_topics=include_topics,
                    cancel_event=local_cancel,
                    wait_for_active=wait_for_active,
                    active_wait_timeout=active_wait_timeout,
                )
            finally:
                owned_db.close()

        try:
            return await anyio.to_thread.run_sync(_worker, abandon_on_cancel=True)
        except BaseException:
            local_cancel.set()
            raise
