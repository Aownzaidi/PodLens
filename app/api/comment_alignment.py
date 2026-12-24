"""FastAPI endpoints and bounded local job manager for Module A Phase 4 Stage 6.

Exposes Stage 5 alignment orchestration and Stage 4B historical persistence under
``/api/videos/{video_id}/comment-alignment*`` without duplicating matching, caching,
compatibility, or orchestration logic.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Event, Lock
from typing import Callable, Iterator, Optional
from weakref import WeakKeyDictionary

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.auth import require_approved_user
from app.api.schemas import (
    CommentAlignmentCancelRequest,
    CommentAlignmentCancelResponse,
    CommentAlignmentDecisionOut,
    CommentAlignmentMatchesResponse,
    CommentAlignmentOverviewResponse,
    CommentAlignmentProcessRequest,
    CommentAlignmentProcessResponse,
    CommentAlignmentRunDetailResponse,
    CommentAlignmentRunSummaryOut,
    CommentAlignmentRunsResponse,
    CommentAlignmentSegmentMatchOut,
    CommentAlignmentSingleMatchResponse,
    CommentAlignmentStatusResponse,
    CommentAlignmentTopicRefOut,
)
from app.config import Settings
from app.core.exceptions import (
    AlignmentBusyError,
    AlignmentPersistenceError,
    ConcurrentAlignmentError,
    CorruptedAlignmentPersistenceError,
    HistoricalAlignmentIncompleteError,
    InvalidTranscriptSelectionError,
    TranscriptUnavailableError,
    VideoNotFoundError,
)
from app.database import repository
from app.database.alignment_repository import (
    _SUPPORTED_CLEAN_RUN_STATUSES,
    MAX_DECISIONS_PAGE_SIZE,
    RequestRowCache,
    get_alignment_decision_for_comment,
    get_alignment_decisions_page,
    get_comment_alignment_decisions_with_matches,
    get_latest_alignment_run,
    get_latest_clean_completed_alignment_run,
    get_latest_pending_alignment_run,
    list_alignment_runs_paginated,
    load_transcript_topic_links,
    reconstruct_alignment_result,
    validate_run_historical_completeness,
)
from app.database.connection import SessionLocal, engine as default_engine, get_db
from app.models.database_models import (
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAlignmentRunStatus,
    Transcript,
    TranscriptSelectionMode,
    TranscriptStatus,
    Video,
)
from app.services.alignment_compatibility import (
    compute_alignment_compatibility_fingerprint,
    compute_source_comment_snapshot_fingerprint,
    compute_transcript_segment_fingerprint,
    resolve_immutable_model_revision,
)
from app.services.alignment_orchestration_service import (
    AlignmentExecutionStage,
    AlignmentLifecycleStatus,
    AlignmentOrchestrationRequest,
    AlignmentOrchestrationResult,
    AlignmentOrchestrationService,
    _IN_PROCESS_ALIGNMENT_GUARD,
    _begin_consistent_deferred_read_tx,
    _engine_lock_key_from_session_factory,
    _sanitize_error_message,
    get_shared_alignment_orchestration_service,
)
from app.services.comment_alignment_service import (
    load_video_comments_for_alignment,
    prepare_comment_for_alignment,
)
from app.services.comment_matching import AlignmentMatchingConfig
from app.services.embedding_service import get_shared_embedding_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Comment Alignment"])

_BIND_FACTORIES_LOCK = Lock()
_BIND_SESSION_FACTORIES: WeakKeyDictionary[Engine, sessionmaker] = WeakKeyDictionary()

_VALID_DECISION_STATUSES = {
    "matched_semantic",
    "matched_timestamp_only",
    "matched_semantic_and_timestamp",
    "unmatched",
    "unresolved_conflict",
    "excluded",
    "failed",
}
_VALID_ALIGNMENT_SOURCES = {"semantic", "explicit_timestamp", "unmatched"}
_VALID_SPAM_STATUSES = {"spam", "not_spam", "unknown"}
_VALID_SORT_BY = {"decision_id", "comment_id", "like_count", "similarity"}
_VALID_SORT_ORDER = {"asc", "desc"}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@contextmanager
def _ca_error_guard(video_id: str) -> Iterator[None]:
    """Translate unexpected backend errors into sanitized HTTP 500 without leaking secrets/paths."""
    try:
        yield
    except HTTPException:
        raise
    except (HistoricalAlignmentIncompleteError, CorruptedAlignmentPersistenceError) as exc:
        raise HTTPException(
            status_code=422,
            detail=_sanitize_error_message(exc),
        ) from exc
    except AlignmentBusyError as exc:
        raise HTTPException(
            status_code=503,
            detail=_sanitize_error_message(exc),
        ) from exc
    except AlignmentPersistenceError as exc:
        raise HTTPException(
            status_code=500,
            detail=_sanitize_error_message(exc),
        ) from exc
    except Exception as exc:
        logger.exception(
            "Unexpected comment alignment API error for %s: %s",
            video_id,
            _sanitize_error_message(exc),
        )
        raise HTTPException(
            status_code=500,
            detail="Internal error while processing comment alignment request.",
        ) from exc


def _get_effective_settings() -> Settings:
    from app.api import routes as api_routes

    return api_routes.get_settings()


def _validate_video_id(video_id: str) -> str:
    from app.api.routes import _validate_youtube_video_id_param

    return _validate_youtube_video_id_param(video_id)


def _session_factory_for_db(db: Session) -> Callable[[], Session]:
    bind = db.get_bind()
    if isinstance(bind, Engine):
        if bind is default_engine:
            return SessionLocal
        with _BIND_FACTORIES_LOCK:
            factory = _BIND_SESSION_FACTORIES.get(bind)
            if factory is None:
                factory = sessionmaker(
                    bind=bind, autoflush=False, autocommit=False, future=True
                )
                _BIND_SESSION_FACTORIES[bind] = factory
            return factory
    return SessionLocal


def build_alignment_orchestration_service(
    settings: Settings,
    *,
    session_factory: Callable[[], Session],
) -> AlignmentOrchestrationService:
    """Construct or reuse the shared Stage 5 AlignmentOrchestrationService."""
    emb_svc = get_shared_embedding_service(
        model_name=settings.embedding_model_name,
        model_revision=settings.embedding_model_revision,
        expected_dim=settings.embedding_dimensions,
        max_seq_length=settings.embedding_max_seq_length,
        batch_size=settings.embedding_batch_size,
        force_cpu=settings.force_cpu,
        local_files_only=settings.embedding_local_files_only,
    )
    return get_shared_alignment_orchestration_service(
        settings,
        session_factory=session_factory,
        embedding_service=emb_svc,
    )


@dataclass
class _ActiveAlignmentJobEntry:
    job_id: str
    lock_key: tuple[str, int]
    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    force_reprocess: bool
    accepted_at: datetime
    lifecycle_status: str = "queued"
    execution_stage: str = AlignmentExecutionStage.RESOLVING_SNAPSHOT.value
    pending_run_id: int | None = None
    started: bool = False
    cancel_requested: bool = False
    cancel_event: Event = field(default_factory=Event)
    done_event: Event = field(default_factory=Event)
    task: asyncio.Task | None = None


@dataclass(frozen=True)
class _TerminalAlignmentJobSnapshot:
    job_id: str
    lock_key: tuple[str, int]
    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    accepted_at: datetime
    completed_at: datetime
    lifecycle_status: str
    persisted_status: str | None
    execution_stage: str
    result_run_id: int | None
    reused_cached: bool
    reused_comment_count: int
    newly_processed_comment_count: int
    cancel_requested: bool
    retry_recommended: bool
    error_message: str | None


class CommentAlignmentJobManager:
    """Single-process bounded background job coordinator for Phase 4 Stage 6."""

    def __init__(
        self,
        *,
        max_concurrent_jobs: int = 2,
        max_active_jobs: int = 64,
        max_recent_jobs: int = 256,
    ) -> None:
        self._max_concurrent_jobs = max(1, int(max_concurrent_jobs))
        self._max_active_jobs = max(1, int(max_active_jobs))
        self._max_recent_jobs = max(16, int(max_recent_jobs))
        self._lock = Lock()
        self._shutting_down: bool = False
        self._active_jobs: dict[tuple[str, int], _ActiveAlignmentJobEntry] = {}
        self._tasks: set[asyncio.Task] = set()
        self._recent_by_job_id: OrderedDict[str, _TerminalAlignmentJobSnapshot] = OrderedDict()
        self._latest_terminal_by_lock: dict[tuple[str, int], str] = {}
        self._loop_semaphores: WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = WeakKeyDictionary()

    def configure_bounds(
        self,
        *,
        max_concurrent_jobs: int,
        max_active_jobs: int,
        max_recent_jobs: int,
    ) -> None:
        with self._lock:
            self._max_concurrent_jobs = max(1, int(max_concurrent_jobs))
            self._max_active_jobs = max(1, int(max_active_jobs))
            self._max_recent_jobs = max(16, int(max_recent_jobs))
            while len(self._recent_by_job_id) > self._max_recent_jobs:
                evicted_id, evicted = self._recent_by_job_id.popitem(last=False)
                if self._latest_terminal_by_lock.get(evicted.lock_key) == evicted_id:
                    self._latest_terminal_by_lock.pop(evicted.lock_key, None)

    def startup(self, settings: Settings | None = None) -> None:
        with self._lock:
            self._shutting_down = False
            if settings is not None:
                self._max_concurrent_jobs = max(1, int(settings.alignment_job_max_concurrent))
                self._max_active_jobs = max(1, int(settings.alignment_job_max_active))
                self._max_recent_jobs = max(16, int(settings.alignment_job_max_recent))

    def is_shutting_down(self) -> bool:
        with self._lock:
            return self._shutting_down

    def _get_loop_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        sem = self._loop_semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(self._max_concurrent_jobs)
            self._loop_semaphores[loop] = sem
        return sem

    def get_active_job(self, lock_key: tuple[str, int]) -> _ActiveAlignmentJobEntry | None:
        with self._lock:
            entry = self._active_jobs.get(lock_key)
            if entry is not None and not entry.done_event.is_set():
                return entry
            return None

    def get_active_job_by_id(self, job_id: str) -> _ActiveAlignmentJobEntry | None:
        with self._lock:
            for entry in self._active_jobs.values():
                if entry.job_id == job_id and not entry.done_event.is_set():
                    return entry
            return None

    def get_terminal_job_by_id(self, job_id: str) -> _TerminalAlignmentJobSnapshot | None:
        with self._lock:
            return self._recent_by_job_id.get(job_id)

    def get_latest_terminal_job(
        self, lock_key: tuple[str, int]
    ) -> _TerminalAlignmentJobSnapshot | None:
        with self._lock:
            jid = self._latest_terminal_by_lock.get(lock_key)
            if not jid:
                return None
            return self._recent_by_job_id.get(jid)

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for e in self._active_jobs.values() if not e.done_event.is_set())

    def tracked_task_count(self) -> int:
        with self._lock:
            return len(self._tasks)

    def _record_terminal_unlocked(
        self,
        entry: _ActiveAlignmentJobEntry,
        *,
        lifecycle_status: str,
        persisted_status: str | None,
        execution_stage: str,
        result_run_id: int | None,
        reused_cached: bool,
        reused_comment_count: int,
        newly_processed_comment_count: int,
        retry_recommended: bool,
        error_message: str | None,
    ) -> None:
        snap = _TerminalAlignmentJobSnapshot(
            job_id=entry.job_id,
            lock_key=entry.lock_key,
            video_id=entry.video_id,
            transcript_id=entry.transcript_id,
            transcript_version=entry.transcript_version,
            selection_mode=entry.selection_mode,
            accepted_at=entry.accepted_at,
            completed_at=_utc_now(),
            lifecycle_status=lifecycle_status,
            persisted_status=persisted_status,
            execution_stage=execution_stage,
            result_run_id=result_run_id,
            reused_cached=bool(reused_cached),
            reused_comment_count=int(reused_comment_count),
            newly_processed_comment_count=int(newly_processed_comment_count),
            cancel_requested=bool(entry.cancel_requested),
            retry_recommended=bool(retry_recommended),
            error_message=_sanitize_error_message(error_message) if error_message else None,
        )
        self._recent_by_job_id[entry.job_id] = snap
        self._recent_by_job_id.move_to_end(entry.job_id)
        self._latest_terminal_by_lock[entry.lock_key] = entry.job_id
        while len(self._recent_by_job_id) > self._max_recent_jobs:
            evicted_id, evicted = self._recent_by_job_id.popitem(last=False)
            if self._latest_terminal_by_lock.get(evicted.lock_key) == evicted_id:
                self._latest_terminal_by_lock.pop(evicted.lock_key, None)

    def _on_task_done(self, task: asyncio.Task) -> None:
        try:
            if not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    logger.warning(
                        "Comment alignment task %s terminated with exception: %s",
                        task.get_name(),
                        _sanitize_error_message(exc),
                    )
        except Exception:
            pass
        finally:
            with self._lock:
                self._tasks.discard(task)

    async def _run_job(
        self,
        entry: _ActiveAlignmentJobEntry,
        orchestrator: AlignmentOrchestrationService,
    ) -> None:
        lifecycle_status = AlignmentLifecycleStatus.FAILED.value
        persisted_status: str | None = None
        execution_stage = AlignmentExecutionStage.FAILED.value
        result_run_id: int | None = None
        reused_cached = False
        reused_count = 0
        new_count = 0
        retry_recommended = True
        error_message: str | None = None

        def _on_stage(stage: AlignmentExecutionStage, _tid: int | None) -> None:
            try:
                with self._lock:
                    if not entry.done_event.is_set():
                        entry.execution_stage = stage.value
            except Exception:
                logger.debug("Ignoring stage callback error for job %s", entry.job_id, exc_info=True)

        def _on_pending(pending_id: int | None) -> None:
            try:
                with self._lock:
                    if not entry.done_event.is_set():
                        entry.pending_run_id = pending_id
            except Exception:
                logger.debug("Ignoring pending callback error for job %s", entry.job_id, exc_info=True)

        try:
            sem = self._get_loop_semaphore()
            async with sem:
                if self.is_shutting_down() or entry.cancel_event.is_set():
                    lifecycle_status = AlignmentLifecycleStatus.CANCELLED.value
                    execution_stage = AlignmentExecutionStage.CANCELLED.value
                    error_message = "[cancelled] Alignment job cancelled before worker execution."
                    return

                with self._lock:
                    entry.started = True
                    if not entry.cancel_requested:
                        entry.lifecycle_status = "running"

                req = AlignmentOrchestrationRequest(
                    video_id=entry.video_id,
                    transcript_id=entry.transcript_id,
                    force_reprocess=entry.force_reprocess,
                    raise_on_failure=False,
                    expected_selection_mode=entry.selection_mode,
                    expected_transcript_version=entry.transcript_version,
                )
                orch_result: AlignmentOrchestrationResult = await orchestrator.run_async(
                    req,
                    cancel_event=entry.cancel_event,
                    stage_callback=_on_stage,
                    pending_run_callback=_on_pending,
                )
                lifecycle_status = orch_result.lifecycle_status.value
                persisted_status = orch_result.run_status
                execution_stage = orch_result.execution_stage.value
                result_run_id = orch_result.run_id
                reused_cached = bool(orch_result.cache_reused)
                reused_count = int(orch_result.reused_comment_count)
                new_count = int(orch_result.newly_processed_comment_count)
                error_message = orch_result.error_message
                if orch_result.alignment_result is not None:
                    retry_recommended = bool(orch_result.alignment_result.retry_recommended)
                else:
                    retry_recommended = lifecycle_status in ("failed", "partial", "cancelled")

        except asyncio.CancelledError:
            entry.cancel_event.set()
            lifecycle_status = AlignmentLifecycleStatus.CANCELLED.value
            execution_stage = AlignmentExecutionStage.CANCELLED.value
            error_message = "[cancelled] Alignment job task cancelled."
        except (VideoNotFoundError, TranscriptUnavailableError, InvalidTranscriptSelectionError) as exc:
            lifecycle_status = AlignmentLifecycleStatus.FAILED.value
            execution_stage = AlignmentExecutionStage.FAILED.value
            error_message = _sanitize_error_message(exc)
        except Exception as exc:
            logger.exception(
                "Comment alignment job %s failed unexpectedly: %s",
                entry.job_id,
                _sanitize_error_message(exc),
            )
            lifecycle_status = AlignmentLifecycleStatus.FAILED.value
            execution_stage = AlignmentExecutionStage.FAILED.value
            error_message = _sanitize_error_message(exc)
        finally:
            with self._lock:
                entry.pending_run_id = None
                entry.lifecycle_status = lifecycle_status
                entry.execution_stage = execution_stage
                self._record_terminal_unlocked(
                    entry,
                    lifecycle_status=lifecycle_status,
                    persisted_status=persisted_status,
                    execution_stage=execution_stage,
                    result_run_id=result_run_id,
                    reused_cached=reused_cached,
                    reused_comment_count=reused_count,
                    newly_processed_comment_count=new_count,
                    retry_recommended=retry_recommended,
                    error_message=error_message,
                )
                entry.done_event.set()
                if self._active_jobs.get(entry.lock_key) is entry:
                    self._active_jobs.pop(entry.lock_key, None)

    def submit_or_coalesce(
        self,
        *,
        lock_key: tuple[str, int],
        video_id: str,
        transcript_id: int,
        transcript_version: int,
        selection_mode: str,
        force_reprocess: bool,
        orchestrator: AlignmentOrchestrationService,
    ) -> tuple[_ActiveAlignmentJobEntry, bool]:
        """Atomically register a new alignment job, coalesce compatible duplicate, or raise 409/503."""
        with self._lock:
            if self._shutting_down:
                raise HTTPException(
                    status_code=503,
                    detail="Service is shutting down and not accepting new comment alignment jobs.",
                )

            existing = self._active_jobs.get(lock_key)
            if existing is not None and not existing.done_event.is_set():
                if existing.force_reprocess or force_reprocess:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            "A conflicting comment alignment job is already active for this transcript "
                            f"(job_id={existing.job_id})."
                        ),
                    )
                if existing.cancel_requested:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            "An active comment alignment job is currently cancelling for this transcript "
                            f"(job_id={existing.job_id})."
                        ),
                    )
                return existing, True

            if _IN_PROCESS_ALIGNMENT_GUARD.is_active(lock_key):
                raise HTTPException(
                    status_code=409,
                    detail="Comment alignment is already active for this transcript.",
                )

            active_total = sum(
                1 for e in self._active_jobs.values() if not e.done_event.is_set()
            )
            if active_total >= self._max_active_jobs:
                raise HTTPException(
                    status_code=503,
                    detail="Comment alignment queue is currently at capacity; please retry shortly.",
                )

            entry = _ActiveAlignmentJobEntry(
                job_id=uuid.uuid4().hex,
                lock_key=lock_key,
                video_id=video_id,
                transcript_id=int(transcript_id),
                transcript_version=int(transcript_version),
                selection_mode=str(selection_mode),
                force_reprocess=bool(force_reprocess),
                accepted_at=_utc_now(),
            )
            self._latest_terminal_by_lock.pop(lock_key, None)
            task = asyncio.create_task(
                self._run_job(entry, orchestrator),
                name=f"ca-job-{transcript_id}-{entry.job_id[:8]}",
            )
            entry.task = task
            self._active_jobs[lock_key] = entry
            self._tasks.add(task)
            task.add_done_callback(self._on_task_done)
            return entry, False

    def request_cancel(self, entry: _ActiveAlignmentJobEntry) -> _ActiveAlignmentJobEntry:
        with self._lock:
            if not entry.done_event.is_set():
                entry.cancel_requested = True
                entry.cancel_event.set()
                entry.lifecycle_status = "cancellation_requested"
            return entry

    async def shutdown(self, timeout: float = 5.0) -> None:
        """Stop accepting jobs, signal cooperative cancellation, and wait up to timeout."""
        with self._lock:
            self._shutting_down = True
            entries = list(self._active_jobs.values())
            tasks = list(self._tasks)

        for entry in entries:
            entry.cancel_requested = True
            entry.cancel_event.set()
            if not entry.done_event.is_set():
                entry.lifecycle_status = "cancellation_requested"
            if not entry.started and entry.task is not None and not entry.task.done():
                entry.task.cancel()

        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=max(0.05, float(timeout)),
                )
            except asyncio.TimeoutError:
                still_running = [t for t in tasks if not t.done()]
                if still_running:
                    for task in still_running:
                        task.cancel()
                    await asyncio.gather(*still_running, return_exceptions=True)
                still_unwinding = [
                    e
                    for e in entries
                    if e.started and _IN_PROCESS_ALIGNMENT_GUARD.is_active(e.lock_key)
                ]
                if still_running or still_unwinding:
                    logger.warning(
                        "Timed out waiting %.2fs for %d comment alignment task(s) during shutdown; "
                        "synchronous worker(s) may still be unwinding under cooperative cancel_event.",
                        timeout,
                        max(len(still_running), len(still_unwinding)),
                    )


_ALIGNMENT_JOB_MANAGER = CommentAlignmentJobManager()


def startup_comment_alignment_jobs(settings: Settings | None = None) -> None:
    """Hook called by FastAPI lifespan startup."""
    _ALIGNMENT_JOB_MANAGER.startup(settings)


async def shutdown_comment_alignment_jobs(timeout: float = 5.0) -> None:
    """Hook called by FastAPI lifespan shutdown."""
    await _ALIGNMENT_JOB_MANAGER.shutdown(timeout=timeout)


def get_alignment_job_manager() -> CommentAlignmentJobManager:
    return _ALIGNMENT_JOB_MANAGER


def _resolve_video_and_transcript_ro(
    db: Session,
    video_id: str,
    *,
    transcript_id: int | None = None,
    video: Video | None = None,
) -> tuple[int, Transcript, str]:
    """Validate video_id, transcript ownership, and Option C resolution read-only.

    ``video`` lets the caller supply an already-loaded row so a single request does
    not re-SELECT it; when omitted the row is loaded here exactly as before.
    """
    if video is None:
        video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        raise HTTPException(
            status_code=404,
            detail=f"Video '{video_id}' not found. Run analysis first.",
        )

    if transcript_id is not None:
        tx = repository.get_transcript_by_id(db, int(transcript_id))
        if tx is None:
            raise HTTPException(
                status_code=404,
                detail=f"Transcript '{transcript_id}' not found.",
            )
        if int(tx.video_id) != int(video.id):
            raise HTTPException(
                status_code=422,
                detail=f"Transcript '{transcript_id}' does not belong to video '{video_id}'.",
            )
        if tx.status != TranscriptStatus.AVAILABLE:
            raise HTTPException(
                status_code=409,
                detail=f"Transcript '{transcript_id}' is unavailable (status: '{tx.status.value}').",
            )
        return int(video.id), tx, TranscriptSelectionMode.MANUAL.value

    pref = repository.get_transcript_preference(db, video.id)
    if pref is not None and pref.selection_mode == TranscriptSelectionMode.MANUAL:
        tx = (
            repository.get_transcript_by_id(db, int(pref.selected_transcript_id))
            if pref.selected_transcript_id is not None
            else None
        )
        if tx is None or int(tx.video_id) != int(video.id) or tx.status != TranscriptStatus.AVAILABLE:
            raise HTTPException(
                status_code=409,
                detail="Saved manual transcript selection is invalid or unavailable.",
            )
        return int(video.id), tx, TranscriptSelectionMode.MANUAL.value

    # `pref` was already read just above; pass it through so Option C resolution
    # does not re-SELECT video_transcript_preferences for the same video.
    tx = repository.resolve_selected_transcript(db, video.id, pref=pref)
    if tx is None:
        raise HTTPException(
            status_code=404,
            detail=f"No available transcript found for video '{video_id}'.",
        )
    return int(video.id), tx, TranscriptSelectionMode.AUTOMATIC.value


def _resolve_access_and_transcript_ro(
    db: Session,
    user,
    video_id: str,
    *,
    transcript_id: int | None = None,
) -> tuple[int, Transcript, str]:
    """Ownership check + Option C transcript resolution with one video SELECT.

    The access decision is unchanged: the same ``check_video_ownership_for_user``
    verdict produces the same 404, and the same transcript resolution rules apply.
    The only difference is that the ``videos`` row is read once per request and
    reused for both steps instead of being read once for each.
    """
    video = repository.get_video_by_video_id(db, video_id)
    if not repository.check_video_ownership_for_user(db, user, video_id, video=video):
        db.rollback()
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
    return _resolve_video_and_transcript_ro(
        db, video_id, transcript_id=transcript_id, video=video
    )


def currentness_prelude_ro(
    *,
    clean_run: CommentAlignmentRun | None,
    latest_attempt: CommentAlignmentRun | None,
    lock_key: tuple[str, int],
) -> tuple[str, list[str]] | None:
    """Cheap currentness branches that need no DB reads and no embedding model.

    Returns ``(status, reasons)`` when one of the cheap branches decides the
    outcome, or ``None`` when the caller must fall through to the expensive
    fingerprint verification. Shared by ``_compute_currentness_ro`` (Phase 4)
    and the Phase 5 sentiment-timeline endpoint's cheap path so the two can
    never disagree on these cases.
    """
    reasons: list[str] = []
    active_job = _ALIGNMENT_JOB_MANAGER.get_active_job(lock_key)
    if active_job is not None or _IN_PROCESS_ALIGNMENT_GUARD.is_active(lock_key):
        reasons.append("active_processing_in_progress")
        if active_job is not None and active_job.force_reprocess:
            reasons.append("active_force_reprocess")
        return "processing", reasons

    if latest_attempt is not None and latest_attempt.status == CommentAlignmentRunStatus.PENDING:
        reasons.append("pending_attempt_present")
        return "processing", reasons

    if clean_run is None:
        if latest_attempt is not None and latest_attempt.status in (
            CommentAlignmentRunStatus.FAILED,
            CommentAlignmentRunStatus.UNAVAILABLE,
            CommentAlignmentRunStatus.PARTIAL_TIMESTAMP_ONLY,
        ):
            reasons.append(f"latest_attempt_{latest_attempt.status.value}")
            return "stale", reasons
        reasons.append("no_alignment_run")
        return "unavailable", reasons

    if latest_attempt is not None and int(latest_attempt.id) > int(clean_run.id):
        if (
            latest_attempt.is_degraded
            or latest_attempt.retry_recommended
            or not latest_attempt.cache_eligible
            or latest_attempt.status
            in (
                CommentAlignmentRunStatus.FAILED,
                CommentAlignmentRunStatus.UNAVAILABLE,
                CommentAlignmentRunStatus.PARTIAL_TIMESTAMP_ONLY,
            )
        ):
            reasons.append(f"newer_attempt_{latest_attempt.status.value}")
            return "stale", reasons

    return None


def _compute_currentness_ro(
    db: Session,
    *,
    video_pk: int,
    transcript: Transcript,
    clean_run: CommentAlignmentRun | None,
    latest_attempt: CommentAlignmentRun | None,
    lock_key: tuple[str, int],
    settings: Settings,
    rows: RequestRowCache | None = None,
) -> tuple[str, list[str]]:
    """Determine read-only currentness status without loading ML model weights.

    ``rows`` is the request's shared row cache. The comments and segments read
    here are the same ones run validation needs, so whichever runs first loads
    them and the other reuses them inside the same transaction. The fingerprints
    and the resulting status are computed from identical data either way.
    """
    early = currentness_prelude_ro(
        clean_run=clean_run,
        latest_attempt=latest_attempt,
        lock_key=lock_key,
    )
    if early is not None:
        return early
    assert clean_run is not None  # the prelude returns for every clean_run is None case
    reasons: list[str] = []

    # Check source comments, spam, segments, topics, and model revision without loading model weights
    emb_svc = get_shared_embedding_service(
        model_name=settings.embedding_model_name,
        model_revision=settings.embedding_model_revision,
        expected_dim=settings.embedding_dimensions,
        max_seq_length=settings.embedding_max_seq_length,
        batch_size=settings.embedding_batch_size,
        force_cpu=settings.force_cpu,
        local_files_only=settings.embedding_local_files_only,
    )
    resolved_rev = resolve_immutable_model_revision(emb_svc, allow_model_load=False)
    if resolved_rev is None:
        reasons.append("embedding_revision_unverified_without_model_load")
        return "compatibility_unverified", reasons

    if rows is not None:
        comments = rows.comments_for_video(video_pk)
        raw_segments = rows.segments_for_transcript(transcript.id)
    else:
        comments = load_video_comments_for_alignment(db, video_pk)
        raw_segments = repository.get_transcript_segments(db, transcript.id)
    ts_available = bool(transcript.timestamp_available)
    seg_fp, cov_start, cov_end = compute_transcript_segment_fingerprint(
        transcript_id=transcript.id,
        transcript_version=transcript.version_number,
        timestamp_available=ts_available,
        segments=raw_segments,
    )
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
            duration_tolerance_seconds=settings.alignment_timestamp_duration_tolerance_seconds,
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
        video_duration_seconds=clean_run.video_duration_seconds,
        max_timestamp_hours=settings.alignment_max_timestamp_hours,
        timestamp_duration_tolerance_seconds=settings.alignment_timestamp_duration_tolerance_seconds,
        embedding_model_name=emb_svc.model_name,
        embedding_model_revision=resolved_rev,
        embedding_dimensions=emb_svc.expected_dim,
        embedding_max_seq_length=int(getattr(emb_svc, "_max_seq_length", settings.embedding_max_seq_length)),
        embedding_batch_size=int(getattr(emb_svc, "_batch_size", settings.embedding_batch_size)),
        embedding_force_cpu=bool(getattr(emb_svc, "_force_cpu", settings.force_cpu)),
        preprocessing_version=settings.alignment_preprocessing_version,
        filter_spam=settings.alignment_filter_spam,
        matching_config=AlignmentMatchingConfig.from_settings(settings),
        topic_attribution_status=topic_map.status,
        topic_attribution_fingerprint=topic_map.fingerprint,
    )

    if str(clean_run.alignment_compatibility_fingerprint) != str(compat_fp):
        reasons.append("compatibility_or_transcript_or_topic_changed")
    if str(clean_run.source_comment_snapshot_fingerprint) != str(src_fp):
        reasons.append("source_comments_or_spam_changed")
    if reasons:
        return "stale", reasons
    return "current_verified", reasons


def _safe_json_loads(raw: str | None, default):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _decision_to_out(dec: CommentAlignmentDecision, comment: Comment) -> CommentAlignmentDecisionOut:
    matches_out: list[CommentAlignmentSegmentMatchOut] = []
    for m in sorted(dec.segment_matches, key=lambda x: int(x.rank)):
        raw_topics = _safe_json_loads(m.topic_attribution_json, [])
        topics_out = [
            CommentAlignmentTopicRefOut(
                topic_id=int(t.get("topic_id", 0)),
                topic_index=int(t.get("topic_index", 0)),
                label=str(t.get("label", "")),
                keywords=[str(k) for k in t.get("keywords", [])],
            )
            for t in raw_topics
            if isinstance(t, dict)
        ]
        matches_out.append(
            CommentAlignmentSegmentMatchOut(
                match_rank=int(m.rank),
                segment_id=int(m.segment_id),
                segment_index=int(m.segment_index_snapshot),
                segment_start_seconds=m.segment_start_seconds_snapshot,
                segment_end_seconds=m.segment_end_seconds_snapshot,
                similarity_score=m.similarity_score,
                alignment_source=(
                    m.alignment_source.value
                    if hasattr(m.alignment_source, "value")
                    else str(m.alignment_source)
                ),
                supporting_evidence=[str(x) for x in _safe_json_loads(m.supporting_evidence_json, [])],
                explicit_timestamp_seconds=m.explicit_timestamp_seconds,
                explicit_timestamps=[float(x) for x in _safe_json_loads(m.explicit_timestamps_json, [])],
                timestamp_resolution_type=m.timestamp_resolution_type,
                timestamp_distance_seconds=m.timestamp_distance_seconds,
                overlapping_segment_ids=[int(x) for x in _safe_json_loads(m.overlapping_segment_ids_json, [])],
                discussion_relation=m.discussion_relation,
                evidence_group_id=m.evidence_group_id,
                topics=topics_out,
                warnings=[str(x) for x in _safe_json_loads(m.warnings_json, [])],
            )
        )

    primary_source = matches_out[0].alignment_source if matches_out else "unmatched"
    top_sim = matches_out[0].similarity_score if matches_out else None
    parsed_ts = _safe_json_loads(dec.parsed_timestamps_json, [])

    return CommentAlignmentDecisionOut(
        comment_id=int(dec.comment_id),
        youtube_comment_id=str(comment.youtube_comment_id),
        current_comment_text=str(comment.original_text),
        decision_status=str(dec.outcome_status),
        spam_status=str(dec.spam_status),
        semantic_eligible=bool(dec.semantic_evaluated),
        timestamp_eligible=bool(parsed_ts),
        primary_alignment_source=primary_source,
        top_similarity_score=top_sim,
        reused_from_decision_id=dec.reused_from_decision_id,
        rejection_reason=dec.rejection_reason,
        is_degraded=not bool(dec.cache_eligible),
        retry_recommended=bool(dec.retry_recommended),
        accepted_matches=matches_out,
        warnings=[str(x) for x in _safe_json_loads(dec.warnings_json, [])],
    )


def _run_to_summary_out(
    run: CommentAlignmentRun,
    *,
    historically_complete: bool | None = None,
) -> CommentAlignmentRunSummaryOut:
    is_complete_snapshot = run.status in _SUPPORTED_CLEAN_RUN_STATUSES and run.status not in (
        CommentAlignmentRunStatus.PENDING,
        CommentAlignmentRunStatus.FAILED,
    )
    return CommentAlignmentRunSummaryOut(
        run_id=int(run.id),
        transcript_id=int(run.transcript_id),
        transcript_version=int(run.transcript_version_snapshot),
        selection_mode=str(run.selection_mode),
        status=run.status.value,
        is_complete_snapshot=bool(is_complete_snapshot),
        historically_complete=historically_complete,
        is_degraded=bool(run.is_degraded),
        cache_eligible=bool(run.cache_eligible),
        retry_recommended=bool(run.retry_recommended),
        force_reprocess=bool(run.force_reprocess),
        total_comments=int(run.total_comments),
        eligible_comments=int(run.eligible_comments),
        matched_comments=int(run.matched_comments),
        unmatched_comments=int(run.unmatched_comments),
        excluded_comments=int(run.excluded_comments),
        failed_comments=int(run.failed_comments),
        accepted_segment_match_count=int(run.accepted_segment_match_count),
        reused_comment_count=int(run.reused_comment_count),
        newly_processed_comment_count=int(run.newly_processed_comment_count),
        alignment_compatibility_fingerprint=str(run.alignment_compatibility_fingerprint),
        topic_attribution_status=str(run.topic_attribution_status),
        error_message=run.error_message,
        started_at=run.started_at,
        completed_at=run.completed_at,
        created_at=run.created_at,
    )


def _run_to_overview_out(
    *,
    video_id: str,
    transcript_id: int,
    transcript_version: int,
    selection_mode: str,
    run: CommentAlignmentRun | None,
    currentness_status: str,
    currentness_reasons: list[str],
    latest_attempt: CommentAlignmentRun | None,
) -> CommentAlignmentOverviewResponse:
    if run is None:
        return CommentAlignmentOverviewResponse(
            video_id=video_id,
            transcript_id=transcript_id,
            transcript_version=transcript_version,
            selection_mode=selection_mode,
            run_id=None,
            currentness_status=currentness_status,
            currentness_reasons=currentness_reasons,
            latest_attempt_run_id=int(latest_attempt.id) if latest_attempt is not None else None,
            latest_attempt_status=latest_attempt.status.value if latest_attempt is not None else None,
        )

    return CommentAlignmentOverviewResponse(
        video_id=video_id,
        transcript_id=int(run.transcript_id),
        transcript_version=int(run.transcript_version_snapshot),
        selection_mode=str(run.selection_mode),
        run_id=int(run.id),
        currentness_status=currentness_status,
        currentness_reasons=currentness_reasons,
        latest_attempt_run_id=int(latest_attempt.id) if latest_attempt is not None else int(run.id),
        latest_attempt_status=latest_attempt.status.value if latest_attempt is not None else run.status.value,
        result_status=run.status.value,
        readiness_status=str(run.readiness_status),
        semantic_status=str(run.semantic_status),
        semantic_ready=bool(run.semantic_ready),
        timestamp_ready=bool(run.timestamp_ready),
        topic_attribution_status=str(run.topic_attribution_status),
        is_degraded=bool(run.is_degraded),
        retry_recommended=bool(run.retry_recommended),
        cache_eligible=bool(run.cache_eligible),
        total_comments=int(run.total_comments),
        eligible_comments=int(run.eligible_comments),
        matched_comments=int(run.matched_comments),
        unmatched_comments=int(run.unmatched_comments),
        excluded_comments=int(run.excluded_comments),
        failed_comments=int(run.failed_comments),
        semantic_match_count=int(run.semantic_match_count),
        timestamp_match_count=int(run.timestamp_match_count),
        timestamp_only_match_count=int(run.timestamp_only_match_count),
        conflict_count=int(run.conflict_count),
        accepted_segment_match_count=int(run.accepted_segment_match_count),
        reused_comment_count=int(run.reused_comment_count),
        newly_processed_comment_count=int(run.newly_processed_comment_count),
        alignment_algorithm_version=str(run.alignment_algorithm_version),
        preprocessing_version=str(run.preprocessing_version),
        embedding_model_name=str(run.embedding_model_name),
        embedding_model_revision=run.embedding_model_revision,
        alignment_compatibility_fingerprint=str(run.alignment_compatibility_fingerprint),
        warnings=[str(x) for x in _safe_json_loads(run.warnings_json, [])],
        created_at=run.created_at,
    )


# ---------------------------------------------------------------------------
# FastAPI Routes (/api/videos/{video_id}/comment-alignment*)
# ---------------------------------------------------------------------------


@router.post(
    "/videos/{video_id}/comment-alignment/process",
    response_model=CommentAlignmentProcessResponse,
    status_code=202,
)
async def process_comment_alignment(
    video_id: str,
    payload: CommentAlignmentProcessRequest = Body(default_factory=CommentAlignmentProcessRequest),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    video_id = _validate_video_id(video_id)
    with _ca_error_guard(video_id):
        settings = _get_effective_settings()
        session_factory = _session_factory_for_db(db)
        _begin_consistent_deferred_read_tx(db)
        if not repository.check_video_ownership_for_user(db, user, video_id):
            db.rollback()
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
        _video_pk, tx, selection_mode = _resolve_video_and_transcript_ro(
            db, video_id, transcript_id=payload.transcript_id
        )
        tx_id = int(tx.id)
        tx_ver = int(tx.version_number)
        db.rollback()

        engine_key = _engine_lock_key_from_session_factory(session_factory)
        lock_key = (engine_key, tx_id)
        orchestrator = build_alignment_orchestration_service(
            settings, session_factory=session_factory
        )
        entry, coalesced = _ALIGNMENT_JOB_MANAGER.submit_or_coalesce(
            lock_key=lock_key,
            video_id=video_id,
            transcript_id=tx_id,
            transcript_version=tx_ver,
            selection_mode=selection_mode,
            force_reprocess=payload.force_reprocess,
            orchestrator=orchestrator,
        )
        body = CommentAlignmentProcessResponse(
            job_id=entry.job_id,
            video_id=video_id,
            transcript_id=tx_id,
            transcript_version=tx_ver,
            selection_mode=selection_mode,
            lifecycle_status=entry.lifecycle_status,
            execution_stage=entry.execution_stage,
            force_reprocess=entry.force_reprocess,
            coalesced=coalesced,
            accepted_at=entry.accepted_at,
            message=(
                "Joined active comment alignment job."
                if coalesced
                else "Comment alignment job scheduled."
            ),
        )
        return JSONResponse(status_code=202, content=body.model_dump(mode="json"))


@router.get(
    "/videos/{video_id}/comment-alignment/status",
    response_model=CommentAlignmentStatusResponse,
)
def get_comment_alignment_status(
    video_id: str,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    job_id: Optional[str] = Query(default=None, min_length=1),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    video_id = _validate_video_id(video_id)
    with _ca_error_guard(video_id):
        if job_id is not None:
            active = _ALIGNMENT_JOB_MANAGER.get_active_job_by_id(job_id)
            if active is not None:
                if active.video_id != video_id:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Job '{job_id}' does not belong to video '{video_id}'.",
                    )
                if transcript_id is not None and active.transcript_id != int(transcript_id):
                    raise HTTPException(
                        status_code=422,
                        detail=f"Job '{job_id}' is pinned to transcript '{active.transcript_id}', not '{transcript_id}'.",
                    )
                return CommentAlignmentStatusResponse(
                    job_id=active.job_id,
                    video_id=active.video_id,
                    transcript_id=active.transcript_id,
                    transcript_version=active.transcript_version,
                    selection_mode=active.selection_mode,
                    lifecycle_status=active.lifecycle_status,
                    execution_stage=active.execution_stage,
                    pending_run_id=active.pending_run_id,
                    cancel_requested=active.cancel_requested,
                    accepted_at=active.accepted_at,
                )

            term = _ALIGNMENT_JOB_MANAGER.get_terminal_job_by_id(job_id)
            if term is not None:
                if term.video_id != video_id:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Job '{job_id}' does not belong to video '{video_id}'.",
                    )
                if transcript_id is not None and term.transcript_id != int(transcript_id):
                    raise HTTPException(
                        status_code=422,
                        detail=f"Job '{job_id}' is pinned to transcript '{term.transcript_id}', not '{transcript_id}'.",
                    )
                return CommentAlignmentStatusResponse(
                    job_id=term.job_id,
                    video_id=term.video_id,
                    transcript_id=term.transcript_id,
                    transcript_version=term.transcript_version,
                    selection_mode=term.selection_mode,
                    lifecycle_status=term.lifecycle_status,
                    persisted_status=term.persisted_status,
                    execution_stage=term.execution_stage,
                    result_run_id=term.result_run_id,
                    reused_cached=term.reused_cached,
                    reused_comment_count=term.reused_comment_count,
                    newly_processed_comment_count=term.newly_processed_comment_count,
                    cancel_requested=term.cancel_requested,
                    retry_recommended=term.retry_recommended,
                    error_message=term.error_message,
                    accepted_at=term.accepted_at,
                    completed_at=term.completed_at,
                )
            raise HTTPException(status_code=404, detail=f"Alignment job '{job_id}' not found.")

        session_factory = _session_factory_for_db(db)
        _begin_consistent_deferred_read_tx(db)
        if not repository.check_video_ownership_for_user(db, user, video_id):
            db.rollback()
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
        _video_pk, tx, selection_mode = _resolve_video_and_transcript_ro(
            db, video_id, transcript_id=transcript_id
        )
        tx_id = int(tx.id)
        tx_ver = int(tx.version_number)
        engine_key = _engine_lock_key_from_session_factory(session_factory)
        lock_key = (engine_key, tx_id)

        active = _ALIGNMENT_JOB_MANAGER.get_active_job(lock_key)
        if active is not None:
            db.rollback()
            return CommentAlignmentStatusResponse(
                job_id=active.job_id,
                video_id=video_id,
                transcript_id=active.transcript_id,
                transcript_version=active.transcript_version,
                selection_mode=active.selection_mode,
                lifecycle_status=active.lifecycle_status,
                execution_stage=active.execution_stage,
                pending_run_id=active.pending_run_id,
                cancel_requested=active.cancel_requested,
                accepted_at=active.accepted_at,
            )

        latest_run = get_latest_alignment_run(db, tx_id)
        pending_run = get_latest_pending_alignment_run(db, tx_id)
        term = _ALIGNMENT_JOB_MANAGER.get_latest_terminal_job(lock_key)

        # Snapshot every field needed below BEFORE the rollback. The rollback
        # expires both ORM instances, so touching an attribute afterwards issues
        # a fresh SELECT -- and a run row the worker has meanwhile replaced is
        # gone by then, which raised ObjectDeletedError and answered 500 to a
        # poller that happened to ask at that moment.
        pending = None
        if pending_run is not None:
            pending = {
                "id": int(pending_run.id),
                "status": pending_run.status.value,
            }
        latest = None
        if latest_run is not None:
            latest = {
                "id": int(latest_run.id),
                "status": latest_run.status,
                "transcript_version_snapshot": int(latest_run.transcript_version_snapshot),
                "selection_mode": str(latest_run.selection_mode),
                "reused_comment_count": int(latest_run.reused_comment_count),
                "newly_processed_comment_count": int(latest_run.newly_processed_comment_count),
                "retry_recommended": bool(latest_run.retry_recommended),
                "error_message": latest_run.error_message,
                "started_at": latest_run.started_at,
                "completed_at": latest_run.completed_at,
            }
        db.rollback()

        # Check active/stale persisted PENDING or newer DB run before returning cached terminal job
        if pending is not None and not _IN_PROCESS_ALIGNMENT_GUARD.is_active(lock_key):
            return CommentAlignmentStatusResponse(
                video_id=video_id,
                transcript_id=tx_id,
                transcript_version=tx_ver,
                selection_mode=selection_mode,
                lifecycle_status="interrupted_pending",
                persisted_status=pending["status"],
                pending_run_id=pending["id"],
                retry_recommended=True,
                stale_pending_detected=True,
                error_message="Persisted pending attempt has no active in-process worker.",
            )

        if term is not None and (
            latest is None or latest["id"] <= int(term.result_run_id or 0)
        ):
            return CommentAlignmentStatusResponse(
                job_id=term.job_id,
                video_id=video_id,
                transcript_id=term.transcript_id,
                transcript_version=term.transcript_version,
                selection_mode=term.selection_mode,
                lifecycle_status=term.lifecycle_status,
                persisted_status=term.persisted_status,
                execution_stage=term.execution_stage,
                result_run_id=term.result_run_id,
                reused_cached=term.reused_cached,
                reused_comment_count=term.reused_comment_count,
                newly_processed_comment_count=term.newly_processed_comment_count,
                cancel_requested=term.cancel_requested,
                retry_recommended=term.retry_recommended,
                error_message=term.error_message,
                accepted_at=term.accepted_at,
                completed_at=term.completed_at,
            )

        if latest is None:
            return CommentAlignmentStatusResponse(
                video_id=video_id,
                transcript_id=tx_id,
                transcript_version=tx_ver,
                selection_mode=selection_mode,
                lifecycle_status="not_started",
            )

        return CommentAlignmentStatusResponse(
            video_id=video_id,
            transcript_id=tx_id,
            transcript_version=latest["transcript_version_snapshot"],
            selection_mode=latest["selection_mode"],
            lifecycle_status=latest["status"].value,
            persisted_status=latest["status"].value,
            result_run_id=(
                latest["id"]
                if latest["status"] in _SUPPORTED_CLEAN_RUN_STATUSES
                and latest["status"] not in (CommentAlignmentRunStatus.PENDING, CommentAlignmentRunStatus.FAILED)
                else None
            ),
            reused_comment_count=latest["reused_comment_count"],
            newly_processed_comment_count=latest["newly_processed_comment_count"],
            retry_recommended=latest["retry_recommended"],
            error_message=latest["error_message"],
            accepted_at=latest["started_at"],
            completed_at=latest["completed_at"],
        )


@router.get(
    "/videos/{video_id}/comment-alignment",
    response_model=CommentAlignmentOverviewResponse,
)
def get_comment_alignment_overview(
    video_id: str,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    video_id = _validate_video_id(video_id)
    with _ca_error_guard(video_id):
        settings = _get_effective_settings()
        session_factory = _session_factory_for_db(db)
        _begin_consistent_deferred_read_tx(db)
        video_pk, tx, selection_mode = _resolve_access_and_transcript_ro(
            db, user, video_id, transcript_id=transcript_id
        )
        tx_id = int(tx.id)
        tx_ver = int(tx.version_number)
        engine_key = _engine_lock_key_from_session_factory(session_factory)
        lock_key = (engine_key, tx_id)

        rows = RequestRowCache(
            db, transcript_id=tx_id, video_pk=video_pk, transcript=tx,
            eager_membership=True,  # the currentness check below needs these rows
        )
        clean_run = get_latest_clean_completed_alignment_run(db, tx_id, rows=rows)
        latest_attempt = get_latest_alignment_run(db, tx_id)
        currentness, reasons = _compute_currentness_ro(
            db,
            video_pk=video_pk,
            transcript=tx,
            clean_run=clean_run,
            latest_attempt=latest_attempt,
            lock_key=lock_key,
            settings=settings,
            rows=rows,
        )
        out = _run_to_overview_out(
            video_id=video_id,
            transcript_id=tx_id,
            transcript_version=tx_ver,
            selection_mode=selection_mode,
            run=clean_run,
            currentness_status=currentness,
            currentness_reasons=reasons,
            latest_attempt=latest_attempt,
        )
        db.rollback()
        return out


@router.get(
    "/videos/{video_id}/comment-alignment/matches",
    response_model=CommentAlignmentMatchesResponse,
)
def list_comment_alignment_matches(
    video_id: str,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    run_id: Optional[int] = Query(default=None, ge=1),
    limit: int = Query(default=50, ge=1, le=MAX_DECISIONS_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
    decision_status: Optional[str] = Query(default=None),
    alignment_source: Optional[str] = Query(default=None),
    spam_status: Optional[str] = Query(default=None),
    sort_by: str = Query(default="decision_id"),
    sort_order: str = Query(default="asc"),
    include_currentness: bool = Query(
        default=True,
        description=(
            "When false, skip the currentness check and return "
            "currentness_status=null. The Timeline page uses this because the "
            "overview endpoint already reports the status for the same run, and "
            "repeating the check costs a full comment+segment reload. Ownership "
            "and transcript resolution are unaffected."
        ),
    ),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    video_id = _validate_video_id(video_id)
    if decision_status is not None and decision_status not in _VALID_DECISION_STATUSES:
        raise HTTPException(status_code=422, detail=f"Invalid decision_status filter '{decision_status}'.")
    if alignment_source is not None and alignment_source not in _VALID_ALIGNMENT_SOURCES:
        raise HTTPException(status_code=422, detail=f"Invalid alignment_source filter '{alignment_source}'.")
    if spam_status is not None and spam_status not in _VALID_SPAM_STATUSES:
        raise HTTPException(status_code=422, detail=f"Invalid spam_status filter '{spam_status}'.")
    if sort_by not in _VALID_SORT_BY:
        raise HTTPException(status_code=422, detail=f"Invalid sort_by '{sort_by}'.")
    if sort_order not in _VALID_SORT_ORDER:
        raise HTTPException(status_code=422, detail=f"Invalid sort_order '{sort_order}'.")

    with _ca_error_guard(video_id):
        settings = _get_effective_settings()
        session_factory = _session_factory_for_db(db)
        _begin_consistent_deferred_read_tx(db)
        video_pk, tx, _selection_mode = _resolve_access_and_transcript_ro(
            db, user, video_id, transcript_id=transcript_id
        )
        tx_id = int(tx.id)
        engine_key = _engine_lock_key_from_session_factory(session_factory)
        lock_key = (engine_key, tx_id)

        if run_id is not None:
            target_run = db.get(CommentAlignmentRun, int(run_id))
            if target_run is None or int(target_run.transcript_id) != tx_id:
                db.rollback()
                raise HTTPException(
                    status_code=404,
                    detail=f"Alignment run '{run_id}' not found for transcript '{tx_id}'.",
                )
            if target_run.status in (CommentAlignmentRunStatus.PENDING, CommentAlignmentRunStatus.FAILED):
                db.rollback()
                raise HTTPException(
                    status_code=409,
                    detail=f"Alignment run '{run_id}' is not a complete result snapshot (status='{target_run.status.value}').",
                )
            currentness = "historical" if include_currentness else None
        else:
            rows = RequestRowCache(
                db, transcript_id=tx_id, video_pk=video_pk, transcript=tx,
                eager_membership=include_currentness,
            )
            target_run = get_latest_clean_completed_alignment_run(db, tx_id, rows=rows)
            if target_run is None:
                db.rollback()
                raise HTTPException(
                    status_code=404,
                    detail=f"No completed comment alignment run found for transcript '{tx_id}'.",
                )
            if not include_currentness:
                # The caller already has the status for this run from the overview
                # endpoint. Report "not asked for" as null rather than guessing --
                # in particular never "current_verified", which would assert a
                # check that did not run.
                currentness = None
            else:
                latest_attempt = get_latest_alignment_run(db, tx_id)
                currentness, _reasons = _compute_currentness_ro(
                    db,
                    video_pk=video_pk,
                    transcript=tx,
                    clean_run=target_run,
                    latest_attempt=latest_attempt,
                    lock_key=lock_key,
                    settings=settings,
                    rows=rows,
                )

        page_rows, total = get_alignment_decisions_page(
            db,
            alignment_run_id=int(target_run.id),
            limit=limit,
            offset=offset,
            outcome_status=decision_status,
            alignment_source=alignment_source,
            spam_status=spam_status,
            sort_by=sort_by,
            sort_order=sort_order,
        )
        items = [_decision_to_out(dec, comment) for dec, comment in page_rows]
        out = CommentAlignmentMatchesResponse(
            video_id=video_id,
            transcript_id=int(target_run.transcript_id),
            transcript_version=int(target_run.transcript_version_snapshot),
            run_id=int(target_run.id),
            currentness_status=currentness,
            total=total,
            limit=limit,
            offset=offset,
            items=items,
        )
        db.rollback()
        return out


@router.get(
    "/videos/{video_id}/comment-alignment/matches/{comment_id}",
    response_model=CommentAlignmentSingleMatchResponse,
)
def get_single_comment_alignment_match(
    video_id: str,
    comment_id: int,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    run_id: Optional[int] = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    video_id = _validate_video_id(video_id)
    if comment_id < 1:
        raise HTTPException(status_code=422, detail="comment_id must be >= 1.")

    with _ca_error_guard(video_id):
        settings = _get_effective_settings()
        session_factory = _session_factory_for_db(db)
        _begin_consistent_deferred_read_tx(db)
        if not repository.check_video_ownership_for_user(db, user, video_id):
            db.rollback()
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
        video_pk, tx, _selection_mode = _resolve_video_and_transcript_ro(
            db, video_id, transcript_id=transcript_id
        )
        tx_id = int(tx.id)
        engine_key = _engine_lock_key_from_session_factory(session_factory)
        lock_key = (engine_key, tx_id)

        comment_row = db.get(Comment, int(comment_id))
        if comment_row is None or int(comment_row.video_id) != video_pk:
            db.rollback()
            raise HTTPException(
                status_code=404,
                detail=f"Comment '{comment_id}' not found for video '{video_id}'.",
            )

        if run_id is not None:
            target_run = db.get(CommentAlignmentRun, int(run_id))
            if target_run is None or int(target_run.transcript_id) != tx_id:
                db.rollback()
                raise HTTPException(
                    status_code=404,
                    detail=f"Alignment run '{run_id}' not found for transcript '{tx_id}'.",
                )
            if target_run.status in (CommentAlignmentRunStatus.PENDING, CommentAlignmentRunStatus.FAILED):
                db.rollback()
                raise HTTPException(
                    status_code=409,
                    detail=f"Alignment run '{run_id}' is not a complete result snapshot.",
                )
            currentness = "historical"
        else:
            rows = RequestRowCache(
                db, transcript_id=tx_id, video_pk=video_pk, transcript=tx,
                eager_membership=True,
            )
            target_run = get_latest_clean_completed_alignment_run(db, tx_id, rows=rows)
            if target_run is None:
                db.rollback()
                raise HTTPException(
                    status_code=404,
                    detail=f"No completed comment alignment run found for transcript '{tx_id}'.",
                )
            latest_attempt = get_latest_alignment_run(db, tx_id)
            currentness, _reasons = _compute_currentness_ro(
                db,
                video_pk=video_pk,
                transcript=tx,
                clean_run=target_run,
                latest_attempt=latest_attempt,
                lock_key=lock_key,
                settings=settings,
                rows=rows,
            )

        pair = get_alignment_decision_for_comment(
            db, alignment_run_id=int(target_run.id), comment_id=int(comment_id)
        )
        if pair is None:
            db.rollback()
            raise HTTPException(
                status_code=404,
                detail=f"Comment '{comment_id}' was not part of alignment run '{target_run.id}'.",
            )
        dec_out = _decision_to_out(pair[0], pair[1])
        out = CommentAlignmentSingleMatchResponse(
            video_id=video_id,
            transcript_id=int(target_run.transcript_id),
            transcript_version=int(target_run.transcript_version_snapshot),
            run_id=int(target_run.id),
            currentness_status=currentness,
            decision=dec_out,
        )
        db.rollback()
        return out


@router.get(
    "/videos/{video_id}/comment-alignment/runs",
    response_model=CommentAlignmentRunsResponse,
)
def list_comment_alignment_runs(
    video_id: str,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    video_id = _validate_video_id(video_id)
    with _ca_error_guard(video_id):
        _begin_consistent_deferred_read_tx(db)
        if not repository.check_video_ownership_for_user(db, user, video_id):
            db.rollback()
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
        _video_pk, tx, _selection_mode = _resolve_video_and_transcript_ro(
            db, video_id, transcript_id=transcript_id
        )
        tx_id = int(tx.id)
        runs, total = list_alignment_runs_paginated(
            db, transcript_id=tx_id, limit=limit, offset=offset
        )
        summaries = [_run_to_summary_out(r) for r in runs]
        db.rollback()
        return CommentAlignmentRunsResponse(
            video_id=video_id,
            transcript_id=tx_id,
            total=total,
            limit=limit,
            offset=offset,
            runs=summaries,
        )


@router.get(
    "/videos/{video_id}/comment-alignment/runs/{run_id}",
    response_model=CommentAlignmentRunDetailResponse,
)
def get_comment_alignment_run_detail(
    video_id: str,
    run_id: int,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    video_id = _validate_video_id(video_id)
    if run_id < 1:
        raise HTTPException(status_code=422, detail="run_id must be >= 1.")

    with _ca_error_guard(video_id):
        settings = _get_effective_settings()
        session_factory = _session_factory_for_db(db)
        _begin_consistent_deferred_read_tx(db)
        if not repository.check_video_ownership_for_user(db, user, video_id):
            db.rollback()
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
        video_pk, tx, _selection_mode = _resolve_video_and_transcript_ro(
            db, video_id, transcript_id=transcript_id
        )
        tx_id = int(tx.id)

        run = db.get(CommentAlignmentRun, int(run_id))
        if run is None:
            db.rollback()
            raise HTTPException(status_code=404, detail=f"Alignment run '{run_id}' not found.")

        run_tx = db.get(Transcript, int(run.transcript_id))
        if run_tx is None or int(run_tx.video_id) != video_pk:
            db.rollback()
            raise HTTPException(
                status_code=404,
                detail=f"Alignment run '{run_id}' does not belong to video '{video_id}'.",
            )
        if transcript_id is not None and int(run.transcript_id) != tx_id:
            db.rollback()
            raise HTTPException(
                status_code=422,
                detail=f"Alignment run '{run_id}' belongs to transcript '{run.transcript_id}', not '{transcript_id}'.",
            )

        if run.status in (CommentAlignmentRunStatus.PENDING, CommentAlignmentRunStatus.FAILED):
            summary = _run_to_summary_out(run, historically_complete=False)
            out = CommentAlignmentRunDetailResponse(
                video_id=video_id,
                transcript_id=int(run.transcript_id),
                transcript_version=int(run.transcript_version_snapshot),
                run_id=int(run.id),
                is_historical=True,
                is_complete_snapshot=False,
                currentness_status="incomplete_attempt",
                run=summary,
                overview=None,
                warnings=[
                    f"Run '{run.id}' is a '{run.status.value}' lifecycle attempt with no complete alignment evidence."
                ],
            )
            db.rollback()
            return out

        decisions_loaded = get_comment_alignment_decisions_with_matches(db, int(run.id))
        validate_run_historical_completeness(None, run, decisions_loaded, raise_on_incomplete=True)
        reconstruct_alignment_result(run, decisions_loaded)

        engine_key = _engine_lock_key_from_session_factory(session_factory)
        lock_key = (engine_key, int(run.transcript_id))
        clean_run = get_latest_clean_completed_alignment_run(db, int(run.transcript_id))
        if clean_run is not None and int(clean_run.id) == int(run.id):
            latest_attempt = get_latest_alignment_run(db, int(run.transcript_id))
            currentness, reasons = _compute_currentness_ro(
                db,
                video_pk=video_pk,
                transcript=run_tx,
                clean_run=clean_run,
                latest_attempt=latest_attempt,
                lock_key=lock_key,
                settings=settings,
            )
        else:
            currentness, reasons = "historical", ["superseded_historical_snapshot"]

        summary = _run_to_summary_out(run, historically_complete=True)
        overview = _run_to_overview_out(
            video_id=video_id,
            transcript_id=int(run.transcript_id),
            transcript_version=int(run.transcript_version_snapshot),
            selection_mode=str(run.selection_mode),
            run=run,
            currentness_status=currentness,
            currentness_reasons=reasons,
            latest_attempt=run,
        )
        out = CommentAlignmentRunDetailResponse(
            video_id=video_id,
            transcript_id=int(run.transcript_id),
            transcript_version=int(run.transcript_version_snapshot),
            run_id=int(run.id),
            is_historical=(currentness != "current_verified"),
            is_complete_snapshot=True,
            currentness_status=currentness,
            run=summary,
            overview=overview,
            warnings=overview.warnings,
        )
        db.rollback()
        return out


@router.post(
    "/videos/{video_id}/comment-alignment/cancel",
    response_model=CommentAlignmentCancelResponse,
)
def cancel_comment_alignment_job(
    video_id: str,
    job_id: Optional[str] = Query(default=None, min_length=1),
    payload: Optional[CommentAlignmentCancelRequest] = Body(default=None),
):
    video_id = _validate_video_id(video_id)
    effective_job_id = job_id or (payload.job_id if payload is not None else None)
    if not effective_job_id:
        raise HTTPException(status_code=422, detail="job_id is required to cancel an alignment job.")

    with _ca_error_guard(video_id):
        active = _ALIGNMENT_JOB_MANAGER.get_active_job_by_id(effective_job_id)
        if active is not None:
            if active.video_id != video_id:
                raise HTTPException(
                    status_code=404,
                    detail=f"Job '{effective_job_id}' does not belong to video '{video_id}'.",
                )
            _ALIGNMENT_JOB_MANAGER.request_cancel(active)
            return CommentAlignmentCancelResponse(
                job_id=active.job_id,
                video_id=active.video_id,
                transcript_id=active.transcript_id,
                lifecycle_status=active.lifecycle_status,
                cancel_requested=True,
                result_run_id=None,
                message="Cooperative cancellation requested; worker cleanup in progress.",
            )

        term = _ALIGNMENT_JOB_MANAGER.get_terminal_job_by_id(effective_job_id)
        if term is not None:
            if term.video_id != video_id:
                raise HTTPException(
                    status_code=404,
                    detail=f"Job '{effective_job_id}' does not belong to video '{video_id}'.",
                )
            return CommentAlignmentCancelResponse(
                job_id=term.job_id,
                video_id=term.video_id,
                transcript_id=term.transcript_id,
                lifecycle_status=term.lifecycle_status,
                cancel_requested=term.cancel_requested,
                result_run_id=term.result_run_id,
                message=f"Job has already reached terminal status '{term.lifecycle_status}'.",
            )

        raise HTTPException(
            status_code=404,
            detail=f"Alignment job '{effective_job_id}' not found.",
        )
