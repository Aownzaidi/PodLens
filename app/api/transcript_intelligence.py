"""FastAPI endpoints and single-process job coordinator for Module A Phase 3.

Exposes TranscriptIntelligenceService cleanly under /api/videos/{video_id}/transcript-intelligence*
without duplicating embedding, clustering, summarization, transcript resolution, or caching logic.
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

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.auth import require_approved_user
from app.api.schemas import (
    DiscussionSpanOut,
    EmbeddingMetadataOut,
    SummaryKeyPointOut,
    TranscriptIntelligenceProcessRequest,
    TranscriptIntelligenceProcessResponse,
    TranscriptIntelligenceResultResponse,
    TranscriptIntelligenceStatusResponse,
    TranscriptProcessingRunOut,
    TranscriptProcessingRunsResponse,
    TranscriptSummaryArtifactOut,
    TranscriptSummaryResponse,
    TranscriptSummaryVersionOut,
    TranscriptTopicOut,
    TranscriptTopicsResponse,
)
from app.config import Settings
from app.core.exceptions import InvalidTranscriptSelectionError
from app.core.redaction import scrub_provider_names
from app.database import repository
from app.database.connection import SessionLocal, engine as default_engine, get_db
from app.models.database_models import (
    Transcript,
    TranscriptProcessingRun,
    TranscriptProcessingStatus,
    TranscriptSegment,
    TranscriptSegmentEmbedding,
    TranscriptSelectionMode,
    TranscriptStatus,
    TranscriptSummary,
    TranscriptSummaryStatus,
)
from app.services.embedding_service import (
    _resolve_hf_cached_commit,
    compute_segment_text_hash,
    get_shared_embedding_service,
)
from app.services.summarization_service import (
    SummarizationCancelledError,
    TranscriptSummarizationService,
)
from app.services.topic_service import (
    build_topic_discussion_spans,
    compute_transcript_content_hash,
    preprocess_segment_for_nlp,
)
from app.services.transcript_intelligence_service import (
    _ACTIVE_RUN_STATUSES,
    _IN_PROCESS_GUARD,
    ConcurrentProcessingError,
    TranscriptIntelligenceService,
    _ProcessingCancelledError,
    _ResolvedTranscriptTarget,
    _sanitize_error_message as _redact_secrets_in_error,
    get_shared_transcript_intelligence_service,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Transcript Intelligence"])


def _sanitize_error_message(message: str | None) -> str | None:
    """Secret redaction, plus the AI vendor/model identity, for anything leaving the API.

    The service-level sanitizer still writes the unscrubbed text to the database
    and the log; the vendor name is only dropped on the way to the browser.
    """
    return scrub_provider_names(_redact_secrets_in_error(message))

_CITATION_NOTE = (
    "citation_verified indicates structural segment-reference validation only; "
    "it does not prove semantic entailment or factual accuracy."
)
_TERMINAL_STATUSES = {
    TranscriptProcessingStatus.COMPLETED,
    TranscriptProcessingStatus.PARTIAL,
    TranscriptProcessingStatus.FAILED,
}

_BIND_FACTORIES_LOCK = Lock()
_BIND_SESSION_FACTORIES: WeakKeyDictionary[Engine, sessionmaker] = WeakKeyDictionary()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@contextmanager
def _ti_error_guard(video_id: str) -> Iterator[None]:
    """Translate any unexpected backend error into a sanitized HTTP 500 without leaking secrets/paths."""
    try:
        yield
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "Unexpected transcript intelligence API error for %s: %s",
            video_id,
            _sanitize_error_message(str(exc)),
        )
        raise HTTPException(
            status_code=500,
            detail="Internal error while processing transcript intelligence request.",
        ) from exc


def _get_effective_settings() -> Settings:
    """Resolve active Settings via app.api.routes so existing monkeypatch targets apply cleanly."""
    from app.api import routes as api_routes

    return api_routes.get_settings()


def _validate_video_id(video_id: str) -> str:
    from app.api.routes import _validate_youtube_video_id_param

    return _validate_youtube_video_id_param(video_id)


def _session_factory_for_db(db: Session) -> Callable[[], Session]:
    """Return a dedicated sessionmaker bound to db's Engine without leaking to podlens.db in tests."""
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


def build_transcript_intelligence_service(
    settings: Settings,
    *,
    session_factory: Callable[[], Session],
    continue_on_topic_failure: bool = True,
) -> TranscriptIntelligenceService:
    """Construct or reuse the shared TranscriptIntelligenceService safely."""
    if continue_on_topic_failure:
        return get_shared_transcript_intelligence_service(
            settings, session_factory=session_factory
        )
    return TranscriptIntelligenceService.from_settings(
        settings,
        session_factory=session_factory,
        continue_on_topic_failure=False,
    )


def _has_nonblocking_revision(embedding_service) -> bool:
    """Return True if revision is known or locally cached without network/model downloads."""
    if getattr(embedding_service, "_resolved_revision", None):
        return True
    if getattr(embedding_service, "_loader_override", None) is not None:
        return True
    try:
        cached = _resolve_hf_cached_commit(
            embedding_service.model_name,
            getattr(embedding_service, "_requested_revision", "main"),
        )
        return bool(cached)
    except Exception:
        return False


def _is_guard_held(lock_key: tuple[str, int]) -> bool:
    with _IN_PROCESS_GUARD._table_lock:
        entry = _IN_PROCESS_GUARD._entries.get(lock_key)
        if not entry:
            return False
        lock_obj = entry[0]
        return bool(lock_obj.locked())


@dataclass
class _ActiveJobEntry:
    job_id: str
    lock_key: tuple[str, int]
    video_id: str
    transcript_id: int
    transcript_version: int
    include_topics: bool
    force_reprocess: bool
    continue_on_topic_failure: bool
    baseline_run_id: int | None
    accepted_at: datetime
    cancel_event: Event = field(default_factory=Event)
    done_event: Event = field(default_factory=Event)
    task: asyncio.Task | None = None
    started: bool = False
    last_error: str | None = None


@dataclass(frozen=True)
class _TerminalJobSnapshot:
    job_id: str
    lock_key: tuple[str, int]
    video_id: str
    transcript_id: int
    transcript_version: int
    baseline_run_id: int | None
    accepted_at: datetime
    completed_at: datetime
    outcome_status: str  # "completed" | "partial" | "failed" | "cancelled"
    result_run_id: int | None
    reused_cached: bool
    failure_stage: str | None
    error_message: str | None


class TranscriptIntelligenceJobManager:
    """Single-process bounded async task coordinator and deduplicator."""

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
        self._active_jobs: dict[tuple[str, int], _ActiveJobEntry] = {}
        self._tasks: set[asyncio.Task] = set()
        self._recent_by_job_id: OrderedDict[str, _TerminalJobSnapshot] = OrderedDict()
        self._latest_terminal_by_lock: dict[tuple[str, int], str] = {}
        self._loop_semaphores: WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = WeakKeyDictionary()

    def startup(self) -> None:
        """Reset shutdown gate on application lifespan startup."""
        with self._lock:
            self._shutting_down = False

    def is_shutting_down(self) -> bool:
        with self._lock:
            return self._shutting_down

    def can_return_immediate_cache(self, lock_key: tuple[str, int]) -> bool:
        """Atomically verify neither shutdown nor an active/locked job overlaps immediate cache reuse."""
        with self._lock:
            if self._shutting_down:
                return False
            existing = self._active_jobs.get(lock_key)
            if existing is not None and not existing.done_event.is_set():
                return False
        return not _is_guard_held(lock_key)

    def _get_loop_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        sem = self._loop_semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(self._max_concurrent_jobs)
            self._loop_semaphores[loop] = sem
        return sem

    def get_active_job(self, lock_key: tuple[str, int]) -> _ActiveJobEntry | None:
        with self._lock:
            entry = self._active_jobs.get(lock_key)
            if entry is not None and not entry.done_event.is_set():
                return entry
            return None

    def get_job_by_id(self, job_id: str) -> _ActiveJobEntry | None:
        with self._lock:
            for entry in self._active_jobs.values():
                if entry.job_id == job_id and not entry.done_event.is_set():
                    return entry
            return None

    def get_recent_job_by_id(self, job_id: str) -> _TerminalJobSnapshot | None:
        with self._lock:
            return self._recent_by_job_id.get(job_id)

    def get_latest_terminal_job(
        self, lock_key: tuple[str, int]
    ) -> _TerminalJobSnapshot | None:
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
        entry: _ActiveJobEntry,
        *,
        outcome_status: str,
        result_run_id: int | None,
        reused_cached: bool,
        failure_stage: str | None,
        error_message: str | None,
    ) -> None:
        snap = _TerminalJobSnapshot(
            job_id=entry.job_id,
            lock_key=entry.lock_key,
            video_id=entry.video_id,
            transcript_id=entry.transcript_id,
            transcript_version=entry.transcript_version,
            baseline_run_id=entry.baseline_run_id,
            accepted_at=entry.accepted_at,
            completed_at=_utc_now(),
            outcome_status=outcome_status,
            result_run_id=result_run_id,
            reused_cached=bool(reused_cached),
            failure_stage=failure_stage,
            error_message=_sanitize_error_message(error_message),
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
                        "Transcript intelligence task %s terminated with exception: %s",
                        task.get_name(),
                        _sanitize_error_message(str(exc)),
                    )
        except Exception:
            pass
        finally:
            with self._lock:
                self._tasks.discard(task)

    async def _run_job(
        self,
        entry: _ActiveJobEntry,
        orchestrator: TranscriptIntelligenceService,
    ) -> None:
        outcome_status = "failed"
        result_run_id: int | None = None
        reused_cached = False
        failure_stage: str | None = "initialization"
        error_message: str | None = None

        try:
            sem = self._get_loop_semaphore()
            async with sem:
                if self.is_shutting_down() or entry.cancel_event.is_set():
                    outcome_status = "cancelled"
                    failure_stage = "cancelled"
                    error_message = "Transcript processing was cancelled before execution."
                    return
                entry.started = True
                res = await orchestrator.process_transcript_async(
                    entry.transcript_id,
                    force_reprocess=entry.force_reprocess,
                    include_topics=entry.include_topics,
                    wait_for_active=False,
                    cancel_event=entry.cancel_event,
                )
                outcome_status = res.status
                result_run_id = res.processing_run_id
                reused_cached = bool(res.reused_cached)
                failure_stage = res.failure_stage
                error_message = _sanitize_error_message(res.error_message)
        except (
            asyncio.CancelledError,
            _ProcessingCancelledError,
            SummarizationCancelledError,
        ):
            outcome_status = "cancelled"
            failure_stage = "cancelled"
            error_message = "Transcript processing was cancelled."
            entry.last_error = error_message
            logger.info(
                "Cancelled transcript intelligence job %s (transcript_id=%s).",
                entry.job_id,
                entry.transcript_id,
            )
        except ConcurrentProcessingError as exc:
            outcome_status = "failed"
            failure_stage = "concurrency_guard"
            error_message = _sanitize_error_message(str(exc))
            entry.last_error = error_message
            logger.warning(
                "Job %s skipped because transcript %s was already locked: %s",
                entry.job_id,
                entry.transcript_id,
                entry.last_error,
            )
        except Exception as exc:
            outcome_status = "failed"
            failure_stage = "initialization"
            error_message = _sanitize_error_message(str(exc)) or "Background processing failed."
            entry.last_error = error_message
            logger.exception(
                "Transcript intelligence background job %s failed (transcript_id=%s): %s",
                entry.job_id,
                entry.transcript_id,
                entry.last_error,
            )
        finally:
            with self._lock:
                self._record_terminal_unlocked(
                    entry,
                    outcome_status=outcome_status,
                    result_run_id=result_run_id,
                    reused_cached=reused_cached,
                    failure_stage=failure_stage,
                    error_message=error_message,
                )
                entry.done_event.set()
                if self._active_jobs.get(entry.lock_key) is entry:
                    self._active_jobs.pop(entry.lock_key, None)

    def schedule_or_reuse(
        self,
        *,
        lock_key: tuple[str, int],
        video_id: str,
        transcript_id: int,
        transcript_version: int,
        baseline_run_id: int | None,
        payload: TranscriptIntelligenceProcessRequest,
        orchestrator: TranscriptIntelligenceService,
    ) -> tuple[_ActiveJobEntry, bool]:
        """Atomically enqueue a new background job or return compatible active job.

        Returns `(entry, is_duplicate)`. Raises `HTTPException(409 | 503)` on conflicts/shutdown.
        """
        with self._lock:
            if self._shutting_down:
                raise HTTPException(
                    status_code=503,
                    detail="Server is shutting down; cannot accept new transcript intelligence jobs.",
                )
            existing = self._active_jobs.get(lock_key)
            if existing is not None and not existing.done_event.is_set():
                if payload.force_reprocess:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"Transcript '{transcript_id}' already has active processing "
                            f"(job '{existing.job_id}'). Wait for completion before forcing reprocessing."
                        ),
                    )
                if (
                    existing.include_topics != payload.include_topics
                    or existing.continue_on_topic_failure != payload.continue_on_topic_failure
                ):
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"Transcript '{transcript_id}' already has active processing "
                            f"(job '{existing.job_id}') with different processing options."
                        ),
                    )
                return existing, True

            if _is_guard_held(lock_key):
                raise HTTPException(
                    status_code=409,
                    detail=f"Transcript '{transcript_id}' is currently being processed.",
                )

            active_total = sum(
                1 for e in self._active_jobs.values() if not e.done_event.is_set()
            )
            if active_total >= self._max_active_jobs:
                raise HTTPException(
                    status_code=503,
                    detail="Transcript intelligence processing queue is currently at capacity; please retry shortly.",
                )

            entry = _ActiveJobEntry(
                job_id=uuid.uuid4().hex,
                lock_key=lock_key,
                video_id=video_id,
                transcript_id=transcript_id,
                transcript_version=transcript_version,
                include_topics=payload.include_topics,
                force_reprocess=payload.force_reprocess,
                continue_on_topic_failure=payload.continue_on_topic_failure,
                baseline_run_id=baseline_run_id,
                accepted_at=_utc_now(),
            )
            self._latest_terminal_by_lock.pop(lock_key, None)
            task = asyncio.create_task(
                self._run_job(entry, orchestrator),
                name=f"ti-job-{transcript_id}-{entry.job_id[:8]}",
            )
            entry.task = task
            self._active_jobs[lock_key] = entry
            self._tasks.add(task)
            task.add_done_callback(self._on_task_done)
            return entry, False

    async def shutdown(self, timeout: float = 5.0) -> None:
        """Stop accepting jobs, signal cooperative cancellation, and wait up to timeout."""
        with self._lock:
            self._shutting_down = True
            entries = list(self._active_jobs.values())
            tasks = list(self._tasks)

        for entry in entries:
            entry.cancel_event.set()
            # Cancel unstarted queued waiters immediately so they never start execution.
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
                    logger.warning(
                        "Timed out waiting %.2fs for %d transcript intelligence task(s) during shutdown; "
                        "abandoned worker threads continue unwinding under cooperative cancel_event and Stage 6 locks.",
                        timeout,
                        len(still_running),
                    )


_JOB_MANAGER = TranscriptIntelligenceJobManager()


def startup_transcript_intelligence_jobs() -> None:
    """Hook called by FastAPI lifespan startup to allow scheduling cleanly."""
    _JOB_MANAGER.startup()


async def shutdown_transcript_intelligence_jobs(timeout: float = 5.0) -> None:
    """Hook called by FastAPI lifespan shutdown to cancel & clean up background jobs."""
    await _JOB_MANAGER.shutdown(timeout=timeout)


def get_job_manager() -> TranscriptIntelligenceJobManager:
    return _JOB_MANAGER


def _require_video_access(db: Session, user, video_id: str, *, video=None) -> None:
    """Refuse a video owned by somebody else, exactly as comment_alignment.py does.

    The 404 is deliberately the same one a missing video gets, so the response
    cannot be used to find out whether another user's video exists. A video that
    nobody owns stays readable by every approved user.
    """
    if not repository.check_video_ownership_for_user(db, user, video_id, video=video):
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' was not found.")


def _resolve_video_and_transcript(
    db: Session,
    video_id: str,
    *,
    user,
    transcript_id: int | None = None,
) -> tuple[_ResolvedTranscriptTarget, int | None]:
    """Validate video_id, access, transcript ownership, and Option C resolution without mutation."""
    _validate_video_id(video_id)
    video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' was not found.")
    _require_video_access(db, user, video_id, video=video)

    pref = repository.get_transcript_preference(db, video.id)
    if transcript_id is not None:
        candidate = repository.get_transcript_by_id(db, transcript_id)
        if candidate is None:
            raise HTTPException(
                status_code=404, detail=f"Transcript '{transcript_id}' was not found."
            )
        if candidate.video_id != video.id:
            raise HTTPException(
                status_code=422,
                detail=f"Transcript '{transcript_id}' does not belong to video '{video_id}'.",
            )
        if candidate.status != TranscriptStatus.AVAILABLE:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Selected transcript '{candidate.id}' (version {candidate.version_number}) "
                    f"is unavailable (status: '{candidate.status.value}')."
                ),
            )
        if (
            pref is not None
            and pref.selection_mode == TranscriptSelectionMode.MANUAL
            and pref.selected_transcript_id == candidate.id
        ):
            sel_mode = TranscriptSelectionMode.MANUAL.value
        else:
            sel_mode = "explicit"
        return _ResolvedTranscriptTarget(
            video_id=video_id,
            transcript=candidate,
            selection_mode=sel_mode,
        ), video.id

    sel_mode = (
        pref.selection_mode.value
        if pref is not None
        else TranscriptSelectionMode.AUTOMATIC.value
    )
    try:
        resolved = repository.resolve_selected_transcript(db, video.id)
    except InvalidTranscriptSelectionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if resolved is None:
        raise HTTPException(
            status_code=404,
            detail=f"No available transcript found for video '{video_id}'.",
        )

    return _ResolvedTranscriptTarget(
        video_id=video_id,
        transcript=resolved,
        selection_mode=sel_mode,
    ), video.id


def _parse_json_list(raw: str | None) -> list:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _parse_json_dict(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _sanitize_warning_list(raw: str | None) -> list[str]:
    out: list[str] = []
    for item in _parse_json_list(raw):
        cleaned = _sanitize_error_message(str(item))
        if cleaned:
            out.append(cleaned)
    return out


def _read_only_summarization_helper(settings: Settings) -> TranscriptSummarizationService:
    """Build a signature-only helper (no network or model loading) for read-only compatibility checks."""
    return TranscriptSummarizationService(
        api_key=None,
        model=settings.resolved_summary_model(),
        api_base=settings.llm_api_base,
        prompt_version=settings.summary_prompt_version,
        short_transcript_max_tokens=settings.summary_short_transcript_max_tokens,
        chunk_max_input_tokens=settings.summary_chunk_max_input_tokens,
        chunk_max_output_tokens=settings.summary_chunk_max_output_tokens,
        reduce_max_output_tokens=settings.summary_reduce_max_output_tokens,
        reasoning_effort=settings.summary_reasoning_effort,
        tpm_budget=settings.summary_tpm_budget,
        span_merge_gap_seconds=settings.topic_span_merge_gap_seconds,
    )


def _compute_compatible_signatures(
    db: Session,
    transcript_id: int,
    settings: Settings,
) -> tuple[str, dict[str, str], list]:
    """Compute `(content_hash, valid_input_signatures_by_mode, chunks)` without invoking models/LLMs."""
    helper = _read_only_summarization_helper(settings)
    ctx_topics = helper.prepare_summary_context(db, transcript_id, include_topics=True)
    ctx_plain = helper.prepare_summary_context(db, transcript_id, include_topics=False)
    return (
        ctx_topics["content_hash"],
        {
            "with_topics": ctx_topics["input_signature"],
            "without_topics": ctx_plain["input_signature"],
        },
        ctx_topics["chunks"],
    )


def _is_summary_compatible(
    row: TranscriptSummary,
    *,
    content_hash: str,
    settings: Settings,
    valid_signatures: dict[str, str],
) -> bool:
    if (
        row.content_hash != content_hash
        or row.model_name != settings.resolved_summary_model()
        or row.prompt_version != settings.summary_prompt_version
    ):
        return False
    usage = _parse_json_dict(row.token_usage_json)
    sig = usage.get("input_signature")
    return bool(sig and sig in valid_signatures.values())


def _extract_reliable_chunk_progress(
    summaries: list[TranscriptSummary],
    *,
    content_hash: str,
    settings: Settings,
    valid_signatures: dict[str, str],
    chunks: list,
    active_run: TranscriptProcessingRun | None,
) -> tuple[int | None, int | None]:
    """Expose `(chunks_completed, chunks_total)` only from compatible validated checkpoints."""
    for row in summaries:
        if active_run is not None and row.created_at and active_run.started_at:
            if row.updated_at < active_run.started_at and active_run.status in _ACTIVE_RUN_STATUSES:
                continue
        if not _is_summary_compatible(
            row, content_hash=content_hash, settings=settings, valid_signatures=valid_signatures
        ):
            continue
        usage = _parse_json_dict(row.token_usage_json)
        if row.status == TranscriptSummaryStatus.COMPLETED:
            ct = usage.get("chunks_total")
            cc = usage.get("chunks_completed")
            if isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0:
                completed_val = cc if (isinstance(cc, int) and not isinstance(cc, bool) and cc >= 0) else ct
                return completed_val, ct
            return None, None
        if row.status == TranscriptSummaryStatus.IN_PROGRESS:
            parsed = TranscriptSummarizationService._parse_compatible_checkpoints(
                row.chunk_summaries_json, chunks
            )
            if parsed is not None:
                ct = usage.get("chunks_total")
                if isinstance(ct, int) and not isinstance(ct, bool) and ct == len(chunks):
                    return len(parsed), ct
                return len(parsed), len(chunks)
            return None, None
    return None, None


def _serialize_key_points(
    raw_json: str | None, *, timestamp_available: bool
) -> list[SummaryKeyPointOut]:
    out: list[SummaryKeyPointOut] = []
    for item in _parse_json_list(raw_json):
        if not isinstance(item, dict):
            continue
        pt = str(item.get("point") or "").strip()
        if not pt:
            continue
        raw_idxs = item.get("supporting_segment_indices")
        idxs = (
            [
                idx
                for idx in raw_idxs
                if isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0
            ]
            if isinstance(raw_idxs, list)
            else []
        )
        verified = bool(item.get("citation_verified", False)) and bool(idxs)
        if not timestamp_available:
            start_s = None
            end_s = None
            spans: list[DiscussionSpanOut] = []
        else:
            start_s = item.get("start_seconds")
            end_s = item.get("end_seconds")
            spans = []
            for sp in item.get("discussion_spans") or []:
                if not isinstance(sp, dict):
                    continue
                sp_idxs = [
                    x
                    for x in (sp.get("segment_indices") or [])
                    if isinstance(x, int) and not isinstance(x, bool)
                ]
                spans.append(
                    DiscussionSpanOut(
                        start_seconds=sp.get("start_seconds"),
                        end_seconds=sp.get("end_seconds"),
                        segment_indices=sp_idxs,
                    )
                )
        out.append(
            SummaryKeyPointOut(
                point=pt,
                supporting_segment_indices=idxs,
                citation_verified=verified,
                start_seconds=start_s,
                end_seconds=end_s,
                discussion_spans=spans,
            )
        )
    return out


def _serialize_summary_artifact(
    row: TranscriptSummary,
    *,
    transcript: Transcript,
    content_hash: str,
    settings: Settings,
    valid_signatures: dict[str, str],
    chunks: list,
    is_historical: bool = False,
) -> TranscriptSummaryArtifactOut:
    compatible = _is_summary_compatible(
        row, content_hash=content_hash, settings=settings, valid_signatures=valid_signatures
    )
    usage = _parse_json_dict(row.token_usage_json)
    c_completed, c_total = _extract_reliable_chunk_progress(
        [row],
        content_hash=content_hash,
        settings=settings,
        valid_signatures=valid_signatures,
        chunks=chunks,
        active_run=None,
    )
    return TranscriptSummaryArtifactOut(
        summary_id=row.id,
        summary_version=row.summary_version,
        status=row.status.value,
        summary_text=row.summary_text,
        key_points=_serialize_key_points(
            row.key_points_json, timestamp_available=transcript.timestamp_available
        ),
        model_name=row.model_name,
        prompt_version=row.prompt_version,
        content_hash=row.content_hash,
        is_force_reprocessed=bool(row.is_force_reprocessed),
        is_compatible_with_current_config=compatible,
        is_historical=is_historical,
        chunks_total=c_total,
        chunks_completed=c_completed,
        token_usage=usage,
        error_message=_sanitize_error_message(row.error_message),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _serialize_summary_version(
    row: TranscriptSummary,
    *,
    content_hash: str,
    settings: Settings,
    valid_signatures: dict[str, str],
) -> TranscriptSummaryVersionOut:
    return TranscriptSummaryVersionOut(
        summary_id=row.id,
        summary_version=row.summary_version,
        status=row.status.value,
        model_name=row.model_name,
        prompt_version=row.prompt_version,
        is_force_reprocessed=bool(row.is_force_reprocessed),
        is_compatible_with_current_config=_is_summary_compatible(
            row, content_hash=content_hash, settings=settings, valid_signatures=valid_signatures
        ),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _serialize_topics(
    db: Session,
    *,
    transcript: Transcript,
    segments: list[TranscriptSegment],
    merge_gap_seconds: float,
) -> tuple[list[TranscriptTopicOut], list[int]]:
    stored = repository.get_topics_for_transcript(db, transcript.id)
    topic_outs: list[TranscriptTopicOut] = []
    linked_indices: set[int] = set()

    for topic_row in stored:
        linked_segs = repository.get_segments_for_topic(db, topic_row.id)
        seg_indices = [int(s.segment_index) for s in linked_segs]
        linked_indices.update(seg_indices)
        start_s, end_s, spans_raw = build_topic_discussion_spans(
            linked_segs,
            timestamp_available=transcript.timestamp_available,
            merge_gap_seconds=merge_gap_seconds,
        )
        keywords = [str(k) for k in _parse_json_list(topic_row.keywords_json)]
        spans_out = [
            DiscussionSpanOut(
                start_seconds=sp["start_seconds"],
                end_seconds=sp["end_seconds"],
                segment_indices=[int(i) for i in sp["segment_indices"]],
            )
            for sp in spans_raw
        ]
        topic_outs.append(
            TranscriptTopicOut(
                topic_id=topic_row.id,
                topic_index=topic_row.topic_index,
                label=topic_row.label,
                keywords=keywords,
                representative_excerpt=topic_row.representative_excerpt,
                start_seconds=start_s if transcript.timestamp_available else None,
                end_seconds=end_s if transcript.timestamp_available else None,
                segment_count=topic_row.segment_count,
                segment_indices=seg_indices,
                discussion_spans=spans_out if transcript.timestamp_available else [],
            )
        )

    outliers = [
        int(s.segment_index) for s in segments if int(s.segment_index) not in linked_indices
    ]
    return topic_outs, outliers


def _serialize_run(
    row: TranscriptProcessingRun, *, transcript_version: int
) -> TranscriptProcessingRunOut:
    return TranscriptProcessingRunOut(
        run_id=row.id,
        transcript_id=row.transcript_id,
        transcript_version=transcript_version,
        status=row.status.value,
        content_hash=row.content_hash,
        algorithm_version=row.algorithm_version,
        topic_count=row.topic_count,
        topics_status=row.topics_status,
        summary_status=row.summary_status,
        force_reprocess=bool(row.force_reprocess),
        warnings=_sanitize_warning_list(row.warnings_json),
        error_message=_sanitize_error_message(row.error_message),
        started_at=row.started_at,
        completed_at=row.completed_at,
    )


def _derive_failure_stage(run: TranscriptProcessingRun) -> str | None:
    if run.status not in (
        TranscriptProcessingStatus.FAILED,
        TranscriptProcessingStatus.PARTIAL,
    ):
        return None
    if run.topics_status == "insufficient_data" and run.summary_status == "unavailable":
        return "transcript_validation"
    if run.topics_status == "skipped" and run.summary_status == "skipped":
        return "embedding"
    if run.topics_status == "failed":
        return "clustering"
    if run.summary_status in ("failed", "unavailable"):
        return "summarization"
    msg = (run.error_message or "").lower()
    for stage in ("transcript_validation", "embedding", "clustering", "summarization"):
        if f"[{stage}]" in msg:
            return stage
    return "unknown"


@dataclass(frozen=True)
class _EffectiveState:
    eff_run: TranscriptProcessingRun | None
    active_job: _ActiveJobEntry | None
    terminal_job: _TerminalJobSnapshot | None
    active: bool
    is_stale: bool
    stale_reason: str | None
    status: str
    persisted_status: str | None
    current_stage: str
    failure_stage: str | None
    reused_cached: bool
    error_message: str | None
    completed_at: datetime | None


def _effective_run_and_state(
    db: Session,
    *,
    video_id: str,
    transcript: Transcript,
    job_id: str | None = None,
) -> _EffectiveState:
    """Compute canonical read-only state distinguishing active jobs, terminal snapshots, and stale DB runs."""
    lock_key = TranscriptIntelligenceService._engine_lock_key(db, transcript.id)
    guard_held = _is_guard_held(lock_key)
    latest_run = repository.get_latest_transcript_processing_run(db, transcript.id)

    if job_id is not None:
        active_by_id = _JOB_MANAGER.get_job_by_id(job_id)
        recent_by_id = _JOB_MANAGER.get_recent_job_by_id(job_id)
        target_job = active_by_id or recent_by_id
        if target_job is None:
            raise HTTPException(
                status_code=404,
                detail=f"Transcript intelligence job '{job_id}' was not found or is no longer tracked.",
            )
        if target_job.video_id != video_id or target_job.transcript_id != transcript.id:
            raise HTTPException(
                status_code=422,
                detail=f"Job '{job_id}' does not belong to transcript '{transcript.id}' of video '{video_id}'.",
            )
        if active_by_id is not None:
            run_belongs_to_job = latest_run is not None and (
                active_by_id.baseline_run_id is None
                or latest_run.id > active_by_id.baseline_run_id
            )
            if not run_belongs_to_job:
                return _EffectiveState(
                    eff_run=None,
                    active_job=active_by_id,
                    terminal_job=None,
                    active=True,
                    is_stale=False,
                    stale_reason=None,
                    status="accepted",
                    persisted_status=latest_run.status.value if latest_run is not None else None,
                    current_stage="accepted",
                    failure_stage=None,
                    reused_cached=False,
                    error_message=None,
                    completed_at=None,
                )
            assert latest_run is not None
            pst = latest_run.status.value
            return _EffectiveState(
                eff_run=latest_run,
                active_job=active_by_id,
                terminal_job=None,
                active=True,
                is_stale=False,
                stale_reason=None,
                status=pst,
                persisted_status=pst,
                current_stage=pst,
                failure_stage=None,
                reused_cached=False,
                error_message=None,
                completed_at=None,
            )

        assert recent_by_id is not None
        matched_run = (
            repository.get_transcript_processing_run(db, recent_by_id.result_run_id)
            if recent_by_id.result_run_id is not None
            else None
        )
        pst = (
            matched_run.status.value
            if matched_run is not None
            else (latest_run.status.value if latest_run is not None else None)
        )
        cur_stage = (
            "completed"
            if recent_by_id.outcome_status == "completed"
            else (recent_by_id.failure_stage or recent_by_id.outcome_status)
        )
        return _EffectiveState(
            eff_run=matched_run,
            active_job=None,
            terminal_job=recent_by_id,
            active=False,
            is_stale=False,
            stale_reason=None,
            status=recent_by_id.outcome_status,
            persisted_status=pst,
            current_stage=cur_stage,
            failure_stage=recent_by_id.failure_stage,
            reused_cached=recent_by_id.reused_cached,
            error_message=recent_by_id.error_message,
            completed_at=(
                matched_run.completed_at
                if matched_run is not None and matched_run.completed_at is not None
                else recent_by_id.completed_at
            ),
        )

    active_job = _JOB_MANAGER.get_active_job(lock_key)
    recent_job = _JOB_MANAGER.get_latest_terminal_job(lock_key)

    # Case 1: Accepted HTTP job exists and has not yet persisted a newer run row
    if active_job is not None and (
        latest_run is None
        or (
            active_job.baseline_run_id is not None
            and latest_run.id <= active_job.baseline_run_id
        )
    ):
        return _EffectiveState(
            eff_run=None,
            active_job=active_job,
            terminal_job=None,
            active=True,
            is_stale=False,
            stale_reason=None,
            status="accepted",
            persisted_status=latest_run.status.value if latest_run is not None else None,
            current_stage="accepted",
            failure_stage=None,
            reused_cached=False,
            error_message=None,
            completed_at=None,
        )

    # Case 2: Most recent job failed or cancelled BEFORE creating a DB TranscriptProcessingRun
    if (
        active_job is None
        and recent_job is not None
        and recent_job.result_run_id is None
        and (
            latest_run is None
            or (
                recent_job.baseline_run_id is not None
                and latest_run.id <= recent_job.baseline_run_id
            )
        )
    ):
        return _EffectiveState(
            eff_run=None,
            active_job=None,
            terminal_job=recent_job,
            active=False,
            is_stale=False,
            stale_reason=None,
            status=recent_job.outcome_status,
            persisted_status=latest_run.status.value if latest_run is not None else None,
            current_stage=recent_job.failure_stage or recent_job.outcome_status,
            failure_stage=recent_job.failure_stage,
            reused_cached=False,
            error_message=recent_job.error_message,
            completed_at=recent_job.completed_at,
        )

    # Case 3: No run recorded at all
    if latest_run is None:
        if guard_held:
            return _EffectiveState(
                eff_run=None,
                active_job=None,
                terminal_job=None,
                active=True,
                is_stale=False,
                stale_reason=None,
                status="pending",
                persisted_status=None,
                current_stage="pending",
                failure_stage=None,
                reused_cached=False,
                error_message=None,
                completed_at=None,
            )
        return _EffectiveState(
            eff_run=None,
            active_job=None,
            terminal_job=None,
            active=False,
            is_stale=False,
            stale_reason=None,
            status="not_started",
            persisted_status=None,
            current_stage="not_started",
            failure_stage=None,
            reused_cached=False,
            error_message=None,
            completed_at=None,
        )

    # Case 4: Persisted run exists
    persisted_st = latest_run.status.value
    worker_alive = (active_job is not None) or guard_held
    if latest_run.status in _ACTIVE_RUN_STATUSES:
        if worker_alive:
            return _EffectiveState(
                eff_run=latest_run,
                active_job=active_job,
                terminal_job=None,
                active=True,
                is_stale=False,
                stale_reason=None,
                status=persisted_st,
                persisted_status=persisted_st,
                current_stage=persisted_st,
                failure_stage=None,
                reused_cached=False,
                error_message=None,
                completed_at=None,
            )
        stale_msg = (
            f"Persisted processing run '{latest_run.id}' remained in '{persisted_st}' state "
            "after interruption with no active worker running. Re-trigger processing to recover."
        )
        return _EffectiveState(
            eff_run=latest_run,
            active_job=None,
            terminal_job=None,
            active=False,
            is_stale=True,
            stale_reason=stale_msg,
            status=persisted_st,
            persisted_status=persisted_st,
            current_stage=persisted_st,
            failure_stage=None,
            reused_cached=False,
            error_message=_sanitize_error_message(latest_run.error_message),
            completed_at=latest_run.completed_at,
        )

    cur_stage = (
        "completed"
        if latest_run.status == TranscriptProcessingStatus.COMPLETED
        else (_derive_failure_stage(latest_run) or persisted_st)
    )
    matched_recent = (
        recent_job
        if (recent_job is not None and recent_job.result_run_id == latest_run.id)
        else None
    )
    return _EffectiveState(
        eff_run=latest_run,
        active_job=active_job if worker_alive else None,
        terminal_job=matched_recent,
        active=False,
        is_stale=False,
        stale_reason=None,
        status=persisted_st,
        persisted_status=persisted_st,
        current_stage=cur_stage,
        failure_stage=_derive_failure_stage(latest_run),
        reused_cached=(matched_recent.reused_cached if matched_recent else False),
        error_message=_sanitize_error_message(latest_run.error_message),
        completed_at=latest_run.completed_at,
    )


def _select_summary_for_retrieval(
    db: Session,
    *,
    transcript: Transcript,
    settings: Settings,
    latest_run: TranscriptProcessingRun | None,
    requested_version: int | None = None,
    is_run_active: bool = False,
) -> tuple[
    TranscriptSummaryArtifactOut | None,
    list[TranscriptSummaryVersionOut],
    str,
    int | None,
    int | None,
]:
    """Select compatible, historical, or failed summary safely without exposing legacy checkpoints or stale runs."""
    content_hash, valid_sigs, chunks = _compute_compatible_signatures(
        db, transcript.id, settings
    )
    all_rows = repository.list_transcript_summaries(db, transcript.id)
    latest_completed_overall = next(
        (r for r in all_rows if r.status == TranscriptSummaryStatus.COMPLETED),
        None,
    )
    version_outs = [
        _serialize_summary_version(
            row, content_hash=content_hash, settings=settings, valid_signatures=valid_sigs
        )
        for row in all_rows
    ]

    if requested_version is not None:
        match = next(
            (r for r in all_rows if r.summary_version == requested_version), None
        )
        if match is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"Summary version {requested_version} was not found for "
                    f"transcript '{transcript.id}'."
                ),
            )
        if match.status == TranscriptSummaryStatus.IN_PROGRESS:
            parsed = TranscriptSummarizationService._parse_compatible_checkpoints(
                match.chunk_summaries_json, chunks
            )
            if parsed is None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Summary version {requested_version} is an incompatible or unverified "
                        "in-progress checkpoint."
                    ),
                )
        compatible = _is_summary_compatible(
            match, content_hash=content_hash, settings=settings, valid_signatures=valid_sigs
        )
        is_hist_version = (not compatible) or bool(
            latest_completed_overall is not None and match.id != latest_completed_overall.id
        )
        art = _serialize_summary_artifact(
            match,
            transcript=transcript,
            content_hash=content_hash,
            settings=settings,
            valid_signatures=valid_sigs,
            chunks=chunks,
            is_historical=is_hist_version,
        )
        return art, version_outs, match.status.value, art.chunks_completed, art.chunks_total

    c_completed, c_total = _extract_reliable_chunk_progress(
        all_rows,
        content_hash=content_hash,
        settings=settings,
        valid_signatures=valid_sigs,
        chunks=chunks,
        active_run=latest_run,
    )

    # During an active run (including active force_reprocess), never surface older completed summaries as current.
    if is_run_active or (latest_run is not None and latest_run.status in _ACTIVE_RUN_STATUSES):
        sum_st = latest_run.summary_status if latest_run is not None else "pending"
        return None, version_outs, sum_st, c_completed, c_total

    # If the latest terminal run did NOT complete summarization (failed/unavailable/skipped), never mask it with an older summary.
    if (
        latest_run is not None
        and latest_run.status in (TranscriptProcessingStatus.FAILED, TranscriptProcessingStatus.PARTIAL)
        and latest_run.summary_status != "completed"
    ):
        if (
            latest_run.summary_status == "failed"
            and all_rows
            and all_rows[0].status in (TranscriptSummaryStatus.FAILED, TranscriptSummaryStatus.UNAVAILABLE)
        ):
            art = _serialize_summary_artifact(
                all_rows[0],
                transcript=transcript,
                content_hash=content_hash,
                settings=settings,
                valid_signatures=valid_sigs,
                chunks=chunks,
                is_historical=False,
            )
            return art, version_outs, latest_run.summary_status, c_completed, c_total
        return None, version_outs, latest_run.summary_status, c_completed, c_total

    # 1) Prefer latest strictly compatible COMPLETED summary
    for row in all_rows:
        if row.status == TranscriptSummaryStatus.COMPLETED and _is_summary_compatible(
            row, content_hash=content_hash, settings=settings, valid_signatures=valid_sigs
        ):
            is_hist = bool(latest_completed_overall and row.id != latest_completed_overall.id)
            art = _serialize_summary_artifact(
                row,
                transcript=transcript,
                content_hash=content_hash,
                settings=settings,
                valid_signatures=valid_sigs,
                chunks=chunks,
                is_historical=is_hist,
            )
            return art, version_outs, "completed", c_completed, c_total

    # 2) Otherwise inspect historical completed (matching transcript content_hash) or latest terminal failed/unavailable
    for row in all_rows:
        if (
            row.status == TranscriptSummaryStatus.COMPLETED
            and row.content_hash == content_hash
        ):
            art = _serialize_summary_artifact(
                row,
                transcript=transcript,
                content_hash=content_hash,
                settings=settings,
                valid_signatures=valid_sigs,
                chunks=chunks,
                is_historical=True,
            )
            return (
                art,
                version_outs,
                latest_run.summary_status if latest_run else "completed",
                c_completed,
                c_total,
            )

    for row in all_rows:
        if row.status in (TranscriptSummaryStatus.FAILED, TranscriptSummaryStatus.UNAVAILABLE):
            art = _serialize_summary_artifact(
                row,
                transcript=transcript,
                content_hash=content_hash,
                settings=settings,
                valid_signatures=valid_sigs,
                chunks=chunks,
                is_historical=False,
            )
            return (
                art,
                version_outs,
                latest_run.summary_status if latest_run else row.status.value,
                c_completed,
                c_total,
            )

    if latest_run is not None:
        return None, version_outs, latest_run.summary_status, c_completed, c_total
    return None, version_outs, "not_generated", c_completed, c_total


def _build_embedding_metadata(
    db: Session,
    *,
    transcript: Transcript,
    segments: list[TranscriptSegment],
    settings: Settings,
    latest_run: TranscriptProcessingRun | None,
) -> EmbeddingMetadataOut:
    usable_segments = sum(1 for s in segments if preprocess_segment_for_nlp(s.text))
    cached_count = 0
    rev_from_run: str | None = None
    if latest_run is not None:
        snap = _parse_json_dict(latest_run.config_snapshot_json)
        raw_rev = snap.get("embedding_model_revision")
        if isinstance(raw_rev, str) and raw_rev.strip():
            rev_from_run = raw_rev.strip()

    emb_rows = list(
        db.execute(
            select(TranscriptSegmentEmbedding).where(
                TranscriptSegmentEmbedding.transcript_id == transcript.id,
                TranscriptSegmentEmbedding.model_name == settings.embedding_model_name,
                TranscriptSegmentEmbedding.embedding_dim == settings.embedding_dimensions,
            )
        )
        .scalars()
        .all()
    )
    resolved_rev = rev_from_run
    if resolved_rev is None and emb_rows:
        resolved_rev = emb_rows[-1].model_revision
    if resolved_rev:
        expected_hashes = {
            s.id: compute_segment_text_hash(preprocess_segment_for_nlp(s.text) or s.text)
            for s in segments
        }
        valid_ids = {
            row.segment_id
            for row in emb_rows
            if row.model_revision == resolved_rev
            and expected_hashes.get(row.segment_id) == row.text_hash
            and len(row.vector_blob) == settings.embedding_dimensions * 4
        }
        cached_count = len(valid_ids)

    return EmbeddingMetadataOut(
        model_name=settings.embedding_model_name,
        model_revision=resolved_rev,
        embedding_dim=settings.embedding_dimensions,
        total_segments=len(segments),
        usable_segments=usable_segments,
        cached_segments=cached_count,
        cache_complete=(len(segments) > 0 and cached_count == len(segments)),
    )


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/videos/{video_id}/transcript-intelligence/process",
    response_model=TranscriptIntelligenceProcessResponse,
    status_code=202,
    responses={
        200: {"model": TranscriptIntelligenceProcessResponse},
        202: {"model": TranscriptIntelligenceProcessResponse},
        404: {"description": "Video or transcript not found"},
        409: {"description": "Conflicting processing operation or unavailable manual selection"},
        422: {"description": "Invalid payload, video_id, or cross-video transcript ownership"},
        503: {"description": "Background processing queue saturated"},
    },
)
async def start_transcript_intelligence_processing(
    video_id: str,
    payload: TranscriptIntelligenceProcessRequest | None = None,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Validate transcript ownership/selection and initiate async transcript intelligence processing."""
    with _ti_error_guard(video_id):
        req = payload or TranscriptIntelligenceProcessRequest()
        target, _ = _resolve_video_and_transcript(
            db, video_id, user=user, transcript_id=req.transcript_id
        )
        transcript = target.transcript
        settings = _get_effective_settings()
        session_factory = _session_factory_for_db(db)
        orch = build_transcript_intelligence_service(
            settings,
            session_factory=session_factory,
            continue_on_topic_failure=req.continue_on_topic_failure,
        )

        lock_key = TranscriptIntelligenceService._engine_lock_key(db, transcript.id)
        latest_run = repository.get_latest_transcript_processing_run(db, transcript.id)

        # Fast-path read-only cache check only when no active worker/shutdown holds this transcript,
        # force_reprocess is False, latest persisted run completed, and revision resolution will not download weights.
        if (
            not req.force_reprocess
            and latest_run is not None
            and latest_run.status == TranscriptProcessingStatus.COMPLETED
            and _JOB_MANAGER.can_return_immediate_cache(lock_key)
            and _has_nonblocking_revision(orch.embedding_service)
        ):
            segments = repository.get_transcript_segments(db, transcript.id)
            content_hash = compute_transcript_content_hash(
                segments, transcript.timestamp_available
            )
            non_empty_indices, derived_by_id = orch._build_derived_nlp_texts(segments)
            cached = orch._try_fast_cached_result(
                db,
                target=target,
                segments=segments,
                non_empty_indices=non_empty_indices,
                derived_by_id=derived_by_id,
                content_hash=content_hash,
                include_topics=req.include_topics,
                recovered_stale_ids=[],
            )
            if cached is not None and _JOB_MANAGER.can_return_immediate_cache(lock_key):
                resp = TranscriptIntelligenceProcessResponse(
                    job_id=None,
                    video_id=video_id,
                    transcript_id=transcript.id,
                    transcript_version=transcript.version_number,
                    selection_mode=target.selection_mode,
                    processing_run_id=cached.processing_run_id,
                    status="completed",
                    persisted_status="completed",
                    active=False,
                    reused_cached=True,
                    duplicate_request=False,
                    accepted_at=None,
                    message="Compatible cached transcript intelligence result returned immediately.",
                )
                return JSONResponse(status_code=200, content=resp.model_dump(mode="json"))

        baseline_run_id = latest_run.id if latest_run is not None else None
        entry, is_dup = _JOB_MANAGER.schedule_or_reuse(
            lock_key=lock_key,
            video_id=video_id,
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            baseline_run_id=baseline_run_id,
            payload=req,
            orchestrator=orch,
        )

        if is_dup and latest_run is not None and latest_run.status in _ACTIVE_RUN_STATUSES and (
            entry.baseline_run_id is None or latest_run.id > entry.baseline_run_id
        ):
            pub_status = latest_run.status.value
            run_id_out: int | None = latest_run.id
        else:
            pub_status = "accepted"
            run_id_out = None

        msg = (
            "Compatible transcript intelligence job is already active; poll /status for progress."
            if is_dup
            else "Transcript intelligence processing accepted; poll /status for progress."
        )
        resp = TranscriptIntelligenceProcessResponse(
            job_id=entry.job_id,
            video_id=video_id,
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            selection_mode=target.selection_mode,
            processing_run_id=run_id_out,
            status=pub_status,
            persisted_status=latest_run.status.value if latest_run is not None else None,
            active=True,
            reused_cached=False,
            duplicate_request=is_dup,
            accepted_at=entry.accepted_at,
            message=msg,
        )
        return JSONResponse(status_code=202, content=resp.model_dump(mode="json"))


@router.get(
    "/videos/{video_id}/transcript-intelligence/status",
    response_model=TranscriptIntelligenceStatusResponse,
)
def get_transcript_intelligence_status(
    video_id: str,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    job_id: Optional[str] = Query(default=None, min_length=8, max_length=64),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Read-only status check combining persisted run state, compatible chunk progress, and active/recent job state."""
    with _ti_error_guard(video_id):
        target, _ = _resolve_video_and_transcript(
            db, video_id, user=user, transcript_id=transcript_id
        )
        transcript = target.transcript
        settings = _get_effective_settings()

        state = _effective_run_and_state(
            db, video_id=video_id, transcript=transcript, job_id=job_id
        )
        eff_run = state.eff_run
        active_job = state.active_job
        term_job = state.terminal_job

        content_hash, valid_sigs, chunks = _compute_compatible_signatures(
            db, transcript.id, settings
        )
        summaries = repository.list_transcript_summaries(db, transcript.id)
        c_completed, c_total = _extract_reliable_chunk_progress(
            summaries,
            content_hash=content_hash,
            settings=settings,
            valid_signatures=valid_sigs,
            chunks=chunks,
            active_run=eff_run,
        )

        job_id_out = (
            active_job.job_id
            if active_job is not None
            else (term_job.job_id if term_job is not None else None)
        )
        accepted_at_out = (
            active_job.accepted_at
            if active_job is not None
            else (term_job.accepted_at if term_job is not None else None)
        )

        if eff_run is None:
            sub_status = (
                "pending"
                if state.active
                else ("failed" if state.status in ("failed", "cancelled") else "not_generated")
            )
            return TranscriptIntelligenceStatusResponse(
                video_id=video_id,
                transcript_id=transcript.id,
                transcript_version=transcript.version_number,
                selection_mode=target.selection_mode,
                processing_run_id=None,
                job_id=job_id_out,
                status=state.status,
                persisted_status=state.persisted_status,
                current_stage=state.current_stage,
                failure_stage=state.failure_stage,
                topics_status=sub_status,
                summary_status=sub_status,
                topic_count=0,
                chunks_total=None,
                chunks_completed=None,
                active=state.active,
                is_stale=state.is_stale,
                stale_reason=state.stale_reason,
                reused_cached=state.reused_cached,
                warnings=[],
                error_message=state.error_message,
                accepted_at=accepted_at_out,
                started_at=None,
                completed_at=state.completed_at,
            )

        return TranscriptIntelligenceStatusResponse(
            video_id=video_id,
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            selection_mode=target.selection_mode,
            processing_run_id=eff_run.id,
            job_id=job_id_out,
            status=state.status,
            persisted_status=state.persisted_status,
            current_stage=state.current_stage,
            failure_stage=state.failure_stage,
            topics_status=eff_run.topics_status,
            summary_status=eff_run.summary_status,
            topic_count=eff_run.topic_count,
            chunks_total=c_total,
            chunks_completed=c_completed,
            active=state.active,
            is_stale=state.is_stale,
            stale_reason=state.stale_reason,
            reused_cached=state.reused_cached,
            warnings=_sanitize_warning_list(eff_run.warnings_json),
            error_message=state.error_message,
            accepted_at=accepted_at_out,
            started_at=eff_run.started_at,
            completed_at=eff_run.completed_at,
        )


@router.get(
    "/videos/{video_id}/transcript-intelligence",
    response_model=TranscriptIntelligenceResultResponse,
)
def get_transcript_intelligence_results(
    video_id: str,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Retrieve combined read-only embeddings metadata, topics, spans, summary, and run metadata."""
    with _ti_error_guard(video_id):
        target, _ = _resolve_video_and_transcript(
            db, video_id, user=user, transcript_id=transcript_id
        )
        transcript = target.transcript
        settings = _get_effective_settings()
        segments = repository.get_transcript_segments(db, transcript.id)

        state = _effective_run_and_state(
            db, video_id=video_id, transcript=transcript
        )
        eff_run = state.eff_run

        emb_meta = _build_embedding_metadata(
            db,
            transcript=transcript,
            segments=segments,
            settings=settings,
            latest_run=eff_run,
        )
        topic_outs, outliers = _serialize_topics(
            db,
            transcript=transcript,
            segments=segments,
            merge_gap_seconds=settings.topic_span_merge_gap_seconds,
        )
        summary_art, version_outs, summary_st, _, _ = _select_summary_for_retrieval(
            db,
            transcript=transcript,
            settings=settings,
            latest_run=eff_run,
            is_run_active=state.active,
        )

        if eff_run is None:
            sub_status = (
                "pending"
                if state.active
                else ("failed" if state.status in ("failed", "cancelled") else "not_generated")
            )
            return TranscriptIntelligenceResultResponse(
                video_id=video_id,
                transcript_id=transcript.id,
                transcript_version=transcript.version_number,
                selection_mode=target.selection_mode,
                timestamp_available=transcript.timestamp_available,
                processing_run_id=None,
                status=state.status,
                persisted_status=state.persisted_status,
                current_stage=state.current_stage,
                failure_stage=state.failure_stage,
                results_available=False,
                is_partial=False,
                active=state.active,
                is_stale=state.is_stale,
                stale_reason=state.stale_reason,
                embedding=emb_meta,
                topics_status=sub_status,
                topics=[],
                outlier_segment_indices=[],
                summary_status=sub_status,
                summary=None,
                historical_summaries=[
                    v for v in version_outs if v.status == TranscriptSummaryStatus.COMPLETED.value
                ],
                processing_run=None,
                warnings=[],
                error_message=state.error_message,
                citation_verification_note=_CITATION_NOTE,
            )

        is_partial = eff_run.status == TranscriptProcessingStatus.PARTIAL
        results_available = eff_run.status in (
            TranscriptProcessingStatus.COMPLETED,
            TranscriptProcessingStatus.PARTIAL,
        )
        historical_completed = [
            v
            for v in version_outs
            if v.status == TranscriptSummaryStatus.COMPLETED.value
            and (summary_art is None or v.summary_id != summary_art.summary_id)
        ]

        return TranscriptIntelligenceResultResponse(
            video_id=video_id,
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            selection_mode=target.selection_mode,
            timestamp_available=transcript.timestamp_available,
            processing_run_id=eff_run.id,
            status=state.status,
            persisted_status=state.persisted_status,
            current_stage=state.current_stage,
            failure_stage=state.failure_stage,
            results_available=results_available,
            is_partial=is_partial,
            active=state.active,
            is_stale=state.is_stale,
            stale_reason=state.stale_reason,
            embedding=emb_meta,
            topics_status=eff_run.topics_status,
            topics=topic_outs if eff_run.topics_status == "completed" else [],
            outlier_segment_indices=(
                outliers if eff_run.topics_status in ("completed", "no_topics") else []
            ),
            summary_status=summary_st,
            summary=summary_art,
            historical_summaries=historical_completed,
            processing_run=_serialize_run(eff_run, transcript_version=transcript.version_number),
            warnings=_sanitize_warning_list(eff_run.warnings_json),
            error_message=state.error_message,
            citation_verification_note=_CITATION_NOTE,
        )


@router.get(
    "/videos/{video_id}/transcript-intelligence/topics",
    response_model=TranscriptTopicsResponse,
)
def get_transcript_intelligence_topics(
    video_id: str,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Retrieve stored podcast topics and reconstructed non-contiguous discussion spans."""
    with _ti_error_guard(video_id):
        target, _ = _resolve_video_and_transcript(
            db, video_id, user=user, transcript_id=transcript_id
        )
        transcript = target.transcript
        settings = _get_effective_settings()
        segments = repository.get_transcript_segments(db, transcript.id)

        state = _effective_run_and_state(
            db, video_id=video_id, transcript=transcript
        )
        eff_run = state.eff_run
        if eff_run is None:
            sub_status = (
                "pending"
                if state.active
                else ("failed" if state.status in ("failed", "cancelled") else "not_generated")
            )
            return TranscriptTopicsResponse(
                video_id=video_id,
                transcript_id=transcript.id,
                transcript_version=transcript.version_number,
                selection_mode=target.selection_mode,
                timestamp_available=transcript.timestamp_available,
                processing_run_id=None,
                status=state.status,
                topics_status=sub_status,
                clustering_method=None,
                topic_count=0,
                topics=[],
                outlier_segment_indices=[],
                warnings=[],
                error_message=state.error_message,
            )

        topic_outs, outliers = _serialize_topics(
            db,
            transcript=transcript,
            segments=segments,
            merge_gap_seconds=settings.topic_span_merge_gap_seconds,
        )
        snap = _parse_json_dict(eff_run.config_snapshot_json)
        clustering_method: str | None = None
        if eff_run.topics_status == "insufficient_data":
            clustering_method = "insufficient_data"
        elif eff_run.topics_status in ("completed", "no_topics"):
            bertopic_min = int(snap.get("bertopic_min_segments", settings.topic_bertopic_min_segments))
            usable_cnt = sum(1 for s in segments if preprocess_segment_for_nlp(s.text))
            clustering_method = "bertopic" if usable_cnt >= bertopic_min else "agglomerative_tfidf"

        return TranscriptTopicsResponse(
            video_id=video_id,
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            selection_mode=target.selection_mode,
            timestamp_available=transcript.timestamp_available,
            processing_run_id=eff_run.id,
            status=state.status,
            topics_status=eff_run.topics_status,
            clustering_method=clustering_method,
            topic_count=len(topic_outs) if eff_run.topics_status == "completed" else 0,
            topics=topic_outs if eff_run.topics_status == "completed" else [],
            outlier_segment_indices=(
                outliers if eff_run.topics_status in ("completed", "no_topics") else []
            ),
            warnings=_sanitize_warning_list(eff_run.warnings_json),
            error_message=state.error_message,
        )


@router.get(
    "/videos/{video_id}/transcript-intelligence/summary",
    response_model=TranscriptSummaryResponse,
)
def get_transcript_intelligence_summary(
    video_id: str,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    summary_version: Optional[int] = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Retrieve compatible, historical, or failed summary artifacts and version history."""
    with _ti_error_guard(video_id):
        target, _ = _resolve_video_and_transcript(
            db, video_id, user=user, transcript_id=transcript_id
        )
        transcript = target.transcript
        settings = _get_effective_settings()

        state = _effective_run_and_state(
            db, video_id=video_id, transcript=transcript
        )
        eff_run = state.eff_run
        summary_art, version_outs, summary_st, _, _ = _select_summary_for_retrieval(
            db,
            transcript=transcript,
            settings=settings,
            latest_run=eff_run,
            requested_version=summary_version,
            is_run_active=state.active,
        )
        if eff_run is None and summary_version is None:
            sub_status = (
                "pending"
                if state.active
                else ("failed" if state.status in ("failed", "cancelled") else "not_generated")
            )
            return TranscriptSummaryResponse(
                video_id=video_id,
                transcript_id=transcript.id,
                transcript_version=transcript.version_number,
                selection_mode=target.selection_mode,
                timestamp_available=transcript.timestamp_available,
                processing_run_id=None,
                status=state.status,
                summary_status=sub_status,
                summary=None,
                available_versions=version_outs,
                warnings=[],
                error_message=state.error_message,
                citation_verification_note=_CITATION_NOTE,
            )

        return TranscriptSummaryResponse(
            video_id=video_id,
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            selection_mode=target.selection_mode,
            timestamp_available=transcript.timestamp_available,
            processing_run_id=eff_run.id if eff_run else None,
            status=state.status,
            summary_status=summary_st,
            summary=summary_art,
            available_versions=version_outs,
            warnings=_sanitize_warning_list(eff_run.warnings_json) if eff_run else [],
            error_message=state.error_message,
            citation_verification_note=_CITATION_NOTE,
        )


@router.get(
    "/videos/{video_id}/transcript-intelligence/runs",
    response_model=TranscriptProcessingRunsResponse,
)
def list_transcript_intelligence_runs(
    video_id: str,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Retrieve bounded reverse-chronological processing run history scoped strictly to this video."""
    with _ti_error_guard(video_id):
        _validate_video_id(video_id)
        video = repository.get_video_by_video_id(db, video_id)
        if video is None:
            raise HTTPException(status_code=404, detail=f"Video '{video_id}' was not found.")
        _require_video_access(db, user, video_id, video=video)

        if transcript_id is not None:
            cand = repository.get_transcript_by_id(db, transcript_id)
            if cand is None:
                raise HTTPException(
                    status_code=404, detail=f"Transcript '{transcript_id}' was not found."
                )
            if cand.video_id != video.id:
                raise HTTPException(
                    status_code=422,
                    detail=f"Transcript '{transcript_id}' does not belong to video '{video_id}'.",
                )

        try:
            selected = repository.resolve_selected_transcript(db, video.id)
            selected_tid = selected.id if selected is not None else None
        except InvalidTranscriptSelectionError:
            selected_tid = None

        base_stmt = (
            select(TranscriptProcessingRun, Transcript.version_number)
            .join(Transcript, Transcript.id == TranscriptProcessingRun.transcript_id)
            .where(Transcript.video_id == video.id)
        )
        count_stmt = (
            select(func.count(TranscriptProcessingRun.id))
            .select_from(TranscriptProcessingRun)
            .join(Transcript, Transcript.id == TranscriptProcessingRun.transcript_id)
            .where(Transcript.video_id == video.id)
        )
        if transcript_id is not None:
            base_stmt = base_stmt.where(Transcript.id == transcript_id)
            count_stmt = count_stmt.where(Transcript.id == transcript_id)

        total = int(db.scalar(count_stmt) or 0)
        rows = db.execute(
            base_stmt.order_by(TranscriptProcessingRun.id.desc())
            .limit(limit)
            .offset(offset)
        ).all()

        return TranscriptProcessingRunsResponse(
            video_id=video_id,
            selected_transcript_id=selected_tid,
            filtered_transcript_id=transcript_id,
            total=total,
            limit=limit,
            offset=offset,
            runs=[
                _serialize_run(run_row, transcript_version=int(ver))
                for run_row, ver in rows
            ],
        )
