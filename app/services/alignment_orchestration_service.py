"""Module A — Phase 4 Stage 5: Alignment Orchestration, Lifecycle Management & Failure Recovery.

Coordinates Phase 4 Stages 2–4B into a single production-safe service:
- Option C transcript resolution with concurrent automatic-selection re-verification.
- Canonical database + transcript single-flight guard ``(engine_key, transcript_id)``.
- Non-blocking Phase 3 transcript intelligence coordination (never holding DB locks while waiting).
- Consistent physical ``BEGIN DEFERRED`` read snapshot for prep, topic links, exact-repeat fast path,
  and incremental cache planning (closed before any MiniLM inference).
- Transient ``PENDING`` attempt lifecycle, stale unowned ``PENDING`` recovery, and atomic retirement
  inside the final ``BEGIN IMMEDIATE`` persistence commit.
- Bounded ``StaleAlignmentSnapshotError`` and ``AlignmentBusyError`` retries.
- Cooperative ``threading.Event`` cancellation at safe boundaries.
- Sanitized failure recording and ``anyio.to_thread.run_sync(..., abandon_on_cancel=True)`` async execution.
"""
from __future__ import annotations

import logging
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from threading import Event, Lock, local
from typing import Any, Callable, Iterator, Literal, Sequence

import anyio
import numpy as np
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.exceptions import (
    AlignmentBusyError,
    AlignmentPersistenceError,
    ConcurrentAlignmentError,
    InvalidTranscriptSelectionError,
    StaleAlignmentSnapshotError,
    TranscriptUnavailableError,
    VideoNotFoundError,
)
from app.database import repository
from app.database.alignment_repository import (
    AlignmentCachePlan,
    PersistedAlignmentRecord,
    build_alignment_cache_plan,
    create_pending_alignment_attempt,
    get_verified_exact_repeat_run,
    load_transcript_topic_links,
    mark_alignment_attempt_failed,
    recover_stale_pending_alignment_runs,
    save_comment_alignment_result,
)
from app.database.connection import SessionLocal
from app.services.alignment_compatibility import (
    compute_alignment_compatibility_fingerprint,
    compute_source_comment_snapshot_fingerprint,
    compute_transcript_segment_fingerprint,
    resolve_immutable_model_revision,
)
from app.services.alignment_persistence import (
    _derive_readiness,
    merge_cached_and_delta_alignment_results,
)
from app.services.comment_alignment_service import (
    CommentAlignmentService,
    PreparedAlignmentInputs,
    PreparedComment,
    PreparedCommentEmbeddings,
    PreparedTranscriptEmbeddings,
    SegmentTimingMetadata,
    _extract_valid_segment_timings,
    prepare_comment_embeddings,
    prepare_transcript_embeddings_for_alignment,
    preprocess_segment_for_nlp,
)
from app.services.comment_matching import (
    AlignmentMatchingConfig,
    CommentAlignmentResult,
    TranscriptTopicAttributionMap,
    match_prepared_inputs,
)
from app.services.embedding_service import EmbeddingService
from app.services.transcript_intelligence_service import (
    is_transcript_intelligence_active,
    wait_for_transcript_intelligence_idle,
)

logger = logging.getLogger(__name__)

_TOKEN_SECRET_RE = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|authorization|bearer)\s*[:=]\s*\S+"
)
_WINDOWS_OR_UNIX_PATH_RE = re.compile(r"(?:[A-Za-z]:\\[^\s]+|/(?:Users|home|var|tmp|opt|etc)/[^\s]+)")


class AlignmentExecutionStage(str, Enum):
    """Explicit lifecycle stage of an alignment orchestration attempt."""

    RESOLVING_SNAPSHOT = "resolving_snapshot"
    RECOVERING_STALE_RUNS = "recovering_stale_runs"
    CHECKING_CACHE = "checking_cache"
    PREPARING_EMBEDDINGS = "preparing_embeddings"
    MATCHING_COMMENTS = "matching_comments"
    PERSISTING_RESULT = "persisting_result"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class AlignmentLifecycleStatus(str, Enum):
    """Terminal or conflict outcome status returned by AlignmentOrchestrationService."""

    ACCEPTED = "accepted"
    ACTIVE = "active"
    COMPLETED = "completed"
    CACHED_REUSED = "cached_reused"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BUSY_CONFLICT = "busy_conflict"


ConflictPolicy = Literal["raise", "return_conflict", "wait"]


@dataclass(frozen=True)
class AlignmentOrchestrationRequest:
    """Typed request contract for Phase 4 Stage 5 alignment orchestration."""

    video_id: str
    transcript_id: int | None = None
    force_reprocess: bool = False
    persist_on_full_cache_hit: bool = False
    include_topics: bool = True
    video_duration_seconds: float | None = None
    conflict_policy: ConflictPolicy = "raise"
    conflict_wait_timeout_seconds: float | None = None
    raise_on_failure: bool = True
    expected_selection_mode: str | None = None
    expected_transcript_version: int | None = None


@dataclass
class AlignmentOrchestrationResult:
    """Typed orchestration outcome summarizing lifecycle, cache reuse, retries, and run state."""

    lifecycle_status: AlignmentLifecycleStatus
    execution_stage: AlignmentExecutionStage
    video_id: str
    transcript_id: int | None = None
    transcript_version: int | None = None
    selection_mode: str | None = None
    run_id: int | None = None
    run_status: str | None = None
    cache_reused: bool = False
    reused_comment_count: int = 0
    newly_processed_comment_count: int = 0
    stale_snapshot_retries: int = 0
    busy_retries: int = 0
    recovered_stale_run_ids: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None
    alignment_result: CommentAlignmentResult | None = None
    persisted_record: PersistedAlignmentRecord | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def _sanitize_error_message(exc: BaseException | str, *, max_len: int = 300) -> str:
    """Return a concise, single-line sanitized error message safe for DB/API persistence."""
    raw = str(exc) if not isinstance(exc, str) else exc
    single_line = " ".join(raw.split())
    scrubbed = _TOKEN_SECRET_RE.sub(r"\1=[REDACTED]", single_line)
    scrubbed = _WINDOWS_OR_UNIX_PATH_RE.sub("[PATH]", scrubbed)
    if not scrubbed:
        scrubbed = exc.__class__.__name__ if not isinstance(exc, str) else "Alignment error"
    return scrubbed[:max_len]


def _is_in_memory_bind(bind) -> bool:
    if bind is None:
        return False
    url = getattr(bind, "url", None)
    if url is None:
        return False
    url_str = str(url)
    if ":memory:" in url_str:
        return True
    db_name = getattr(url, "database", None)
    return db_name in (None, "", ":memory:")


def _engine_lock_key_from_session_factory(session_factory: Callable[[], Session]) -> str:
    """Derive a canonical lock namespace key matching Phase 3's _engine_lock_key."""
    db = session_factory()
    try:
        bind = db.get_bind()
    finally:
        db.close()

    if bind is None:
        return f"session_factory:{id(session_factory)}"
    url = getattr(bind, "url", None)
    if url is not None:
        try:
            parsed = make_url(str(url))
            backend = (parsed.get_backend_name() or "").lower()
            db_path = parsed.database
            if backend == "sqlite" and db_path and db_path != ":memory:" and not _is_in_memory_bind(bind):
                import os

                resolved = Path(db_path).resolve()
                return f"sqlite_file:{os.path.normcase(str(resolved))}"
        except Exception:
            pass
    return f"{getattr(bind, 'url', 'bind')}@{id(bind)}"


class _InProcessAlignmentGuard:
    """Single-process reference-counted mutex table keyed by (engine_key, transcript_id)."""

    def __init__(self) -> None:
        self._table_lock = Lock()
        self._entries: dict[tuple[str, int], list] = {}  # key -> [Lock, ref_count, active_attempt_id]

    @contextmanager
    def acquire(
        self,
        key: tuple[str, int],
        *,
        blocking: bool = False,
        timeout: float | None = None,
        cancel_event: Event | None = None,
    ) -> Iterator[None]:
        with self._table_lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = [Lock(), 0, None]
                self._entries[key] = entry
            entry[1] += 1
            lock: Lock = entry[0]

        acquired = False
        try:
            if not blocking:
                acquired = lock.acquire(blocking=False)
            elif cancel_event is not None:
                deadline = (
                    time.monotonic() + max(0.0, float(timeout))
                    if timeout is not None
                    else None
                )
                while True:
                    if cancel_event.is_set():
                        raise _InternalCancelled()
                    step = 0.05
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        step = min(step, rem)
                    acquired = lock.acquire(timeout=step)
                    if acquired:
                        break
            elif timeout is not None:
                acquired = lock.acquire(timeout=max(0.0, float(timeout)))
            else:
                acquired = lock.acquire()

            if not acquired:
                raise ConcurrentAlignmentError(
                    f"Transcript '{key[1]}' already has an active comment alignment run in this process."
                )
            yield
        finally:
            if acquired:
                with self._table_lock:
                    cur = self._entries.get(key)
                    if cur is not None:
                        cur[2] = None
                lock.release()
            with self._table_lock:
                cur = self._entries.get(key)
                if cur is not None:
                    cur[1] -= 1
                    if cur[1] <= 0:
                        self._entries.pop(key, None)

    def set_active_attempt_id(self, key: tuple[str, int], attempt_run_id: int | None) -> None:
        with self._table_lock:
            cur = self._entries.get(key)
            if cur is not None:
                cur[2] = int(attempt_run_id) if attempt_run_id is not None else None

    def active_attempt_ids(self) -> set[int]:
        with self._table_lock:
            return {
                int(entry[2])
                for entry in self._entries.values()
                if entry[2] is not None and entry[0].locked()
            }

    def is_active(self, key: tuple[str, int]) -> bool:
        with self._table_lock:
            entry = self._entries.get(key)
            return bool(entry is not None and entry[0].locked())


_IN_PROCESS_ALIGNMENT_GUARD = _InProcessAlignmentGuard()

_SHARED_ALIGNMENT_ORCH_LOCK = Lock()
_SHARED_ALIGNMENT_ORCH_SERVICES: dict[tuple, "AlignmentOrchestrationService"] = {}


def _begin_consistent_deferred_read_tx(ro_db: Session) -> None:
    """Establish a consistent dialect-appropriate read snapshot before the first SELECT."""
    bind = ro_db.get_bind()
    dialect_name = (getattr(getattr(bind, "dialect", None), "name", "") or "").lower()
    if dialect_name == "sqlite":
        conn = ro_db.connection()
        raw = getattr(conn.connection, "driver_connection", None) or conn.connection
        if not getattr(raw, "in_transaction", False):
            conn.exec_driver_sql("BEGIN DEFERRED")
    elif dialect_name == "postgresql":
        if not ro_db.in_nested_transaction():
            in_tx_fn = getattr(ro_db, "in_transaction", None)
            if callable(in_tx_fn) and in_tx_fn():
                # FastAPI dependencies (e.g. get_current_user) share the request Session
                # and may have executed a read-only SELECT before the endpoint runs.
                # Only roll back when no ORM writes are pending so uncommitted changes
                # are never silently discarded.
                if (
                    getattr(ro_db, "new", None)
                    or getattr(ro_db, "dirty", None)
                    or getattr(ro_db, "deleted", None)
                ):
                    raise RuntimeError(
                        "Cannot start a consistent PostgreSQL read snapshot on a Session with pending uncommitted writes."
                    )
                ro_db.rollback()

            # Prefer setting the snapshot as connection characteristics rather
            # than as its own statement. With psycopg these become part of the
            # BEGIN that the first SELECT emits, so the snapshot costs no extra
            # round-trip (~150-210ms to eu-west-1). The explicit SET is kept as a
            # fallback: it is the behaviour this has always had, and the
            # execution-option names are driver-specific, so a driver that does
            # not accept them must not break the read.
            #
            # Neither path leaks into a later write on the same pooled
            # connection. SQLAlchemy registers both of these as *connection
            # characteristics*: setting them appends a finalize_callback on the
            # connection record (engine/default.py _set_connection_characteristics)
            # which the pool runs on check-in, resetting the isolation level to
            # the dialect default and read-only to False
            # (PGReadOnlyConnectionCharacteristic.reset_characteristic ->
            # set_readonly(conn, False)). The fallback SET TRANSACTION applies
            # only to the current transaction, which ends at the rollback in the
            # caller's finally block.
            try:
                ro_db.connection(
                    execution_options={
                        "isolation_level": "REPEATABLE READ",
                        "postgresql_readonly": True,
                    }
                )
            except Exception:  # noqa: BLE001 - fall back to the explicit statement
                conn = ro_db.connection()
                conn.exec_driver_sql(
                    "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
                )


def _lifecycle_status_from_persisted(record: PersistedAlignmentRecord, *, cache_reused: bool) -> AlignmentLifecycleStatus:
    if cache_reused:
        return AlignmentLifecycleStatus.CACHED_REUSED
    if record.status in ("completed", "semantic_only_completed", "no_eligible_comments"):
        return AlignmentLifecycleStatus.COMPLETED
    if record.status in ("timestamp_only_completed", "partial_timestamp_only"):
        return AlignmentLifecycleStatus.PARTIAL
    if record.status == "unavailable":
        return AlignmentLifecycleStatus.UNAVAILABLE
    return AlignmentLifecycleStatus.FAILED


class AlignmentOrchestrationService:
    """Orchestrates Phase 4 comment-to-transcript alignment with full lifecycle safety."""

    def __init__(
        self,
        *,
        alignment_service: CommentAlignmentService | None = None,
        embedding_service: EmbeddingService | None = None,
        session_factory: Callable[[], Session] | None = SessionLocal,
        settings: Settings | None = None,
        stale_snapshot_max_retries: int | None = None,
        busy_max_retries: int | None = None,
        busy_retry_delay_seconds: float | None = None,
        stale_run_recovery_seconds: float | None = None,
        recover_stale_runs: bool | None = None,
        stage_hook: Callable[[AlignmentExecutionStage, int | None], None] | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self._settings = cfg
        self._session_factory = session_factory
        if alignment_service is not None:
            self._alignment_service = alignment_service
        elif embedding_service is not None:
            self._alignment_service = CommentAlignmentService(
                embedding_service=embedding_service,
                preprocessing_version=cfg.alignment_preprocessing_version,
                filter_spam=cfg.alignment_filter_spam,
                max_timestamp_hours=cfg.alignment_max_timestamp_hours,
                timestamp_duration_tolerance_seconds=cfg.alignment_timestamp_duration_tolerance_seconds,
                session_factory=session_factory,
                matching_config=AlignmentMatchingConfig.from_settings(cfg),
            )
        else:
            self._alignment_service = CommentAlignmentService.from_settings(
                cfg,
                session_factory=session_factory,
            )
        self._stale_snapshot_max_retries = int(
            cfg.alignment_stale_snapshot_max_retries
            if stale_snapshot_max_retries is None
            else stale_snapshot_max_retries
        )
        self._busy_max_retries = int(
            cfg.alignment_busy_max_retries if busy_max_retries is None else busy_max_retries
        )
        self._busy_retry_delay_seconds = float(
            cfg.alignment_busy_retry_delay_seconds
            if busy_retry_delay_seconds is None
            else busy_retry_delay_seconds
        )
        self._stale_run_recovery_seconds = float(
            cfg.alignment_stale_run_recovery_seconds
            if stale_run_recovery_seconds is None
            else stale_run_recovery_seconds
        )
        self._recover_stale_runs = bool(
            cfg.alignment_recover_stale_runs
            if recover_stale_runs is None
            else recover_stale_runs
        )
        self._stage_hook = stage_hook
        self._callback_tls = local()

    @property
    def alignment_service(self) -> CommentAlignmentService:
        return self._alignment_service

    @property
    def embedding_service(self) -> EmbeddingService:
        return self._alignment_service.embedding_service

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        session_factory: Callable[[], Session] | None = SessionLocal,
        embedding_service: EmbeddingService | None = None,
    ) -> "AlignmentOrchestrationService":
        cfg = settings or get_settings()
        return cls(
            settings=cfg,
            session_factory=session_factory,
            embedding_service=embedding_service,
        )

    def _emit_stage(self, stage: AlignmentExecutionStage, transcript_id: int | None) -> None:
        if self._stage_hook is not None:
            self._stage_hook(stage, transcript_id)
        cb = getattr(self._callback_tls, "stage_callback", None)
        if cb is not None:
            cb(stage, transcript_id)

    def _emit_pending_run(self, pending_run_id: int | None) -> None:
        cb = getattr(self._callback_tls, "pending_run_callback", None)
        if cb is not None:
            cb(pending_run_id)

    def _run_with_busy_retry(
        self,
        fn: Callable[[], Any],
        *,
        cancel_event: Event | None = None,
    ) -> tuple[Any, int]:
        retries = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise _InternalCancelled()
            try:
                return fn(), retries
            except AlignmentBusyError:
                if retries >= self._busy_max_retries:
                    raise
                retries += 1
                if cancel_event is not None:
                    if cancel_event.wait(self._busy_retry_delay_seconds):
                        raise _InternalCancelled()
                else:
                    time.sleep(self._busy_retry_delay_seconds)

    def _resolve_initial_transcript_id(self, request: AlignmentOrchestrationRequest) -> int:
        assert self._session_factory is not None
        if request.transcript_id is not None:
            return int(request.transcript_id)
        ro_db = self._session_factory()
        try:
            _begin_consistent_deferred_read_tx(ro_db)
            video = repository.get_video_by_video_id(ro_db, request.video_id)
            if video is None:
                raise VideoNotFoundError(
                    f"Video '{request.video_id}' was not found in the database."
                )
            transcript = repository.resolve_selected_transcript(ro_db, video.id)
            if transcript is None:
                raise TranscriptUnavailableError(
                    f"No available transcript found for video '{request.video_id}'."
                )
            return int(transcript.id)
        finally:
            try:
                ro_db.rollback()
            finally:
                ro_db.close()

    def _wait_for_phase3_if_active(
        self,
        engine_key: str,
        transcript_id: int,
        *,
        cancel_event: Event | None = None,
    ) -> None:
        while is_transcript_intelligence_active(engine_key, transcript_id):
            if cancel_event is not None and cancel_event.is_set():
                raise _InternalCancelled()
            if wait_for_transcript_intelligence_idle(engine_key, transcript_id, timeout=0.1):
                break

    def run(
        self,
        request: AlignmentOrchestrationRequest,
        *,
        cancel_event: Event | None = None,
        stage_callback: Callable[[AlignmentExecutionStage, int | None], None] | None = None,
        pending_run_callback: Callable[[int | None], None] | None = None,
    ) -> AlignmentOrchestrationResult:
        """Execute end-to-end Phase 4 alignment orchestration synchronously."""
        if self._session_factory is None:
            raise AlignmentPersistenceError(
                "AlignmentOrchestrationService requires a valid session_factory."
            )

        prev_stage_cb = getattr(self._callback_tls, "stage_callback", None)
        prev_pending_cb = getattr(self._callback_tls, "pending_run_callback", None)
        self._callback_tls.stage_callback = stage_callback
        self._callback_tls.pending_run_callback = pending_run_callback
        try:
            return self._run_impl(request, cancel_event=cancel_event)
        finally:
            self._callback_tls.stage_callback = prev_stage_cb
            self._callback_tls.pending_run_callback = prev_pending_cb

    def _run_impl(
        self,
        request: AlignmentOrchestrationRequest,
        *,
        cancel_event: Event | None = None,
    ) -> AlignmentOrchestrationResult:

        started_at = datetime.now(timezone.utc)
        self._emit_stage(AlignmentExecutionStage.RESOLVING_SNAPSHOT, request.transcript_id)

        if cancel_event is not None and cancel_event.is_set():
            return AlignmentOrchestrationResult(
                lifecycle_status=AlignmentLifecycleStatus.CANCELLED,
                execution_stage=AlignmentExecutionStage.CANCELLED,
                video_id=request.video_id,
                transcript_id=request.transcript_id,
                error_message="[cancelled] Alignment run cancelled before start.",
                started_at=started_at,
                completed_at=datetime.now(timezone.utc),
            )

        engine_key = _engine_lock_key_from_session_factory(self._session_factory)
        target_transcript_id = self._resolve_initial_transcript_id(request)

        # Re-resolution loop handles automatic transcript selection changing while waiting on a guard.
        for _reselect_attempt in range(4):
            guard_key = (engine_key, target_transcript_id)
            blocking = request.conflict_policy == "wait"
            try:
                with _IN_PROCESS_ALIGNMENT_GUARD.acquire(
                    guard_key,
                    blocking=blocking,
                    timeout=request.conflict_wait_timeout_seconds,
                    cancel_event=cancel_event,
                ):
                    result, switched_transcript_id = self._run_inside_transcript_guard(
                        request=request,
                        engine_key=engine_key,
                        guard_key=guard_key,
                        locked_transcript_id=target_transcript_id,
                        started_at=started_at,
                        cancel_event=cancel_event,
                    )
                    if switched_transcript_id is not None:
                        target_transcript_id = switched_transcript_id
                        continue
                    return result
            except _InternalCancelled:
                return AlignmentOrchestrationResult(
                    lifecycle_status=AlignmentLifecycleStatus.CANCELLED,
                    execution_stage=AlignmentExecutionStage.CANCELLED,
                    video_id=request.video_id,
                    transcript_id=target_transcript_id,
                    error_message="[cancelled] Alignment run cancelled while waiting for guard.",
                    started_at=started_at,
                    completed_at=datetime.now(timezone.utc),
                )
            except ConcurrentAlignmentError as exc:
                if request.conflict_policy == "return_conflict":
                    return AlignmentOrchestrationResult(
                        lifecycle_status=AlignmentLifecycleStatus.BUSY_CONFLICT,
                        execution_stage=AlignmentExecutionStage.RESOLVING_SNAPSHOT,
                        video_id=request.video_id,
                        transcript_id=target_transcript_id,
                        error_message=_sanitize_error_message(exc),
                        started_at=started_at,
                        completed_at=datetime.now(timezone.utc),
                    )
                raise

        raise ConcurrentAlignmentError(
            f"Automatic transcript selection for video '{request.video_id}' changed repeatedly under concurrency."
        )

    def _run_inside_transcript_guard(
        self,
        *,
        request: AlignmentOrchestrationRequest,
        engine_key: str,
        guard_key: tuple[str, int],
        locked_transcript_id: int,
        started_at: datetime,
        cancel_event: Event | None,
    ) -> tuple[AlignmentOrchestrationResult | None, int | None]:
        assert self._session_factory is not None
        emb_svc = self.embedding_service
        cfg = self._alignment_service.matching_config
        emb_max_seq = int(getattr(emb_svc, "_max_seq_length", 256))
        emb_batch = int(getattr(emb_svc, "_batch_size", 32))
        emb_force_cpu = bool(getattr(emb_svc, "_force_cpu", True))

        stale_snapshot_retries = 0
        total_busy_retries = 0
        recovered_ids: list[int] = []

        while True:
            pending_run_id: int | None = None
            current_stage = AlignmentExecutionStage.RESOLVING_SNAPSHOT

            try:
                self._wait_for_phase3_if_active(
                    engine_key,
                    locked_transcript_id,
                    cancel_event=cancel_event,
                )

                # Step 1: Recover stale unowned PENDING attempts for this transcript.
                if self._recover_stale_runs:
                    current_stage = AlignmentExecutionStage.RECOVERING_STALE_RUNS
                    self._emit_stage(current_stage, locked_transcript_id)
                    active_ids = _IN_PROCESS_ALIGNMENT_GUARD.active_attempt_ids()
                    rec, b_ret = self._run_with_busy_retry(
                        lambda: recover_stale_pending_alignment_runs(
                            self._session_factory,
                            transcript_id=locked_transcript_id,
                            stale_after_seconds=self._stale_run_recovery_seconds,
                            active_attempt_ids=active_ids,
                        ),
                        cancel_event=cancel_event,
                    )
                    total_busy_retries += b_ret
                    recovered_ids.extend(rec)

                if cancel_event is not None and cancel_event.is_set():
                    raise _InternalCancelled()

                # Step 2: Consistent physical BEGIN DEFERRED read snapshot.
                current_stage = AlignmentExecutionStage.CHECKING_CACHE
                self._emit_stage(current_stage, locked_transcript_id)
                ro_db = self._session_factory()
                try:
                    _begin_consistent_deferred_read_tx(ro_db)
                    (
                        _video,
                        transcript,
                        selection_mode,
                        raw_segments,
                        prepared_comments,
                        cov_start,
                        cov_end,
                        valid_duration,
                        prep_warnings,
                    ) = self._alignment_service.prepare_comments_for_alignment_only(
                        ro_db,
                        video_id=request.video_id,
                        transcript_id=request.transcript_id,
                        video_duration_seconds=request.video_duration_seconds,
                    )

                    # Concurrent selection-change guard when transcript_id=None:
                    transcript_id_val = int(transcript.id)
                    transcript_version_val = int(transcript.version_number)
                    if request.expected_selection_mode is not None:
                        selection_mode = str(request.expected_selection_mode)
                    if (
                        request.expected_transcript_version is not None
                        and transcript_version_val != int(request.expected_transcript_version)
                    ):
                        raise TranscriptUnavailableError(
                            f"Pinned transcript '{transcript_id_val}' version changed "
                            f"(expected v{request.expected_transcript_version}, found v{transcript_version_val})."
                        )
                    if request.transcript_id is None and transcript_id_val != int(locked_transcript_id):
                        return None, transcript_id_val

                    if request.include_topics:
                        try:
                            topic_map = load_transcript_topic_links(ro_db, transcript_id_val)
                        except SQLAlchemyError as exc:
                            logger.warning("Topic lookup failed during orchestration snapshot: %s", exc)
                            topic_map = TranscriptTopicAttributionMap(
                                transcript_id=transcript_id_val,
                                topics_by_segment_id={},
                                status="lookup_failed",
                                warnings=[
                                    f"Topic attribution lookup failed ({exc}); matched without topic attribution."
                                ],
                            )
                    else:
                        topic_map = None

                    topic_status = topic_map.status if topic_map is not None else "skipped"
                    topic_fp = topic_map.fingerprint if topic_map is not None else None

                    ts_available = bool(transcript.timestamp_available)
                    seg_fp, fp_cov_start, fp_cov_end = compute_transcript_segment_fingerprint(
                        transcript_id=transcript_id_val,
                        transcript_version=transcript_version_val,
                        timestamp_available=ts_available,
                        segments=raw_segments,
                    )
                    src_fp = compute_source_comment_snapshot_fingerprint(
                        [(pc.comment_id, pc.comment_content_hash) for pc in prepared_comments]
                    )

                    resolved_rev = resolve_immutable_model_revision(emb_svc, allow_model_load=False)
                    compat_fp: str | None = None
                    if resolved_rev is not None:
                        compat_fp = compute_alignment_compatibility_fingerprint(
                            transcript_id=transcript_id_val,
                            transcript_version=transcript_version_val,
                            transcript_segment_fingerprint=seg_fp,
                            timestamp_available=ts_available,
                            coverage_start_seconds=fp_cov_start,
                            coverage_end_seconds=fp_cov_end,
                            video_duration_seconds=valid_duration,
                            max_timestamp_hours=self._alignment_service._max_timestamp_hours,
                            timestamp_duration_tolerance_seconds=self._alignment_service._duration_tolerance_seconds,
                            embedding_model_name=emb_svc.model_name,
                            embedding_model_revision=resolved_rev,
                            embedding_dimensions=emb_svc.expected_dim,
                            embedding_max_seq_length=emb_max_seq,
                            embedding_batch_size=emb_batch,
                            embedding_force_cpu=emb_force_cpu,
                            preprocessing_version=self._alignment_service._preprocessing_version,
                            filter_spam=self._alignment_service._filter_spam,
                            matching_config=cfg,
                            topic_attribution_status=topic_status,
                            topic_attribution_fingerprint=topic_fp,
                        )

                    # Exact-repeat fast path (zero PENDING row, zero MiniLM encoding)
                    if (
                        not request.force_reprocess
                        and not request.persist_on_full_cache_hit
                        and compat_fp is not None
                    ):
                        exact_hit = get_verified_exact_repeat_run(
                            ro_db,
                            transcript_id=transcript_id_val,
                            transcript_version=transcript_version_val,
                            video_id=request.video_id,
                            selection_mode=selection_mode,
                            alignment_compatibility_fingerprint=compat_fp,
                            source_comment_snapshot_fingerprint=src_fp,
                            prepared_comments=prepared_comments,
                        )
                        if exact_hit is not None:
                            existing_run, reconstructed = exact_hit
                            record = PersistedAlignmentRecord(
                                run_id=int(existing_run.id),
                                transcript_id=int(existing_run.transcript_id),
                                transcript_version=int(existing_run.transcript_version_snapshot),
                                video_id=str(existing_run.video_id_snapshot),
                                status=existing_run.status.value,
                                is_degraded=bool(existing_run.is_degraded),
                                cache_eligible=bool(existing_run.cache_eligible),
                                retry_recommended=bool(existing_run.retry_recommended),
                                force_reprocess=bool(existing_run.force_reprocess),
                                alignment_compatibility_fingerprint=str(
                                    existing_run.alignment_compatibility_fingerprint
                                ),
                                transcript_segment_fingerprint=str(
                                    existing_run.transcript_segment_fingerprint
                                ),
                                source_comment_snapshot_fingerprint=str(
                                    existing_run.source_comment_snapshot_fingerprint
                                ),
                                topic_attribution_status=str(existing_run.topic_attribution_status),
                                topic_attribution_fingerprint=existing_run.topic_attribution_fingerprint,
                                reused_comment_count=len(prepared_comments),
                                newly_processed_comment_count=0,
                                total_comments=int(existing_run.total_comments),
                                matched_comments=int(existing_run.matched_comments),
                                accepted_segment_match_count=int(
                                    existing_run.accepted_segment_match_count
                                ),
                                result=reconstructed,
                            )
                            return (
                                AlignmentOrchestrationResult(
                                    lifecycle_status=AlignmentLifecycleStatus.CACHED_REUSED,
                                    execution_stage=AlignmentExecutionStage.COMPLETED,
                                    video_id=request.video_id,
                                    transcript_id=transcript_id_val,
                                    transcript_version=transcript_version_val,
                                    selection_mode=selection_mode,
                                    run_id=record.run_id,
                                    run_status=record.status,
                                    cache_reused=True,
                                    reused_comment_count=len(prepared_comments),
                                    newly_processed_comment_count=0,
                                    stale_snapshot_retries=stale_snapshot_retries,
                                    busy_retries=total_busy_retries,
                                    recovered_stale_run_ids=list(recovered_ids),
                                    warnings=list(reconstructed.warnings),
                                    alignment_result=reconstructed,
                                    persisted_record=record,
                                    started_at=started_at,
                                    completed_at=datetime.now(timezone.utc),
                                ),
                                None,
                            )

                    usable_segment_count = sum(
                        1 for s in raw_segments if preprocess_segment_for_nlp(s.text)
                    )
                    total_segment_count = len(raw_segments)
                    has_usable_transcript_text = usable_segment_count > 0
                    timings_by_seg, _, _, _ = _extract_valid_segment_timings(
                        raw_segments, timestamp_available=ts_available
                    )
                    fallback_seg_timings = [
                        SegmentTimingMetadata(
                            segment_id=int(s.id),
                            segment_index=int(s.segment_index),
                            start_seconds=timings_by_seg[s.id][0],
                            end_seconds=timings_by_seg[s.id][1],
                            timing_valid=bool(
                                ts_available
                                and timings_by_seg[s.id][0] is not None
                                and timings_by_seg[s.id][1] is not None
                            ),
                        )
                        for s in raw_segments
                    ]

                    cache_plan = build_alignment_cache_plan(
                        ro_db,
                        transcript_id=transcript_id_val,
                        prepared_comments=prepared_comments,
                        alignment_compatibility_fingerprint=compat_fp,
                        force_reprocess=request.force_reprocess,
                    )
                finally:
                    try:
                        ro_db.rollback()
                    finally:
                        ro_db.close()

                if cancel_event is not None and cancel_event.is_set():
                    raise _InternalCancelled()

                # If model revision was not cached yet, resolve via model load before PENDING/delta
                if resolved_rev is None:
                    resolved_rev = resolve_immutable_model_revision(emb_svc, allow_model_load=True)
                    compat_fp = compute_alignment_compatibility_fingerprint(
                        transcript_id=transcript_id_val,
                        transcript_version=transcript_version_val,
                        transcript_segment_fingerprint=seg_fp,
                        timestamp_available=ts_available,
                        coverage_start_seconds=fp_cov_start,
                        coverage_end_seconds=fp_cov_end,
                        video_duration_seconds=valid_duration,
                        max_timestamp_hours=self._alignment_service._max_timestamp_hours,
                        timestamp_duration_tolerance_seconds=self._alignment_service._duration_tolerance_seconds,
                        embedding_model_name=emb_svc.model_name,
                        embedding_model_revision=resolved_rev,
                        embedding_dimensions=emb_svc.expected_dim,
                        embedding_max_seq_length=emb_max_seq,
                        embedding_batch_size=emb_batch,
                        embedding_force_cpu=emb_force_cpu,
                        preprocessing_version=self._alignment_service._preprocessing_version,
                        filter_spam=self._alignment_service._filter_spam,
                        matching_config=cfg,
                        topic_attribution_status=topic_status,
                        topic_attribution_fingerprint=topic_fp,
                    )
                    if not request.force_reprocess:
                        plan_db = self._session_factory()
                        try:
                            _begin_consistent_deferred_read_tx(plan_db)
                            if not request.persist_on_full_cache_hit:
                                exact_hit = get_verified_exact_repeat_run(
                                    plan_db,
                                    transcript_id=transcript_id_val,
                                    transcript_version=transcript_version_val,
                                    video_id=request.video_id,
                                    selection_mode=selection_mode,
                                    alignment_compatibility_fingerprint=compat_fp,
                                    source_comment_snapshot_fingerprint=src_fp,
                                    prepared_comments=prepared_comments,
                                )
                                if exact_hit is not None:
                                    existing_run, reconstructed = exact_hit
                                    record = PersistedAlignmentRecord(
                                        run_id=int(existing_run.id),
                                        transcript_id=int(existing_run.transcript_id),
                                        transcript_version=int(
                                            existing_run.transcript_version_snapshot
                                        ),
                                        video_id=str(existing_run.video_id_snapshot),
                                        status=existing_run.status.value,
                                        is_degraded=bool(existing_run.is_degraded),
                                        cache_eligible=bool(existing_run.cache_eligible),
                                        retry_recommended=bool(existing_run.retry_recommended),
                                        force_reprocess=bool(existing_run.force_reprocess),
                                        alignment_compatibility_fingerprint=str(
                                            existing_run.alignment_compatibility_fingerprint
                                        ),
                                        transcript_segment_fingerprint=str(
                                            existing_run.transcript_segment_fingerprint
                                        ),
                                        source_comment_snapshot_fingerprint=str(
                                            existing_run.source_comment_snapshot_fingerprint
                                        ),
                                        topic_attribution_status=str(
                                            existing_run.topic_attribution_status
                                        ),
                                        topic_attribution_fingerprint=existing_run.topic_attribution_fingerprint,
                                        reused_comment_count=len(prepared_comments),
                                        newly_processed_comment_count=0,
                                        total_comments=int(existing_run.total_comments),
                                        matched_comments=int(existing_run.matched_comments),
                                        accepted_segment_match_count=int(
                                            existing_run.accepted_segment_match_count
                                        ),
                                        result=reconstructed,
                                    )
                                    return (
                                        AlignmentOrchestrationResult(
                                            lifecycle_status=AlignmentLifecycleStatus.CACHED_REUSED,
                                            execution_stage=AlignmentExecutionStage.COMPLETED,
                                            video_id=request.video_id,
                                            transcript_id=transcript_id_val,
                                            transcript_version=transcript_version_val,
                                            selection_mode=selection_mode,
                                            run_id=record.run_id,
                                            run_status=record.status,
                                            cache_reused=True,
                                            reused_comment_count=len(prepared_comments),
                                            newly_processed_comment_count=0,
                                            stale_snapshot_retries=stale_snapshot_retries,
                                            busy_retries=total_busy_retries,
                                            recovered_stale_run_ids=list(recovered_ids),
                                            warnings=list(reconstructed.warnings),
                                            alignment_result=reconstructed,
                                            persisted_record=record,
                                            started_at=started_at,
                                            completed_at=datetime.now(timezone.utc),
                                        ),
                                        None,
                                    )
                            cache_plan = build_alignment_cache_plan(
                                plan_db,
                                transcript_id=transcript_id_val,
                                prepared_comments=prepared_comments,
                                alignment_compatibility_fingerprint=compat_fp,
                                force_reprocess=request.force_reprocess,
                            )
                        finally:
                            try:
                                plan_db.rollback()
                            finally:
                                plan_db.close()

                assert compat_fp is not None
                if cancel_event is not None and cancel_event.is_set():
                    raise _InternalCancelled()

                # Step 3: Create transient PENDING attempt marker (short-lived BEGIN IMMEDIATE).
                pending_run_id, b_ret = self._run_with_busy_retry(
                    lambda: create_pending_alignment_attempt(
                        self._session_factory,
                        transcript_id=transcript_id_val,
                        video_id=request.video_id,
                        transcript_version=transcript_version_val,
                        selection_mode=selection_mode,
                        alignment_algorithm_version=cfg.alignment_algorithm_version,
                        preprocessing_version=self._alignment_service._preprocessing_version,
                        embedding_model_name=emb_svc.model_name,
                        embedding_model_revision=resolved_rev,
                        embedding_dimensions=emb_svc.expected_dim,
                        alignment_compatibility_fingerprint=compat_fp,
                        source_comment_snapshot_fingerprint=src_fp,
                        transcript_segment_fingerprint=seg_fp,
                        topic_snapshot_fingerprint=topic_fp,
                        force_reprocess=request.force_reprocess,
                        started_at=started_at,
                    ),
                    cancel_event=cancel_event,
                )
                total_busy_retries += b_ret
                _IN_PROCESS_ALIGNMENT_GUARD.set_active_attempt_id(guard_key, pending_run_id)
                self._emit_pending_run(pending_run_id)

                # Step 4: Execute delta embedding & matching outside DB write locks.
                extra_warnings = list(prep_warnings)
                if topic_map is not None:
                    extra_warnings.extend(topic_map.warnings)

                def _run_delta_subset(
                    delta_subset: Sequence[PreparedComment],
                ) -> tuple[CommentAlignmentResult | None, int, list[str]]:
                    if not delta_subset:
                        return None, 0, []
                    subset_needs_sem = any(
                        pc.semantic_eligible and pc.semantic_text for pc in delta_subset
                    )
                    run_warnings: list[str] = []
                    encoded_cnt = 0
                    if subset_needs_sem:
                        if cancel_event is not None and cancel_event.is_set():
                            raise _InternalCancelled()
                        t_db = self._session_factory()
                        try:
                            t_emb = prepare_transcript_embeddings_for_alignment(
                                t_db,
                                transcript_id_val,
                                embedding_service=emb_svc,
                                enforce_clean_session=True,
                            )
                            if t_db.is_active:
                                t_db.commit()
                            else:
                                t_db.rollback()
                        except Exception:
                            t_db.rollback()
                            raise
                        finally:
                            t_db.close()

                        if cancel_event is not None and cancel_event.is_set():
                            raise _InternalCancelled()

                        c_emb = prepare_comment_embeddings(
                            delta_subset,
                            embedding_service=emb_svc,
                        )
                        encoded_cnt = int(c_emb.encoded_count)
                    else:
                        t_emb = PreparedTranscriptEmbeddings(
                            transcript_id=transcript_id_val,
                            transcript_version=transcript_version_val,
                            segment_ids=[],
                            segment_indices=[],
                            segment_start_seconds=[],
                            segment_end_seconds=[],
                            embeddings=np.empty((0, emb_svc.expected_dim), dtype=np.float32),
                            total_segments=total_segment_count,
                            usable_segments=usable_segment_count,
                            cached_count=0,
                            newly_embedded_count=0,
                            embedding_model_name=emb_svc.model_name,
                            embedding_model_revision=resolved_rev,
                            embedding_dim=emb_svc.expected_dim,
                            timestamp_available=ts_available,
                            coverage_start_seconds=fp_cov_start,
                            coverage_end_seconds=fp_cov_end,
                            status="reused_cached" if has_usable_transcript_text else "unavailable",
                            segment_timings=fallback_seg_timings,
                        )
                        c_emb = PreparedCommentEmbeddings(
                            prepared_comments=list(delta_subset),
                            encoded_comment_ids=[],
                            failed_comment_ids=[],
                            embeddings=np.empty((0, emb_svc.expected_dim), dtype=np.float32),
                            embedding_model_name=emb_svc.model_name,
                            embedding_model_revision=resolved_rev,
                            embedding_dim=emb_svc.expected_dim,
                            eligible_count=0,
                            encoded_count=0,
                            excluded_count=len(delta_subset),
                            unknown_spam_count=sum(
                                1 for pc in delta_subset if pc.spam_status == "unknown"
                            ),
                            timestamp_eligible_count=sum(
                                1 for pc in delta_subset if pc.timestamp_eligible
                            ),
                            status="no_eligible_comments",
                        )

                    if cancel_event is not None and cancel_event.is_set():
                        raise _InternalCancelled()

                    current_inner_stage = AlignmentExecutionStage.MATCHING_COMMENTS
                    self._emit_stage(current_inner_stage, transcript_id_val)

                    sem_ready, ts_ready, read_status, compat_err = _derive_readiness(c_emb, t_emb)
                    if compat_err:
                        run_warnings.append(compat_err)
                    delta_prep = PreparedAlignmentInputs(
                        video_id=request.video_id,
                        transcript_id=transcript_id_val,
                        transcript_version=transcript_version_val,
                        selection_mode=selection_mode,
                        comment_embeddings=c_emb,
                        transcript_embeddings=t_emb,
                        unknown_spam_count=c_emb.unknown_spam_count,
                        warnings=list(dict.fromkeys([*t_emb.warnings, *c_emb.warnings])),
                        ready_for_matching=sem_ready,
                        semantic_ready=sem_ready,
                        timestamp_ready=ts_ready,
                        readiness_status=read_status,
                        video_duration_seconds=valid_duration,
                    )
                    res = match_prepared_inputs(delta_prep, topic_links=topic_map, config=cfg)
                    return res, encoded_cnt, run_warnings

                current_stage = AlignmentExecutionStage.PREPARING_EMBEDDINGS
                self._emit_stage(current_stage, transcript_id_val)
                delta_result, _encoded_delta_count, delta_warnings = _run_delta_subset(
                    cache_plan.delta_comments
                )
                extra_warnings.extend(delta_warnings)

                if cancel_event is not None and cancel_event.is_set():
                    raise _InternalCancelled()

                effective_rev = (
                    getattr(emb_svc, "_resolved_revision", None)
                    or (
                        delta_result.embedding_model_revision
                        if delta_result is not None
                        and delta_result.embedding_model_revision is not None
                        else None
                    )
                    or resolved_rev
                )
                if effective_rev != resolved_rev:
                    new_compat_fp = compute_alignment_compatibility_fingerprint(
                        transcript_id=transcript_id_val,
                        transcript_version=transcript_version_val,
                        transcript_segment_fingerprint=seg_fp,
                        timestamp_available=ts_available,
                        coverage_start_seconds=fp_cov_start,
                        coverage_end_seconds=fp_cov_end,
                        video_duration_seconds=valid_duration,
                        max_timestamp_hours=self._alignment_service._max_timestamp_hours,
                        timestamp_duration_tolerance_seconds=self._alignment_service._duration_tolerance_seconds,
                        embedding_model_name=emb_svc.model_name,
                        embedding_model_revision=effective_rev,
                        embedding_dimensions=emb_svc.expected_dim,
                        embedding_max_seq_length=emb_max_seq,
                        embedding_batch_size=emb_batch,
                        embedding_force_cpu=emb_force_cpu,
                        preprocessing_version=self._alignment_service._preprocessing_version,
                        filter_spam=self._alignment_service._filter_spam,
                        matching_config=cfg,
                        topic_attribution_status=topic_status,
                        topic_attribution_fingerprint=topic_fp,
                    )
                    if cache_plan.reused_items_by_comment_id:
                        rebuild_db = self._session_factory()
                        try:
                            _begin_consistent_deferred_read_tx(rebuild_db)
                            cache_plan = build_alignment_cache_plan(
                                rebuild_db,
                                transcript_id=transcript_id_val,
                                prepared_comments=prepared_comments,
                                alignment_compatibility_fingerprint=new_compat_fp,
                                force_reprocess=request.force_reprocess,
                            )
                        finally:
                            try:
                                rebuild_db.rollback()
                            finally:
                                rebuild_db.close()
                        delta_result, _extra_encoded, rebuilt_warnings = _run_delta_subset(
                            cache_plan.delta_comments
                        )
                        extra_warnings.extend(rebuilt_warnings)
                        if delta_result is not None and delta_result.embedding_model_revision is not None:
                            effective_rev = delta_result.embedding_model_revision
                    compat_fp = new_compat_fp

                if cancel_event is not None and cancel_event.is_set():
                    raise _InternalCancelled()

                merged_result = merge_cached_and_delta_alignment_results(
                    video_id=request.video_id,
                    transcript_id=transcript_id_val,
                    transcript_version=transcript_version_val,
                    selection_mode=selection_mode,
                    embedding_model_name=emb_svc.model_name,
                    embedding_model_revision=effective_rev,
                    matching_config=cfg,
                    prepared_comments=prepared_comments,
                    reused_items_by_comment_id=cache_plan.reused_items_by_comment_id,
                    delta_result=delta_result,
                    topic_attribution_status=topic_status,
                    topic_links_fingerprint=topic_fp,
                    has_usable_transcript_text=has_usable_transcript_text,
                    timestamp_available=ts_available,
                    has_timed_coverage=(fp_cov_start is not None and fp_cov_end is not None),
                    extra_warnings=extra_warnings,
                )

                # Step 5: Atomic persistence + PENDING retirement inside BEGIN IMMEDIATE.
                current_stage = AlignmentExecutionStage.PERSISTING_RESULT
                self._emit_stage(current_stage, transcript_id_val)
                persisted, b_ret = self._run_with_busy_retry(
                    lambda: save_comment_alignment_result(
                        merged_result,
                        transcript_segment_fingerprint=seg_fp,
                        source_comment_snapshot_fingerprint=src_fp,
                        alignment_compatibility_fingerprint=compat_fp,
                        preprocessing_version=self._alignment_service._preprocessing_version,
                        embedding_dimensions=emb_svc.expected_dim,
                        embedding_batch_size=emb_batch,
                        embedding_max_seq_length=emb_max_seq,
                        embedding_force_cpu=emb_force_cpu,
                        filter_spam=self._alignment_service._filter_spam,
                        max_timestamp_hours=self._alignment_service._max_timestamp_hours,
                        timestamp_duration_tolerance_seconds=self._alignment_service._duration_tolerance_seconds,
                        video_duration_seconds=valid_duration,
                        force_reprocess=request.force_reprocess,
                        reused_decision_ids_by_comment_id=cache_plan.reused_source_decision_ids_by_comment_id,
                        started_at=started_at,
                        retire_pending_run_id=pending_run_id,
                        session_factory=self._session_factory,
                    ),
                    cancel_event=cancel_event,
                )
                total_busy_retries += b_ret
                _IN_PROCESS_ALIGNMENT_GUARD.set_active_attempt_id(guard_key, None)
                self._emit_pending_run(None)

                full_cache_reused = False
                lifecycle_status = _lifecycle_status_from_persisted(
                    persisted,
                    cache_reused=full_cache_reused,
                )
                self._emit_stage(AlignmentExecutionStage.COMPLETED, transcript_id_val)
                return (
                    AlignmentOrchestrationResult(
                        lifecycle_status=lifecycle_status,
                        execution_stage=AlignmentExecutionStage.COMPLETED,
                        video_id=request.video_id,
                        transcript_id=persisted.transcript_id,
                        transcript_version=persisted.transcript_version,
                        selection_mode=selection_mode,
                        run_id=persisted.run_id,
                        run_status=persisted.status,
                        cache_reused=full_cache_reused,
                        reused_comment_count=persisted.reused_comment_count,
                        newly_processed_comment_count=persisted.newly_processed_comment_count,
                        stale_snapshot_retries=stale_snapshot_retries,
                        busy_retries=total_busy_retries,
                        recovered_stale_run_ids=list(recovered_ids),
                        warnings=list(persisted.result.warnings),
                        alignment_result=persisted.result,
                        persisted_record=persisted,
                        started_at=started_at,
                        completed_at=datetime.now(timezone.utc),
                    ),
                    None,
                )

            except _InternalCancelled:
                if pending_run_id is not None:
                    try:
                        mark_alignment_attempt_failed(
                            self._session_factory,
                            pending_run_id,
                            error_message="[cancelled] Alignment run cancelled by caller.",
                        )
                    except Exception as mark_exc:
                        logger.warning(
                            "Failed to mark cancelled pending alignment attempt %s: %s",
                            pending_run_id,
                            mark_exc,
                        )
                    _IN_PROCESS_ALIGNMENT_GUARD.set_active_attempt_id(guard_key, None)
                self._emit_pending_run(None)
                self._emit_stage(AlignmentExecutionStage.CANCELLED, locked_transcript_id)
                return (
                    AlignmentOrchestrationResult(
                        lifecycle_status=AlignmentLifecycleStatus.CANCELLED,
                        execution_stage=AlignmentExecutionStage.CANCELLED,
                        video_id=request.video_id,
                        transcript_id=locked_transcript_id,
                        run_id=pending_run_id,
                        run_status="failed" if pending_run_id is not None else None,
                        stale_snapshot_retries=stale_snapshot_retries,
                        busy_retries=total_busy_retries,
                        recovered_stale_run_ids=list(recovered_ids),
                        error_message="[cancelled] Alignment run cancelled by caller.",
                        started_at=started_at,
                        completed_at=datetime.now(timezone.utc),
                    ),
                    None,
                )

            except StaleAlignmentSnapshotError as exc:
                sanitized = _sanitize_error_message(f"[stale_snapshot] {exc}")
                if pending_run_id is not None:
                    try:
                        mark_alignment_attempt_failed(
                            self._session_factory,
                            pending_run_id,
                            error_message=sanitized,
                        )
                    except Exception as mark_exc:
                        logger.warning(
                            "Failed to mark stale pending alignment attempt %s: %s",
                            pending_run_id,
                            mark_exc,
                        )
                    _IN_PROCESS_ALIGNMENT_GUARD.set_active_attempt_id(guard_key, None)
                self._emit_pending_run(None)

                if stale_snapshot_retries < self._stale_snapshot_max_retries:
                    stale_snapshot_retries += 1
                    logger.info(
                        "Retrying alignment for transcript %s after StaleAlignmentSnapshotError (%s/%s)",
                        locked_transcript_id,
                        stale_snapshot_retries,
                        self._stale_snapshot_max_retries,
                    )
                    continue

                self._emit_stage(AlignmentExecutionStage.FAILED, locked_transcript_id)
                if request.raise_on_failure:
                    raise
                return (
                    AlignmentOrchestrationResult(
                        lifecycle_status=AlignmentLifecycleStatus.FAILED,
                        execution_stage=AlignmentExecutionStage.FAILED,
                        video_id=request.video_id,
                        transcript_id=locked_transcript_id,
                        run_id=pending_run_id,
                        run_status="failed" if pending_run_id is not None else None,
                        stale_snapshot_retries=stale_snapshot_retries,
                        busy_retries=total_busy_retries,
                        recovered_stale_run_ids=list(recovered_ids),
                        error_message=sanitized,
                        started_at=started_at,
                        completed_at=datetime.now(timezone.utc),
                    ),
                    None,
                )

            except (VideoNotFoundError, TranscriptUnavailableError, InvalidTranscriptSelectionError):
                _IN_PROCESS_ALIGNMENT_GUARD.set_active_attempt_id(guard_key, None)
                self._emit_pending_run(None)
                raise

            except Exception as exc:
                sanitized = _sanitize_error_message(exc)
                if pending_run_id is not None:
                    try:
                        mark_alignment_attempt_failed(
                            self._session_factory,
                            pending_run_id,
                            error_message=sanitized,
                        )
                    except Exception as mark_exc:
                        logger.warning(
                            "Failed to mark failed pending alignment attempt %s: %s",
                            pending_run_id,
                            mark_exc,
                        )
                    _IN_PROCESS_ALIGNMENT_GUARD.set_active_attempt_id(guard_key, None)
                self._emit_pending_run(None)
                self._emit_stage(AlignmentExecutionStage.FAILED, locked_transcript_id)
                if request.raise_on_failure:
                    raise
                return (
                    AlignmentOrchestrationResult(
                        lifecycle_status=AlignmentLifecycleStatus.FAILED,
                        execution_stage=AlignmentExecutionStage.FAILED,
                        video_id=request.video_id,
                        transcript_id=locked_transcript_id,
                        run_id=pending_run_id,
                        run_status="failed" if pending_run_id is not None else None,
                        stale_snapshot_retries=stale_snapshot_retries,
                        busy_retries=total_busy_retries,
                        recovered_stale_run_ids=list(recovered_ids),
                        error_message=sanitized,
                        started_at=started_at,
                        completed_at=datetime.now(timezone.utc),
                    ),
                    None,
                )

    async def run_async(
        self,
        request: AlignmentOrchestrationRequest,
        *,
        cancel_event: Event | None = None,
        stage_callback: Callable[[AlignmentExecutionStage, int | None], None] | None = None,
        pending_run_callback: Callable[[int | None], None] | None = None,
    ) -> AlignmentOrchestrationResult:
        """Execute alignment orchestration in a worker thread with worker-owned sessions."""
        effective_cancel = cancel_event or Event()
        try:
            return await anyio.to_thread.run_sync(
                lambda: self.run(
                    request,
                    cancel_event=effective_cancel,
                    stage_callback=stage_callback,
                    pending_run_callback=pending_run_callback,
                ),
                abandon_on_cancel=True,
            )
        except anyio.get_cancelled_exc_class():
            effective_cancel.set()
            raise


class _InternalCancelled(Exception):
    """Internal control-flow signal for cooperative cancellation."""


def get_shared_alignment_orchestration_service(
    settings: Settings | None = None,
    *,
    session_factory: Callable[[], Session] | None = SessionLocal,
    embedding_service: EmbeddingService | None = None,
) -> AlignmentOrchestrationService:
    """Return a process-wide cached AlignmentOrchestrationService for the given configuration."""
    cfg = settings or get_settings()
    key = (
        id(session_factory),
        id(embedding_service) if embedding_service is not None else None,
        cfg.embedding_model_name,
        cfg.embedding_model_revision,
        cfg.alignment_algorithm_version,
        cfg.alignment_preprocessing_version,
        cfg.alignment_stale_snapshot_max_retries,
        cfg.alignment_busy_max_retries,
        cfg.alignment_busy_retry_delay_seconds,
        cfg.alignment_stale_run_recovery_seconds,
        cfg.alignment_recover_stale_runs,
    )
    with _SHARED_ALIGNMENT_ORCH_LOCK:
        svc = _SHARED_ALIGNMENT_ORCH_SERVICES.get(key)
        if svc is None:
            svc = AlignmentOrchestrationService.from_settings(
                cfg,
                session_factory=session_factory,
                embedding_service=embedding_service,
            )
            _SHARED_ALIGNMENT_ORCH_SERVICES[key] = svc
        return svc
