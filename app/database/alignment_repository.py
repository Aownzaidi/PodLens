"""Module A — Phase 4 Stage 4: Additive alignment persistence, reconstruction & cache planning.

Provides:
- Strict validation & canonical serialization/deserialization of Stage 3 metadata.
- Short-lived internally owned atomic persistence with SQLite ``BEGIN IMMEDIATE`` writer
  reservation and intra-transaction source snapshot revalidation.
- Explicit guarded caller-owned physical-transaction helper rejecting unsafe bare savepoints.
- Comprehensive historical completeness checks (including ``expected_match_count`` and
  surviving segment/rank continuity).
- Read-only chunked ``build_alignment_cache_plan`` honoring latest-outcome retry rules.
- Lossless ``reconstruct_alignment_result`` restoring the full Stage 3 contract.
"""
from __future__ import annotations

import json
import math
import time
import weakref
from dataclasses import dataclass, field, fields as dataclass_fields
from datetime import datetime, timedelta, timezone
from typing import AbstractSet, Any, Callable, Iterable, Mapping, Sequence, TypeVar

from sqlalchemy import delete, event, func, insert, select, update
from sqlalchemy.exc import DBAPIError, IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, joinedload, selectinload

from app.core.exceptions import (
    AlignmentBusyError,
    AlignmentPersistenceError,
    CorruptedAlignmentPersistenceError,
    HistoricalAlignmentIncompleteError,
    StaleAlignmentSnapshotError,
)
from app.database import repository
from app.database.connection import SessionLocal
from app.models.database_models import (
    AlignmentSource,
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAlignmentRunStatus,
    CommentAlignmentSegmentMatch,
    CommentAnalysis,
    Transcript,
    TranscriptSegment,
    TranscriptStatus,
)
from app.services.alignment_compatibility import (
    RESULT_METADATA_SCHEMA_VERSION,
    canonical_json_dumps,
    compute_alignment_compatibility_fingerprint,
    compute_source_comment_snapshot_fingerprint,
    compute_transcript_segment_fingerprint,
    validate_finite_json_value,
)
from app.services.comment_alignment_service import (
    ParsedTimestampRef,
    PreparedComment,
    _assert_clean_caller_session,
    _normalize_optional_duration,
    compute_comment_content_hash,
    hash_spam_status,
    load_transcript_topic_links,
    load_video_comments_for_alignment,
)
from app.services import spam_rules
from app.services.sentiment_timeline_service import TimelineDecisionRow
from app.services.comment_matching import (
    AlignmentMatchingConfig,
    CommentAlignmentItem,
    CommentAlignmentResult,
    DiagnosticSegmentCandidate,
    SegmentMatchCandidate,
    TimestampReferenceOutcome,
    TopicAttributionRef,
)

_SQLITE_IN_CHUNK_SIZE = 400
_SUPPORTED_CLEAN_RUN_STATUSES = (
    CommentAlignmentRunStatus.COMPLETED,
    CommentAlignmentRunStatus.SEMANTIC_ONLY_COMPLETED,
    CommentAlignmentRunStatus.TIMESTAMP_ONLY_COMPLETED,
    CommentAlignmentRunStatus.NO_ELIGIBLE_COMMENTS,
)
_VALID_OUTCOME_STATUSES = {
    "matched_semantic",
    "matched_timestamp_only",
    "matched_semantic_and_timestamp",
    "unmatched",
    "unresolved_conflict",
    "excluded",
    "failed",
}
_VALID_SPAM_STATUSES = {"spam", "not_spam", "unknown"}
_VALID_TIMESTAMP_OUTCOME_STATUSES = {
    "corroborated",
    "positional_only",
    "conflicting",
    "ambiguous",
    "unresolved",
}
_DECISION_INSERT_BATCH_SIZE = 40
_MATCH_INSERT_BATCH_SIZE = 45

# Unforgeable active BEGIN IMMEDIATE physical SQLite transaction registry keyed by
# live SQLAlchemy SessionTransaction instances, cleared on transaction completion.
_ACTIVE_IMMEDIATE_SQLITE_TXS: weakref.WeakKeyDictionary[Any, dict[str, Any]] = (
    weakref.WeakKeyDictionary()
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise CorruptedAlignmentPersistenceError(
        f"Unsupported non-finite JSON numeric constant {token!r}."
    )


def _strict_json_loads(raw_json: str, *, field_name: str) -> Any:
    if not isinstance(raw_json, str):
        raise CorruptedAlignmentPersistenceError(
            f"Expected JSON string for '{field_name}', got {type(raw_json).__name__}."
        )
    try:
        parsed = json.loads(raw_json, parse_constant=_reject_nonfinite_json_constant)
    except CorruptedAlignmentPersistenceError:
        raise
    except Exception as exc:
        raise CorruptedAlignmentPersistenceError(
            f"Malformed JSON in '{field_name}': {exc}"
        ) from exc
    return validate_finite_json_value(parsed, path=field_name)


def _chunked(seq: Sequence[int], size: int = _SQLITE_IN_CHUNK_SIZE) -> Iterable[list[int]]:
    for i in range(0, len(seq), size):
        yield list(seq[i : i + size])


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _extract_pg_sqlstate(exc: BaseException) -> str | None:
    for candidate in (exc, getattr(exc, "orig", None), getattr(exc, "__cause__", None)):
        if candidate is None:
            continue
        code = getattr(candidate, "sqlstate", None) or getattr(candidate, "pgcode", None)
        if code:
            return str(code)
    return None


def _is_postgres_transient_lock_error(exc: BaseException) -> bool:
    sqlstate = _extract_pg_sqlstate(exc)
    if sqlstate in {"40001", "40P01", "55P03"}:
        return True
    msg = str(exc).lower()
    return (
        "could not serialize access" in msg
        or "deadlock detected" in msg
        or "could not obtain lock" in msg
    )


def _session_dialect_name(db: Session) -> str:
    bind = db.get_bind()
    return (getattr(getattr(bind, "dialect", None), "name", "") or "").lower()


def acquire_alignment_write_lock(
    db: Session,
    *,
    transcript_id: int | None = None,
    alignment_run_id: int | None = None,
) -> bool:
    """Serialize concurrent alignment writers on PostgreSQL via parent-first row locks.

    - SQLite relies on ``BEGIN IMMEDIATE`` (via ``begin_immediate_sqlite_transaction``),
      so this helper is a no-op on SQLite.
    - PostgreSQL locks the parent ``Transcript`` row (``SELECT ... FOR UPDATE``) first,
      followed optionally by the target ``CommentAlignmentRun`` row, preventing lost
      updates and deadlock lock-order inversions across concurrent writers.
    """
    if _session_dialect_name(db) != "postgresql":
        return False

    target_tx_id = int(transcript_id) if transcript_id is not None else None
    if target_tx_id is None and alignment_run_id is not None:
        target_tx_id = db.scalar(
            select(CommentAlignmentRun.transcript_id).where(
                CommentAlignmentRun.id == int(alignment_run_id)
            )
        )
    if target_tx_id is not None:
        db.execute(
            select(Transcript.id)
            .where(Transcript.id == int(target_tx_id))
            .with_for_update()
        ).first()
    if alignment_run_id is not None:
        db.execute(
            select(CommentAlignmentRun.id)
            .where(CommentAlignmentRun.id == int(alignment_run_id))
            .with_for_update()
        ).first()
    return True


_T = TypeVar("_T")


def _run_owned_tx_with_pg_retry(
    session_factory: Callable[[], Session],
    fn: Callable[[Session], _T],
    *,
    max_pg_retries: int = 3,
    retry_delay_seconds: float = 0.05,
) -> _T:
    """Run an owned DB transaction with bounded retry ONLY for PostgreSQL transient errors.

    Uses PostgreSQL READ COMMITTED + parent-first ``SELECT ... FOR UPDATE`` locks so
    concurrent writers see committed updates immediately after lock acquisition, while
    retrying transient ``40001``/``40P01``/``55P03`` errors. Preserves SQLite single-attempt
    semantics so SQLite busy errors surface immediately.
    """
    attempt = 0
    while True:
        owned = session_factory()
        dialect = _session_dialect_name(owned)
        try:
            return fn(owned)
        except (OperationalError, DBAPIError) as exc:
            owned.rollback()
            if dialect == "postgresql" and _is_postgres_transient_lock_error(exc):
                if attempt < max_pg_retries:
                    attempt += 1
                    time.sleep(retry_delay_seconds * attempt)
                    continue
                raise AlignmentBusyError(
                    f"PostgreSQL serialization/lock contention after {attempt} retries: {exc}"
                ) from exc
            raise
        except Exception:
            owned.rollback()
            raise
        finally:
            owned.close()


def _extract_sqlite_raw_connection(conn: Any) -> Any:
    return getattr(conn.connection, "driver_connection", None) or getattr(
        conn.connection, "dbapi_connection", None
    )


def _clear_sqlite_tx_marker(db: Session, ended_tx: Any = None) -> None:
    if ended_tx is not None:
        _ACTIVE_IMMEDIATE_SQLITE_TXS.pop(ended_tx, None)
        if db.info.get("_podlens_sqlite_physical_tx_id") == id(ended_tx):
            db.info.pop("_podlens_sqlite_physical_tx_id", None)
    else:
        db.info.pop("_podlens_sqlite_physical_tx_id", None)


def _register_sqlite_tx_cleanup_hook(db: Session) -> None:
    if db.info.get("_podlens_sqlite_tx_hook_registered"):
        return

    @event.listens_for(db, "after_transaction_end")
    def _on_tx_end(session: Session, transaction: Any) -> None:
        _clear_sqlite_tx_marker(session, transaction)

    db.info["_podlens_sqlite_tx_hook_registered"] = True


def begin_immediate_sqlite_transaction(db: Session) -> bool:
    """Establish a physical ``BEGIN IMMEDIATE`` SQLite writer lock if SQLite without active physical tx."""
    if not db.is_active:
        raise AlignmentPersistenceError(
            "Session transaction is inactive; roll back before beginning immediate transaction."
        )
    bind = db.get_bind()
    dialect_name = (getattr(getattr(bind, "dialect", None), "name", "") or "").lower()
    if not dialect_name.startswith("sqlite"):
        return False
    conn = db.connection()
    if getattr(conn, "invalidated", False) or getattr(conn, "closed", False):
        raise AlignmentPersistenceError("SQLite connection is invalidated or closed.")
    raw_conn = _extract_sqlite_raw_connection(conn)
    if raw_conn is not None and getattr(raw_conn, "in_transaction", False):
        raise AlignmentPersistenceError(
            "Cannot execute BEGIN IMMEDIATE because a physical SQLite transaction is already active."
        )
    _register_sqlite_tx_cleanup_hook(db)
    try:
        conn.exec_driver_sql("BEGIN IMMEDIATE")
        root_tx = db.get_transaction()
        if root_tx is not None:
            _ACTIVE_IMMEDIATE_SQLITE_TXS[root_tx] = {
                "conn_ref": weakref.ref(conn),
                "raw_conn_id": id(raw_conn) if raw_conn is not None else None,
                "session_id": id(db),
            }
            db.info["_podlens_sqlite_physical_tx_id"] = id(root_tx)
    except OperationalError as exc:
        if _is_sqlite_lock_error(exc):
            raise AlignmentBusyError(
                f"SQLite database is busy/locked while reserving write transaction: {exc}"
            ) from exc
        raise
    return True


def _assert_safe_enclosing_physical_transaction(db: Session) -> None:
    """Reject caller-owned SQLite sessions lacking a genuine reserved BEGIN IMMEDIATE transaction."""
    if not db.is_active:
        raise AlignmentPersistenceError(
            "Caller-owned Session transaction is inactive; roll back before persisting."
        )
    bind = db.get_bind()
    dialect_name = (getattr(getattr(bind, "dialect", None), "name", "") or "").lower()
    if not dialect_name.startswith("sqlite"):
        return
    if not db.in_transaction():
        raise AlignmentPersistenceError(
            "Caller-owned SQLite Session lacks an active transaction. "
            "Use save_comment_alignment_result() or call begin_immediate_sqlite_transaction(db) first."
        )
    conn = db.connection()
    if getattr(conn, "invalidated", False) or getattr(conn, "closed", False):
        raise AlignmentPersistenceError("Caller-owned SQLite connection is invalidated or closed.")
    raw_conn = _extract_sqlite_raw_connection(conn)
    if raw_conn is None or not getattr(raw_conn, "in_transaction", False):
        raise AlignmentPersistenceError(
            "Caller-owned SQLite Session lacks an active physical transaction. "
            "Use save_comment_alignment_result() or call begin_immediate_sqlite_transaction(db) first."
        )
    root_tx = db.get_transaction()
    while root_tx is not None and getattr(root_tx, "parent", None) is not None:
        root_tx = root_tx.parent
    if root_tx is None or not getattr(root_tx, "is_active", False):
        raise AlignmentPersistenceError(
            "Caller-owned SQLite Session has no active root physical transaction."
        )
    guard = _ACTIVE_IMMEDIATE_SQLITE_TXS.get(root_tx)
    if (
        guard is None
        or guard.get("session_id") != id(db)
        or guard["conn_ref"]() is not conn
        or (guard["raw_conn_id"] is not None and guard["raw_conn_id"] != id(raw_conn))
        or db.info.get("_podlens_sqlite_physical_tx_id") != id(root_tx)
    ):
        raise AlignmentPersistenceError(
            "Caller-owned SQLite transaction was not established via begin_immediate_sqlite_transaction(db) "
            "(or connection/transaction changed); cannot guarantee writer-reserved source validation."
        )


# ---------------------------------------------------------------------------
# Structured Data Classes
# ---------------------------------------------------------------------------


class RequestRowCache:
    """Rows loaded once per request and shared by the readers that need them.

    Run reconstruction/validation and the currentness check each used to load the
    same transcript, comments and segments for themselves. They now take this
    object and load each set at most once, inside the caller's existing
    transaction.

    Scope is deliberately one request: an instance is created by the endpoint and
    discarded with it. It is **not** a cache between requests -- nothing here
    outlives the transaction it was loaded in, so the data a reader sees is
    exactly the data it would have selected itself.

    Validation semantics are unchanged. The validator only needs to know whether
    a referenced segment/comment id exists under the same transcript/video, and
    the full sets loaded here are supersets filtered by those same predicates, so
    membership tests give the same answers the per-chunk ``IN`` queries gave.
    """

    __slots__ = ("_db", "_transcript_id", "_video_pk", "_transcript", "_transcript_loaded",
                 "_comments", "_segments", "_eager_membership")

    def __init__(self, db: Session, *, transcript_id: int | None = None,
                 video_pk: int | None = None, transcript=None,
                 eager_membership: bool = False):
        self._db = db
        self._transcript_id = int(transcript_id) if transcript_id is not None else None
        self._video_pk = int(video_pk) if video_pk is not None else None
        self._transcript = transcript
        self._transcript_loaded = transcript is not None
        self._comments: list | None = None
        self._segments: list | None = None
        # Set by a caller that will run the currentness check after validation.
        # Validation then loads the full comment/segment sets to answer its
        # membership questions, and the currentness check reuses them, instead of
        # validation issuing narrow id queries and currentness loading the sets
        # again. Left False, validation keeps its own narrow queries -- which is
        # what a read with include_currentness=false wants, since nothing later in
        # that request needs the full sets.
        self._eager_membership = bool(eager_membership)

    def transcript(self, transcript_id: int):
        """The transcript row, loaded once. Falls back to a direct read for a
        transcript other than the one this cache was built for."""
        if self._transcript_loaded and self._transcript_id == int(transcript_id):
            return self._transcript
        if self._transcript_id is None or self._transcript_id != int(transcript_id):
            return repository.get_transcript_by_id(self._db, int(transcript_id))
        self._transcript = repository.get_transcript_by_id(self._db, int(transcript_id))
        self._transcript_loaded = True
        return self._transcript

    def comments_for_video(self, video_pk: int) -> list:
        """Every comment for the video with its analysis, loaded once."""
        if self._video_pk is not None and self._video_pk == int(video_pk) and self._comments is not None:
            return self._comments
        rows = list(load_video_comments_for_alignment(self._db, int(video_pk)))
        if self._video_pk is None or self._video_pk == int(video_pk):
            self._video_pk = int(video_pk)
            self._comments = rows
        return rows

    def segments_for_transcript(self, transcript_id: int) -> list:
        """Every segment for the transcript, loaded once."""
        if self._transcript_id is not None and self._transcript_id == int(transcript_id) and self._segments is not None:
            return self._segments
        rows = list(repository.get_transcript_segments(self._db, int(transcript_id)))
        if self._transcript_id is None or self._transcript_id == int(transcript_id):
            self._transcript_id = int(transcript_id)
            self._segments = rows
        return rows

    # -- membership helpers used by validation ------------------------------

    def known_segment_ids(self, transcript_id: int) -> set[int] | None:
        """Segment ids for the transcript, or None when not already loaded.

        Returns None rather than loading, so a validation-only path never pulls a
        full segment set it would otherwise have checked with narrow id queries.
        """
        if self._transcript_id == int(transcript_id) and self._segments is not None:
            return {int(s.id) for s in self._segments}
        if self._eager_membership and self._transcript_id == int(transcript_id):
            return {int(s.id) for s in self.segments_for_transcript(transcript_id)}
        return None

    def known_comment_ids(self, video_pk: int) -> set[int] | None:
        """Comment ids for the video, or None when not already loaded."""
        if self._video_pk == int(video_pk) and self._comments is not None:
            return {int(c.id) for c in self._comments}
        if self._eager_membership and self._video_pk == int(video_pk):
            return {int(c.id) for c in self.comments_for_video(video_pk)}
        return None


@dataclass(frozen=True)
class HistoricalCompletenessReport:
    is_complete: bool
    reasons: list[str] = field(default_factory=list)
    surviving_decisions: int = 0
    expected_decisions: int = 0
    surviving_matches: int = 0
    expected_matches: int = 0
    missing_segment_ids: list[int] = field(default_factory=list)
    corrupted_decision_ids: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class AlignmentCachePlan:
    transcript_id: int
    alignment_compatibility_fingerprint: str | None
    force_reprocess: bool
    reused_items_by_comment_id: dict[int, CommentAlignmentItem] = field(default_factory=dict)
    reused_source_decision_ids_by_comment_id: dict[int, int] = field(default_factory=dict)
    delta_comments: list[PreparedComment] = field(default_factory=list)
    miss_reasons_by_comment_id: dict[int, str] = field(default_factory=dict)
    compatible_reusable_count: int = 0
    missing_count: int = 0
    edited_or_spam_changed_count: int = 0
    invalidated_count: int = 0
    retry_required_count: int = 0
    corrupted_or_incomplete_count: int = 0
    force_bypassed_count: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def all_cached(self) -> bool:
        return (
            self.alignment_compatibility_fingerprint is not None
            and not self.force_reprocess
            and len(self.delta_comments) == 0
        )


@dataclass(frozen=True)
class PersistedAlignmentRecord:
    """Detached safe summary returned after atomic alignment persistence."""

    run_id: int
    transcript_id: int
    transcript_version: int
    video_id: str
    status: str
    is_degraded: bool
    cache_eligible: bool
    retry_recommended: bool
    force_reprocess: bool
    alignment_compatibility_fingerprint: str
    transcript_segment_fingerprint: str
    source_comment_snapshot_fingerprint: str
    topic_attribution_status: str
    topic_attribution_fingerprint: str | None
    reused_comment_count: int
    newly_processed_comment_count: int
    total_comments: int
    matched_comments: int
    accepted_segment_match_count: int
    result: CommentAlignmentResult


# ---------------------------------------------------------------------------
# Strict JSON Metadata Serialization & Deserialization
# ---------------------------------------------------------------------------


def _serialize_parsed_timestamps(refs: Sequence[ParsedTimestampRef]) -> str:
    payload = [
        {
            "raw_text": str(r.raw_text),
            "seconds": float(r.seconds) if r.seconds is not None else None,
            "source_start": int(r.source_start),
            "source_end": int(r.source_end),
            "syntax_valid": bool(r.syntax_valid),
            "duration_valid": r.duration_valid,
            "within_transcript_coverage": r.within_transcript_coverage,
            "duration_status": str(r.duration_status),
            "context_ambiguous": bool(r.context_ambiguous),
            "usable_for_alignment": bool(r.usable_for_alignment),
            "boundary_tolerated": bool(r.boundary_tolerated),
            "rejection_reason": r.rejection_reason,
        }
        for r in refs
    ]
    return canonical_json_dumps(payload)


def _deserialize_parsed_timestamps(raw_json: str) -> list[ParsedTimestampRef]:
    items = _strict_json_loads(raw_json, field_name="parsed_timestamps_json")
    if not isinstance(items, list):
        raise CorruptedAlignmentPersistenceError("parsed_timestamps_json must decode to a list.")
    out: list[ParsedTimestampRef] = []
    for idx, obj in enumerate(items):
        if not isinstance(obj, dict):
            raise CorruptedAlignmentPersistenceError(f"parsed_timestamps_json[{idx}] must be an object.")
        try:
            sec = obj["seconds"]
            if sec is not None:
                sec = float(sec)
                if not math.isfinite(sec) or sec < 0.0:
                    raise ValueError("seconds must be non-negative finite")
            s_start = int(obj["source_start"])
            s_end = int(obj["source_end"])
            if s_start < 0 or s_end < s_start:
                raise ValueError("invalid source span bounds")
            out.append(
                ParsedTimestampRef(
                    raw_text=str(obj["raw_text"]),
                    seconds=sec,
                    source_start=s_start,
                    source_end=s_end,
                    syntax_valid=bool(obj["syntax_valid"]),
                    duration_valid=obj["duration_valid"],
                    within_transcript_coverage=obj["within_transcript_coverage"],
                    duration_status=str(obj["duration_status"]),
                    context_ambiguous=bool(obj["context_ambiguous"]),
                    usable_for_alignment=bool(obj["usable_for_alignment"]),
                    boundary_tolerated=bool(obj["boundary_tolerated"]),
                    rejection_reason=obj.get("rejection_reason"),
                )
            )
        except Exception as exc:
            raise CorruptedAlignmentPersistenceError(
                f"Invalid entry in parsed_timestamps_json[{idx}]: {exc}"
            ) from exc
    return out


def _serialize_timestamp_outcomes_clean(outcomes: Sequence[TimestampReferenceOutcome]) -> str:
    payload = [
        {
            "raw_text": str(o.raw_text),
            "seconds": float(o.seconds) if o.seconds is not None else None,
            "segment_id": int(o.segment_id) if o.segment_id is not None else None,
            "segment_index": int(o.segment_index) if o.segment_index is not None else None,
            "status": str(o.status),
            "resolution_type": o.resolution_type,
            "distance_seconds": float(o.distance_seconds) if o.distance_seconds is not None else None,
            "similarity_score": float(o.similarity_score) if o.similarity_score is not None else None,
            "reason": o.reason,
        }
        for o in outcomes
    ]
    return canonical_json_dumps(payload)


def _deserialize_timestamp_outcomes(raw_json: str) -> list[TimestampReferenceOutcome]:
    items = _strict_json_loads(raw_json, field_name="timestamp_outcomes_json")
    if not isinstance(items, list):
        raise CorruptedAlignmentPersistenceError("timestamp_outcomes_json must decode to a list.")
    out: list[TimestampReferenceOutcome] = []
    for idx, obj in enumerate(items):
        if not isinstance(obj, dict):
            raise CorruptedAlignmentPersistenceError(f"timestamp_outcomes_json[{idx}] must be an object.")
        try:
            sec = float(obj["seconds"]) if obj["seconds"] is not None else None
            dist = float(obj["distance_seconds"]) if obj["distance_seconds"] is not None else None
            sim = float(obj["similarity_score"]) if obj["similarity_score"] is not None else None
            ts_status = str(obj["status"])
            if ts_status not in _VALID_TIMESTAMP_OUTCOME_STATUSES:
                raise ValueError(f"unsupported timestamp outcome status {ts_status!r}")
            if sec is not None and (not math.isfinite(sec) or sec < 0.0):
                raise ValueError("seconds < 0")
            if dist is not None and (not math.isfinite(dist) or dist < 0.0):
                raise ValueError("distance_seconds < 0")
            if sim is not None and (not math.isfinite(sim) or not (-1.0 <= sim <= 1.0)):
                raise ValueError("similarity_score out of [-1, 1]")
            out.append(
                TimestampReferenceOutcome(
                    raw_text=str(obj["raw_text"]),
                    seconds=sec,
                    segment_id=int(obj["segment_id"]) if obj["segment_id"] is not None else None,
                    segment_index=int(obj["segment_index"]) if obj["segment_index"] is not None else None,
                    status=ts_status,
                    resolution_type=obj.get("resolution_type"),
                    distance_seconds=dist,
                    similarity_score=sim,
                    reason=obj.get("reason"),
                )
            )
        except Exception as exc:
            raise CorruptedAlignmentPersistenceError(
                f"Invalid entry in timestamp_outcomes_json[{idx}]: {exc}"
            ) from exc
    return out


def _serialize_diagnostics(diags: Sequence[DiagnosticSegmentCandidate]) -> str:
    payload = [
        {
            "segment_id": int(d.segment_id),
            "segment_index": int(d.segment_index),
            "rank": int(d.rank),
            "similarity_score": float(d.similarity_score) if d.similarity_score is not None else None,
            "raw_similarity_score": (
                float(d.raw_similarity_score) if d.raw_similarity_score is not None else None
            ),
            "start_seconds": float(d.start_seconds) if d.start_seconds is not None else None,
            "end_seconds": float(d.end_seconds) if d.end_seconds is not None else None,
            "source_hint": str(d.source_hint),
            "explicit_timestamp_seconds": (
                float(d.explicit_timestamp_seconds)
                if d.explicit_timestamp_seconds is not None
                else None
            ),
            "timestamp_resolution_type": d.timestamp_resolution_type,
            "timestamp_distance_seconds": (
                float(d.timestamp_distance_seconds)
                if d.timestamp_distance_seconds is not None
                else None
            ),
            "overlapping_segment_ids": [int(x) for x in d.overlapping_segment_ids],
            "topic_ids": [int(x) for x in d.topic_ids],
            "note": d.note,
        }
        for d in diags
    ]
    return canonical_json_dumps(payload)


def _deserialize_diagnostics(raw_json: str) -> list[DiagnosticSegmentCandidate]:
    items = _strict_json_loads(raw_json, field_name="diagnostic_candidates_json")
    if not isinstance(items, list):
        raise CorruptedAlignmentPersistenceError("diagnostic_candidates_json must decode to a list.")
    out: list[DiagnosticSegmentCandidate] = []
    for idx, obj in enumerate(items):
        if not isinstance(obj, dict):
            raise CorruptedAlignmentPersistenceError(f"diagnostic_candidates_json[{idx}] must be an object.")
        try:
            sim = float(obj["similarity_score"]) if obj["similarity_score"] is not None else None
            raw_sim = float(obj["raw_similarity_score"]) if obj["raw_similarity_score"] is not None else None
            s_sec = float(obj["start_seconds"]) if obj["start_seconds"] is not None else None
            e_sec = float(obj["end_seconds"]) if obj["end_seconds"] is not None else None
            ex_ts = float(obj["explicit_timestamp_seconds"]) if obj["explicit_timestamp_seconds"] is not None else None
            dist = float(obj["timestamp_distance_seconds"]) if obj["timestamp_distance_seconds"] is not None else None
            if sim is not None and (not math.isfinite(sim) or not (-1.0 <= sim <= 1.0)):
                raise ValueError("similarity_score out of [-1, 1]")
            if raw_sim is not None and (not math.isfinite(raw_sim) or not (-1.0 <= raw_sim <= 1.0)):
                raise ValueError("raw_similarity_score out of [-1, 1]")
            if (s_sec is None) != (e_sec is None):
                raise ValueError("incomplete segment timing pair")
            if s_sec is not None and e_sec is not None:
                if not math.isfinite(s_sec) or not math.isfinite(e_sec) or s_sec < 0.0 or e_sec < s_sec:
                    raise ValueError("invalid segment timing interval")
            if ex_ts is not None and (not math.isfinite(ex_ts) or ex_ts < 0.0):
                raise ValueError("explicit_timestamp_seconds < 0")
            if dist is not None and (not math.isfinite(dist) or dist < 0.0):
                raise ValueError("timestamp_distance_seconds < 0")
            out.append(
                DiagnosticSegmentCandidate(
                    segment_id=int(obj["segment_id"]),
                    segment_index=int(obj["segment_index"]),
                    rank=int(obj["rank"]),
                    similarity_score=sim,
                    raw_similarity_score=raw_sim,
                    start_seconds=s_sec,
                    end_seconds=e_sec,
                    source_hint=str(obj["source_hint"]),
                    explicit_timestamp_seconds=ex_ts,
                    timestamp_resolution_type=obj.get("timestamp_resolution_type"),
                    timestamp_distance_seconds=dist,
                    overlapping_segment_ids=[int(x) for x in obj["overlapping_segment_ids"]],
                    topic_ids=[int(x) for x in obj["topic_ids"]],
                    note=obj.get("note"),
                )
            )
        except Exception as exc:
            raise CorruptedAlignmentPersistenceError(
                f"Invalid entry in diagnostic_candidates_json[{idx}]: {exc}"
            ) from exc
    return out


def _serialize_topic_snapshots(topics: Sequence[TopicAttributionRef]) -> str:
    payload = [
        {
            "topic_id": int(t.topic_id),
            "topic_index": int(t.topic_index) if t.topic_index is not None else None,
            "label": t.label,
            "transcript_id": int(t.transcript_id) if t.transcript_id is not None else None,
        }
        for t in topics
    ]
    return canonical_json_dumps(payload)


def _deserialize_topic_snapshots(raw_json: str, *, expected_transcript_id: int) -> list[TopicAttributionRef]:
    items = _strict_json_loads(raw_json, field_name="topic_attribution_json")
    if not isinstance(items, list):
        raise CorruptedAlignmentPersistenceError("topic_attribution_json must decode to a list.")
    out: list[TopicAttributionRef] = []
    for idx, obj in enumerate(items):
        if not isinstance(obj, dict):
            raise CorruptedAlignmentPersistenceError(f"topic_attribution_json[{idx}] must be an object.")
        try:
            tid = int(obj["transcript_id"]) if obj.get("transcript_id") is not None else expected_transcript_id
            if tid != expected_transcript_id:
                raise ValueError(f"Cross-transcript topic snapshot transcript_id={tid}")
            out.append(
                TopicAttributionRef(
                    topic_id=int(obj["topic_id"]),
                    topic_index=int(obj["topic_index"]) if obj.get("topic_index") is not None else None,
                    label=obj.get("label"),
                    transcript_id=tid,
                )
            )
        except Exception as exc:
            raise CorruptedAlignmentPersistenceError(
                f"Invalid entry in topic_attribution_json[{idx}]: {exc}"
            ) from exc
    return out


def _deserialize_str_list(raw_json: str, *, field_name: str) -> list[str]:
    parsed = _strict_json_loads(raw_json, field_name=field_name)
    if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
        raise CorruptedAlignmentPersistenceError(f"{field_name} must decode to list[str].")
    return list(parsed)


def _deserialize_int_list(raw_json: str, *, field_name: str) -> list[int]:
    parsed = _strict_json_loads(raw_json, field_name=field_name)
    if not isinstance(parsed, list):
        raise CorruptedAlignmentPersistenceError(f"{field_name} must decode to list[int].")
    out: list[int] = []
    for x in parsed:
        if isinstance(x, bool) or not isinstance(x, int):
            raise CorruptedAlignmentPersistenceError(f"{field_name} contains non-int item {x!r}.")
        out.append(int(x))
    return out


def _deserialize_float_list(raw_json: str, *, field_name: str) -> list[float]:
    parsed = _strict_json_loads(raw_json, field_name=field_name)
    if not isinstance(parsed, list):
        raise CorruptedAlignmentPersistenceError(f"{field_name} must decode to list[float].")
    out: list[float] = []
    for x in parsed:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise CorruptedAlignmentPersistenceError(f"{field_name} contains non-float item {x!r}.")
        f = float(x)
        if not math.isfinite(f) or f < 0.0:
            raise CorruptedAlignmentPersistenceError(
                f"{field_name} contains invalid negative/non-finite timestamp {f!r}."
            )
        out.append(f)
    return out


# ---------------------------------------------------------------------------
# Historical Completeness Validation & Result Reconstruction
# ---------------------------------------------------------------------------


def validate_run_historical_completeness(
    db: Session | None,
    run: CommentAlignmentRun,
    decisions: Sequence[CommentAlignmentDecision],
    *,
    raise_on_incomplete: bool = False,
    rows: "RequestRowCache | None" = None,
) -> HistoricalCompletenessReport:
    """Verify full structural and child-evidence integrity of a stored alignment run."""
    reasons: list[str] = []
    corruption_reasons: list[str] = []
    corrupted_dec_ids: list[int] = []
    missing_seg_ids: list[int] = []

    if run.result_metadata_schema_version != RESULT_METADATA_SCHEMA_VERSION:
        msg = f"unsupported_metadata_schema:{run.result_metadata_schema_version}"
        reasons.append(msg)
        corruption_reasons.append(msg)

    surviving_decisions = len(decisions)
    if surviving_decisions != int(run.total_comments):
        reasons.append(
            f"decision_count_mismatch:expected={run.total_comments},actual={surviving_decisions}"
        )

    surviving_matches = sum(len(d.segment_matches) for d in decisions)
    if surviving_matches != int(run.accepted_segment_match_count):
        reasons.append(
            f"accepted_match_count_mismatch:expected={run.accepted_segment_match_count},actual={surviving_matches}"
        )

    referenced_seg_ids: set[int] = set()
    referenced_comment_ids: set[int] = set()
    for d in decisions:
        referenced_comment_ids.add(int(d.comment_id))
        if int(d.transcript_id) != int(run.transcript_id):
            msg = f"decision_cross_transcript:{d.id}"
            reasons.append(msg)
            corruption_reasons.append(msg)
            corrupted_dec_ids.append(int(d.id))
            continue

        if str(d.alignment_compatibility_fingerprint) != str(run.alignment_compatibility_fingerprint):
            msg = f"decision_{d.id}_compat_fingerprint_mismatch"
            reasons.append(msg)
            corruption_reasons.append(msg)
            corrupted_dec_ids.append(int(d.id))

        matches = sorted(d.segment_matches, key=lambda m: int(m.rank))
        has_shortage = len(matches) != int(d.expected_match_count)
        if has_shortage:
            reasons.append(
                f"decision_{d.id}_expected_match_count_mismatch:"
                f"expected={d.expected_match_count},actual={len(matches)}"
            )
            corrupted_dec_ids.append(int(d.id))
        if d.is_matched and len(matches) == 0:
            msg = f"decision_{d.id}_matched_without_segments"
            reasons.append(msg)
            if not has_shortage:
                corruption_reasons.append(msg)
            corrupted_dec_ids.append(int(d.id))
        if (not d.is_matched) and len(matches) > 0:
            msg = f"decision_{d.id}_unmatched_with_segments"
            reasons.append(msg)
            corruption_reasons.append(msg)
            corrupted_dec_ids.append(int(d.id))

        if matches:
            ranks = [int(m.rank) for m in matches]
            if ranks[0] != 1:
                msg = f"decision_{d.id}_missing_rank_1"
                reasons.append(msg)
                if not has_shortage:
                    corruption_reasons.append(msg)
            if ranks != list(range(1, len(matches) + 1)):
                msg = f"decision_{d.id}_non_contiguous_ranks:{ranks}"
                reasons.append(msg)
                if not has_shortage:
                    corruption_reasons.append(msg)
                corrupted_dec_ids.append(int(d.id))
            sids = [int(m.segment_id) for m in matches]
            if len(set(sids)) != len(sids):
                msg = f"decision_{d.id}_duplicate_segment_ids"
                reasons.append(msg)
                corruption_reasons.append(msg)
                corrupted_dec_ids.append(int(d.id))
            for m in matches:
                referenced_seg_ids.add(int(m.segment_id))

    if db is not None:
        tx = (
            rows.transcript(run.transcript_id)
            if rows is not None
            else repository.get_transcript_by_id(db, run.transcript_id)
        )
        if tx is None:
            reasons.append(f"missing_transcript:{run.transcript_id}")
        else:
            if int(tx.version_number) != int(run.transcript_version_snapshot):
                msg = (
                    f"denormalized_transcript_version_mismatch:"
                    f"snapshot={run.transcript_version_snapshot},live={tx.version_number}"
                )
                reasons.append(msg)
                corruption_reasons.append(msg)
            if tx.video is None:
                reasons.append(f"missing_parent_video_for_transcript:{run.transcript_id}")
            elif str(tx.video.video_id) != str(run.video_id_snapshot):
                msg = (
                    f"denormalized_video_id_mismatch:"
                    f"snapshot={run.video_id_snapshot},live={tx.video.video_id}"
                )
                reasons.append(msg)
                corruption_reasons.append(msg)

            if referenced_seg_ids:
                valid_segs: set[int] = set()
                # When the request already loaded this transcript's segments, the
                # same predicate (id in chunk AND transcript_id == run's) is a
                # membership test against that set -- same answer, no extra query.
                preloaded_segs = (
                    rows.known_segment_ids(run.transcript_id) if rows is not None else None
                )
                if preloaded_segs is not None:
                    valid_segs = referenced_seg_ids & preloaded_segs
                else:
                    for chunk in _chunked(sorted(referenced_seg_ids)):
                        seg_rows = db.execute(
                            select(TranscriptSegment.id).where(
                                TranscriptSegment.id.in_(chunk),
                                TranscriptSegment.transcript_id == run.transcript_id,
                            )
                        ).scalars().all()
                        valid_segs.update(int(x) for x in seg_rows)
                missing_seg_ids = sorted(referenced_seg_ids - valid_segs)
                if missing_seg_ids:
                    # Distinguish cross-transcript foreign segments (corruption) from deleted segments
                    foreign_segs: list[int] = []
                    for chunk in _chunked(missing_seg_ids):
                        foreign_segs.extend(
                            int(x)
                            for x in db.execute(
                                select(TranscriptSegment.id).where(TranscriptSegment.id.in_(chunk))
                            )
                            .scalars()
                            .all()
                        )
                    if foreign_segs:
                        msg = f"cross_transcript_segments:{sorted(foreign_segs)}"
                        reasons.append(msg)
                        corruption_reasons.append(msg)
                    else:
                        reasons.append(f"missing_or_foreign_segments:{missing_seg_ids}")

            if referenced_comment_ids:
                valid_cids: set[int] = set()
                preloaded_cids = (
                    rows.known_comment_ids(tx.video_id) if rows is not None else None
                )
                if preloaded_cids is not None:
                    valid_cids = referenced_comment_ids & preloaded_cids
                else:
                    for chunk in _chunked(sorted(referenced_comment_ids)):
                        cid_rows = db.execute(
                            select(Comment.id).where(
                                Comment.id.in_(chunk),
                                Comment.video_id == tx.video_id,
                            )
                        ).scalars().all()
                        valid_cids.update(int(x) for x in cid_rows)
                missing_cids = sorted(referenced_comment_ids - valid_cids)
                if missing_cids:
                    reasons.append(f"missing_source_comments:{missing_cids}")

    is_complete = len(reasons) == 0
    report = HistoricalCompletenessReport(
        is_complete=is_complete,
        reasons=reasons,
        surviving_decisions=surviving_decisions,
        expected_decisions=int(run.total_comments),
        surviving_matches=surviving_matches,
        expected_matches=int(run.accepted_segment_match_count),
        missing_segment_ids=missing_seg_ids,
        corrupted_decision_ids=sorted(set(corrupted_dec_ids)),
    )
    if not is_complete and raise_on_incomplete:
        incomplete_only = [r for r in reasons if r not in corruption_reasons]
        if corruption_reasons and not incomplete_only:
            raise CorruptedAlignmentPersistenceError(
                f"Historical alignment run '{run.id}' has corrupted metadata: {'; '.join(corruption_reasons)}"
            )
        if corruption_reasons and any(
            r.startswith(("decision_cross_transcript", "cross_transcript_segments", "denormalized_", "decision_"))
            and "compat_fingerprint_mismatch" in r or "cross_transcript" in r or "denormalized_" in r
            for r in corruption_reasons
        ):
            raise CorruptedAlignmentPersistenceError(
                f"Historical alignment run '{run.id}' failed integrity validation: {'; '.join(reasons)}"
            )
        raise HistoricalAlignmentIncompleteError(
            f"Historical alignment run '{run.id}' is incomplete: {'; '.join(reasons)}"
        )
    return report


def _reconstruct_item_from_decision(
    decision: CommentAlignmentDecision,
    *,
    expected_transcript_id: int,
) -> CommentAlignmentItem:
    if int(decision.transcript_id) != int(expected_transcript_id):
        raise CorruptedAlignmentPersistenceError(
            f"Decision '{decision.id}' belongs to transcript '{decision.transcript_id}', "
            f"expected '{expected_transcript_id}'."
        )
    if decision.outcome_status not in _VALID_OUTCOME_STATUSES:
        raise CorruptedAlignmentPersistenceError(
            f"Unsupported outcome_status {decision.outcome_status!r} on decision '{decision.id}'."
        )
    if decision.spam_status not in _VALID_SPAM_STATUSES:
        raise CorruptedAlignmentPersistenceError(
            f"Unsupported spam_status {decision.spam_status!r} on decision '{decision.id}'."
        )

    parsed_ts = _deserialize_parsed_timestamps(decision.parsed_timestamps_json)
    ts_outcomes = _deserialize_timestamp_outcomes(decision.timestamp_outcomes_json)
    diagnostics = _deserialize_diagnostics(decision.diagnostic_candidates_json)
    item_warnings = _deserialize_str_list(decision.warnings_json, field_name="decision.warnings_json")

    matches_ordered = sorted(decision.segment_matches, key=lambda m: int(m.rank))
    if len(matches_ordered) != int(decision.expected_match_count):
        raise HistoricalAlignmentIncompleteError(
            f"Decision '{decision.id}' expected {decision.expected_match_count} matches, "
            f"found {len(matches_ordered)}."
        )
    if matches_ordered:
        ranks = [int(m.rank) for m in matches_ordered]
        if ranks != list(range(1, len(matches_ordered) + 1)):
            raise CorruptedAlignmentPersistenceError(
                f"Decision '{decision.id}' has non-contiguous match ranks {ranks}."
            )

    accepted: list[SegmentMatchCandidate] = []
    for m in matches_ordered:
        sim = float(m.similarity_score) if m.similarity_score is not None else None
        raw_sim = float(m.raw_similarity_score) if m.raw_similarity_score is not None else None
        thresh = float(m.threshold_used) if m.threshold_used is not None else None
        ex_ts = float(m.explicit_timestamp_seconds) if m.explicit_timestamp_seconds is not None else None
        dist = float(m.timestamp_distance_seconds) if m.timestamp_distance_seconds is not None else None
        if sim is not None and (not math.isfinite(sim) or not (-1.0 <= sim <= 1.0)):
            raise CorruptedAlignmentPersistenceError(f"Invalid similarity_score {sim!r} on match '{m.id}'.")
        if raw_sim is not None and (not math.isfinite(raw_sim) or not (-1.0 <= raw_sim <= 1.0)):
            raise CorruptedAlignmentPersistenceError(f"Invalid raw_similarity_score {raw_sim!r} on match '{m.id}'.")
        if thresh is not None and (not math.isfinite(thresh) or not (0.0 <= thresh <= 1.0)):
            raise CorruptedAlignmentPersistenceError(f"Invalid threshold_used {thresh!r} on match '{m.id}'.")
        if ex_ts is not None and (not math.isfinite(ex_ts) or ex_ts < 0.0):
            raise CorruptedAlignmentPersistenceError(f"Invalid explicit_timestamp_seconds {ex_ts!r} on match '{m.id}'.")
        if dist is not None and (not math.isfinite(dist) or dist < 0.0):
            raise CorruptedAlignmentPersistenceError(f"Invalid timestamp_distance_seconds {dist!r} on match '{m.id}'.")

        supp_ev = _deserialize_str_list(
            m.supporting_evidence_json, field_name="supporting_evidence_json"
        )
        ex_timestamps = _deserialize_float_list(
            m.explicit_timestamps_json, field_name="explicit_timestamps_json"
        )
        overlap_ids = _deserialize_int_list(
            m.overlapping_segment_ids_json, field_name="overlapping_segment_ids_json"
        )
        topic_refs = _deserialize_topic_snapshots(
            m.topic_attribution_json, expected_transcript_id=expected_transcript_id
        )
        match_warnings = _deserialize_str_list(m.warnings_json, field_name="match.warnings_json")

        s_snap = (
            float(m.segment_start_seconds_snapshot)
            if m.segment_start_seconds_snapshot is not None
            else None
        )
        e_snap = (
            float(m.segment_end_seconds_snapshot)
            if m.segment_end_seconds_snapshot is not None
            else None
        )
        if (s_snap is None) != (e_snap is None):
            raise CorruptedAlignmentPersistenceError(
                f"Match '{m.id}' has asymmetric segment timing snapshot ({s_snap!r}, {e_snap!r})."
            )
        if s_snap is not None and e_snap is not None:
            if not math.isfinite(s_snap) or not math.isfinite(e_snap) or s_snap < 0.0 or e_snap < s_snap:
                raise CorruptedAlignmentPersistenceError(
                    f"Match '{m.id}' has invalid segment timing interval ({s_snap!r}, {e_snap!r})."
                )

        accepted.append(
            SegmentMatchCandidate(
                segment_id=int(m.segment_id),
                segment_index=int(m.segment_index_snapshot),
                rank=int(m.rank),
                similarity_score=sim,
                raw_similarity_score=raw_sim,
                threshold_used=thresh,
                alignment_source=str(m.alignment_source),
                supporting_evidence=supp_ev,
                start_seconds=s_snap,
                end_seconds=e_snap,
                explicit_timestamp_seconds=ex_ts,
                explicit_timestamps=ex_timestamps,
                timestamp_resolution_type=m.timestamp_resolution_type,
                timestamp_distance_seconds=dist,
                overlapping_segment_ids=overlap_ids,
                discussion_relation=m.discussion_relation,
                evidence_group_id=int(m.evidence_group_id) if m.evidence_group_id is not None else None,
                topic_ids=[t.topic_id for t in topic_refs],
                topics=topic_refs,
                warnings=match_warnings,
            )
        )

    if bool(decision.is_matched) != (len(accepted) > 0):
        raise HistoricalAlignmentIncompleteError(
            f"Decision '{decision.id}' matched flag ({decision.is_matched}) disagrees with accepted matches ({len(accepted)})."
        )

    return CommentAlignmentItem(
        comment_id=int(decision.comment_id),
        youtube_comment_id=str(decision.youtube_comment_id_snapshot),
        comment_content_hash=str(decision.comment_content_hash),
        spam_status=str(decision.spam_status),
        is_matched=bool(decision.is_matched),
        outcome_status=str(decision.outcome_status),
        primary_match=accepted[0] if accepted else None,
        accepted_matches=accepted,
        rejection_reason=decision.rejection_reason,
        ambiguity_status=decision.ambiguity_status,
        diagnostic_candidates=diagnostics,
        parsed_timestamps=parsed_ts,
        evidence_conflict=bool(decision.evidence_conflict),
        warnings=item_warnings,
        timestamp_outcomes=ts_outcomes,
        semantic_evaluated=bool(decision.semantic_evaluated),
        cache_eligible=bool(decision.cache_eligible),
        retry_recommended=bool(decision.retry_recommended),
    )


def _reconstruct_result_from_validated(
    run: CommentAlignmentRun,
    decisions: Sequence[CommentAlignmentDecision],
) -> CommentAlignmentResult:
    config_snapshot = _strict_json_loads(
        run.configuration_snapshot_json, field_name="configuration_snapshot_json"
    )
    if not isinstance(config_snapshot, dict):
        raise CorruptedAlignmentPersistenceError("configuration_snapshot_json must be a dict.")
    run_warnings = _deserialize_str_list(run.warnings_json, field_name="run.warnings_json")

    ordered_decisions = sorted(decisions, key=lambda d: int(d.id))
    items = [
        _reconstruct_item_from_decision(d, expected_transcript_id=int(run.transcript_id))
        for d in ordered_decisions
    ]

    return CommentAlignmentResult(
        video_id=str(run.video_id_snapshot),
        transcript_id=int(run.transcript_id),
        transcript_version=int(run.transcript_version_snapshot),
        selection_mode=str(run.selection_mode),
        embedding_model_name=str(run.embedding_model_name),
        embedding_model_revision=run.embedding_model_revision,
        alignment_algorithm_version=str(run.alignment_algorithm_version),
        configuration_snapshot=config_snapshot,
        semantic_ready=bool(run.semantic_ready),
        timestamp_ready=bool(run.timestamp_ready),
        readiness_status=str(run.readiness_status),
        topic_attribution_status=str(run.topic_attribution_status),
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
        total_accepted_segment_matches=int(run.accepted_segment_match_count),
        status=run.status.value if isinstance(run.status, CommentAlignmentRunStatus) else str(run.status),
        warnings=run_warnings,
        items=items,
        topic_links_fingerprint=run.topic_attribution_fingerprint,
        semantic_status=str(run.semantic_status),
        is_degraded=bool(run.is_degraded),
        cache_eligible=bool(run.cache_eligible),
        retry_recommended=bool(run.retry_recommended),
    )


def reconstruct_alignment_result(
    run: CommentAlignmentRun,
    decisions: Sequence[CommentAlignmentDecision],
    *,
    db: Session | None = None,
    rows: "RequestRowCache | None" = None,
) -> CommentAlignmentResult:
    """Reconstruct an audited Stage 3 ``CommentAlignmentResult`` from persisted rows."""
    if run.result_metadata_schema_version != RESULT_METADATA_SCHEMA_VERSION:
        raise CorruptedAlignmentPersistenceError(
            f"Unsupported alignment result metadata schema version: {run.result_metadata_schema_version!r}."
        )
    validate_run_historical_completeness(
        db, run, decisions, raise_on_incomplete=True, rows=rows
    )
    return _reconstruct_result_from_validated(run, decisions)


# ---------------------------------------------------------------------------
# Read-Only Cache Planning & Historical Retrieval Queries
# ---------------------------------------------------------------------------


def build_alignment_cache_plan(
    db: Session,
    *,
    transcript_id: int,
    prepared_comments: Sequence[PreparedComment],
    alignment_compatibility_fingerprint: str | None,
    force_reprocess: bool = False,
) -> AlignmentCachePlan:
    """Inspect committed decisions read-only and partition source comments into reuse vs delta.

    Applies strict latest-outcome semantics: if the latest decision for
    ``(transcript_id, compat_fp, comment_id)`` has matching hash yet is retry-required,
    degraded, corrupted, or historically incomplete, it does NOT fall back to an older
    successful cache entry.
    """
    ordered_comments = list(prepared_comments)
    comment_ids = [int(pc.comment_id) for pc in ordered_comments]
    if len(set(comment_ids)) != len(comment_ids):
        raise AlignmentPersistenceError("Duplicate comment_id in prepared_comments for cache plan.")

    if force_reprocess:
        return AlignmentCachePlan(
            transcript_id=int(transcript_id),
            alignment_compatibility_fingerprint=alignment_compatibility_fingerprint,
            force_reprocess=True,
            delta_comments=ordered_comments,
            miss_reasons_by_comment_id={int(pc.comment_id): "force_reprocess" for pc in ordered_comments},
            force_bypassed_count=len(ordered_comments),
        )

    if not alignment_compatibility_fingerprint:
        return AlignmentCachePlan(
            transcript_id=int(transcript_id),
            alignment_compatibility_fingerprint=None,
            force_reprocess=False,
            delta_comments=ordered_comments,
            miss_reasons_by_comment_id={
                int(pc.comment_id): "unresolved_model_revision" for pc in ordered_comments
            },
            invalidated_count=len(ordered_comments),
            warnings=["Immutable model revision unresolved; conservative cache miss applied."],
        )

    if not comment_ids:
        return AlignmentCachePlan(
            transcript_id=int(transcript_id),
            alignment_compatibility_fingerprint=alignment_compatibility_fingerprint,
            force_reprocess=False,
        )

    with db.no_autoflush:
        tx = repository.get_transcript_by_id(db, transcript_id)
        if tx is None or tx.status != TranscriptStatus.AVAILABLE:
            return AlignmentCachePlan(
                transcript_id=int(transcript_id),
                alignment_compatibility_fingerprint=alignment_compatibility_fingerprint,
                force_reprocess=False,
                delta_comments=ordered_comments,
                miss_reasons_by_comment_id={
                    int(pc.comment_id): "unavailable_transcript" for pc in ordered_comments
                },
                invalidated_count=len(ordered_comments),
            )

        # Load current valid segment IDs for target transcript in bulk to detect deleted segments
        valid_segment_ids = set(
            int(sid)
            for sid in db.execute(
                select(TranscriptSegment.id).where(
                    TranscriptSegment.transcript_id == transcript_id
                )
            )
            .scalars()
            .all()
        )

        # Load ONLY the latest decision ID per comment under compat_fp in SQLite-safe chunks,
        # avoiding eager-loading historical superseded decision/match graphs.
        latest_compat_by_cid: dict[int, CommentAlignmentDecision] = {}
        latest_dec_ids: list[int] = []
        for chunk in _chunked(comment_ids):
            max_rows = db.execute(
                select(
                    CommentAlignmentDecision.comment_id,
                    func.max(CommentAlignmentDecision.id),
                )
                .where(
                    CommentAlignmentDecision.transcript_id == transcript_id,
                    CommentAlignmentDecision.alignment_compatibility_fingerprint
                    == alignment_compatibility_fingerprint,
                    CommentAlignmentDecision.comment_id.in_(chunk),
                )
                .group_by(CommentAlignmentDecision.comment_id)
            ).all()
            latest_dec_ids.extend(int(max_id) for _, max_id in max_rows if max_id is not None)

        for chunk in _chunked(latest_dec_ids):
            rows = (
                db.execute(
                    select(CommentAlignmentDecision)
                    .options(
                        selectinload(CommentAlignmentDecision.segment_matches),
                        selectinload(CommentAlignmentDecision.alignment_run),
                    )
                    .where(CommentAlignmentDecision.id.in_(chunk))
                )
                .scalars()
                .all()
            )
            for row in rows:
                latest_compat_by_cid[int(row.comment_id)] = row

        # Only check prior compatibility-mismatch existence for comments not found under compat_fp
        any_prior_cids: set[int] = set()
        missing_compat_cids = [cid for cid in comment_ids if cid not in latest_compat_by_cid]
        for chunk in _chunked(missing_compat_cids):
            prior_rows = (
                db.execute(
                    select(CommentAlignmentDecision.comment_id)
                    .where(
                        CommentAlignmentDecision.transcript_id == transcript_id,
                        CommentAlignmentDecision.comment_id.in_(chunk),
                    )
                    .distinct()
                )
                .scalars()
                .all()
            )
            any_prior_cids.update(int(c) for c in prior_rows)

        # Verify run-level decision & accepted-match counts for touched runs in bulk
        run_ids = sorted({int(d.alignment_run_id) for d in latest_compat_by_cid.values()})
        actual_counts_by_run: dict[int, int] = {}
        actual_match_counts_by_run: dict[int, int] = {}
        for chunk in _chunked(run_ids):
            cnt_rows = db.execute(
                select(
                    CommentAlignmentDecision.alignment_run_id,
                    func.count(CommentAlignmentDecision.id),
                )
                .where(CommentAlignmentDecision.alignment_run_id.in_(chunk))
                .group_by(CommentAlignmentDecision.alignment_run_id)
            ).all()
            for r_id, cnt in cnt_rows:
                actual_counts_by_run[int(r_id)] = int(cnt)
            match_cnt_rows = db.execute(
                select(
                    CommentAlignmentDecision.alignment_run_id,
                    func.count(CommentAlignmentSegmentMatch.id),
                )
                .join(
                    CommentAlignmentSegmentMatch,
                    CommentAlignmentSegmentMatch.decision_id == CommentAlignmentDecision.id,
                )
                .where(CommentAlignmentDecision.alignment_run_id.in_(chunk))
                .group_by(CommentAlignmentDecision.alignment_run_id)
            ).all()
            for r_id, mcnt in match_cnt_rows:
                actual_match_counts_by_run[int(r_id)] = int(mcnt)

    reused_by_cid: dict[int, CommentAlignmentItem] = {}
    reused_src_by_cid: dict[int, int] = {}
    delta: list[PreparedComment] = []
    miss_reasons: dict[int, str] = {}
    warnings: list[str] = []

    missing_cnt = 0
    edited_cnt = 0
    invalidated_cnt = 0
    retry_cnt = 0
    corrupted_cnt = 0

    for pc in ordered_comments:
        cid = int(pc.comment_id)
        latest = latest_compat_by_cid.get(cid)
        if latest is None:
            delta.append(pc)
            if cid in any_prior_cids:
                miss_reasons[cid] = "invalidated_by_compatibility"
                invalidated_cnt += 1
            else:
                miss_reasons[cid] = "missing"
                missing_cnt += 1
            continue

        if latest.comment_content_hash != pc.comment_content_hash:
            delta.append(pc)
            miss_reasons[cid] = "edited_or_spam_changed"
            edited_cnt += 1
            continue

        # Latest attempt under this compat_fp & hash MUST itself be clean & cache_eligible
        owning_run = latest.alignment_run
        if owning_run is None or owning_run.result_metadata_schema_version != RESULT_METADATA_SCHEMA_VERSION:
            delta.append(pc)
            miss_reasons[cid] = "corrupted_or_incomplete"
            corrupted_cnt += 1
            continue

        # Whole-run degradation from transcript/pipeline failure blocks all items;
        # a single-comment failure inside a completed semantic run blocks only that item.
        whole_run_unusable = bool(
            owning_run.status
            in (
                CommentAlignmentRunStatus.FAILED,
                CommentAlignmentRunStatus.PENDING,
                CommentAlignmentRunStatus.UNAVAILABLE,
                CommentAlignmentRunStatus.PARTIAL_TIMESTAMP_ONLY,
            )
            or owning_run.semantic_status == "failed"
            or owning_run.topic_attribution_status == "lookup_failed"
            or owning_run.embedding_model_revision is None
        )
        if (
            not latest.cache_eligible
            or latest.retry_recommended
            or latest.outcome_status == "failed"
            or whole_run_unusable
        ):
            delta.append(pc)
            miss_reasons[cid] = "retry_required"
            retry_cnt += 1
            continue

        # Check run & decision structural completeness
        run_surviving = actual_counts_by_run.get(int(owning_run.id), -1)
        run_surviving_matches = actual_match_counts_by_run.get(int(owning_run.id), 0)
        if (
            run_surviving != int(owning_run.total_comments)
            or run_surviving_matches != int(owning_run.accepted_segment_match_count)
        ):
            delta.append(pc)
            miss_reasons[cid] = "corrupted_or_incomplete"
            corrupted_cnt += 1
            continue

        try:
            matches = sorted(latest.segment_matches, key=lambda m: int(m.rank))
            if len(matches) != int(latest.expected_match_count):
                raise HistoricalAlignmentIncompleteError("expected_match_count mismatch")
            if any(int(m.segment_id) not in valid_segment_ids for m in matches):
                raise HistoricalAlignmentIncompleteError("deleted or foreign segment_id")
            reconstructed_item = _reconstruct_item_from_decision(
                latest, expected_transcript_id=int(transcript_id)
            )
            if (
                reconstructed_item.outcome_status != latest.outcome_status
                or not reconstructed_item.cache_eligible
                or reconstructed_item.retry_recommended
            ):
                raise CorruptedAlignmentPersistenceError("inconsistent cache_eligible metadata")
        except (HistoricalAlignmentIncompleteError, CorruptedAlignmentPersistenceError) as exc:
            delta.append(pc)
            miss_reasons[cid] = "corrupted_or_incomplete"
            corrupted_cnt += 1
            warnings.append(f"Rejected corrupted/incomplete cached decision '{latest.id}': {exc}")
            continue

        reused_by_cid[cid] = reconstructed_item
        reused_src_by_cid[cid] = int(latest.id)

    return AlignmentCachePlan(
        transcript_id=int(transcript_id),
        alignment_compatibility_fingerprint=alignment_compatibility_fingerprint,
        force_reprocess=False,
        reused_items_by_comment_id=reused_by_cid,
        reused_source_decision_ids_by_comment_id=reused_src_by_cid,
        delta_comments=delta,
        miss_reasons_by_comment_id=miss_reasons,
        compatible_reusable_count=len(reused_by_cid),
        missing_count=missing_cnt,
        edited_or_spam_changed_count=edited_cnt,
        invalidated_count=invalidated_cnt,
        retry_required_count=retry_cnt,
        corrupted_or_incomplete_count=corrupted_cnt,
        force_bypassed_count=0,
        warnings=list(dict.fromkeys(warnings)),
    )


def get_comment_alignment_run(db: Session, run_id: int) -> CommentAlignmentRun | None:
    return db.get(CommentAlignmentRun, run_id)


def get_latest_alignment_run(db: Session, transcript_id: int) -> CommentAlignmentRun | None:
    """Return latest attempted run (including failed or degraded runs)."""
    return (
        db.execute(
            select(CommentAlignmentRun)
            .where(CommentAlignmentRun.transcript_id == transcript_id)
            .order_by(CommentAlignmentRun.id.desc())
        )
        .scalars()
        .first()
    )


def get_alignment_runs_for_transcript(
    db: Session,
    transcript_id: int,
    *,
    limit: int = 50,
) -> list[CommentAlignmentRun]:
    return list(
        db.execute(
            select(CommentAlignmentRun)
            .where(CommentAlignmentRun.transcript_id == transcript_id)
            .order_by(CommentAlignmentRun.id.desc())
            .limit(max(1, int(limit)))
        )
        .scalars()
        .all()
    )


def get_comment_alignment_decisions_with_matches(
    db: Session,
    alignment_run_id: int,
) -> list[CommentAlignmentDecision]:
    """Fetch all decisions and eager-loaded ranked matches for a run deterministically."""
    decisions = list(
        db.execute(
            select(CommentAlignmentDecision)
            .where(CommentAlignmentDecision.alignment_run_id == alignment_run_id)
            .order_by(CommentAlignmentDecision.id.asc())
        )
        .scalars()
        .all()
    )
    if not decisions:
        return []

    dec_ids = [int(d.id) for d in decisions]
    matches_by_dec: dict[int, list[CommentAlignmentSegmentMatch]] = {did: [] for did in dec_ids}
    for chunk in _chunked(dec_ids):
        m_rows = (
            db.execute(
                select(CommentAlignmentSegmentMatch)
                .where(CommentAlignmentSegmentMatch.decision_id.in_(chunk))
                .order_by(
                    CommentAlignmentSegmentMatch.decision_id.asc(),
                    CommentAlignmentSegmentMatch.rank.asc(),
                )
            )
            .scalars()
            .all()
        )
        for m in m_rows:
            matches_by_dec[int(m.decision_id)].append(m)

    # Populate ORM relationship caches via SQLAlchemy attributes without issuing N+1 queries
    from sqlalchemy.orm.attributes import set_committed_value

    for d in decisions:
        set_committed_value(d, "segment_matches", matches_by_dec.get(int(d.id), []))
    return decisions


def get_timeline_decision_rows(
    db: Session,
    *,
    alignment_run_id: int,
) -> list[TimelineDecisionRow]:
    """Read-only projection of a run's decisions with the rank-1 match left-joined.

    Phase 5 Stage 2. One row per decision, accepted or not: the rank-1 segment match is
    outer-joined so a single query serves both the timeline aggregation and the
    excluded/unmatched breakdown. ``comment_analyses`` is outer-joined too, because a
    comment having an analysis row is not guaranteed by the schema.

    Returns a column projection rather than ORM entities, so the large JSON blobs on
    ``comment_alignment_decisions`` are never loaded. ``sentiment_label`` still comes back
    as a ``SentimentLabel`` member because the column keeps its ``Enum`` type.
    """
    stmt = (
        select(
            CommentAlignmentDecision.comment_id,
            CommentAlignmentDecision.outcome_status,
            CommentAlignmentDecision.is_matched,
            CommentAlignmentDecision.rejection_reason,
            CommentAlignmentDecision.spam_status,
            CommentAlignmentSegmentMatch.segment_id,
            CommentAlignmentSegmentMatch.segment_index_snapshot,
            CommentAlignmentSegmentMatch.segment_start_seconds_snapshot,
            CommentAlignmentSegmentMatch.segment_end_seconds_snapshot,
            CommentAlignmentSegmentMatch.alignment_source,
            CommentAnalysis.sentiment_label,
            CommentAnalysis.sentiment_confidence,
            Comment.is_reply,
            Comment.like_count,
        )
        .select_from(CommentAlignmentDecision)
        .outerjoin(
            CommentAlignmentSegmentMatch,
            (CommentAlignmentSegmentMatch.decision_id == CommentAlignmentDecision.id)
            & (CommentAlignmentSegmentMatch.rank == 1),
        )
        .join(Comment, Comment.id == CommentAlignmentDecision.comment_id)
        .outerjoin(
            CommentAnalysis,
            CommentAnalysis.comment_id == CommentAlignmentDecision.comment_id,
        )
        .where(CommentAlignmentDecision.alignment_run_id == int(alignment_run_id))
        .order_by(CommentAlignmentDecision.id.asc())
    )
    return [
        TimelineDecisionRow(
            comment_id=int(r.comment_id),
            outcome_status=str(r.outcome_status),
            is_matched=bool(r.is_matched),
            rejection_reason=r.rejection_reason,
            spam_status=r.spam_status,
            segment_id=None if r.segment_id is None else int(r.segment_id),
            segment_index_snapshot=(
                None if r.segment_index_snapshot is None else int(r.segment_index_snapshot)
            ),
            segment_start_seconds_snapshot=(
                None
                if r.segment_start_seconds_snapshot is None
                else float(r.segment_start_seconds_snapshot)
            ),
            segment_end_seconds_snapshot=(
                None
                if r.segment_end_seconds_snapshot is None
                else float(r.segment_end_seconds_snapshot)
            ),
            alignment_source=r.alignment_source,
            sentiment_label=r.sentiment_label,
            sentiment_confidence=(
                None if r.sentiment_confidence is None else float(r.sentiment_confidence)
            ),
            is_reply=bool(r.is_reply),
            like_count=int(r.like_count or 0),
        )
        for r in db.execute(stmt).all()
    ]


def _get_latest_clean_run_matching(
    db: Session,
    transcript_id: int,
    *,
    compat_fp: str | None = None,
    rows: "RequestRowCache | None" = None,
) -> CommentAlignmentRun | None:
    stmt = select(CommentAlignmentRun).where(
        CommentAlignmentRun.transcript_id == transcript_id,
        CommentAlignmentRun.is_degraded.is_(False),
        CommentAlignmentRun.cache_eligible.is_(True),
        CommentAlignmentRun.retry_recommended.is_(False),
        CommentAlignmentRun.status.in_(_SUPPORTED_CLEAN_RUN_STATUSES),
    )
    if compat_fp is not None:
        stmt = stmt.where(
            CommentAlignmentRun.alignment_compatibility_fingerprint == compat_fp
        )
    candidates = db.execute(stmt.order_by(CommentAlignmentRun.id.desc())).scalars().all()
    for candidate in candidates:
        decisions = get_comment_alignment_decisions_with_matches(db, candidate.id)
        try:
            reconstruct_alignment_result(candidate, decisions, db=db, rows=rows)
            return candidate
        except AlignmentPersistenceError:
            continue
    return None


def get_verified_exact_repeat_run(
    db: Session,
    *,
    transcript_id: int,
    transcript_version: int,
    video_id: str,
    selection_mode: str,
    alignment_compatibility_fingerprint: str,
    source_comment_snapshot_fingerprint: str,
    prepared_comments: Sequence[PreparedComment],
) -> tuple[CommentAlignmentRun, CommentAlignmentResult] | None:
    """Verify and reconstruct a complete exact-repeat historical snapshot in one pass.

    Returns ``None`` whenever any newer blocking attempt exists under the same context,
    snapshot hashes/collection disagree, metadata is incomplete/corrupted, or no single
    clean historical run matches the full requested comment collection.
    """
    expected_pairs = {
        (int(pc.comment_id), str(pc.comment_content_hash)) for pc in prepared_comments
    }
    candidates = (
        db.execute(
            select(CommentAlignmentRun)
            .where(
                CommentAlignmentRun.transcript_id == transcript_id,
                CommentAlignmentRun.alignment_compatibility_fingerprint
                == alignment_compatibility_fingerprint,
                CommentAlignmentRun.source_comment_snapshot_fingerprint
                == source_comment_snapshot_fingerprint,
                CommentAlignmentRun.transcript_version_snapshot == int(transcript_version),
                CommentAlignmentRun.video_id_snapshot == str(video_id),
                CommentAlignmentRun.selection_mode == str(selection_mode),
                CommentAlignmentRun.is_degraded.is_(False),
                CommentAlignmentRun.cache_eligible.is_(True),
                CommentAlignmentRun.retry_recommended.is_(False),
                CommentAlignmentRun.status.in_(_SUPPORTED_CLEAN_RUN_STATUSES),
                CommentAlignmentRun.total_comments == len(expected_pairs),
            )
            .order_by(CommentAlignmentRun.id.desc())
        )
        .scalars()
        .all()
    )
    if not candidates:
        return None

    # Latest attempted run under the exact (transcript, compat_fp, src_fp) context MUST NOT
    # be a newer failed/degraded/retry-recommended attempt that supersedes earlier clean runs.
    top_candidate = candidates[0]
    newer_blocking = db.execute(
        select(CommentAlignmentRun.id)
        .where(
            CommentAlignmentRun.transcript_id == transcript_id,
            CommentAlignmentRun.alignment_compatibility_fingerprint
            == alignment_compatibility_fingerprint,
            CommentAlignmentRun.source_comment_snapshot_fingerprint
            == source_comment_snapshot_fingerprint,
            CommentAlignmentRun.id > int(top_candidate.id),
            (
                CommentAlignmentRun.is_degraded.is_(True)
                | CommentAlignmentRun.retry_recommended.is_(True)
                | CommentAlignmentRun.cache_eligible.is_(False)
                | CommentAlignmentRun.status.in_(
                    (
                        CommentAlignmentRunStatus.FAILED,
                        CommentAlignmentRunStatus.PENDING,
                        CommentAlignmentRunStatus.UNAVAILABLE,
                        CommentAlignmentRunStatus.PARTIAL_TIMESTAMP_ONLY,
                    )
                )
            ),
        )
        .limit(1)
    ).first()
    if newer_blocking is not None:
        return None

    for candidate in candidates:
        decisions = get_comment_alignment_decisions_with_matches(db, candidate.id)
        if len(decisions) != len(expected_pairs):
            continue
        actual_pairs = {
            (int(d.comment_id), str(d.comment_content_hash)) for d in decisions
        }
        if actual_pairs != expected_pairs:
            continue
        try:
            reconstructed = reconstruct_alignment_result(candidate, decisions, db=db)
            return candidate, reconstructed
        except AlignmentPersistenceError:
            continue
    return None


def get_latest_clean_completed_alignment_run(
    db: Session,
    transcript_id: int,
    *,
    rows: "RequestRowCache | None" = None,
) -> CommentAlignmentRun | None:
    """Return latest non-degraded, historically complete, uncorrupted alignment run.

    ``rows`` lets the caller share rows it has already loaded in this request with
    the validation pass, instead of that pass re-reading them.
    """
    return _get_latest_clean_run_matching(db, transcript_id, rows=rows)


def get_latest_compatible_alignment_run(
    db: Session,
    transcript_id: int,
    alignment_compatibility_fingerprint: str,
) -> CommentAlignmentRun | None:
    return _get_latest_clean_run_matching(
        db, transcript_id, compat_fp=alignment_compatibility_fingerprint
    )


def delete_alignment_run(db: Session, alignment_run_id: int) -> bool:
    """Delete an alignment run and its child decisions/matches safely even with FK OFF."""
    run = db.get(CommentAlignmentRun, alignment_run_id)
    if run is None:
        return False
    dec_ids_subq = select(CommentAlignmentDecision.id).where(
        CommentAlignmentDecision.alignment_run_id == alignment_run_id
    )
    db.execute(
        update(CommentAlignmentDecision)
        .where(CommentAlignmentDecision.reused_from_decision_id.in_(dec_ids_subq))
        .values(reused_from_decision_id=None)
    )
    db.execute(
        delete(CommentAlignmentSegmentMatch).where(
            CommentAlignmentSegmentMatch.decision_id.in_(dec_ids_subq)
        )
    )
    db.execute(
        delete(CommentAlignmentDecision).where(
            CommentAlignmentDecision.alignment_run_id == alignment_run_id
        )
    )
    db.execute(
        delete(CommentAlignmentRun).where(CommentAlignmentRun.id == alignment_run_id)
    )
    db.flush()
    return True


# ---------------------------------------------------------------------------
# Atomic Persistence & Intra-Transaction Source Revalidation
# ---------------------------------------------------------------------------

# Matching-config snapshot keys introduced after the original Stage 4 schema. Runs
# persisted before they existed legitimately lack them, so they fall back to the
# dataclass default; every other field stays strictly required (a snapshot missing
# one is corrupt and must still raise KeyError rather than silently defaulting).
_SNAPSHOT_OPTIONAL_MATCHING_FIELDS = frozenset(
    {
        "alignment_similarity_batch_size",
        "alignment_relevance_gate_enabled",
    }
)


def _matching_config_from_snapshot(snapshot: Mapping[str, Any]) -> AlignmentMatchingConfig:
    """Rebuild the Stage 3 matching config from a persisted configuration snapshot.

    Driven by ``dataclasses.fields`` rather than an enumerated argument list so a field
    added to ``AlignmentMatchingConfig`` can never be silently dropped on the persistence
    path again. Dropping ``alignment_relevance_gate_enabled`` here is exactly what made
    gate-ON runs unpersistable (the recomputed compatibility fingerprint and comment
    content hashes both disagreed with the values Stage 2/3 produced).
    """
    kwargs: dict[str, Any] = {}
    for f in dataclass_fields(AlignmentMatchingConfig):
        if f.name in _SNAPSHOT_OPTIONAL_MATCHING_FIELDS and f.name not in snapshot:
            continue
        kwargs[f.name] = snapshot[f.name]
    return AlignmentMatchingConfig(**kwargs)


def _validate_result_structure_before_db(
    result: CommentAlignmentResult,
    *,
    matching_config: AlignmentMatchingConfig,
    preprocessing_version: str,
    embedding_dimensions: int,
) -> None:
    if int(result.transcript_id) <= 0 or int(result.transcript_version) < 1:
        raise CorruptedAlignmentPersistenceError("Invalid transcript identity/version in alignment result.")
    if int(embedding_dimensions) <= 0:
        raise CorruptedAlignmentPersistenceError("embedding_dimensions must be positive.")
    if not (preprocessing_version or "").strip():
        raise CorruptedAlignmentPersistenceError("preprocessing_version must not be empty.")
    try:
        CommentAlignmentRunStatus(result.status)
    except ValueError as exc:
        raise CorruptedAlignmentPersistenceError(
            f"Unsupported run status {result.status!r}."
        ) from exc

    seen_cids: set[int] = set()
    for item in result.items:
        cid = int(item.comment_id)
        if cid in seen_cids:
            raise CorruptedAlignmentPersistenceError(f"Duplicate comment_id '{cid}' in result.items.")
        seen_cids.add(cid)
        if item.outcome_status not in _VALID_OUTCOME_STATUSES:
            raise CorruptedAlignmentPersistenceError(
                f"Invalid outcome_status {item.outcome_status!r} for comment '{cid}'."
            )
        if item.spam_status not in _VALID_SPAM_STATUSES:
            raise CorruptedAlignmentPersistenceError(
                f"Invalid spam_status {item.spam_status!r} for comment '{cid}'."
            )
        n_acc = len(item.accepted_matches)
        if item.is_matched and n_acc == 0:
            raise CorruptedAlignmentPersistenceError(
                f"Matched item for comment '{cid}' has 0 accepted matches."
            )
        if not item.is_matched and n_acc > 0:
            raise CorruptedAlignmentPersistenceError(
                f"Unmatched item for comment '{cid}' has {n_acc} accepted matches."
            )
        if n_acc > int(matching_config.alignment_max_matches_per_comment):
            raise CorruptedAlignmentPersistenceError(
                f"Comment '{cid}' accepted_matches ({n_acc}) exceeds alignment_max_matches_per_comment "
                f"({matching_config.alignment_max_matches_per_comment})."
            )
        if item.is_matched and (item.primary_match is None or int(item.primary_match.segment_id) != int(item.accepted_matches[0].segment_id)):
            raise CorruptedAlignmentPersistenceError(
                f"primary_match does not match rank-1 accepted match for comment '{cid}'."
            )
        ranks = [int(m.rank) for m in item.accepted_matches]
        if ranks != list(range(1, n_acc + 1)):
            raise CorruptedAlignmentPersistenceError(
                f"Non-contiguous match ranks {ranks} for comment '{cid}'."
            )
        seg_ids = [int(m.segment_id) for m in item.accepted_matches]
        if len(set(seg_ids)) != len(seg_ids):
            raise CorruptedAlignmentPersistenceError(
                f"Duplicate segment_id in accepted_matches for comment '{cid}'."
            )
        for m in item.accepted_matches:
            if m.alignment_source not in (
                AlignmentSource.SEMANTIC.value,
                AlignmentSource.EXPLICIT_TIMESTAMP.value,
            ):
                raise CorruptedAlignmentPersistenceError(
                    f"Invalid alignment_source {m.alignment_source!r} for comment '{cid}'."
                )
            for sc_label, sc in (
                ("similarity_score", m.similarity_score),
                ("raw_similarity_score", m.raw_similarity_score),
            ):
                if sc is not None and (isinstance(sc, bool) or not math.isfinite(float(sc)) or not (-1.0 <= float(sc) <= 1.0)):
                    raise CorruptedAlignmentPersistenceError(
                        f"Invalid {sc_label} {sc!r} for comment '{cid}' segment '{m.segment_id}'."
                    )
            if m.threshold_used is not None and (
                isinstance(m.threshold_used, bool)
                or not math.isfinite(float(m.threshold_used))
                or not (0.0 <= float(m.threshold_used) <= 1.0)
            ):
                raise CorruptedAlignmentPersistenceError(
                    f"Invalid threshold_used {m.threshold_used!r}."
                )
            for ts_sec in m.explicit_timestamps:
                if isinstance(ts_sec, bool) or not math.isfinite(float(ts_sec)) or float(ts_sec) < 0.0:
                    raise CorruptedAlignmentPersistenceError(
                        f"Invalid explicit timestamp {ts_sec!r} for comment '{cid}'."
                    )
            if m.timestamp_distance_seconds is not None and (
                isinstance(m.timestamp_distance_seconds, bool)
                or not math.isfinite(float(m.timestamp_distance_seconds))
                or float(m.timestamp_distance_seconds) < 0.0
            ):
                raise CorruptedAlignmentPersistenceError(
                    f"Invalid timestamp_distance_seconds {m.timestamp_distance_seconds!r}."
                )

    # Validate aggregate counter math matches items exactly
    excl = sum(1 for it in result.items if it.outcome_status == "excluded")
    fail = sum(1 for it in result.items if it.outcome_status == "failed")
    matched = sum(1 for it in result.items if it.is_matched)
    unmatched = sum(1 for it in result.items if it.outcome_status in ("unmatched", "unresolved_conflict"))
    elig = len(result.items) - excl
    sem_cnt = sum(
        1
        for it in result.items
        if it.is_matched and any(AlignmentSource.SEMANTIC.value in m.supporting_evidence for m in it.accepted_matches)
    )
    ts_cnt = sum(
        1
        for it in result.items
        if it.is_matched and any(AlignmentSource.EXPLICIT_TIMESTAMP.value in m.supporting_evidence for m in it.accepted_matches)
    )
    ts_only = sum(
        1
        for it in result.items
        if it.is_matched and all(AlignmentSource.SEMANTIC.value not in m.supporting_evidence for m in it.accepted_matches)
    )
    conf = sum(1 for it in result.items if it.evidence_conflict)
    tot_matches = sum(len(it.accepted_matches) for it in result.items)

    checks = (
        ("total_comments", result.total_comments, len(result.items)),
        ("eligible_comments", result.eligible_comments, elig),
        ("matched_comments", result.matched_comments, matched),
        ("unmatched_comments", result.unmatched_comments, unmatched),
        ("excluded_comments", result.excluded_comments, excl),
        ("failed_comments", result.failed_comments, fail),
        ("semantic_match_count", result.semantic_match_count, sem_cnt),
        ("timestamp_match_count", result.timestamp_match_count, ts_cnt),
        ("timestamp_only_match_count", result.timestamp_only_match_count, ts_only),
        ("conflict_count", result.conflict_count, conf),
        ("total_accepted_segment_matches", result.total_accepted_segment_matches, tot_matches),
    )
    for cname, got, expected in checks:
        if int(got) != int(expected):
            raise CorruptedAlignmentPersistenceError(
                f"Aggregate counter '{cname}' mismatch ({got} != {expected})."
            )


def _revalidate_and_persist_in_active_tx(
    db: Session,
    *,
    result: CommentAlignmentResult,
    transcript_segment_fingerprint: str,
    source_comment_snapshot_fingerprint: str,
    alignment_compatibility_fingerprint: str,
    preprocessing_version: str,
    embedding_dimensions: int,
    embedding_batch_size: int,
    embedding_max_seq_length: int,
    embedding_force_cpu: bool,
    filter_spam: bool,
    max_timestamp_hours: int,
    timestamp_duration_tolerance_seconds: float,
    video_duration_seconds: float | None,
    force_reprocess: bool,
    reused_decision_ids_by_comment_id: Mapping[int, int] | None,
    started_at: datetime | None,
    config_snapshot: Mapping[str, Any] | None,
    retire_pending_run_id: int | None = None,
) -> PersistedAlignmentRecord:
    matching_cfg = _matching_config_from_snapshot(
        {
            **result.configuration_snapshot,
            "alignment_algorithm_version": result.alignment_algorithm_version,
        }
    )
    _validate_result_structure_before_db(
        result,
        matching_config=matching_cfg,
        preprocessing_version=preprocessing_version,
        embedding_dimensions=embedding_dimensions,
    )

    valid_duration, invalid_dur = _normalize_optional_duration(video_duration_seconds)
    if invalid_dur:
        raise CorruptedAlignmentPersistenceError(
            f"Invalid video_duration_seconds {video_duration_seconds!r}."
        )

    # Re-fetch source state INSIDE the held transaction before any INSERT
    with db.no_autoflush:
        acquire_alignment_write_lock(db, transcript_id=result.transcript_id)
        transcript = repository.get_transcript_by_id(db, result.transcript_id)
        if transcript is None or transcript.video is None:
            raise StaleAlignmentSnapshotError(
                f"Transcript '{result.transcript_id}' no longer exists."
            )
        if transcript.video.video_id != result.video_id:
            raise StaleAlignmentSnapshotError(
                f"Transcript '{transcript.id}' belongs to video '{transcript.video.video_id}', "
                f"expected '{result.video_id}'."
            )
        if transcript.status != TranscriptStatus.AVAILABLE:
            raise StaleAlignmentSnapshotError(
                f"Transcript '{transcript.id}' became unavailable (status={transcript.status.value!r})."
            )
        if int(transcript.version_number) != int(result.transcript_version):
            raise StaleAlignmentSnapshotError(
                f"Transcript '{transcript.id}' version changed "
                f"({transcript.version_number} != {result.transcript_version})."
            )

        live_segments = repository.get_transcript_segments(db, transcript.id)
        seg_by_id = {int(s.id): s for s in live_segments}
        live_seg_fp, live_cov_start, live_cov_end = compute_transcript_segment_fingerprint(
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            timestamp_available=bool(transcript.timestamp_available),
            segments=live_segments,
        )
        if live_seg_fp != transcript_segment_fingerprint:
            raise StaleAlignmentSnapshotError(
                f"Transcript '{transcript.id}' segments/timings changed prior to commit."
            )

        # Verify all accepted segment IDs & snapshots match live DB rows strictly
        for item in result.items:
            for m in item.accepted_matches:
                seg_row = seg_by_id.get(int(m.segment_id))
                if seg_row is None:
                    raise StaleAlignmentSnapshotError(
                        f"Accepted segment '{m.segment_id}' does not belong to transcript '{transcript.id}'."
                    )
                if int(seg_row.segment_index) != int(m.segment_index):
                    raise CorruptedAlignmentPersistenceError(
                        f"Segment '{m.segment_id}' index mismatch ({m.segment_index} != {seg_row.segment_index})."
                    )
                if transcript.timestamp_available:
                    if seg_row.start_seconds is not None and m.start_seconds is not None:
                        if abs(float(seg_row.start_seconds) - float(m.start_seconds)) > 1e-6:
                            raise StaleAlignmentSnapshotError(
                                f"Segment '{m.segment_id}' start_seconds changed before commit."
                            )
                    if seg_row.end_seconds is not None and m.end_seconds is not None:
                        if abs(float(seg_row.end_seconds) - float(m.end_seconds)) > 1e-6:
                            raise StaleAlignmentSnapshotError(
                                f"Segment '{m.segment_id}' end_seconds changed before commit."
                            )
                elif m.start_seconds is not None or m.end_seconds is not None:
                    raise CorruptedAlignmentPersistenceError(
                        f"Untimestamped transcript match '{m.segment_id}' contains fabricated timing."
                    )

        # Verify current comments & hashes match snapshot strictly
        live_comments = list(
            db.execute(
                select(Comment)
                .options(joinedload(Comment.analysis))
                .where(Comment.video_id == transcript.video_id)
                .order_by(Comment.id.asc())
            )
            .scalars()
            .all()
        )
        live_c_by_id = {int(c.id): c for c in live_comments}
        item_by_cid = {int(it.comment_id): it for it in result.items}
        if set(live_c_by_id.keys()) != set(item_by_cid.keys()):
            raise StaleAlignmentSnapshotError(
                f"Source comment collection for video '{result.video_id}' changed during alignment "
                f"(expected {len(item_by_cid)}, live {len(live_c_by_id)})."
            )

        live_pairs: list[tuple[int, str]] = []
        for cid, c_row in live_c_by_id.items():
            # `spam_state` is the value the column holds, compared against the
            # item below. `hash_state` is what goes into the hash and may carry
            # the other-language suffix the column cannot hold -- it must agree
            # with prepare_comment_for_alignment, or the live hash would never
            # match the stored one. Keeping the two apart matters: conflating
            # them made every other-language comment look stale.
            other_language = False
            if c_row.analysis is None or c_row.analysis.is_spam is None:
                spam_state = "unknown"
            elif c_row.analysis.is_spam:
                spam_state = "spam"
            else:
                spam_state = "not_spam"
                other_language = spam_rules.is_other_language(c_row.analysis)
            hash_state = hash_spam_status(spam_state, other_language=other_language)
            live_hash = compute_comment_content_hash(
                original_text=c_row.original_text or "",
                processed_text=c_row.processed_text,
                spam_status=hash_state,
                is_reply=bool(c_row.is_reply),
                parent_youtube_comment_id=c_row.parent_youtube_comment_id,
                preprocessing_version=preprocessing_version,
                filter_spam=filter_spam,
                # Stage 2 hashed this comment with the run's relevance-gate flag in
                # effect (prepare_comment_for_alignment -> compute_comment_content_hash).
                # Omitting it here made the two hashes unmatchable whenever the gate was
                # on, so no gate-ON run could ever be persisted.
                relevance_gate_enabled=matching_cfg.alignment_relevance_gate_enabled,
            )
            item = item_by_cid[cid]
            if item.comment_content_hash != live_hash or item.spam_status != spam_state:
                raise StaleAlignmentSnapshotError(
                    f"Comment '{cid}' text or spam state changed before persistence."
                )
            live_pairs.append((cid, live_hash))

        live_src_fp = compute_source_comment_snapshot_fingerprint(live_pairs)
        if live_src_fp != source_comment_snapshot_fingerprint:
            raise StaleAlignmentSnapshotError("Source comment snapshot fingerprint mismatch.")

        # Re-verify topic state when topics were loaded or explicitly empty
        if result.topic_attribution_status not in ("skipped", "lookup_failed"):
            live_topic_map = load_transcript_topic_links(db, transcript.id)
            if (
                live_topic_map.status != result.topic_attribution_status
                or live_topic_map.fingerprint != result.topic_links_fingerprint
            ):
                raise StaleAlignmentSnapshotError(
                    f"Topic links changed for transcript '{transcript.id}' during alignment."
                )

        # Re-compute & verify alignment compatibility fingerprint
        expected_compat_fp = compute_alignment_compatibility_fingerprint(
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            transcript_segment_fingerprint=live_seg_fp,
            timestamp_available=bool(transcript.timestamp_available),
            coverage_start_seconds=live_cov_start,
            coverage_end_seconds=live_cov_end,
            video_duration_seconds=valid_duration,
            max_timestamp_hours=max_timestamp_hours,
            timestamp_duration_tolerance_seconds=timestamp_duration_tolerance_seconds,
            embedding_model_name=result.embedding_model_name,
            embedding_model_revision=result.embedding_model_revision,
            embedding_dimensions=embedding_dimensions,
            embedding_max_seq_length=embedding_max_seq_length,
            embedding_batch_size=embedding_batch_size,
            embedding_force_cpu=embedding_force_cpu,
            preprocessing_version=preprocessing_version,
            filter_spam=filter_spam,
            matching_config=matching_cfg,
            topic_attribution_status=result.topic_attribution_status,
            topic_attribution_fingerprint=result.topic_links_fingerprint,
        )
        if expected_compat_fp != alignment_compatibility_fingerprint:
            raise CorruptedAlignmentPersistenceError(
                "alignment_compatibility_fingerprint does not match verified configuration & source inputs."
            )

        # Re-verify reused provenance references inside held tx
        reused_map = dict(reused_decision_ids_by_comment_id or {})
        if force_reprocess and reused_map:
            raise CorruptedAlignmentPersistenceError(
                "force_reprocess=True cannot accept reused_decision_ids_by_comment_id."
            )
        if reused_map:
            src_ids = sorted(set(int(v) for v in reused_map.values()))
            src_by_id: dict[int, CommentAlignmentDecision] = {}
            for chunk in _chunked(src_ids):
                rows = (
                    db.execute(
                        select(CommentAlignmentDecision)
                        .options(selectinload(CommentAlignmentDecision.segment_matches))
                        .where(CommentAlignmentDecision.id.in_(chunk))
                    )
                    .scalars()
                    .all()
                )
                for r in rows:
                    src_by_id[int(r.id)] = r
            for cid, src_dec_id in reused_map.items():
                if cid not in item_by_cid:
                    raise CorruptedAlignmentPersistenceError(
                        f"Reused comment_id '{cid}' is not present in result.items."
                    )
                src_row = src_by_id.get(int(src_dec_id))
                if (
                    src_row is None
                    or int(src_row.transcript_id) != transcript.id
                    or int(src_row.comment_id) != int(cid)
                    or src_row.alignment_compatibility_fingerprint != alignment_compatibility_fingerprint
                    or src_row.comment_content_hash != item_by_cid[cid].comment_content_hash
                    or not src_row.cache_eligible
                    or src_row.retry_recommended
                    or len(src_row.segment_matches) != int(src_row.expected_match_count)
                ):
                    raise StaleAlignmentSnapshotError(
                        f"Reused source decision '{src_dec_id}' for comment '{cid}' is invalid or stale."
                    )

    # Independently derive cache_eligible & retry_recommended safety invariants
    has_degradation = bool(
        result.is_degraded
        or result.semantic_status == "failed"
        or result.failed_comments > 0
        or result.topic_attribution_status == "lookup_failed"
        or result.status == CommentAlignmentRunStatus.PARTIAL_TIMESTAMP_ONLY.value
        or result.status == CommentAlignmentRunStatus.FAILED.value
    )
    run_retry = bool(has_degradation or any(it.retry_recommended for it in result.items))
    run_cache_eligible = bool(
        not has_degradation
        and not run_retry
        and result.embedding_model_revision is not None
        and result.status in tuple(s.value for s in _SUPPORTED_CLEAN_RUN_STATUSES)
    )

    reused_count = len(reused_map)
    newly_processed_count = len(result.items) - reused_count

    full_cfg_snapshot = dict(config_snapshot) if config_snapshot is not None else dict(result.configuration_snapshot)
    full_cfg_snapshot.setdefault("alignment_preprocessing_version", preprocessing_version)
    full_cfg_snapshot.setdefault("alignment_filter_spam", bool(filter_spam))
    full_cfg_snapshot.setdefault("alignment_max_timestamp_hours", int(max_timestamp_hours))
    full_cfg_snapshot.setdefault(
        "alignment_timestamp_duration_tolerance_seconds",
        float(timestamp_duration_tolerance_seconds),
    )
    full_cfg_snapshot.setdefault("embedding_dimensions", int(embedding_dimensions))
    full_cfg_snapshot.setdefault("embedding_max_seq_length", int(embedding_max_seq_length))
    full_cfg_snapshot.setdefault("embedding_batch_size", int(embedding_batch_size))
    full_cfg_snapshot.setdefault("force_cpu", bool(embedding_force_cpu))

    now_utc = _utcnow()
    run_status_enum = CommentAlignmentRunStatus(result.status)
    completed_ts = None if run_status_enum == CommentAlignmentRunStatus.PENDING else now_utc

    run_row = CommentAlignmentRun(
        transcript_id=transcript.id,
        transcript_version_snapshot=int(transcript.version_number),
        video_id_snapshot=str(transcript.video.video_id),
        selection_mode=str(result.selection_mode),
        result_metadata_schema_version=RESULT_METADATA_SCHEMA_VERSION,
        status=run_status_enum,
        readiness_status=str(result.readiness_status),
        semantic_status=str(result.semantic_status),
        semantic_ready=bool(result.semantic_ready),
        timestamp_ready=bool(result.timestamp_ready),
        is_degraded=has_degradation,
        cache_eligible=run_cache_eligible,
        retry_recommended=run_retry,
        force_reprocess=bool(force_reprocess),
        alignment_algorithm_version=str(result.alignment_algorithm_version),
        preprocessing_version=str(preprocessing_version),
        embedding_model_name=str(result.embedding_model_name),
        embedding_model_revision=result.embedding_model_revision,
        embedding_dimensions=int(embedding_dimensions),
        video_duration_seconds=valid_duration,
        transcript_segment_fingerprint=live_seg_fp,
        topic_attribution_status=str(result.topic_attribution_status),
        topic_attribution_fingerprint=result.topic_links_fingerprint,
        source_comment_snapshot_fingerprint=live_src_fp,
        alignment_compatibility_fingerprint=alignment_compatibility_fingerprint,
        configuration_snapshot_json=canonical_json_dumps(full_cfg_snapshot),
        total_comments=int(result.total_comments),
        eligible_comments=int(result.eligible_comments),
        matched_comments=int(result.matched_comments),
        unmatched_comments=int(result.unmatched_comments),
        excluded_comments=int(result.excluded_comments),
        failed_comments=int(result.failed_comments),
        semantic_match_count=int(result.semantic_match_count),
        timestamp_match_count=int(result.timestamp_match_count),
        timestamp_only_match_count=int(result.timestamp_only_match_count),
        conflict_count=int(result.conflict_count),
        accepted_segment_match_count=int(result.total_accepted_segment_matches),
        reused_comment_count=reused_count,
        newly_processed_comment_count=newly_processed_count,
        warnings_json=canonical_json_dumps(list(result.warnings)),
        error_message=None,
        created_at=now_utc,
        started_at=_ensure_utc(started_at) or now_utc,
        completed_at=completed_ts,
        updated_at=now_utc,
    )
    db.add(run_row)
    db.flush()

    decision_payloads: list[dict[str, Any]] = []
    item_by_cid_for_matches: dict[int, CommentAlignmentItem] = {}
    for item in result.items:
        cid = int(item.comment_id)
        item_by_cid_for_matches[cid] = item
        item_retry = bool(
            item.retry_recommended
            or item.outcome_status == "failed"
            or result.topic_attribution_status == "lookup_failed"
        )
        item_cache_ok = bool(
            item.cache_eligible
            and not item_retry
            and item.outcome_status != "failed"
            and result.topic_attribution_status != "lookup_failed"
            and result.embedding_model_revision is not None
        )
        decision_payloads.append(
            {
                "alignment_run_id": run_row.id,
                "transcript_id": transcript.id,
                "comment_id": cid,
                "youtube_comment_id_snapshot": str(item.youtube_comment_id),
                "comment_content_hash": str(item.comment_content_hash),
                "alignment_compatibility_fingerprint": alignment_compatibility_fingerprint,
                "spam_status": str(item.spam_status),
                "outcome_status": str(item.outcome_status),
                "is_matched": bool(item.is_matched),
                "semantic_evaluated": bool(item.semantic_evaluated),
                "cache_eligible": item_cache_ok,
                "retry_recommended": item_retry,
                "evidence_conflict": bool(item.evidence_conflict),
                "rejection_reason": item.rejection_reason,
                "ambiguity_status": item.ambiguity_status,
                "expected_match_count": len(item.accepted_matches),
                "parsed_timestamps_json": _serialize_parsed_timestamps(item.parsed_timestamps),
                "timestamp_outcomes_json": _serialize_timestamp_outcomes_clean(
                    item.timestamp_outcomes
                ),
                "diagnostic_candidates_json": _serialize_diagnostics(item.diagnostic_candidates),
                "warnings_json": canonical_json_dumps(list(item.warnings)),
                "reused_from_decision_id": reused_map.get(cid),
                "created_at": now_utc,
            }
        )

    decision_id_by_cid: dict[int, int] = {}
    for i in range(0, len(decision_payloads), _DECISION_INSERT_BATCH_SIZE):
        batch = decision_payloads[i : i + _DECISION_INSERT_BATCH_SIZE]
        ret_rows = db.execute(
            insert(CommentAlignmentDecision)
            .values(batch)
            .returning(CommentAlignmentDecision.id, CommentAlignmentDecision.comment_id)
        ).all()
        for dec_id, cid in ret_rows:
            decision_id_by_cid[int(cid)] = int(dec_id)

    match_payloads: list[dict[str, Any]] = []
    for item in result.items:
        dec_id = decision_id_by_cid[int(item.comment_id)]
        for cand in item.accepted_matches:
            seg_row = seg_by_id[int(cand.segment_id)]
            match_payloads.append(
                {
                    "decision_id": dec_id,
                    "segment_id": int(cand.segment_id),
                    "segment_index_snapshot": int(seg_row.segment_index),
                    "segment_start_seconds_snapshot": (
                        float(seg_row.start_seconds)
                        if transcript.timestamp_available and seg_row.start_seconds is not None
                        else None
                    ),
                    "segment_end_seconds_snapshot": (
                        float(seg_row.end_seconds)
                        if transcript.timestamp_available and seg_row.end_seconds is not None
                        else None
                    ),
                    "rank": int(cand.rank),
                    "similarity_score": (
                        float(cand.similarity_score) if cand.similarity_score is not None else None
                    ),
                    "raw_similarity_score": (
                        float(cand.raw_similarity_score)
                        if cand.raw_similarity_score is not None
                        else None
                    ),
                    "threshold_used": (
                        float(cand.threshold_used) if cand.threshold_used is not None else None
                    ),
                    "alignment_source": str(cand.alignment_source),
                    "supporting_evidence_json": canonical_json_dumps(list(cand.supporting_evidence)),
                    "explicit_timestamp_seconds": (
                        float(cand.explicit_timestamp_seconds)
                        if cand.explicit_timestamp_seconds is not None
                        else None
                    ),
                    "explicit_timestamps_json": canonical_json_dumps(
                        [float(t) for t in cand.explicit_timestamps]
                    ),
                    "timestamp_resolution_type": cand.timestamp_resolution_type,
                    "timestamp_distance_seconds": (
                        float(cand.timestamp_distance_seconds)
                        if cand.timestamp_distance_seconds is not None
                        else None
                    ),
                    "overlapping_segment_ids_json": canonical_json_dumps(
                        [int(x) for x in cand.overlapping_segment_ids]
                    ),
                    "discussion_relation": cand.discussion_relation,
                    "evidence_group_id": (
                        int(cand.evidence_group_id) if cand.evidence_group_id is not None else None
                    ),
                    "topic_attribution_json": _serialize_topic_snapshots(cand.topics),
                    "warnings_json": canonical_json_dumps(list(cand.warnings)),
                    "created_at": now_utc,
                }
            )

    for i in range(0, len(match_payloads), _MATCH_INSERT_BATCH_SIZE):
        batch = match_payloads[i : i + _MATCH_INSERT_BATCH_SIZE]
        db.execute(insert(CommentAlignmentSegmentMatch).values(batch))

    decisions_loaded = get_comment_alignment_decisions_with_matches(db, run_row.id)
    validate_run_historical_completeness(None, run_row, decisions_loaded, raise_on_incomplete=True)
    reconstructed = _reconstruct_result_from_validated(run_row, decisions_loaded)

    if retire_pending_run_id is not None and int(retire_pending_run_id) != int(run_row.id):
        pending_row = db.get(CommentAlignmentRun, int(retire_pending_run_id))
        if (
            pending_row is not None
            and pending_row.status == CommentAlignmentRunStatus.PENDING
            and int(pending_row.transcript_id) == int(run_row.transcript_id)
        ):
            delete_alignment_run(db, int(pending_row.id))

    return PersistedAlignmentRecord(
        run_id=int(run_row.id),
        transcript_id=int(run_row.transcript_id),
        transcript_version=int(run_row.transcript_version_snapshot),
        video_id=str(run_row.video_id_snapshot),
        status=run_row.status.value,
        is_degraded=bool(run_row.is_degraded),
        cache_eligible=bool(run_row.cache_eligible),
        retry_recommended=bool(run_row.retry_recommended),
        force_reprocess=bool(run_row.force_reprocess),
        alignment_compatibility_fingerprint=str(run_row.alignment_compatibility_fingerprint),
        transcript_segment_fingerprint=str(run_row.transcript_segment_fingerprint),
        source_comment_snapshot_fingerprint=str(run_row.source_comment_snapshot_fingerprint),
        topic_attribution_status=str(run_row.topic_attribution_status),
        topic_attribution_fingerprint=run_row.topic_attribution_fingerprint,
        reused_comment_count=int(run_row.reused_comment_count),
        newly_processed_comment_count=int(run_row.newly_processed_comment_count),
        total_comments=int(run_row.total_comments),
        matched_comments=int(run_row.matched_comments),
        accepted_segment_match_count=int(run_row.accepted_segment_match_count),
        result=reconstructed,
    )


def save_comment_alignment_result(
    result: CommentAlignmentResult,
    *,
    transcript_segment_fingerprint: str,
    source_comment_snapshot_fingerprint: str,
    alignment_compatibility_fingerprint: str,
    preprocessing_version: str,
    embedding_dimensions: int,
    embedding_batch_size: int = 32,
    embedding_max_seq_length: int = 256,
    embedding_force_cpu: bool = True,
    filter_spam: bool = True,
    max_timestamp_hours: int = 24,
    timestamp_duration_tolerance_seconds: float = 2.0,
    video_duration_seconds: float | None = None,
    force_reprocess: bool = False,
    reused_decision_ids_by_comment_id: Mapping[int, int] | None = None,
    started_at: datetime | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
    retire_pending_run_id: int | None = None,
    session_factory: Callable[[], Session] | None = SessionLocal,
) -> PersistedAlignmentRecord:
    """Atomically persist a validated alignment result using a dedicated short-lived session.

    Uses ``BEGIN IMMEDIATE`` on SQLite to acquire writer reservation BEFORE revalidating
    all source transcripts, segments, comments, spam states, and topic links inside the
    commit transaction. Never holds write locks during model inference.
    """
    if session_factory is None:
        raise AlignmentPersistenceError(
            "save_comment_alignment_result requires a valid session_factory."
        )

    # Structural pre-checks before acquiring SQLite write lock
    matching_cfg = _matching_config_from_snapshot(
        {
            **result.configuration_snapshot,
            "alignment_algorithm_version": result.alignment_algorithm_version,
        }
    )
    _validate_result_structure_before_db(
        result,
        matching_config=matching_cfg,
        preprocessing_version=preprocessing_version,
        embedding_dimensions=embedding_dimensions,
    )

    def _attempt_save(owned: Session) -> PersistedAlignmentRecord:
        try:
            begin_immediate_sqlite_transaction(owned)
            record = _revalidate_and_persist_in_active_tx(
                owned,
                result=result,
                transcript_segment_fingerprint=transcript_segment_fingerprint,
                source_comment_snapshot_fingerprint=source_comment_snapshot_fingerprint,
                alignment_compatibility_fingerprint=alignment_compatibility_fingerprint,
                preprocessing_version=preprocessing_version,
                embedding_dimensions=embedding_dimensions,
                embedding_batch_size=embedding_batch_size,
                embedding_max_seq_length=embedding_max_seq_length,
                embedding_force_cpu=embedding_force_cpu,
                filter_spam=filter_spam,
                max_timestamp_hours=max_timestamp_hours,
                timestamp_duration_tolerance_seconds=timestamp_duration_tolerance_seconds,
                video_duration_seconds=video_duration_seconds,
                force_reprocess=force_reprocess,
                reused_decision_ids_by_comment_id=reused_decision_ids_by_comment_id,
                started_at=started_at,
                config_snapshot=config_snapshot,
                retire_pending_run_id=retire_pending_run_id,
            )
            owned.commit()
            return record
        except AlignmentBusyError:
            raise
        except (OperationalError, DBAPIError) as exc:
            if _session_dialect_name(owned) == "postgresql" and _is_postgres_transient_lock_error(exc):
                raise
            if _is_sqlite_lock_error(exc):
                raise AlignmentBusyError(
                    f"SQLite write contention prevented persisting alignment run: {exc}"
                ) from exc
            raise AlignmentPersistenceError(f"Alignment database write failed: {exc}") from exc
        except IntegrityError as exc:
            raise AlignmentPersistenceError(
                f"Alignment database constraint rejected persistence: {exc}"
            ) from exc
        except SQLAlchemyError as exc:
            raise AlignmentPersistenceError(f"Alignment database persistence failed: {exc}") from exc

    return _run_owned_tx_with_pg_retry(session_factory, _attempt_save)


def save_comment_alignment_result_in_session(
    db: Session,
    result: CommentAlignmentResult,
    *,
    transcript_segment_fingerprint: str,
    source_comment_snapshot_fingerprint: str,
    alignment_compatibility_fingerprint: str,
    preprocessing_version: str,
    embedding_dimensions: int,
    embedding_batch_size: int = 32,
    embedding_max_seq_length: int = 256,
    embedding_force_cpu: bool = True,
    filter_spam: bool = True,
    max_timestamp_hours: int = 24,
    timestamp_duration_tolerance_seconds: float = 2.0,
    video_duration_seconds: float | None = None,
    force_reprocess: bool = False,
    reused_decision_ids_by_comment_id: Mapping[int, int] | None = None,
    started_at: datetime | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
    retire_pending_run_id: int | None = None,
) -> PersistedAlignmentRecord:
    """Strict caller-owned persistence helper requiring an active physical outer transaction.

    Rejects dirty caller sessions (`DirtySessionError`) and refuses SQLite sessions without
    an established physical transaction (`raw_conn.in_transaction == True`). Never commits
    or rolls back the caller's outer transaction.
    """
    _assert_clean_caller_session(db)
    _assert_safe_enclosing_physical_transaction(db)
    with db.begin_nested():
        return _revalidate_and_persist_in_active_tx(
            db,
            result=result,
            transcript_segment_fingerprint=transcript_segment_fingerprint,
            source_comment_snapshot_fingerprint=source_comment_snapshot_fingerprint,
            alignment_compatibility_fingerprint=alignment_compatibility_fingerprint,
            preprocessing_version=preprocessing_version,
            embedding_dimensions=embedding_dimensions,
            embedding_batch_size=embedding_batch_size,
            embedding_max_seq_length=embedding_max_seq_length,
            embedding_force_cpu=embedding_force_cpu,
            filter_spam=filter_spam,
            max_timestamp_hours=max_timestamp_hours,
            timestamp_duration_tolerance_seconds=timestamp_duration_tolerance_seconds,
            video_duration_seconds=video_duration_seconds,
            force_reprocess=force_reprocess,
            reused_decision_ids_by_comment_id=reused_decision_ids_by_comment_id,
            started_at=started_at,
            config_snapshot=config_snapshot,
            retire_pending_run_id=retire_pending_run_id,
        )


# ---------------------------------------------------------------------------
# Stage 5: Transient PENDING Attempt Lifecycle & Stale Recovery Helpers
# ---------------------------------------------------------------------------


def create_pending_alignment_attempt(
    session_factory: Callable[[], Session],
    *,
    transcript_id: int,
    video_id: str,
    transcript_version: int,
    selection_mode: str,
    alignment_algorithm_version: str,
    preprocessing_version: str,
    embedding_model_name: str,
    embedding_model_revision: str,
    embedding_dimensions: int,
    alignment_compatibility_fingerprint: str,
    source_comment_snapshot_fingerprint: str = "",
    transcript_segment_fingerprint: str = "",
    topic_snapshot_fingerprint: str | None = None,
    force_reprocess: bool = False,
    started_at: datetime | None = None,
) -> int:
    """Create a transient PENDING attempt row in its own short-lived atomic tx."""
    now_utc = _utcnow()
    started = started_at or now_utc

    def _attempt_create(owned: Session) -> int:
        try:
            begin_immediate_sqlite_transaction(owned)
            acquire_alignment_write_lock(owned, transcript_id=int(transcript_id))
            row = CommentAlignmentRun(
                transcript_id=int(transcript_id),
                video_id_snapshot=str(video_id),
                transcript_version_snapshot=int(transcript_version),
                selection_mode=str(selection_mode),
                result_metadata_schema_version=RESULT_METADATA_SCHEMA_VERSION,
                status=CommentAlignmentRunStatus.PENDING,
                readiness_status="pending",
                semantic_status="pending",
                semantic_ready=False,
                timestamp_ready=False,
                is_degraded=True,
                cache_eligible=False,
                retry_recommended=True,
                force_reprocess=bool(force_reprocess),
                alignment_algorithm_version=str(alignment_algorithm_version),
                preprocessing_version=str(preprocessing_version),
                embedding_model_name=str(embedding_model_name),
                embedding_model_revision=str(embedding_model_revision),
                embedding_dimensions=int(embedding_dimensions),
                alignment_compatibility_fingerprint=str(alignment_compatibility_fingerprint),
                transcript_segment_fingerprint=str(transcript_segment_fingerprint),
                source_comment_snapshot_fingerprint=str(source_comment_snapshot_fingerprint),
                topic_attribution_status="pending",
                topic_attribution_fingerprint=topic_snapshot_fingerprint,
                total_comments=0,
                eligible_comments=0,
                matched_comments=0,
                unmatched_comments=0,
                excluded_comments=0,
                failed_comments=0,
                semantic_match_count=0,
                timestamp_match_count=0,
                timestamp_only_match_count=0,
                conflict_count=0,
                accepted_segment_match_count=0,
                reused_comment_count=0,
                newly_processed_comment_count=0,
                warnings_json="[]",
                configuration_snapshot_json="{}",
                error_message=None,
                started_at=started,
                completed_at=None,
                created_at=now_utc,
                updated_at=now_utc,
            )
            owned.add(row)
            owned.flush()
            run_id = int(row.id)
            owned.commit()
            return run_id
        except AlignmentBusyError:
            raise
        except (OperationalError, DBAPIError) as exc:
            if _session_dialect_name(owned) == "postgresql" and _is_postgres_transient_lock_error(exc):
                raise
            if _is_sqlite_lock_error(exc):
                raise AlignmentBusyError(
                    f"SQLite write contention prevented creating pending alignment attempt: {exc}"
                ) from exc
            raise AlignmentPersistenceError(f"Failed to create pending alignment attempt: {exc}") from exc
        except SQLAlchemyError as exc:
            raise AlignmentPersistenceError(f"Failed to create pending alignment attempt: {exc}") from exc

    return _run_owned_tx_with_pg_retry(session_factory, _attempt_create)


def mark_alignment_attempt_failed(
    session_factory: Callable[[], Session],
    run_id: int,
    *,
    error_message: str,
) -> bool:
    """Transition an existing PENDING attempt row to FAILED without touching completed runs."""
    now_utc = _utcnow()

    def _attempt_mark(owned: Session) -> bool:
        try:
            begin_immediate_sqlite_transaction(owned)
            acquire_alignment_write_lock(owned, alignment_run_id=int(run_id))
            row = owned.get(CommentAlignmentRun, int(run_id))
            if row is None or row.status != CommentAlignmentRunStatus.PENDING:
                owned.rollback()
                return False
            row.status = CommentAlignmentRunStatus.FAILED
            row.is_degraded = True
            row.cache_eligible = False
            row.retry_recommended = True
            row.error_message = str(error_message)[:500]
            row.completed_at = now_utc
            row.updated_at = now_utc
            owned.flush()
            owned.commit()
            return True
        except AlignmentBusyError:
            raise
        except (OperationalError, DBAPIError) as exc:
            if _session_dialect_name(owned) == "postgresql" and _is_postgres_transient_lock_error(exc):
                raise
            if _is_sqlite_lock_error(exc):
                raise AlignmentBusyError(
                    f"SQLite write contention prevented marking alignment attempt failed: {exc}"
                ) from exc
            raise AlignmentPersistenceError(f"Failed to mark alignment attempt failed: {exc}") from exc
        except SQLAlchemyError as exc:
            raise AlignmentPersistenceError(f"Failed to mark alignment attempt failed: {exc}") from exc

    return _run_owned_tx_with_pg_retry(session_factory, _attempt_mark)


def recover_stale_pending_alignment_runs(
    session_factory: Callable[[], Session],
    *,
    transcript_id: int,
    stale_after_seconds: float,
    active_attempt_ids: Sequence[int] | AbstractSet[int] = (),
) -> list[int]:
    """Mark stale unowned PENDING alignment attempts as FAILED, preserving completed snapshots."""
    now_utc = _utcnow()
    cutoff = now_utc - timedelta(seconds=max(0.0, float(stale_after_seconds)))
    active_ids = {int(x) for x in active_attempt_ids}

    def _attempt_recover(owned: Session) -> list[int]:
        try:
            begin_immediate_sqlite_transaction(owned)
            is_pg = _session_dialect_name(owned) == "postgresql"
            if is_pg:
                acquire_alignment_write_lock(owned, transcript_id=int(transcript_id))
            stmt = select(CommentAlignmentRun).where(
                CommentAlignmentRun.transcript_id == int(transcript_id),
                CommentAlignmentRun.status == CommentAlignmentRunStatus.PENDING,
            )
            if is_pg:
                stmt = stmt.with_for_update()
            rows = list(owned.scalars(stmt).all())
            recovered_ids: list[int] = []
            for row in rows:
                if int(row.id) in active_ids:
                    continue
                ref_ts = row.updated_at or row.created_at or row.started_at
                if ref_ts is not None:
                    if ref_ts.tzinfo is None:
                        ref_ts = ref_ts.replace(tzinfo=timezone.utc)
                    if ref_ts > cutoff:
                        continue
                row.status = CommentAlignmentRunStatus.FAILED
                row.is_degraded = True
                row.cache_eligible = False
                row.retry_recommended = True
                row.error_message = "Recovered stale interrupted pending alignment attempt."
                row.completed_at = now_utc
                row.updated_at = now_utc
                recovered_ids.append(int(row.id))

            if recovered_ids:
                owned.flush()
                owned.commit()
            else:
                owned.rollback()
            return recovered_ids
        except AlignmentBusyError:
            raise
        except (OperationalError, DBAPIError) as exc:
            if _session_dialect_name(owned) == "postgresql" and _is_postgres_transient_lock_error(exc):
                raise
            if _is_sqlite_lock_error(exc):
                raise AlignmentBusyError(
                    f"SQLite write contention prevented recovering stale pending runs: {exc}"
                ) from exc
            raise AlignmentPersistenceError(f"Failed to recover stale pending alignment runs: {exc}") from exc
        except SQLAlchemyError as exc:
            raise AlignmentPersistenceError(f"Failed to recover stale pending alignment runs: {exc}") from exc

    return _run_owned_tx_with_pg_retry(session_factory, _attempt_recover)


# ---------------------------------------------------------------------------
# Stage 6: Read-Only Paginated Decision & Run Retrieval Helpers
# ---------------------------------------------------------------------------


def get_latest_pending_alignment_run(
    db: Session,
    transcript_id: int,
) -> CommentAlignmentRun | None:
    """Return the latest PENDING alignment run row for *transcript_id*, if any."""
    return db.execute(
        select(CommentAlignmentRun)
        .where(
            CommentAlignmentRun.transcript_id == int(transcript_id),
            CommentAlignmentRun.status == CommentAlignmentRunStatus.PENDING,
        )
        .order_by(CommentAlignmentRun.id.desc())
        .limit(1)
    ).scalar_one_or_none()


def list_alignment_runs_paginated(
    db: Session,
    *,
    transcript_id: int,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[CommentAlignmentRun], int]:
    """Return a bounded page of historical alignment runs (newest first) and total count."""
    safe_limit = max(1, min(100, int(limit)))
    safe_offset = max(0, int(offset))
    total = int(
        db.execute(
            select(func.count(CommentAlignmentRun.id)).where(
                CommentAlignmentRun.transcript_id == int(transcript_id)
            )
        ).scalar_one()
        or 0
    )
    if total == 0 or safe_offset >= total:
        return [], total
    rows = list(
        db.execute(
            select(CommentAlignmentRun)
            .where(CommentAlignmentRun.transcript_id == int(transcript_id))
            .order_by(CommentAlignmentRun.id.desc())
            .offset(safe_offset)
            .limit(safe_limit)
        )
        .scalars()
        .all()
    )
    return rows, total


#: Server-side ceiling for one page of decisions. The matches endpoint's own
#: ``le=`` is derived from this (app/api/comment_alignment.py), so the two cannot
#: drift apart again: this function used to cap at 100 while the route accepted
#: 500, which silently truncated a 197-decision run to 100 rows.
MAX_DECISIONS_PAGE_SIZE = 500


def get_alignment_decisions_page(
    db: Session,
    *,
    alignment_run_id: int,
    limit: int = 50,
    offset: int = 0,
    outcome_status: str | None = None,
    alignment_source: str | None = None,
    spam_status: str | None = None,
    sort_by: str = "decision_id",
    sort_order: str = "asc",
) -> tuple[list[tuple[CommentAlignmentDecision, Comment]], int]:
    """Return a bounded, N+1-free page of (decision, current_comment) pairs and filtered total.

    Only loads ``segment_matches`` for the decisions on the requested page (never full-run).
    """
    safe_limit = max(1, min(MAX_DECISIONS_PAGE_SIZE, int(limit)))
    safe_offset = max(0, int(offset))

    filters = [CommentAlignmentDecision.alignment_run_id == int(alignment_run_id)]
    if outcome_status:
        filters.append(CommentAlignmentDecision.outcome_status == str(outcome_status))
    if alignment_source:
        if str(alignment_source) == AlignmentSource.UNMATCHED.value:
            filters.append(CommentAlignmentDecision.is_matched.is_(False))
        else:
            filters.append(
                CommentAlignmentDecision.segment_matches.any(
                    CommentAlignmentSegmentMatch.alignment_source
                    == AlignmentSource(alignment_source)
                )
            )
    if spam_status:
        filters.append(CommentAlignmentDecision.spam_status == str(spam_status))

    total = int(
        db.execute(
            select(func.count(CommentAlignmentDecision.id)).where(*filters)
        ).scalar_one()
        or 0
    )
    if total == 0 or safe_offset >= total:
        return [], total

    desc_order = str(sort_order).lower() == "desc"
    if sort_by == "comment_id":
        primary_col = CommentAlignmentDecision.comment_id
        order_exprs = [
            primary_col.desc() if desc_order else primary_col.asc(),
            CommentAlignmentDecision.id.asc(),
        ]
        id_stmt = (
            select(CommentAlignmentDecision.id)
            .where(*filters)
            .order_by(*order_exprs)
            .offset(safe_offset)
            .limit(safe_limit)
        )
    elif sort_by == "like_count":
        order_exprs = [
            Comment.like_count.desc() if desc_order else Comment.like_count.asc(),
            CommentAlignmentDecision.id.asc(),
        ]
        id_stmt = (
            select(CommentAlignmentDecision.id)
            .join(Comment, Comment.id == CommentAlignmentDecision.comment_id)
            .where(*filters)
            .order_by(*order_exprs)
            .offset(safe_offset)
            .limit(safe_limit)
        )
    elif sort_by == "similarity":
        top_sim_subq = (
            select(func.max(CommentAlignmentSegmentMatch.similarity_score))
            .where(CommentAlignmentSegmentMatch.decision_id == CommentAlignmentDecision.id)
            .correlate(CommentAlignmentDecision)
            .scalar_subquery()
        )
        order_exprs = [
            top_sim_subq.desc().nullslast() if desc_order else top_sim_subq.asc().nullslast(),
            CommentAlignmentDecision.id.asc(),
        ]
        id_stmt = (
            select(CommentAlignmentDecision.id)
            .where(*filters)
            .order_by(*order_exprs)
            .offset(safe_offset)
            .limit(safe_limit)
        )
    else:
        order_exprs = [
            CommentAlignmentDecision.id.desc() if desc_order else CommentAlignmentDecision.id.asc()
        ]
        id_stmt = (
            select(CommentAlignmentDecision.id)
            .where(*filters)
            .order_by(*order_exprs)
            .offset(safe_offset)
            .limit(safe_limit)
        )

    page_ids = [int(x) for x in db.execute(id_stmt).scalars().all()]
    if not page_ids:
        return [], total

    rows = db.execute(
        select(CommentAlignmentDecision, Comment)
        .join(Comment, Comment.id == CommentAlignmentDecision.comment_id)
        .options(selectinload(CommentAlignmentDecision.segment_matches))
        .where(CommentAlignmentDecision.id.in_(page_ids))
    ).all()

    by_id = {int(dec.id): (dec, comment) for dec, comment in rows}
    ordered = [by_id[did] for did in page_ids if did in by_id]
    return ordered, total


def get_alignment_decision_for_comment(
    db: Session,
    *,
    alignment_run_id: int,
    comment_id: int,
) -> tuple[CommentAlignmentDecision, Comment] | None:
    """Return a single persisted decision (with segment_matches) and current Comment row."""
    row = db.execute(
        select(CommentAlignmentDecision, Comment)
        .join(Comment, Comment.id == CommentAlignmentDecision.comment_id)
        .options(selectinload(CommentAlignmentDecision.segment_matches))
        .where(
            CommentAlignmentDecision.alignment_run_id == int(alignment_run_id),
            CommentAlignmentDecision.comment_id == int(comment_id),
        )
        .limit(1)
    ).first()
    if row is None:
        return None
    return row[0], row[1]
