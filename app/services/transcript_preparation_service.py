"""One shared way to prepare a video's transcript.

Analyze, Discover's Get summary and the manual "Fetch YouTube captions" button
all go through :func:`prepare_transcript`, so between them they:

* return a transcript that is already saved at once, with no lock and no
  external call at all;
* otherwise take **one lock per video**, so two callers arriving together cost
  one paid call rather than two, and the second gets the first one's transcript;
* remember a refusal in the existing TTL cache table, so a video that has no
  captions is not asked about again for a week, and a network failure or
  exhausted credits is not retried for ten minutes.

The lock is per process, which is what this deployment is documented to be (see
the single-process note in the README). No database connection is held while
waiting for it.
"""
from __future__ import annotations

import json
import logging
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterator
from weakref import WeakKeyDictionary

from sqlalchemy import Engine, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.database import repository
from app.database.connection import SessionLocal, engine as default_engine
from app.models.database_models import Transcript, YouTubeSearchCache
from app.services.caption_service import (
    CaptionAcquisitionOutcome,
    YouTubeCaptionService,
)
from app.services.transcript_service import COMMENT_ONLY_CONFIRMATION_PROMPT

logger = logging.getLogger(__name__)

# How long a refusal is remembered. A confirmed "this video has no captions" is
# a fact about the video, so it keeps for a week; a network error, a block or
# exhausted credits is about this machine or this key right now, so it keeps
# only for minutes.
NO_CAPTIONS_MEMORY_SECONDS = 7 * 24 * 60 * 60
TEMPORARY_FAILURE_MEMORY_SECONDS = 10 * 60

FAILURE_MEMORY_CACHE_KIND = "transcript_block"

# Outcomes worth remembering. Everything else -- an unconfigured key, a missing
# OAuth token, a disabled provider -- is a server configuration matter that is
# fixed by changing the server, not by waiting, so it is never remembered.
_DURABLE_FAILURE_STATUSES = frozenset(
    {"no_captions", "english_captions_unavailable"}
)
_TEMPORARY_FAILURE_STATUSES = frozenset({"blocked", "failed"})

TRANSCRIPT_STATE_READY = "ready"
TRANSCRIPT_STATE_PREPARING = "preparing"
TRANSCRIPT_STATE_UNAVAILABLE = "unavailable"
TRANSCRIPT_STATE_NONE = "none"


# ---------------------------------------------------------------------------
# One lock per video
# ---------------------------------------------------------------------------


class _PerVideoGuard:
    """Reference-counted mutex table keyed by video id, for this process only."""

    def __init__(self) -> None:
        self._table_lock = threading.Lock()
        self._entries: dict[str, list] = {}  # video_id -> [Lock, ref_count]

    @contextmanager
    def acquire(self, video_id: str, *, timeout: float | None = None) -> Iterator[bool]:
        with self._table_lock:
            entry = self._entries.get(video_id)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._entries[video_id] = entry
            entry[1] += 1
            lock: threading.Lock = entry[0]

        acquired = False
        try:
            if timeout is not None:
                acquired = lock.acquire(timeout=max(0.0, float(timeout)))
            else:
                acquired = lock.acquire()
            yield acquired
        finally:
            # Always released, including after an error inside the block.
            if acquired:
                lock.release()
            with self._table_lock:
                current = self._entries.get(video_id)
                if current is not None:
                    current[1] -= 1
                    if current[1] <= 0:
                        self._entries.pop(video_id, None)

    def is_active(self, video_id: str) -> bool:
        with self._table_lock:
            entry = self._entries.get(video_id)
            return bool(entry is not None and entry[0].locked())


_GUARD = _PerVideoGuard()

_threads_lock = threading.Lock()
_threads: dict[str, threading.Thread] = {}


def is_preparing(video_id: str) -> bool:
    """True while this process holds the preparation lock for ``video_id``."""
    return _GUARD.is_active(video_id)


@contextmanager
def hold_for_testing(video_id: str) -> Iterator[None]:
    """Hold the per-video lock, so "preparing" can be observed. For tests only."""
    with _GUARD.acquire(video_id) as acquired:
        assert acquired
        yield


def wait_for_transcript_preparation(timeout: float = 10.0) -> None:
    """Join the background preparation threads. For tests only."""
    with _threads_lock:
        threads = list(_threads.values())
    for thread in threads:
        thread.join(timeout=timeout)


def reset_transcript_preparation_for_testing() -> None:
    with _threads_lock:
        _threads.clear()


# ---------------------------------------------------------------------------
# Remembering a refusal, in the existing TTL cache table
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def failure_memory_key(video_id: str) -> str:
    return f"transcript_block:v1:{video_id}"


def read_failure_memory(db: Session, video_id: str) -> dict | None:
    """The remembered refusal for this video, or None when there is none left."""
    row = db.execute(
        select(YouTubeSearchCache).where(
            YouTubeSearchCache.cache_key == failure_memory_key(video_id)
        )
    ).scalar_one_or_none()
    if row is None or row.expires_at is None or row.expires_at <= _utcnow():
        return None
    try:
        payload = json.loads(row.results_json)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def remember_failure(db: Session, video_id: str, outcome) -> bool:
    """Remember a refusal so the next caller makes no external call.

    Returns True when something was written. Only the outcome word, the reader's
    own message and the captions_exist flag are stored -- never a key or a URL.
    """
    status = getattr(outcome, "outcome_status", "") or ""
    if status in _DURABLE_FAILURE_STATUSES:
        ttl = NO_CAPTIONS_MEMORY_SECONDS
    elif status in _TEMPORARY_FAILURE_STATUSES:
        ttl = TEMPORARY_FAILURE_MEMORY_SECONDS
    else:
        return False

    now = _utcnow()
    payload = json.dumps(
        {
            "video_id": video_id,
            "outcome_status": status,
            "message": getattr(outcome, "message", "") or "",
            "captions_exist": getattr(outcome, "captions_exist", None),
        },
        ensure_ascii=False,
    )
    key = failure_memory_key(video_id)
    existing = db.execute(
        select(YouTubeSearchCache).where(YouTubeSearchCache.cache_key == key)
    ).scalar_one_or_none()
    if existing is None:
        try:
            with db.begin_nested():
                db.add(
                    YouTubeSearchCache(
                        cache_key=key,
                        cache_kind=FAILURE_MEMORY_CACHE_KIND,
                        results_json=payload,
                        fetched_at=now,
                        expires_at=now + timedelta(seconds=ttl),
                    )
                )
                db.flush()
            db.commit()
            return True
        except IntegrityError:
            existing = db.execute(
                select(YouTubeSearchCache).where(YouTubeSearchCache.cache_key == key)
            ).scalar_one_or_none()
            if existing is None:
                db.rollback()
                return False

    existing.cache_kind = FAILURE_MEMORY_CACHE_KIND
    existing.results_json = payload
    existing.fetched_at = now
    existing.expires_at = now + timedelta(seconds=ttl)
    db.commit()
    return True


def forget_failure(db: Session, video_id: str) -> None:
    """Drop the remembered refusal once a transcript has actually been saved."""
    row = db.execute(
        select(YouTubeSearchCache).where(
            YouTubeSearchCache.cache_key == failure_memory_key(video_id)
        )
    ).scalar_one_or_none()
    if row is None:
        return
    db.delete(row)
    db.commit()


def _remembered_outcome(payload: dict) -> CaptionAcquisitionOutcome:
    return CaptionAcquisitionOutcome(
        outcome_status=str(payload.get("outcome_status") or "failed"),
        message=str(payload.get("message") or "No transcript is available for this video."),
        transcript=None,
        provider_used=None,
        captions_exist=payload.get("captions_exist"),
        confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
    )


# ---------------------------------------------------------------------------
# Preparing a transcript
# ---------------------------------------------------------------------------


_BIND_FACTORIES_LOCK = threading.Lock()
_BIND_SESSION_FACTORIES: WeakKeyDictionary = WeakKeyDictionary()


def session_factory_for_db(db: Session) -> Callable[[], Session]:
    """A session factory on the same engine as ``db``.

    The background thread must not borrow the request's session, which is closed
    as soon as the response goes out, but it must use the same database -- which
    in tests is a per-test engine rather than the app's own.
    """
    bind = db.get_bind()
    if isinstance(bind, Engine):
        if bind is default_engine:
            return SessionLocal
        with _BIND_FACTORIES_LOCK:
            factory = _BIND_SESSION_FACTORIES.get(bind)
            if factory is None:
                # expire_on_commit=False matches SessionLocal, so a transcript
                # handed back to a caller stays readable after its session closes.
                factory = sessionmaker(
                    bind=bind,
                    autoflush=False,
                    autocommit=False,
                    expire_on_commit=False,
                    future=True,
                )
                _BIND_SESSION_FACTORIES[bind] = factory
            return factory
    return SessionLocal


def build_caption_service(settings: Settings) -> YouTubeCaptionService:
    return YouTubeCaptionService(
        oauth_token_file=settings.youtube_oauth_token_file,
        enable_transcript_api=settings.enable_youtube_transcript_api,
        transcript_api_languages=settings.youtube_transcript_languages,
        transcript_api_timeout=settings.youtube_transcript_timeout_seconds,
        transcriptapi_key=settings.transcript_api_key,
        transcriptapi_base_url=settings.transcript_api_base,
        transcriptapi_timeout=settings.transcript_api_timeout_seconds,
        max_segment_seconds=settings.transcript_segment_max_seconds,
        max_segment_chars=settings.transcript_segment_max_chars,
    )


def _saved_transcript(db: Session, video_id: str) -> Transcript | None:
    """The transcript this video currently resolves to, or None."""
    video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        return None
    # Propagates InvalidTranscriptSelectionError for a broken manual pin, exactly
    # as acquire_captions already does, so the API still answers 409.
    return repository.resolve_selected_transcript(db, video.id)


def _newest_transcript_id(db: Session, video_id: str) -> int:
    """The highest transcript id this video has, or 0. A "nothing newer" marker."""
    video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        return 0
    newest = db.execute(
        select(func.max(Transcript.id)).where(Transcript.video_id == video.id)
    ).scalar()
    return int(newest or 0)


def _keep_loaded(db: Session, transcript: Transcript | None) -> None:
    """Load a freshly saved transcript's columns before its session closes.

    The save commits, and a session left on SQLAlchemy's default
    ``expire_on_commit=True`` expires the instance, so a caller reading
    ``outcome.transcript.id`` afterwards would get a DetachedInstanceError.
    """
    if transcript is None:
        return
    try:
        db.refresh(transcript)
        db.expunge(transcript)
    except Exception as exc:  # noqa: BLE001 - a row from elsewhere is left alone
        logger.debug(
            "Could not pre-load the prepared transcript (%s); leaving it as it is.",
            type(exc).__name__,
        )


def _reuse_outcome(transcript: Transcript) -> CaptionAcquisitionOutcome:
    return CaptionAcquisitionOutcome(
        outcome_status="available",
        message=f"Reused existing selected transcript (version {transcript.version_number}).",
        transcript=transcript,
        provider_used="existing_database",
        captions_exist=True,
        confirmation_prompt=None,
    )


def prepare_transcript(
    video_id: str,
    *,
    session_factory: Callable[[], Session] = SessionLocal,
    settings: Settings | None = None,
    caption_service: YouTubeCaptionService | None = None,
    preferred_language: str | None = "en",
    force_refresh: bool = False,
) -> CaptionAcquisitionOutcome:
    """Prepare this video's transcript, at most one paid call per attempt.

    Shared by Analyze, Discover's Get summary and the manual captions button, so
    that between them they never pay twice for the same episode.
    """
    cfg = settings or get_settings()

    # (a) Already saved: straight back, with no lock and no external call.
    if not force_refresh:
        with session_factory() as db:
            existing = _saved_transcript(db, video_id)
            if existing is not None:
                return _reuse_outcome(existing)

    # (b) One lock per video. The session above is closed first, so no database
    #     connection is held while waiting here.
    with _GUARD.acquire(video_id) as acquired:
        if not acquired:  # pragma: no cover - only reachable with a timeout set
            raise RuntimeError(f"Could not take the transcript lock for '{video_id}'.")

        if not force_refresh:
            # Another caller may have saved it while this one waited.
            with session_factory() as db:
                existing = _saved_transcript(db, video_id)
                if existing is not None:
                    return _reuse_outcome(existing)
                remembered = read_failure_memory(db, video_id)
            if remembered is not None:
                logger.info(
                    "Transcript preparation for %s skipped: a %s result is still "
                    "remembered, so no external call was made.",
                    video_id,
                    remembered.get("outcome_status"),
                )
                return _remembered_outcome(remembered)

        # (d) The save step re-reads the database, so a transcript that arrives
        #     while the fetch is in flight -- an upload, say -- is kept instead of
        #     being superseded. Only something *newer* than this marker counts, so
        #     an explicit force refresh still saves its new version as asked.
        with session_factory() as db:
            baseline_transcript_id = _newest_transcript_id(db, video_id)

        def _arrived_during_the_fetch(db: Session, vid: str) -> Transcript | None:
            existing = _saved_transcript(db, vid)
            if existing is None or int(existing.id) <= baseline_transcript_id:
                return None
            return existing

        service = caption_service or build_caption_service(cfg)
        set_reuse_check = getattr(service, "set_reuse_check", None)
        if set_reuse_check is not None:
            set_reuse_check(_arrived_during_the_fetch)

        # (c) The existing order: official captions, the free provider, then
        #     TranscriptAPI.com once. force_refresh=True inward because the
        #     database has already been checked twice above -- it also means this
        #     session issues no query, and so holds no connection, until the save.
        with session_factory() as db:
            outcome = service.acquire_captions(
                db,
                video_id,
                preferred_language=preferred_language,
                force_refresh=True,
            )
            _keep_loaded(db, outcome.transcript)

        with session_factory() as db:
            if outcome.outcome_status == "available":
                forget_failure(db, video_id)
            else:
                remember_failure(db, video_id, outcome)

        return outcome


def start_background_transcript_preparation(
    video_id: str,
    *,
    session_factory: Callable[[], Session] = SessionLocal,
    settings: Settings | None = None,
    caption_service: YouTubeCaptionService | None = None,
) -> bool:
    """Prepare the transcript on its own daemon thread, next to the analysis.

    Its own thread rather than a FastAPI background task, because those run one
    after another and would make a slow fetch delay the comment pipeline. Every
    failure is logged and swallowed: the analysis and its response time are never
    affected by it.
    """
    if is_preparing(video_id):
        return False

    def _work() -> None:
        try:
            outcome = prepare_transcript(
                video_id,
                session_factory=session_factory,
                settings=settings,
                caption_service=caption_service,
            )
            logger.info(
                "Background transcript preparation for %s finished: %s (%s).",
                video_id,
                outcome.outcome_status,
                outcome.provider_used or "no provider",
            )
        except Exception as exc:  # noqa: BLE001 - never reaches the analysis
            # Type and video id only: no key, no URL, no caption text.
            logger.warning(
                "Background transcript preparation for %s failed (%s); the comment "
                "analysis is unaffected.",
                video_id,
                type(exc).__name__,
            )
        finally:
            with _threads_lock:
                if _threads.get(video_id) is threading.current_thread():
                    _threads.pop(video_id, None)

    thread = threading.Thread(
        target=_work, name=f"transcript-prep-{video_id}", daemon=True
    )
    with _threads_lock:
        _threads[video_id] = thread
    thread.start()
    return True


def describe_transcript_state(
    db: Session, video_id: str, *, has_transcript: bool
) -> str:
    """"ready", "preparing", "unavailable" or "none". Reads only -- never fetches."""
    if has_transcript:
        return TRANSCRIPT_STATE_READY
    if is_preparing(video_id):
        return TRANSCRIPT_STATE_PREPARING
    if read_failure_memory(db, video_id) is not None:
        return TRANSCRIPT_STATE_UNAVAILABLE
    return TRANSCRIPT_STATE_NONE
