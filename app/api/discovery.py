"""FastAPI routes for the Pod Discovery & Whole-Video AI Summary portal.

Mounted at `/discovery/*` so both guest visitors (browser-session interests)
and signed-in users (persistent SQLite interests and bookmarks) can browse live
YouTube podcasts without bypassing the `/api/*` creator-workspace gate.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from threading import Lock
from typing import Callable, Iterator, Optional
from weakref import WeakKeyDictionary

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.auth import get_current_user, get_optional_user, require_approved_user
from app.config import Settings
from app.core.redaction import scrub_provider_names
from app.core.exceptions import (
    PodLensError,
    VideoNotFoundError,
    YouTubeApiError,
    YouTubeApiNotConfiguredError,
)
from app.database.connection import SessionLocal, engine as default_engine, get_db
from app.models.database_models import User
from app.services.discovery_service import (
    DISCOVERY_TOPICS,
    DescriptionTimestamp,
    DiscoveryFeedResult,
    DiscoverySearchResult,
    DiscoveryVideoCard,
    DiscoveryVideoDetailResult,
    DiscoveryWholeVideoSummary,
    delete_user_bookmark,
    get_discovery_feed,
    get_discovery_video_detail,
    get_existing_whole_video_summary,
    get_user_interests,
    list_user_bookmarks,
    normalize_interest_tags,
    replace_user_interests,
    search_discovery_videos,
    upsert_user_bookmark,
)
from app.services.discovery_summary_service import (
    DiscoveryBusyError,
    DiscoverySummaryJob,
    clean_topic_label,
    clean_topic_text,
    get_discovery_job_manager,
    get_topics_status,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/discovery", tags=["Podcast Discovery"])

_BIND_FACTORIES_LOCK = Lock()
_BIND_SESSION_FACTORIES: WeakKeyDictionary[Engine, sessionmaker] = WeakKeyDictionary()


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class DiscoveryTopicOut(BaseModel):
    id: str
    label: str
    description: str


class DiscoveryUserStateOut(BaseModel):
    authenticated: bool
    name: Optional[str] = None
    email: Optional[str] = None
    is_approved: bool = False
    saved_interests: list[str] = Field(default_factory=list)


class DiscoveryTopicsResponse(BaseModel):
    topics: list[DiscoveryTopicOut]
    user: DiscoveryUserStateOut


class DescriptionTimestampOut(BaseModel):
    seconds: int
    formatted_time: str
    label: str


class DiscoveryVideoCardOut(BaseModel):
    video_id: str
    title: str
    channel_title: Optional[str] = None
    channel_id: Optional[str] = None
    description: Optional[str] = None
    published_at: Optional[str] = None
    thumbnail_url: Optional[str] = None
    view_count: Optional[int] = None
    like_count: Optional[int] = None
    comment_count: Optional[int] = None
    duration_seconds: Optional[int] = None
    timestamp_count: int = 0
    has_description_timestamps: bool = False
    has_cached_summary: bool = False
    matched_interests: list[str] = Field(default_factory=list)
    youtube_url: str


class DiscoveryFeedResponse(BaseModel):
    videos: list[DiscoveryVideoCardOut]
    active_interests: list[str]
    from_cache: bool
    quota_fallback_used: bool = False
    notice: Optional[str] = None
    # How many cards the page shows before "See more". The rest are already in
    # `videos`, so revealing them costs no further request.
    visible_count: int = 8
    # "fresh", "stale" (an older list while a new one is built) or "building"
    # (nothing saved yet; the page asks again in a moment).
    state: str = "fresh"
    # The topics worth offering: those with enough saved episodes behind them.
    available_interests: list[str] = Field(default_factory=list)


class DiscoverySearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=120)
    interests: list[str] = Field(default_factory=list, max_length=10)


class DiscoverySearchResponse(BaseModel):
    query: str
    videos: list[DiscoveryVideoCardOut]
    from_cache: bool
    quota_fallback_used: bool = False
    notice: Optional[str] = None


class DiscoveryTopicSpanOut(BaseModel):
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    segment_count: int


class DiscoveryTopicSummaryOut(BaseModel):
    id: int
    label: str
    keywords: list[str] = Field(default_factory=list)
    summary: Optional[str] = None
    segment_count: int = 0
    spans: list[DiscoveryTopicSpanOut] = Field(default_factory=list)


class DiscoveryWholeVideoSummaryOut(BaseModel):
    video_id: str
    transcript_id: Optional[int] = None
    transcript_version: int = 0
    transcript_source: str
    timestamp_available: bool
    executive_summary: str
    detailed_summary: str
    key_takeaways: list[str] = Field(default_factory=list)
    topics: list[DiscoveryTopicSummaryOut] = Field(default_factory=list)
    # "ready" once topics are stored, "pending" while the background step is
    # still running, "failed" when it gave up, "none" when there is nothing to
    # wait for. The page uses it to decide whether to keep looking.
    topics_status: str = "ready"
    # No `model_used`/provider field: which vendor or model produced the summary
    # is a server-side detail (kept in the log and in the database) and the UI
    # has no use for it, so it does not travel to the browser at all.
    generated_at: Optional[str] = None
    cached: bool = True
    summary_mode: str = "full_transcript"
    fallback_reason: Optional[str] = None


class DiscoveryVideoDetailResponse(BaseModel):
    video: DiscoveryVideoCardOut
    embed_url: str
    timestamps: list[DescriptionTimestampOut]
    summary_status: str
    summary: Optional[DiscoveryWholeVideoSummaryOut] = None
    active_job_id: Optional[str] = None
    bookmarked: bool = False
    from_cache: bool = False


class DiscoverySummarizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force_reprocess: bool = False


class DiscoveryJobResponse(BaseModel):
    job_id: str
    video_id: str
    status: str
    stage: str
    cached: bool = False
    error_message: Optional[str] = None
    summary: Optional[DiscoveryWholeVideoSummaryOut] = None


class DiscoveryVideoTopicsResponse(BaseModel):
    video_id: str
    status: str
    topics: list[DiscoveryTopicSummaryOut] = Field(default_factory=list)


class DiscoveryInterestsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    interests: list[str] = Field(default_factory=list, max_length=20)


class DiscoveryInterestsResponse(BaseModel):
    interests: list[str]


class DiscoveryBookmarkCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: str = Field(..., min_length=11, max_length=32)
    title: Optional[str] = Field(default=None, max_length=512)
    channel_title: Optional[str] = Field(default=None, max_length=256)
    thumbnail_url: Optional[str] = Field(default=None, max_length=512)


class DiscoveryBookmarkOut(BaseModel):
    video_id: str
    title: Optional[str] = None
    channel_title: Optional[str] = None
    thumbnail_url: Optional[str] = None
    created_at: Optional[str] = None


class DiscoveryBookmarksResponse(BaseModel):
    bookmarks: list[DiscoveryBookmarkOut]


# ---------------------------------------------------------------------------
# Helpers & Serializers
# ---------------------------------------------------------------------------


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


@contextmanager
def _discovery_error_guard() -> Iterator[None]:
    try:
        yield
    except HTTPException:
        raise
    except VideoNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except YouTubeApiNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except YouTubeApiError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except DiscoveryBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except PodLensError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected discovery API error: %s", exc)
        raise HTTPException(
            status_code=500, detail="Internal error handling discovery request."
        ) from exc


def _card_out(c: DiscoveryVideoCard) -> DiscoveryVideoCardOut:
    return DiscoveryVideoCardOut(
        video_id=c.video_id,
        title=c.title,
        channel_title=c.channel_title,
        channel_id=c.channel_id,
        description=c.description,
        published_at=c.published_at,
        thumbnail_url=c.thumbnail_url,
        view_count=c.view_count,
        like_count=c.like_count,
        comment_count=c.comment_count,
        duration_seconds=c.duration_seconds,
        timestamp_count=c.timestamp_count,
        has_description_timestamps=c.has_description_timestamps,
        has_cached_summary=c.has_cached_summary,
        matched_interests=list(c.matched_interests),
        youtube_url=c.youtube_url,
    )


def _ts_out(t: DescriptionTimestamp) -> DescriptionTimestampOut:
    return DescriptionTimestampOut(
        seconds=t.seconds,
        formatted_time=t.formatted_time,
        label=t.label,
    )


def _topics_status_for(s: DiscoveryWholeVideoSummary) -> str:
    """Whether this video's topics are in, still coming, or not coming at all."""
    if s.topics:
        return "ready"
    if getattr(s, "summary_mode", "full_transcript") == "metadata_fallback":
        return "none"
    return get_topics_status(s.video_id) or "none"


def _summary_out(s: DiscoveryWholeVideoSummary | None) -> DiscoveryWholeVideoSummaryOut | None:
    if s is None:
        return None
    return DiscoveryWholeVideoSummaryOut(
        video_id=s.video_id,
        transcript_id=s.transcript_id,
        transcript_version=s.transcript_version,
        transcript_source=s.transcript_source,
        timestamp_available=s.timestamp_available,
        executive_summary=s.executive_summary,
        detailed_summary=s.detailed_summary,
        key_takeaways=list(s.key_takeaways),
        # Display only: the stored label and excerpt are untouched, what leaves
        # here is the tidied version the card shows.
        topics=[
            DiscoveryTopicSummaryOut(
                id=t.id,
                label=clean_topic_label(t.label),
                keywords=list(t.keywords),
                # Already one whole sentence chosen for this card, or nothing.
                summary=clean_topic_text(t.summary) if t.summary else None,
                segment_count=t.segment_count,
                spans=[DiscoveryTopicSpanOut(**sp) for sp in t.spans],
            )
            for t in s.topics
        ],
        topics_status=_topics_status_for(s),
        generated_at=s.generated_at,
        cached=s.cached,
        summary_mode=getattr(s, "summary_mode", "full_transcript"),
        fallback_reason=getattr(s, "fallback_reason", None),
    )


def _job_out(job: DiscoverySummaryJob) -> DiscoveryJobResponse:
    return DiscoveryJobResponse(
        job_id=job.job_id,
        video_id=job.video_id,
        status=job.status,
        stage=job.stage,
        cached=job.cached,
        error_message=scrub_provider_names(job.error_message),
        summary=_summary_out(job.result),
    )


# ---------------------------------------------------------------------------
# Public / Hybrid Discovery Endpoints
# ---------------------------------------------------------------------------


@router.get("/topics", response_model=DiscoveryTopicsResponse)
def list_discovery_topics(
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
):
    saved = get_user_interests(db, user.id) if user is not None else []
    return DiscoveryTopicsResponse(
        topics=[
            DiscoveryTopicOut(id=t.id, label=t.label, description=t.description)
            for t in DISCOVERY_TOPICS
        ],
        user=DiscoveryUserStateOut(
            authenticated=user is not None,
            name=user.name if user is not None else None,
            email=user.email if user is not None else None,
            is_approved=bool(user.is_approved) if user is not None else False,
            saved_interests=saved,
        ),
    )


@router.get("/feed", response_model=DiscoveryFeedResponse)
def discovery_feed(
    interests: Optional[str] = Query(
        default=None,
        description="Comma-separated interest tags (used by guests; signed-in users default to saved DB interests).",
    ),
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
):
    with _discovery_error_guard():
        settings = _get_effective_settings()
        if interests is not None:
            requested_tags = [p for p in interests.split(",") if p.strip()]
        elif user is not None:
            requested_tags = get_user_interests(db, user.id)
        else:
            requested_tags = []

        result: DiscoveryFeedResult = get_discovery_feed(
            db, interests=requested_tags, settings=settings
        )
        return DiscoveryFeedResponse(
            videos=[_card_out(v) for v in result.videos],
            active_interests=result.active_interests,
            from_cache=result.from_cache,
            quota_fallback_used=result.quota_fallback_used,
            notice=result.notice,
            visible_count=result.visible_count,
            state=result.state,
            available_interests=result.available_interests,
        )


@router.post("/search", response_model=DiscoverySearchResponse)
def discovery_search(
    payload: DiscoverySearchRequest,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
):
    with _discovery_error_guard():
        settings = _get_effective_settings()
        interest_tags = (
            normalize_interest_tags(payload.interests)
            if payload.interests
            else (get_user_interests(db, user.id) if user is not None else [])
        )
        result: DiscoverySearchResult = search_discovery_videos(
            db,
            query=payload.query,
            interests=interest_tags,
            settings=settings,
        )
        return DiscoverySearchResponse(
            query=result.query,
            videos=[_card_out(v) for v in result.videos],
            from_cache=result.from_cache,
            quota_fallback_used=result.quota_fallback_used,
            notice=result.notice,
        )


@router.get("/videos/{video_id}", response_model=DiscoveryVideoDetailResponse)
def discovery_video_detail(
    video_id: str,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_optional_user),
):
    vid = _validate_video_id(video_id)
    with _discovery_error_guard():
        settings = _get_effective_settings()
        manager = get_discovery_job_manager()
        active_job_id = manager.get_active_job_id(vid)
        detail: DiscoveryVideoDetailResult = get_discovery_video_detail(
            db,
            video_id=vid,
            settings=settings,
            active_job_id=active_job_id,
        )
        is_bookmarked = False
        if user is not None:
            is_bookmarked = any(b.video_id == vid for b in list_user_bookmarks(db, user.id))

        # Browsing and playing stay open to guests; reading a generated summary
        # does not. An unapproved or signed-out visitor is told the summary is
        # locked rather than being handed its text.
        may_read_summary = user is not None and bool(user.is_approved)
        return DiscoveryVideoDetailResponse(
            video=_card_out(detail.video),
            embed_url=detail.embed_url,
            timestamps=[_ts_out(t) for t in detail.timestamps],
            summary_status=detail.summary_status if may_read_summary else "locked",
            summary=_summary_out(detail.summary) if may_read_summary else None,
            active_job_id=detail.active_job_id if may_read_summary else None,
            bookmarked=is_bookmarked,
            from_cache=detail.from_cache,
        )


@router.post("/videos/{video_id}/summarize", response_model=DiscoveryJobResponse)
async def start_discovery_summary(
    video_id: str,
    payload: DiscoverySummarizeRequest | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(require_approved_user),
):
    vid = _validate_video_id(video_id)
    req = payload or DiscoverySummarizeRequest()
    with _discovery_error_guard():
        settings = _get_effective_settings()
        manager = get_discovery_job_manager()
        job = await manager.start_or_reuse_job(
            vid,
            session_factory=_session_factory_for_db(db),
            settings=settings,
            force_reprocess=req.force_reprocess,
        )
        out = _job_out(job)
        status_code = 200 if job.status == "completed" else 202
        return JSONResponse(status_code=status_code, content=out.model_dump())


@router.get("/videos/{video_id}/topics", response_model=DiscoveryVideoTopicsResponse)
def get_discovery_video_topics(
    video_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(require_approved_user),
):
    """The topics of one episode, for the page to fill in once they land.

    Topics are shared per video, like the transcript and the summary, so this
    carries nothing about who generated them and nobody's video list.
    """
    vid = _validate_video_id(video_id)
    with _discovery_error_guard():
        summary = get_existing_whole_video_summary(db, vid)
        if summary is None:
            return DiscoveryVideoTopicsResponse(
                video_id=vid,
                status=get_topics_status(vid) or "none",
                topics=[],
            )
        out = _summary_out(summary)
        assert out is not None
        return DiscoveryVideoTopicsResponse(
            video_id=vid,
            status=out.topics_status,
            topics=out.topics,
        )


@router.get("/jobs/{job_id}", response_model=DiscoveryJobResponse)
def get_discovery_summary_job(
    job_id: str,
    user: User = Depends(require_approved_user),
):
    manager = get_discovery_job_manager()
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=404, detail=f"Discovery summary job '{job_id}' was not found."
        )
    return _job_out(job)


# ---------------------------------------------------------------------------
# Signed-In User Preferences & Bookmarks
# ---------------------------------------------------------------------------


@router.get("/interests", response_model=DiscoveryInterestsResponse)
def read_user_interests(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    return DiscoveryInterestsResponse(interests=get_user_interests(db, user.id))


@router.put("/interests", response_model=DiscoveryInterestsResponse)
def update_user_interests(
    payload: DiscoveryInterestsRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    saved = replace_user_interests(db, user.id, payload.interests)
    return DiscoveryInterestsResponse(interests=saved)


@router.get("/bookmarks", response_model=DiscoveryBookmarksResponse)
def read_user_bookmarks(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    rows = list_user_bookmarks(db, user.id)
    return DiscoveryBookmarksResponse(
        bookmarks=[
            DiscoveryBookmarkOut(
                video_id=b.video_id,
                title=b.title,
                channel_title=b.channel_title,
                thumbnail_url=b.thumbnail_url,
                created_at=b.created_at.isoformat() if b.created_at else None,
            )
            for b in rows
        ]
    )


@router.post("/bookmarks", response_model=DiscoveryBookmarkOut, status_code=201)
def create_user_bookmark(
    payload: DiscoveryBookmarkCreateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    vid = _validate_video_id(payload.video_id)
    row = upsert_user_bookmark(
        db,
        user_id=user.id,
        video_id=vid,
        title=payload.title,
        channel_title=payload.channel_title,
        thumbnail_url=payload.thumbnail_url,
    )
    return DiscoveryBookmarkOut(
        video_id=row.video_id,
        title=row.title,
        channel_title=row.channel_title,
        thumbnail_url=row.thumbnail_url,
        created_at=row.created_at.isoformat() if row.created_at else None,
    )


@router.delete("/bookmarks/{video_id}")
def remove_user_bookmark(
    video_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    vid = _validate_video_id(video_id)
    deleted = delete_user_bookmark(db, user_id=user.id, video_id=vid)
    if not deleted:
        raise HTTPException(status_code=404, detail="Bookmark not found.")
    return {"deleted": True, "video_id": vid}
