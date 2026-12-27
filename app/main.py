"""PodLens FastAPI application entrypoint."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app.api.admin import router as admin_router
from app.api.auth import require_admin_user, require_approved_user
from app.api.auth import router as auth_router
from app.api.discovery import router as discovery_router
from app.api.comment_alignment import (
    shutdown_comment_alignment_jobs,
    startup_comment_alignment_jobs,
)
from app.api.routes import router as api_router
from app.api.transcript_intelligence import (
    shutdown_transcript_intelligence_jobs,
    startup_transcript_intelligence_jobs,
)
from app.config import get_settings
from app.core.exceptions import PodLensError
from app.core.logging_config import configure_logging
from app.database.connection import init_db, warm_connection_pool
from app.services.discovery_service import warm_discovery_feed_on_startup
from app.services.discovery_summary_service import shutdown_discovery_summary_jobs
from app.services.embedding_service import start_embedding_model_preload

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    warm_connection_pool(settings)
    startup_transcript_intelligence_jobs()
    startup_comment_alignment_jobs(settings)
    # Loads the embedding model in the background so the first topics step after
    # a restart does not pay for it. Cannot delay or break startup.
    start_embedding_model_preload(settings)
    # Builds the Discover list in the background when it is missing or expired,
    # so the first visitor after a restart is not the one who pays for it.
    # Cannot delay or break startup, and does nothing under pytest.
    warm_discovery_feed_on_startup(settings=settings)
    logger.info("PodLens started. YouTube configured: %s. LLM configured: %s.",
                settings.youtube_configured, settings.llm_configured)
    if not settings.youtube_configured:
        logger.warning("YOUTUBE_API_KEY not set - video/comment collection is disabled.")
    if not settings.llm_configured:
        logger.warning("LLM_API_KEY not set - audience insight generation is disabled.")
    if not settings.secret_key_configured:
        logger.warning(
            "SECRET_KEY not set - using a random per-process session key. Every user "
            "is signed out when the server restarts. Set SECRET_KEY in .env."
        )
    if not settings.google_oauth_configured:
        logger.warning(
            "GOOGLE_CLIENT_ID/GOOGLE_CLIENT_SECRET not set - Google sign-in is "
            "disabled; email and password sign-in still works."
        )
    if not settings.admin_email_set():
        logger.warning(
            "ADMIN_EMAILS is empty - no account self-approves. Approve the first "
            "account with: python -m scripts.approve_user <email>"
        )
    try:
        yield
    finally:
        await shutdown_transcript_intelligence_jobs(timeout=5.0)
        await shutdown_comment_alignment_jobs(timeout=settings.alignment_shutdown_wait_seconds)
        await shutdown_discovery_summary_jobs(timeout=settings.discovery_shutdown_wait_seconds)


app = FastAPI(
    title="PodLens",
    description="Intelligent YouTube Podcast Analyzer for Audience Insights",
    version="1.0.0",
    lifespan=lifespan,
)

_cors_origins = settings.cors_origin_list()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins if _cors_origins else ["*"],
    allow_credentials=bool(_cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Signed session cookie. Added after CORSMiddleware, so it runs *before* it in the
# request path -- request.session must already exist when a route reads it.
#
# The cookie carries only {"user_id": n, "refreshed_at": ts}: it is signed against
# tampering, not encrypted, so nothing confidential belongs in it. Locally same_site="lax"
# keeps it off cross-site POSTs while arriving on Google's OAuth GET callback; in
# cross-domain production deployments (e.g. Vercel + Render), set COOKIE_SAME_SITE=none,
# COOKIE_SECURE=true, and CORS_ORIGINS=https://your-frontend.vercel.app.
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.resolved_secret_key(),
    session_cookie="podlens_session",
    max_age=settings.session_max_age_seconds,
    same_site=settings.cookie_same_site,
    https_only=settings.cookie_secure,
)


@app.exception_handler(PodLensError)
async def podlens_error_handler(request: Request, exc: PodLensError):
    logger.warning("Domain error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    if errors:
        msg = errors[0].get("msg", "Invalid request parameter.")
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        return JSONResponse(status_code=422, content={"detail": msg})
    return JSONResponse(status_code=422, content={"detail": "Invalid input provided."})


# Public: sign-in, sign-up, sign-out, /auth/me and the Google flow. Mounted before
# the gated API so the sign-in routes can never end up behind the gate they feed.
app.include_router(auth_router)

# Public/Hybrid Discovery portal: guests browse & summarize with session-only
# interests, while signed-in users persist interests and bookmarks.
app.include_router(discovery_router)

# THE gate. Declared exactly once, here, on the router that carries every /api/*
# endpoint (app/api/routes.py re-exports the transcript-intelligence, alignment and
# timeline routers into this one), so a route added to any of those four modules is
# protected the moment it exists -- there is no per-endpoint decorator to forget and
# no flag anywhere that turns this off.
#
#   signed out  -> 401 {"code": "not_signed_in"}
#   unapproved  -> 403 {"code": "pending_approval"}
app.include_router(
    api_router,
    prefix="/api",
    dependencies=[Depends(require_approved_user)],
)
app.include_router(
    admin_router,
    prefix="/api/admin",
    dependencies=[Depends(require_admin_user)],
)

class _NoCacheHtmlStaticFiles(StaticFiles):
    """StaticFiles that tells browsers to revalidate the HTML pages.

    The CSS and JS are cache-busted with ?v=NN, so they may be cached hard. The
    HTML that carries those query strings must not be: a browser holding an old
    copy of index.html keeps requesting the previous ?v= assets, so a deploy only
    reaches the user after a manual refresh. no-cache means "store it, but ask
    before reusing it", which costs one conditional request (a 304) per page
    load, not a full download.
    """

    async def get_response(self, path: str, scope):  # type: ignore[override]
        response = await super().get_response(path, scope)
        # Keyed on the content type, not the path: StaticFiles resolves "/" -- the
        # URL people actually open -- to "." and serves index.html for it in html
        # mode, so a path-suffix test misses exactly the case that matters.
        content_type = response.headers.get("content-type", "")
        if content_type.startswith("text/html"):
            response.headers["Cache-Control"] = "no-cache"
        return response


# Static frontend, public by design: login.html and its css/js must load for a
# signed-out visitor. index.html is served too, but it calls /auth/me on load and
# redirects to /login.html when that answers 401, and every piece of real data on
# it comes from a gated /api/* call.
app.mount("/", _NoCacheHtmlStaticFiles(directory="frontend", html=True), name="frontend")
