"""PodLens FastAPI application entrypoint."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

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
from app.database.connection import init_db

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    startup_transcript_intelligence_jobs()
    startup_comment_alignment_jobs(settings)
    logger.info("PodLens started. YouTube configured: %s. LLM configured: %s.",
                settings.youtube_configured, settings.llm_configured)
    if not settings.youtube_configured:
        logger.warning("YOUTUBE_API_KEY not set - video/comment collection is disabled.")
    if not settings.llm_configured:
        logger.warning("LLM_API_KEY not set - audience insight generation is disabled.")
    try:
        yield
    finally:
        await shutdown_transcript_intelligence_jobs(timeout=5.0)
        await shutdown_comment_alignment_jobs(timeout=settings.alignment_shutdown_wait_seconds)


app = FastAPI(
    title="PodLens",
    description="Intelligent YouTube Podcast Analyzer for Audience Insights",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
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


app.include_router(api_router, prefix="/api")

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
