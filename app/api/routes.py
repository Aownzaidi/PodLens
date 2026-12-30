"""FastAPI routes for the PodLens workflow."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Request, UploadFile
from sqlalchemy.orm import Session

from app.api.auth import require_approved_user
from app.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    CaptionAcquireRequest,
    CaptionAcquireResponse,
    CommentOut,
    CommentsPage,
    DashboardResponse,
    DeleteResponse,
    HistoryItem,
    InsightsOut,
    ReportResponse,
    SentimentStats,
    StatusResponse,
    TranscriptAvailabilityResponse,
    TranscriptDetailOut,
    TranscriptSegmentOut,
    TranscriptSelectionResponse,
    TranscriptSelectRequest,
    TranscriptSummaryOut,
    TranscriptVersionsResponse,
    VideoInfo,
)
from app.config import get_settings
from app.core.exceptions import (
    AnalysisNotFoundError,
    InvalidAudioFileError,
    InvalidTranscriptFormatError,
    InvalidTranscriptSelectionError,
    InvalidYouTubeUrlError,
    PodLensError,
    WhisperNotConfiguredError,
    WhisperTranscriptionError,
)
from app.database.connection import get_db, session_scope
from app.database import repository
from app.services import report_service
from app.services.analysis_service import AnalysisPipeline
from app.services.caption_service import YouTubeCaptionService
from app.services.llm_service import LLMService
from app.services.sentiment_service import SentimentService
from app.services.spam_service import SpamService
from app.services.transcript_preparation_service import (
    describe_transcript_state,
    prepare_transcript,
    session_factory_for_db,
    start_background_transcript_preparation,
)
from app.services.transcript_service import (
    COMMENT_ONLY_CONFIRMATION_PROMPT,
    inspect_transcript_availability,
    record_whisper_failure,
    save_whisper_transcript,
    upload_and_save_transcript,
)
from app.services.whisper_service import GroqWhisperService
from app.services.youtube_service import YouTubeService
from app.utils.youtube_url import extract_video_id

logger = logging.getLogger(__name__)
router = APIRouter()


def _build_pipeline() -> AnalysisPipeline:
    """Construct the pipeline with real service implementations.

    Model classifiers are constructed lazily (HuggingFaceTextClassifier loads
    on first predict_batch call), so the app can start even before model
    artifacts are supplied - failures surface per-analysis, not at startup.
    """
    from app.models.model_loader import HuggingFaceTextClassifier

    settings = get_settings()

    youtube_service = YouTubeService(
        api_key=settings.youtube_api_key, max_comments=settings.max_comments_per_video
    )
    spam_classifier = HuggingFaceTextClassifier(
        model_dir=settings.spam_model_dir,
        batch_size=settings.model_inference_batch_size,
        force_cpu=settings.force_cpu,
        explicit_label_map=settings.parsed_spam_label_map(),
        model_name="spam_bert_tiny",
    )
    sentiment_classifier = HuggingFaceTextClassifier(
        model_dir=settings.sentiment_model_dir,
        batch_size=settings.model_inference_batch_size,
        force_cpu=settings.force_cpu,
        explicit_label_map=settings.parsed_sentiment_label_map(),
        model_name="sentiment_roberta",
    )
    llm_service = LLMService(
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        provider=settings.llm_provider,
        api_base=settings.llm_api_base,
    )

    return AnalysisPipeline(
        youtube_service=youtube_service,
        spam_service=SpamService(spam_classifier),
        sentiment_service=SentimentService(sentiment_classifier),
        llm_service=llm_service,
        spam_ai_review_enabled=settings.spam_ai_review_enabled,
    )


def _run_pipeline_background(analysis_id: int, url: str) -> None:
    pipeline = _build_pipeline()
    with session_scope() as db:
        pipeline.run(db, analysis_id, url)


def _start_transcript_preparation(db: Session, settings, video_id: str) -> None:
    """Prepare this video's transcript beside the comment analysis.

    Its own daemon thread, not a FastAPI background task: those run one after
    another, so a slow fetch would hold up the comment pipeline. The podcast
    check has already run in this request and is deliberately not repeated.
    Nothing here can affect the analysis or the response -- the thread swallows
    and logs its own failures.
    """
    if not getattr(settings, "auto_transcript_on_analyze", False):
        return
    try:
        start_background_transcript_preparation(
            video_id,
            session_factory=session_factory_for_db(db),
            settings=settings,
            caption_service=_build_caption_service(),
        )
    except Exception as exc:  # noqa: BLE001 - starting it must never fail Analyze
        logger.warning(
            "Could not start transcript preparation for %s (%s); analysis continues.",
            video_id,
            type(exc).__name__,
        )


LANGUAGE_REJECTED_MESSAGE = (
    "Only English podcasts are supported. This video is marked as being in another language."
)
VALIDATION_UNAVAILABLE_MESSAGE = "We could not check this video right now. Please try again."
SPEECH_LANGUAGE_REJECTED_MESSAGE = (
    "Only English podcasts are supported. The speech in this video appears to be in another language."
)

# Wall-clock budget for listing caption tracks. Exceeding it allows the video.
CAPTION_LISTING_TIMEOUT_SECONDS = 5.0


def _is_english_code(code: str | None) -> bool:
    """True only for an explicitly English BCP-47 code ("en", "en-US", "EN_gb")."""
    norm = str(code or "").strip().lower().replace("_", "-")
    return norm == "en" or norm.startswith("en-")


def _is_english_audio_language(code: str | None) -> bool:
    """True when YouTube's defaultAudioLanguage is English (or absent/unknown)."""
    if not str(code or "").strip():
        return True
    return _is_english_code(code)


def _list_auto_caption_languages(
    youtube_service: YouTubeService, video_id: str
) -> list[str] | None:
    """Language codes of the video's auto-generated caption tracks, or None if unknown.

    One ``captions.list`` call (50 quota units), listing only -- no caption body
    is downloaded. Returns None whenever the listing fails, is blocked, runs out
    of quota, or times out, so this check can never block a video because of its
    own failure. The warning carries only the exception type: no key, no URL.
    """
    try:
        tracks = youtube_service.list_caption_tracks(
            video_id, timeout_seconds=CAPTION_LISTING_TIMEOUT_SECONDS
        )
    except Exception as exc:  # noqa: BLE001 - any failure means "unknown"
        logger.warning(
            "Caption listing unavailable for %s (%s); allowing video without a speech-language check.",
            video_id,
            type(exc).__name__,
        )
        return None

    return [
        str(track.get("language") or "")
        for track in tracks
        if str(track.get("track_kind") or "").strip().lower() == "asr"
    ]


def _validate_podcast_video(settings, video_id: str) -> None:
    """Enforce YouTube podcast validation before accepting analysis or transcript ingestion."""
    if not settings.youtube_configured:
        raise HTTPException(
            status_code=503,
            detail="YouTube API is not configured on the server (missing YOUTUBE_API_KEY).",
        )
    try:
        from app.services.podcast_classifier import (
            PODCAST_REJECTED_MESSAGE,
            PodcastClassifierLLM,
            is_podcast_video,
        )

        youtube_service = YouTubeService(api_key=settings.youtube_api_key)
        metadata = youtube_service.fetch_video_metadata(video_id)

        # Language gate runs BEFORE the podcast classifier so no LLM call is
        # spent on a video we are going to reject anyway.
        audio_language = getattr(metadata, "default_audio_language", None)
        if audio_language and not _is_english_audio_language(audio_language):
            raise HTTPException(status_code=422, detail=LANGUAGE_REJECTED_MESSAGE)

        if not audio_language:
            logger.info(
                "No defaultAudioLanguage on %s; falling back to the caption-track check.",
                video_id,
            )

        # The declared language lies often enough (an English title and
        # defaultAudioLanguage on a Hindi episode), so auto-generated caption
        # tracks -- which YouTube derives from the speech itself -- are checked
        # too. Manual tracks are ignored: they can be translations.
        auto_languages = _list_auto_caption_languages(youtube_service, video_id)
        if auto_languages and not any(_is_english_code(code) for code in auto_languages):
            raise HTTPException(
                status_code=422, detail=SPEECH_LANGUAGE_REJECTED_MESSAGE
            )

        classifier_llm = PodcastClassifierLLM(
            api_key=settings.classifier_api_key,
            model=settings.classifier_model,
            api_base=settings.classifier_api_base,
        )
        decision = is_podcast_video(metadata, classifier_llm=classifier_llm)
        if not decision.allowed:
            raise HTTPException(
                status_code=422,
                detail=PODCAST_REJECTED_MESSAGE,
            )
    except HTTPException:
        raise
    except PodLensError as exc:
        # Known, user-readable problems (video not found, quota, missing key).
        logger.warning("Podcast validation failed for %s: %s", video_id, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # Unexpected failure: log it, never surface the raw exception.
        logger.exception("Unexpected podcast validation failure for %s: %s", video_id, exc)
        raise HTTPException(
            status_code=503, detail=VALIDATION_UNAVAILABLE_MESSAGE
        ) from exc


def _check_analysis_access(db: Session, user, analysis_id: int, analysis) -> None:
    if analysis is None:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    uid = repository.effective_user_id(user)
    if uid is not None:
        if analysis.user_id is not None:
            if int(analysis.user_id) != uid:
                raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
        elif not repository.user_owns_video(db, uid, analysis.video_id):
            raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")


def _require_analysis_access(db: Session, user, analysis_id: int):
    analysis = repository.get_analysis_result(db, analysis_id)
    _check_analysis_access(db, user, analysis_id, analysis)
    return analysis


def _require_analysis_access_with_comment_counts(db: Session, user, analysis_id: int):
    """The same access check, with the two comment counts on the same query.

    Only the dashboard and the report show those counts, so only they take this
    path; every other endpoint keeps the plain primary-key load above.
    """
    analysis, other_language_count, not_spam_count = (
        repository.get_analysis_result_with_comment_counts(db, analysis_id)
    )
    _check_analysis_access(db, user, analysis_id, analysis)
    return analysis, (other_language_count, not_spam_count)


@router.post("/analyze", response_model=AnalyzeResponse, status_code=202)
def start_analysis(
    payload: AnalyzeRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    try:
        video_id = extract_video_id(payload.url)
    except InvalidYouTubeUrlError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    settings = get_settings()
    # Fetch video metadata and classify BEFORE creating any DB records or
    # starting the background analysis task.
    _validate_podcast_video(settings, video_id)

    # --- Optional transcript check & comment-only confirmation ----------------
    if payload.confirm_comment_only is False:
        avail = inspect_transcript_availability(db, video_id)
        if avail.selection_error:
            raise HTTPException(status_code=409, detail=avail.selection_error)
        if not avail.has_transcript:
            raise HTTPException(
                status_code=400,
                detail="Analysis cancelled: no transcript was provided and comment-only analysis was declined.",
            )
    elif payload.require_transcript_check and payload.confirm_comment_only is None:
        avail = inspect_transcript_availability(db, video_id)
        if avail.selection_error:
            raise HTTPException(status_code=409, detail=avail.selection_error)
        if not avail.has_transcript:
            raise HTTPException(
                status_code=409,
                detail=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

    # Create a placeholder video row if needed so we have something to attach
    # the analysis to immediately; youtube_service.collect() will refresh it.
    from app.models.database_models import AnalysisResult, AnalysisStatus, Video

    uid = repository.effective_user_id(user)
    existing_video = db.query(Video).filter(Video.video_id == video_id).one_or_none()
    if existing_video is None:
        existing_video = Video(video_id=video_id, url=payload.url)
        db.add(existing_video)
        db.flush()
    else:
        # Prevent duplicate concurrent analysis for the same user & video if one is active
        active_filters = [
            AnalysisResult.video_id == existing_video.id,
            AnalysisResult.status.in_([
                AnalysisStatus.PENDING,
                AnalysisStatus.COLLECTING,
                AnalysisStatus.PREPROCESSING,
                AnalysisStatus.SPAM_DETECTION,
                AnalysisStatus.SENTIMENT_ANALYSIS,
                AnalysisStatus.GENERATING_INSIGHTS,
            ]),
        ]
        if uid is not None:
            active_filters.append(AnalysisResult.user_id == uid)
        active_analysis = db.query(AnalysisResult).filter(*active_filters).first()
        if active_analysis:
            if uid is not None:
                repository.link_user_video(db, uid, existing_video.id)
                db.commit()
            # The run already going does not prepare a transcript, so this path
            # starts one too (the lock makes a second start a no-op).
            _start_transcript_preparation(db, settings, video_id)
            return AnalyzeResponse(
                analysis_id=active_analysis.id,
                video_id=video_id,
                status=active_analysis.status.value,
                message="Analysis already in progress. Poll /api/analysis/{id}/status for progress.",
            )

    analysis = repository.create_analysis_result(db, existing_video, user_id=uid)
    db.commit()

    # After the commit, so the thread's own session can see the video row.
    _start_transcript_preparation(db, settings, video_id)

    background_tasks.add_task(_run_pipeline_background, analysis.id, payload.url)

    return AnalyzeResponse(
        analysis_id=analysis.id,
        video_id=video_id,
        status=analysis.status.value,
        message="Analysis started. Poll /api/analysis/{id}/status for progress.",
    )


@router.get("/analysis/{analysis_id}/status", response_model=StatusResponse)
def get_status(
    analysis_id: int,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    analysis = _require_analysis_access(db, user, analysis_id)

    warnings = json.loads(analysis.warnings) if analysis.warnings else []
    return StatusResponse(
        analysis_id=analysis.id,
        video_id=analysis.video.video_id,
        status=analysis.status.value,
        current_stage=analysis.current_stage,
        error_message=analysis.error_message,
        warnings=warnings,
        created_at=analysis.created_at,
        updated_at=analysis.updated_at,
        completed_at=analysis.completed_at,
    )


def _video_info(video) -> VideoInfo:
    return VideoInfo(
        video_id=video.video_id,
        url=video.url,
        title=video.title,
        channel_title=video.channel_title,
        published_at=video.published_at,
        thumbnail_url=video.thumbnail_url,
        view_count=video.view_count,
        like_count=video.like_count,
        comment_count=video.comment_count,
    )


def _comment_out(view: report_service.CommentView) -> CommentOut:
    return CommentOut(
        id=view.id,
        original_text=view.original_text,
        author_display_name=view.author_display_name,
        like_count=view.like_count,
        published_at=view.published_at,
        is_spam=view.is_spam,
        is_other_language=view.is_other_language,
        spam_confidence=view.spam_confidence,
        sentiment_label=view.sentiment_label,
        sentiment_confidence=view.sentiment_confidence,
        is_important=view.is_important,
        importance_score=view.importance_score,
    )


def _insights_out(view: report_service.AnalysisView) -> InsightsOut:
    analysis = view.analysis
    return InsightsOut(
        status=analysis.insights_status or "unavailable",
        audience_summary=analysis.audience_summary,
        discussion_themes=view.discussion_themes,
        future_topics=view.future_topics,
        error=analysis.insights_error,
    )


@router.get("/analysis/{analysis_id}/dashboard", response_model=DashboardResponse)
def get_dashboard(
    analysis_id: int,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    accessed, comment_counts = _require_analysis_access_with_comment_counts(
        db, user, analysis_id
    )
    try:
        view = report_service.load_analysis_view(
            db, analysis_id, analysis=accessed, comment_counts=comment_counts
        )
    except AnalysisNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    analysis = view.analysis
    sentiment = SentimentStats(
        positive=analysis.positive_count,
        negative=analysis.negative_count,
        neutral=analysis.neutral_count,
        total_analyzed=analysis.total_comments_analyzed,
    )

    return DashboardResponse(
        analysis_id=analysis.id,
        status=analysis.status.value,
        video=_video_info(view.video),
        total_comments_collected=analysis.total_comments_collected,
        total_comments_analyzed=analysis.total_comments_analyzed,
        spam_count=analysis.spam_count,
        spam_percentage=analysis.spam_percentage,
        other_language_count=view.other_language_count,
        not_spam_count=view.not_spam_count,
        sentiment=sentiment,
        important_comments=[_comment_out(c) for c in view.important_comments],
        insights=_insights_out(view),
        warnings=view.warnings,
    )


@router.get("/analysis/{analysis_id}/comments", response_model=CommentsPage)
def get_comments(
    analysis_id: int,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
    spam: str | None = Query(default=None, pattern="^(spam|not_spam|other_language)$"),
    sentiment: str | None = Query(default=None, pattern="^(positive|negative|neutral)$"),
    search: str | None = Query(default=None, max_length=256),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=500),
):
    # _require_analysis_access already loaded (and access-checked) the analysis
    # with its video joined, so it is reused here rather than re-selected.
    analysis = _require_analysis_access(db, user, analysis_id)

    # Filtering, counting and paging all happen in SQL: only this page's rows come
    # back, instead of every comment for the video being loaded and sliced in Python.
    page_items, total = repository.get_comments_page(
        db,
        analysis.video.id,
        spam_filter=spam,
        sentiment_filter=sentiment,
        search=search,
        limit=page_size,
        offset=(page - 1) * page_size,
    )

    items = [_comment_out(report_service.comment_to_view(c)) for c in page_items]
    return CommentsPage(items=items, total=total, page=page, page_size=page_size)


@router.get("/analysis/{analysis_id}/report", response_model=ReportResponse)
def get_report(
    analysis_id: int,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    accessed, comment_counts = _require_analysis_access_with_comment_counts(
        db, user, analysis_id
    )
    try:
        view = report_service.load_analysis_view(
            db, analysis_id, analysis=accessed, comment_counts=comment_counts
        )
    except AnalysisNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    analysis = view.analysis
    sentiment = SentimentStats(
        positive=analysis.positive_count,
        negative=analysis.negative_count,
        neutral=analysis.neutral_count,
        total_analyzed=analysis.total_comments_analyzed,
    )
    is_partial = analysis.status.value in ("partial", "failed")

    return ReportResponse(
        analysis_id=analysis.id,
        status=analysis.status.value,
        generated_at=datetime.now(timezone.utc),
        video=_video_info(view.video),
        total_comments_collected=analysis.total_comments_collected,
        total_comments_analyzed=analysis.total_comments_analyzed,
        spam_count=analysis.spam_count,
        spam_percentage=analysis.spam_percentage,
        other_language_count=view.other_language_count,
        not_spam_count=view.not_spam_count,
        sentiment=sentiment,
        important_comments=[_comment_out(c) for c in view.important_comments],
        insights=_insights_out(view),
        warnings=view.warnings,
        is_partial=is_partial,
    )


@router.get("/history", response_model=list[HistoryItem])
def get_history(
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Return analyzed videos owned by the signed-in user."""
    uid = repository.effective_user_id(user)
    return repository.get_analysis_history(db, user_id=uid)


@router.delete("/history/{video_id}", response_model=DeleteResponse)
def delete_video_history(
    video_id: str,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Delete the signed-in user's ownership/analysis for ``video_id`` (and video data if unowned)."""
    uid = repository.effective_user_id(user)
    if uid is not None:
        deleted = repository.delete_video_for_user(db, video_id, uid)
    else:
        deleted = repository.delete_video_by_video_id(db, video_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
    return DeleteResponse(success=True, message=f"Video '{video_id}' and all its data deleted successfully.")


# ---------------------------------------------------------------------------
# Module A — Phase 2: Transcript Acquisition, Upload & Selection Endpoints
# ---------------------------------------------------------------------------

_AVAILABLE_UPLOAD_OPTIONS = ["upload_audio_whisper", "upload_transcript_file"]


def _build_caption_service() -> YouTubeCaptionService:
    settings = get_settings()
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


def _build_whisper_service() -> GroqWhisperService:
    settings = get_settings()
    return GroqWhisperService(
        api_key=settings.resolved_whisper_api_key(),
        model=settings.whisper_model,
        api_base=settings.whisper_api_base,
        max_single_request_bytes=settings.whisper_max_file_bytes,
        max_upload_bytes=settings.max_audio_upload_bytes,
        audio_chunk_seconds=settings.whisper_audio_chunk_seconds,
        chunk_overlap_seconds=settings.whisper_chunk_overlap_seconds,
        timeout_seconds=settings.whisper_timeout_seconds,
        max_retries=settings.whisper_max_retries,
        max_segment_seconds=settings.transcript_segment_max_seconds,
        max_segment_chars=settings.transcript_segment_max_chars,
        ffmpeg_binary=settings.ffmpeg_binary,
        ffprobe_binary=settings.ffprobe_binary,
    )


_MULTIPART_HEADER_OVERHEAD_BYTES = 256 * 1024


def _enforce_content_length(request: Request, max_bytes: int, label: str) -> None:
    """Fast-fail HTTP 413 when declared Content-Length clearly exceeds the upload limit."""
    raw_len = request.headers.get("content-length")
    if not raw_len:
        return
    try:
        declared = int(raw_len)
    except ValueError:
        return
    if declared > max_bytes + _MULTIPART_HEADER_OVERHEAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{label} exceeds maximum allowed size ({max_bytes} bytes).",
        )


def _check_transcript_upload_size(request: Request) -> None:
    settings = get_settings()
    _enforce_content_length(request, settings.max_transcript_file_bytes, "Transcript file")


def _check_audio_upload_size(request: Request) -> None:
    settings = get_settings()
    _enforce_content_length(request, settings.max_audio_upload_bytes, "Audio file")


async def _read_upload_with_limit(
    upload: UploadFile, max_bytes: int, label: str
) -> bytes:
    """Read an uploaded file in chunks, aborting early with HTTP 413 if oversized."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    while True:
        part = await upload.read(chunk_size)
        if not part:
            break
        total += len(part)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{label} exceeds maximum allowed size ({max_bytes} bytes).",
            )
        chunks.append(part)
    return b"".join(chunks)


def _safe_upload_filename(filename: str | None, fallback: str) -> str:
    from pathlib import Path as _Path

    name = _Path(filename or "").name
    if not name or name in (".", ".."):
        return fallback
    return name


def _validate_youtube_video_id_param(video_id: str) -> str:
    import re as _re

    if not _re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id or ""):
        raise HTTPException(
            status_code=422,
            detail="Invalid YouTube video ID. Expected an 11-character video ID.",
        )
    return video_id


def _transcript_summary_out(
    db: Session, transcript, *, selected_id: int | None
) -> TranscriptSummaryOut:
    segments = repository.get_transcript_segments(db, transcript.id)
    return TranscriptSummaryOut(
        id=transcript.id,
        version_number=transcript.version_number,
        source_type=transcript.source_type.value,
        language=transcript.language,
        timestamp_available=transcript.timestamp_available,
        status=transcript.status.value,
        error_message=transcript.error_message,
        segment_count=len(segments),
        is_selected=(selected_id is not None and transcript.id == selected_id),
        created_at=transcript.created_at,
    )


def _transcript_detail_out(
    db: Session, video_id: str, transcript, *, selection_mode: str
) -> TranscriptDetailOut:
    segments = repository.get_transcript_segments(db, transcript.id)
    summary = TranscriptSummaryOut(
        id=transcript.id,
        version_number=transcript.version_number,
        source_type=transcript.source_type.value,
        language=transcript.language,
        timestamp_available=transcript.timestamp_available,
        status=transcript.status.value,
        error_message=transcript.error_message,
        segment_count=len(segments),
        is_selected=True,
        created_at=transcript.created_at,
    )
    seg_outs = [
        TranscriptSegmentOut(
            id=s.id,
            segment_index=s.segment_index,
            start_seconds=s.start_seconds,
            end_seconds=s.end_seconds,
            text=s.text,
        )
        for s in segments
    ]
    return TranscriptDetailOut(
        video_id=video_id,
        selection_mode=selection_mode,
        transcript=summary,
        segments=seg_outs,
    )


def _require_video_access(db: Session, user, video_id: str) -> None:
    if not repository.check_video_ownership_for_user(db, user, video_id):
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' was not found.")


def _saved_transcript_for_reuse(db: Session, video_id: str):
    """The transcript this video already resolves to, read-only, or None."""
    video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        return None
    return repository.resolve_selected_transcript(db, video.id)


def _caption_acquire_response(
    db: Session, video_id: str, transcript
) -> CaptionAcquireResponse:
    """The "nothing to fetch, here is the one you already have" answer."""
    state = inspect_transcript_availability(db, video_id)
    return CaptionAcquireResponse(
        video_id=video_id,
        outcome_status="available",
        message=f"Reused existing selected transcript (version {transcript.version_number}).",
        provider_used="existing_database",
        caption_kind=None,
        captions_exist=True,
        transcript=_transcript_detail_out(
            db, video_id, transcript, selection_mode=state.selection_mode
        ),
        available_upload_options=list(_AVAILABLE_UPLOAD_OPTIONS),
        confirmation_prompt=None,
    )


@router.get("/videos/{video_id}/transcript/status", response_model=TranscriptAvailabilityResponse)
def get_transcript_status(
    video_id: str,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Check transcript availability, active selection state, and available upload options."""
    _validate_youtube_video_id_param(video_id)
    _require_video_access(db, user, video_id)
    settings = get_settings()
    caption_svc = _build_caption_service()
    whisper_svc = _build_whisper_service()

    state = inspect_transcript_availability(db, video_id)
    selected_id = state.selected_transcript.id if state.selected_transcript else None

    selected_out = (
        _transcript_summary_out(db, state.selected_transcript, selected_id=selected_id)
        if state.selected_transcript
        else None
    )
    latest_out = (
        _transcript_summary_out(db, state.latest_transcript, selected_id=selected_id)
        if state.latest_transcript
        else None
    )

    return TranscriptAvailabilityResponse(
        video_id=video_id,
        has_transcript=state.has_transcript,
        selection_mode=state.selection_mode,
        selected_transcript=selected_out,
        latest_transcript=latest_out,
        versions_count=state.versions_count,
        caption_authorization_configured=caption_svc.is_authorized(),
        youtube_transcript_api_enabled=caption_svc.is_transcript_api_enabled(),
        whisper_configured=whisper_svc.is_configured(),
        ffmpeg_available=whisper_svc.ffmpeg_available(),
        available_upload_options=list(_AVAILABLE_UPLOAD_OPTIONS),
        confirmation_prompt=(
            None
            if (state.has_transcript or state.selection_error)
            else COMMENT_ONLY_CONFIRMATION_PROMPT
        ),
        selection_error=state.selection_error,
        transcript_state=describe_transcript_state(
            db, video_id, has_transcript=state.has_transcript
        ),
    )


@router.post("/videos/{video_id}/transcript/acquire-captions", response_model=CaptionAcquireResponse)
def acquire_youtube_captions(
    video_id: str,
    payload: CaptionAcquireRequest | None = None,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Acquire YouTube captions (DB reuse -> official OAuth API -> optional youtube-transcript-api)."""
    _validate_youtube_video_id_param(video_id)
    # Before everything else, so a non-owner is refused before any lookup.
    _require_video_access(db, user, video_id)
    settings = get_settings()
    lang = payload.language if payload else None
    force_refresh = payload.force_refresh if payload else False

    try:
        # A transcript that is already saved is returned before the podcast
        # check, so an episode that needs nothing costs no YouTube or AI call.
        if not force_refresh:
            saved = _saved_transcript_for_reuse(db, video_id)
            if saved is not None:
                return _caption_acquire_response(db, video_id, saved)

        _validate_podcast_video(settings, video_id)
        # Everything this session was needed for above -- the ownership check
        # and the saved-transcript lookup -- is done, and both were read-only.
        # prepare_transcript works in sessions of its own and may wait on the
        # per-video lock and then on the network, so this one lets its pooled
        # connection go first rather than holding it for the whole wait. The
        # reads afterwards simply begin a new transaction on the same session.
        db.rollback()
        outcome = prepare_transcript(
            video_id,
            session_factory=session_factory_for_db(db),
            settings=settings,
            caption_service=_build_caption_service(),
            preferred_language=lang,
            force_refresh=force_refresh,
        )
    except InvalidTranscriptSelectionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    detail_out = None
    if outcome.transcript is not None:
        # prepare_transcript works in its own session, so the row is re-read here
        # before its segments are listed through this request's session.
        saved = repository.get_transcript_by_id(db, int(outcome.transcript.id))
        if saved is not None:
            state = inspect_transcript_availability(db, video_id)
            detail_out = _transcript_detail_out(
                db, video_id, saved, selection_mode=state.selection_mode
            )

    return CaptionAcquireResponse(
        video_id=video_id,
        outcome_status=outcome.outcome_status,
        message=outcome.message,
        provider_used=outcome.provider_used,
        caption_kind=outcome.caption_kind,
        captions_exist=outcome.captions_exist,
        transcript=detail_out,
        available_upload_options=list(_AVAILABLE_UPLOAD_OPTIONS),
        confirmation_prompt=outcome.confirmation_prompt,
    )


@router.post("/videos/{video_id}/transcript/upload", response_model=TranscriptDetailOut, status_code=201)
async def upload_transcript_file(
    video_id: str,
    _: None = Depends(_check_transcript_upload_size),
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Upload a manual TXT, SRT, or VTT transcript as a new version."""
    try:
        _validate_youtube_video_id_param(video_id)
        # Before the podcast check, the upload read and any write.
        _require_video_access(db, user, video_id)
        settings = get_settings()
        _validate_podcast_video(settings, video_id)
        raw_bytes = await _read_upload_with_limit(
            file, settings.max_transcript_file_bytes, "Transcript file"
        )
        safe_filename = _safe_upload_filename(file.filename, "transcript.txt")

        try:
            transcript = upload_and_save_transcript(
                db,
                video_id,
                filename=safe_filename,
                raw_bytes=raw_bytes,
                language=language,
                max_bytes=settings.max_transcript_file_bytes,
                max_segment_seconds=settings.transcript_segment_max_seconds,
                max_segment_chars=settings.transcript_segment_max_chars,
            )
        except InvalidTranscriptFormatError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        state = inspect_transcript_availability(db, video_id)
        return _transcript_detail_out(
            db, video_id, transcript, selection_mode=state.selection_mode
        )
    finally:
        await file.close()


@router.post("/videos/{video_id}/transcript/audio", response_model=TranscriptDetailOut, status_code=201)
async def upload_audio_for_whisper(
    video_id: str,
    _: None = Depends(_check_audio_upload_size),
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Upload an authorized audio file for Groq Whisper transcription."""
    try:
        _validate_youtube_video_id_param(video_id)
        # Before the podcast check, the upload read, Whisper and any write.
        _require_video_access(db, user, video_id)
        settings = get_settings()
        _validate_podcast_video(settings, video_id)
        whisper_svc = _build_whisper_service()
        if not whisper_svc.is_configured():
            raise HTTPException(
                status_code=503,
                detail="Groq Whisper transcription is not configured on the server.",
            )

        raw_bytes = await _read_upload_with_limit(
            file, settings.max_audio_upload_bytes, "Audio file"
        )
        safe_filename = _safe_upload_filename(file.filename, "audio.wav")

        try:
            result = whisper_svc.transcribe_audio_bytes(
                raw_bytes,
                safe_filename,
                language=language,
            )
        except InvalidAudioFileError as exc:
            record_whisper_failure(db, video_id, error_message=str(exc), language=language)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except WhisperNotConfiguredError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except WhisperTranscriptionError as exc:
            record_whisper_failure(db, video_id, error_message=str(exc), language=language)
            msg = str(exc)
            status = 429 if "rate limit" in msg.lower() else (504 if "timed out" in msg.lower() else 502)
            raise HTTPException(status_code=status, detail=msg) from exc

        transcript = save_whisper_transcript(
            db,
            video_id,
            raw_content=result.raw_text,
            segments=result.segments,
            language=result.language,
            timestamp_available=result.timestamp_available,
        )
        state = inspect_transcript_availability(db, video_id)
        return _transcript_detail_out(
            db, video_id, transcript, selection_mode=state.selection_mode
        )
    finally:
        await file.close()


@router.get("/videos/{video_id}/transcripts", response_model=TranscriptVersionsResponse)
def list_video_transcript_versions(
    video_id: str,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """List all transcript versions and current Option C selection preference for a video."""
    _validate_youtube_video_id_param(video_id)
    _require_video_access(db, user, video_id)
    video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' was not found.")

    state = inspect_transcript_availability(db, video_id)
    selected_id = state.selected_transcript.id if state.selected_transcript else None
    pref = repository.get_transcript_preference(db, video.id)
    pref_selected_id = pref.selected_transcript_id if pref else None

    versions = repository.list_transcripts_for_video(db, video.id)
    return TranscriptVersionsResponse(
        video_id=video_id,
        selection_mode=state.selection_mode,
        selected_transcript_id=pref_selected_id,
        versions=[
            _transcript_summary_out(db, t, selected_id=selected_id) for t in versions
        ],
    )


@router.get("/videos/{video_id}/transcript", response_model=TranscriptDetailOut)
def get_selected_video_transcript(
    video_id: str,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Retrieve the currently resolved transcript details and ordered segments."""
    _validate_youtube_video_id_param(video_id)
    _require_video_access(db, user, video_id)
    video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' was not found.")

    pref = repository.get_transcript_preference(db, video.id)
    mode = pref.selection_mode.value if pref else "automatic"
    try:
        selected = repository.resolve_selected_transcript(db, video.id)
    except InvalidTranscriptSelectionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if selected is None:
        raise HTTPException(
            status_code=404, detail=f"No available transcript found for video '{video_id}'."
        )

    return _transcript_detail_out(db, video_id, selected, selection_mode=mode)


@router.post("/videos/{video_id}/transcript/select", response_model=TranscriptSelectionResponse)
def select_video_transcript_version(
    video_id: str,
    payload: TranscriptSelectRequest,
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Switch Option C transcript selection between automatic (latest) and manual (pinned version)."""
    _validate_youtube_video_id_param(video_id)
    _require_video_access(db, user, video_id)
    video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' was not found.")

    if payload.mode == "automatic":
        pref = repository.set_transcript_preference_automatic(db, video.id)
        db.commit()
    else:
        assert payload.transcript_id is not None
        try:
            pref = repository.set_transcript_preference_manual(
                db, video.id, payload.transcript_id
            )
            db.commit()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    resolved = repository.resolve_selected_transcript(db, video.id)
    resolved_id = resolved.id if resolved else None
    resolved_out = (
        _transcript_summary_out(db, resolved, selected_id=resolved_id)
        if resolved
        else None
    )
    return TranscriptSelectionResponse(
        video_id=video_id,
        selection_mode=pref.selection_mode.value,
        selected_transcript_id=pref.selected_transcript_id,
        resolved_transcript=resolved_out,
    )


# Register Module A Phase 3 Stage 7 Transcript Intelligence endpoints
from app.api.transcript_intelligence import router as transcript_intelligence_router  # noqa: E402

router.include_router(transcript_intelligence_router)

# Register Module A Phase 4 Stage 6 Comment Alignment endpoints
from app.api.comment_alignment import router as comment_alignment_router  # noqa: E402

router.include_router(comment_alignment_router)

# Register Module A Phase 5 Stage 3 Audience Sentiment Timeline endpoint
from app.api.sentiment_timeline import router as sentiment_timeline_router  # noqa: E402

router.include_router(sentiment_timeline_router)

