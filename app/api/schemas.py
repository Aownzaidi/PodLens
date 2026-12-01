"""Pydantic request/response schemas for the PodLens API."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.exceptions import InvalidYouTubeUrlError
from app.utils.youtube_url import extract_video_id, is_valid_youtube_url


class AnalyzeRequest(BaseModel):
    url: str = Field(..., min_length=1, description="YouTube podcast video URL")
    require_transcript_check: bool = Field(
        default=False,
        description="If True and no transcript exists, require explicit confirm_comment_only=True.",
    )
    confirm_comment_only: Optional[bool] = Field(
        default=None,
        description="Explicit user confirmation to proceed with comment-only analysis without a transcript.",
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        try:
            extract_video_id(v)
        except InvalidYouTubeUrlError as exc:
            raise ValueError(str(exc)) from exc
        return v


class AnalyzeResponse(BaseModel):
    analysis_id: int
    video_id: str
    status: str
    message: str


class HistoryItem(BaseModel):
    id: int
    video_id: str
    url: str
    title: Optional[str] = None
    channel_title: Optional[str] = None
    comment_count: int = 0
    analyzed_at: Optional[datetime] = None
    analysis_id: Optional[int] = None
    status: Optional[str] = None


class DeleteResponse(BaseModel):
    success: bool
    message: str


class StatusResponse(BaseModel):
    analysis_id: int
    video_id: str
    status: str
    current_stage: Optional[str] = None
    error_message: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None


class VideoInfo(BaseModel):
    video_id: str
    url: str
    title: Optional[str] = None
    channel_title: Optional[str] = None
    published_at: Optional[datetime] = None
    thumbnail_url: Optional[str] = None
    view_count: Optional[int] = None
    like_count: Optional[int] = None
    comment_count: Optional[int] = None


class SentimentStats(BaseModel):
    positive: int = 0
    negative: int = 0
    neutral: int = 0
    total_analyzed: int = 0

    @property
    def positive_pct(self) -> float:
        return round(100 * self.positive / self.total_analyzed, 1) if self.total_analyzed else 0.0

    @property
    def negative_pct(self) -> float:
        return round(100 * self.negative / self.total_analyzed, 1) if self.total_analyzed else 0.0

    @property
    def neutral_pct(self) -> float:
        return round(100 * self.neutral / self.total_analyzed, 1) if self.total_analyzed else 0.0


class CommentOut(BaseModel):
    id: int
    original_text: str
    author_display_name: Optional[str] = None
    like_count: int
    published_at: Optional[datetime] = None
    is_spam: Optional[bool] = None
    spam_confidence: Optional[float] = None
    sentiment_label: Optional[str] = None
    sentiment_confidence: Optional[float] = None
    is_important: bool = False
    importance_score: Optional[float] = None


class CommentsPage(BaseModel):
    items: list[CommentOut]
    total: int
    page: int
    page_size: int


class InsightsOut(BaseModel):
    status: str  # "available" | "unavailable" | "failed"
    audience_summary: Optional[str] = None
    discussion_themes: list[str] = Field(default_factory=list)
    future_topics: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class DashboardResponse(BaseModel):
    analysis_id: int
    status: str
    video: VideoInfo
    total_comments_collected: int
    total_comments_analyzed: int
    spam_count: int
    spam_percentage: float
    sentiment: SentimentStats
    important_comments: list[CommentOut]
    insights: InsightsOut
    warnings: list[str] = Field(default_factory=list)


class ReportResponse(BaseModel):
    analysis_id: int
    status: str
    generated_at: datetime
    video: VideoInfo
    total_comments_collected: int
    total_comments_analyzed: int
    spam_count: int
    spam_percentage: float
    sentiment: SentimentStats
    important_comments: list[CommentOut]
    insights: InsightsOut
    warnings: list[str] = Field(default_factory=list)
    is_partial: bool = False


class ErrorResponse(BaseModel):
    detail: str


# ---------------------------------------------------------------------------
# Module A — Phase 2: Transcript Acquisition, Upload & Versioning Schemas
# ---------------------------------------------------------------------------

class TranscriptSegmentOut(BaseModel):
    id: int
    segment_index: int
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    text: str


class TranscriptSummaryOut(BaseModel):
    id: int
    version_number: int
    source_type: str
    language: Optional[str] = None
    timestamp_available: bool
    status: str
    error_message: Optional[str] = None
    segment_count: int = 0
    is_selected: bool = False
    created_at: datetime


class TranscriptDetailOut(BaseModel):
    video_id: str
    selection_mode: str
    transcript: TranscriptSummaryOut
    segments: list[TranscriptSegmentOut] = Field(default_factory=list)


class TranscriptAvailabilityResponse(BaseModel):
    video_id: str
    has_transcript: bool
    selection_mode: str
    selected_transcript: Optional[TranscriptSummaryOut] = None
    latest_transcript: Optional[TranscriptSummaryOut] = None
    versions_count: int = 0
    caption_authorization_configured: bool = False
    youtube_transcript_api_enabled: bool = False
    whisper_configured: bool = False
    ffmpeg_available: bool = False
    available_upload_options: list[str] = Field(default_factory=list)
    confirmation_prompt: Optional[str] = None
    selection_error: Optional[str] = None


class CaptionAcquireRequest(BaseModel):
    language: Optional[str] = Field(default=None, max_length=32)
    force_refresh: bool = False


class CaptionAcquireResponse(BaseModel):
    video_id: str
    outcome_status: str
    message: str
    provider_used: Optional[str] = None
    caption_kind: Optional[str] = None
    captions_exist: Optional[bool] = None
    transcript: Optional[TranscriptDetailOut] = None
    available_upload_options: list[str] = Field(default_factory=list)
    confirmation_prompt: Optional[str] = None


class TranscriptVersionsResponse(BaseModel):
    video_id: str
    selection_mode: str
    selected_transcript_id: Optional[int] = None
    versions: list[TranscriptSummaryOut] = Field(default_factory=list)


class TranscriptSelectRequest(BaseModel):
    mode: Literal["automatic", "manual"]
    transcript_id: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_mode_and_id(self) -> "TranscriptSelectRequest":
        if self.mode == "manual" and self.transcript_id is None:
            raise ValueError("transcript_id is required when mode is 'manual'.")
        if self.mode == "automatic" and self.transcript_id is not None:
            raise ValueError("transcript_id must be omitted (null) when mode is 'automatic'.")
        return self


class TranscriptSelectionResponse(BaseModel):
    video_id: str
    selection_mode: str
    selected_transcript_id: Optional[int] = None
    resolved_transcript: Optional[TranscriptSummaryOut] = None
