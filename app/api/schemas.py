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


# ---------------------------------------------------------------------------
# Module A — Phase 3 Stage 7: Transcript Intelligence API Schemas
# ---------------------------------------------------------------------------


class TranscriptIntelligenceProcessRequest(BaseModel):
    """Safe, validated request payload for initiating transcript intelligence processing."""

    model_config = {"extra": "forbid"}

    transcript_id: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional explicit transcript version ID belonging to this video.",
    )
    force_reprocess: bool = Field(
        default=False,
        description="Recompute topics and summaries cleanly without overwriting historical summary versions.",
    )
    include_topics: bool = Field(
        default=True,
        description="Include extracted topics as context during summarization.",
    )
    continue_on_topic_failure: bool = Field(
        default=True,
        description="Continue to summarization when topic extraction fails (producing a partial outcome).",
    )


class DiscussionSpanOut(BaseModel):
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    segment_indices: list[int] = Field(default_factory=list)


class SummaryKeyPointOut(BaseModel):
    point: str
    supporting_segment_indices: list[int] = Field(default_factory=list)
    citation_verified: bool = Field(
        default=False,
        description=(
            "Structural segment-reference validation flag only. Indicates cited indices were valid ints "
            "within the validated chunk/batch/transcript scope; does NOT prove semantic entailment or factual accuracy."
        ),
    )
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    discussion_spans: list[DiscussionSpanOut] = Field(default_factory=list)


class TranscriptTopicOut(BaseModel):
    topic_id: int
    topic_index: int
    label: str
    keywords: list[str] = Field(default_factory=list)
    representative_excerpt: Optional[str] = None
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    segment_count: int = 0
    segment_indices: list[int] = Field(default_factory=list)
    discussion_spans: list[DiscussionSpanOut] = Field(default_factory=list)


class TranscriptSummaryVersionOut(BaseModel):
    summary_id: int
    summary_version: int
    status: str
    model_name: str
    prompt_version: str
    is_force_reprocessed: bool = False
    is_compatible_with_current_config: bool = False
    created_at: datetime
    updated_at: datetime


class TranscriptSummaryArtifactOut(BaseModel):
    summary_id: int
    summary_version: int
    status: str
    summary_text: Optional[str] = None
    key_points: list[SummaryKeyPointOut] = Field(default_factory=list)
    model_name: str
    prompt_version: str
    content_hash: str
    is_force_reprocessed: bool = False
    is_compatible_with_current_config: bool = False
    is_historical: bool = False
    chunks_total: Optional[int] = None
    chunks_completed: Optional[int] = None
    token_usage: dict = Field(default_factory=dict)
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class EmbeddingMetadataOut(BaseModel):
    model_name: str
    model_revision: Optional[str] = None
    embedding_dim: int
    total_segments: int = 0
    usable_segments: int = 0
    cached_segments: int = 0
    cache_complete: bool = False


class TranscriptProcessingRunOut(BaseModel):
    run_id: int
    transcript_id: int
    transcript_version: int
    status: str
    content_hash: str
    algorithm_version: str
    topic_count: int = 0
    topics_status: str
    summary_status: str
    force_reprocess: bool = False
    warnings: list[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None


class TranscriptIntelligenceProcessResponse(BaseModel):
    job_id: Optional[str] = None
    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    processing_run_id: Optional[int] = None
    status: str
    persisted_status: Optional[str] = None
    active: bool = False
    reused_cached: bool = False
    duplicate_request: bool = False
    accepted_at: Optional[datetime] = None
    message: str


class TranscriptIntelligenceStatusResponse(BaseModel):
    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    processing_run_id: Optional[int] = None
    job_id: Optional[str] = None
    status: str
    persisted_status: Optional[str] = None
    current_stage: str
    failure_stage: Optional[str] = None
    topics_status: str
    summary_status: str
    topic_count: int = 0
    chunks_total: Optional[int] = None
    chunks_completed: Optional[int] = None
    active: bool = False
    is_stale: bool = False
    stale_reason: Optional[str] = None
    reused_cached: bool = False
    warnings: list[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    accepted_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class TranscriptIntelligenceResultResponse(BaseModel):
    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    timestamp_available: bool
    processing_run_id: Optional[int] = None
    status: str
    persisted_status: Optional[str] = None
    current_stage: str
    failure_stage: Optional[str] = None
    results_available: bool = False
    is_partial: bool = False
    active: bool = False
    is_stale: bool = False
    stale_reason: Optional[str] = None
    embedding: Optional[EmbeddingMetadataOut] = None
    topics_status: str
    topics: list[TranscriptTopicOut] = Field(default_factory=list)
    outlier_segment_indices: list[int] = Field(default_factory=list)
    summary_status: str
    summary: Optional[TranscriptSummaryArtifactOut] = None
    historical_summaries: list[TranscriptSummaryVersionOut] = Field(default_factory=list)
    processing_run: Optional[TranscriptProcessingRunOut] = None
    warnings: list[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    citation_verification_note: str = Field(
        default=(
            "citation_verified indicates structural segment-reference validation only; "
            "it does not prove semantic entailment or factual accuracy."
        )
    )


class TranscriptTopicsResponse(BaseModel):
    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    timestamp_available: bool
    processing_run_id: Optional[int] = None
    status: str
    topics_status: str
    clustering_method: Optional[str] = None
    topic_count: int = 0
    topics: list[TranscriptTopicOut] = Field(default_factory=list)
    outlier_segment_indices: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_message: Optional[str] = None


class TranscriptSummaryResponse(BaseModel):
    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    timestamp_available: bool
    processing_run_id: Optional[int] = None
    status: str
    summary_status: str
    summary: Optional[TranscriptSummaryArtifactOut] = None
    available_versions: list[TranscriptSummaryVersionOut] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    citation_verification_note: str = Field(
        default=(
            "citation_verified indicates structural segment-reference validation only; "
            "it does not prove semantic entailment or factual accuracy."
        )
    )


class TranscriptProcessingRunsResponse(BaseModel):
    video_id: str
    selected_transcript_id: Optional[int] = None
    filtered_transcript_id: Optional[int] = None
    total: int = 0
    limit: int
    offset: int
    runs: list[TranscriptProcessingRunOut] = Field(default_factory=list)
