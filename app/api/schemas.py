"""Pydantic request/response schemas for the PodLens API."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.exceptions import InvalidYouTubeUrlError
from app.utils.youtube_url import extract_video_id, is_valid_youtube_url


# A deliberately permissive address check. pydantic's EmailStr would need the
# email-validator package, which is outside this change's approved dependencies,
# and strict RFC validation is not what protects anything here: the address is
# only ever used as an opaque lookup key, never parsed or sent to.
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _validate_email_field(v: str) -> str:
    cleaned = (v or "").strip()
    if not cleaned or not _EMAIL_RE.match(cleaned):
        raise ValueError("Enter a valid email address.")
    if len(cleaned) > 320:  # the practical maximum length of an address
        raise ValueError("Email address is too long.")
    return cleaned


class SignupRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200, description="Full name")
    email: str = Field(..., description="Email address; stored lowercased")
    # Length is NOT enforced here: a short password must come back as a 400 with
    # code "weak_password", not as a generic 422, so app/api/auth.py checks it
    # against settings.auth_min_password_length and raises the coded error.
    password: str = Field(..., description="At least 8 characters")

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return _validate_email_field(v)


class LoginRequest(BaseModel):
    email: str
    password: str

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return _validate_email_field(v)


class AuthUserOut(BaseModel):
    """The shape /auth/me, /auth/signup and /auth/login all return."""

    email: str
    name: Optional[str] = None
    is_approved: bool
    is_admin: bool
    role: str = "user"


class AdminUserOut(BaseModel):
    id: int
    email: str
    name: Optional[str] = None
    role: str
    is_approved: bool
    is_admin: bool
    analyzed_videos_count: int = 0
    created_at: datetime
    last_login_at: Optional[datetime] = None


class AdminUserRoleUpdateRequest(BaseModel):
    role: Literal["user", "admin"]
    is_approved: Optional[bool] = None


class AdminOverviewOut(BaseModel):
    total_users: int
    admin_count: int
    approved_users: int
    total_videos: int
    total_analyses: int


class LogoutResponse(BaseModel):
    signed_out: bool = True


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
    # Written in another language: never spam, and left out of the analysis.
    is_other_language: bool = False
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
    other_language_count: int = 0
    not_spam_count: int = 0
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
    other_language_count: int = 0
    not_spam_count: int = 0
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
    # "ready" | "preparing" | "unavailable" | "none". Reading it never starts a fetch.
    transcript_state: str = "none"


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


# ---------------------------------------------------------------------------
# Module A — Phase 4 Stage 6: Comment Alignment API Schemas
# ---------------------------------------------------------------------------


class CommentAlignmentProcessRequest(BaseModel):
    """Validated request payload for initiating comment-to-transcript alignment."""

    model_config = {"extra": "forbid"}

    transcript_id: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional explicit transcript ID belonging to this video.",
    )
    force_reprocess: bool = Field(
        default=False,
        description="Bypass compatible decision cache and create a new alignment snapshot.",
    )


class CommentAlignmentCancelRequest(BaseModel):
    """Optional JSON body for POST /comment-alignment/cancel."""

    model_config = {"extra": "forbid"}

    job_id: str = Field(..., min_length=1, description="Independent API job identifier.")


class CommentAlignmentProcessResponse(BaseModel):
    """Response returned by POST /comment-alignment/process."""

    job_id: str
    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    lifecycle_status: str
    execution_stage: str
    force_reprocess: bool = False
    coalesced: bool = False
    accepted_at: datetime
    message: str


class CommentAlignmentStatusResponse(BaseModel):
    """Read-only status snapshot for an active, recent, or persisted alignment state."""

    job_id: Optional[str] = None
    video_id: str
    transcript_id: Optional[int] = None
    transcript_version: Optional[int] = None
    selection_mode: Optional[str] = None
    lifecycle_status: str
    persisted_status: Optional[str] = None
    execution_stage: Optional[str] = None
    pending_run_id: Optional[int] = None
    result_run_id: Optional[int] = None
    reused_cached: bool = False
    reused_comment_count: int = 0
    newly_processed_comment_count: int = 0
    cancel_requested: bool = False
    retry_recommended: bool = False
    stale_pending_detected: bool = False
    error_message: Optional[str] = None
    accepted_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class CommentAlignmentCancelResponse(BaseModel):
    """Response returned by POST /comment-alignment/cancel."""

    job_id: str
    video_id: str
    transcript_id: int
    lifecycle_status: str
    cancel_requested: bool
    result_run_id: Optional[int] = None
    message: str


class CommentAlignmentTopicRefOut(BaseModel):
    """Historical topic snapshot reference attached to a segment match."""

    topic_id: int
    topic_index: int
    label: str
    keywords: list[str] = Field(default_factory=list)


class CommentAlignmentSegmentMatchOut(BaseModel):
    """Persisted accepted segment match (no raw embedding vectors)."""

    match_rank: int
    segment_id: int
    segment_index: int
    segment_start_seconds: Optional[float] = None
    segment_end_seconds: Optional[float] = None
    similarity_score: Optional[float] = None
    alignment_source: str
    supporting_evidence: list[str] = Field(default_factory=list)
    explicit_timestamp_seconds: Optional[float] = None
    explicit_timestamps: list[float] = Field(default_factory=list)
    timestamp_resolution_type: Optional[str] = None
    timestamp_distance_seconds: Optional[float] = None
    overlapping_segment_ids: list[int] = Field(default_factory=list)
    discussion_relation: Optional[str] = None
    evidence_group_id: Optional[int] = None
    topics: list[CommentAlignmentTopicRefOut] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CommentAlignmentDecisionOut(BaseModel):
    """Persisted per-comment alignment decision with current Comment text clearly labeled."""

    comment_id: int
    youtube_comment_id: str
    current_comment_text: str
    current_text_note: str = Field(
        default=(
            "current_comment_text reflects the current Comment row and may differ from "
            "the historical text if edited after the run."
        )
    )
    decision_status: str
    spam_status: str
    semantic_eligible: bool
    timestamp_eligible: bool
    primary_alignment_source: str
    top_similarity_score: Optional[float] = None
    reused_from_decision_id: Optional[int] = None
    rejection_reason: Optional[str] = None
    is_degraded: bool = False
    retry_recommended: bool = False
    accepted_matches: list[CommentAlignmentSegmentMatchOut] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CommentAlignmentOverviewResponse(BaseModel):
    """Read-only overview of comment alignment for a video/transcript."""

    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    run_id: Optional[int] = None
    currentness_status: str
    currentness_reasons: list[str] = Field(default_factory=list)
    latest_attempt_run_id: Optional[int] = None
    latest_attempt_status: Optional[str] = None
    result_status: Optional[str] = None
    readiness_status: Optional[str] = None
    semantic_status: Optional[str] = None
    semantic_ready: bool = False
    timestamp_ready: bool = False
    topic_attribution_status: Optional[str] = None
    is_degraded: bool = False
    retry_recommended: bool = False
    cache_eligible: bool = False
    total_comments: int = 0
    eligible_comments: int = 0
    matched_comments: int = 0
    unmatched_comments: int = 0
    excluded_comments: int = 0
    failed_comments: int = 0
    semantic_match_count: int = 0
    timestamp_match_count: int = 0
    timestamp_only_match_count: int = 0
    conflict_count: int = 0
    accepted_segment_match_count: int = 0
    reused_comment_count: int = 0
    newly_processed_comment_count: int = 0
    alignment_algorithm_version: Optional[str] = None
    preprocessing_version: Optional[str] = None
    embedding_model_name: Optional[str] = None
    embedding_model_revision: Optional[str] = None
    alignment_compatibility_fingerprint: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    created_at: Optional[datetime] = None


class CommentAlignmentMatchesResponse(BaseModel):
    """Paginated comment alignment decisions response."""

    video_id: str
    transcript_id: int
    transcript_version: int
    run_id: int
    # ``None`` only when the caller passed include_currentness=false, i.e. it
    # already has the status from the overview endpoint and does not want this
    # endpoint to repeat the check. It is never None for a default request, and
    # an unknown status is never reported as "current_verified".
    currentness_status: str | None
    total: int
    limit: int
    offset: int
    items: list[CommentAlignmentDecisionOut] = Field(default_factory=list)


class CommentAlignmentSingleMatchResponse(BaseModel):
    """Single-comment alignment decision response."""

    video_id: str
    transcript_id: int
    transcript_version: int
    run_id: int
    currentness_status: str
    decision: CommentAlignmentDecisionOut


class CommentAlignmentRunSummaryOut(BaseModel):
    """Summary of an alignment run or lifecycle attempt (no decisions/vectors)."""

    run_id: int
    transcript_id: int
    transcript_version: int
    selection_mode: str
    status: str
    is_complete_snapshot: bool
    historically_complete: Optional[bool] = None
    is_degraded: bool
    cache_eligible: bool
    retry_recommended: bool
    force_reprocess: bool
    total_comments: int
    eligible_comments: int
    matched_comments: int
    unmatched_comments: int
    excluded_comments: int
    failed_comments: int
    accepted_segment_match_count: int
    reused_comment_count: int
    newly_processed_comment_count: int
    alignment_compatibility_fingerprint: str
    topic_attribution_status: str
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime


class CommentAlignmentRunsResponse(BaseModel):
    """Paginated historical alignment run listing."""

    video_id: str
    transcript_id: int
    total: int
    limit: int
    offset: int
    runs: list[CommentAlignmentRunSummaryOut] = Field(default_factory=list)


class CommentAlignmentRunDetailResponse(BaseModel):
    """Explicit historical alignment run retrieval response."""

    video_id: str
    transcript_id: int
    transcript_version: int
    run_id: int
    is_historical: bool = True
    is_complete_snapshot: bool
    currentness_status: str
    run: CommentAlignmentRunSummaryOut
    overview: Optional[CommentAlignmentOverviewResponse] = None
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Module A Phase 5: Audience Sentiment Timeline
# ---------------------------------------------------------------------------


class SentimentTimelineCountsOut(BaseModel):
    """Raw comment counts for one aggregation unit. Never masked."""

    positive: int = 0
    negative: int = 0
    neutral: int = 0
    unlabeled: int = 0
    n_scored: int = 0
    n_total: int = 0


class SentimentTimelineMetricsOut(BaseModel):
    """Derived presentation metrics; all null when low_sample is true."""

    low_sample: bool
    percent_positive: Optional[float] = None
    percent_negative: Optional[float] = None
    percent_neutral: Optional[float] = None
    net_sentiment: Optional[float] = None
    mean_sentiment_confidence: Optional[float] = None


class SentimentTimelineSegmentOut(BaseModel):
    """Per-segment aggregate, the unit the display buckets are derived from."""

    segment_id: int
    segment_index: int
    position_rel_start: float
    position_rel_end: float
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    timing_source: Optional[str] = None
    is_placeable: bool
    n_comments: int
    counts: SentimentTimelineCountsOut
    metrics: SentimentTimelineMetricsOut
    source_breakdown: dict[str, int] = Field(default_factory=dict)
    reply_count: int = 0
    like_sum: int = 0


class SentimentTimelineBucketOut(BaseModel):
    """One display bucket. In timestamp mode bounds are seconds; otherwise 0-1."""

    bucket_index: int
    bucket_start: float
    bucket_end: float
    segment_ids: list[int] = Field(default_factory=list)
    n_comments: int
    counts: SentimentTimelineCountsOut
    metrics: SentimentTimelineMetricsOut
    source_breakdown: dict[str, int] = Field(default_factory=dict)
    reply_count: int = 0
    like_sum: int = 0
    approx_start_seconds: Optional[float] = None
    approx_end_seconds: Optional[float] = None


class SentimentTimelineTotalsOut(BaseModel):
    """Full accounting of every decision row in the run."""

    total_decisions: int = 0
    aggregated_comments: int = 0
    not_aggregated: dict[str, int] = Field(default_factory=dict)
    excluded_breakdown: dict[str, int] = Field(default_factory=dict)
    unlabeled_sentiment_count: int = 0
    reply_count: int = 0
    like_sum: int = 0
    dropped_no_rank1_match: int = 0
    dropped_inconsistent_decision: int = 0
    dropped_unknown_segment_comments: int = 0
    dropped_unplaceable_comments: int = 0
    dropped_unplaceable_segments: int = 0
    run_counters: dict[str, int] = Field(default_factory=dict)


class SentimentTimelineParametersOut(BaseModel):
    """What the server actually applied, and what it ignored and why."""

    mode: str
    # bucket_seconds is a float and bucket_count an int, so these stay untyped
    # rather than coercing a bucket_count of 20 into 20.0 in the response.
    applied: dict[str, Any] = Field(default_factory=dict)
    ignored: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class SentimentTimelineRunOut(BaseModel):
    """Identity of the Phase 4 alignment run the timeline was built from."""

    run_id: Optional[int] = None
    run_status: Optional[str] = None
    transcript_id: Optional[int] = None
    transcript_version: Optional[int] = None
    selection_mode: Optional[str] = None
    video_duration_seconds: Optional[float] = None
    relevance_gate_enabled: Optional[bool] = None
    alignment_compatibility_fingerprint: Optional[str] = None
    alignment_algorithm_version: Optional[str] = None
    preprocessing_version: Optional[str] = None
    embedding_model_name: Optional[str] = None
    embedding_model_revision: Optional[str] = None


class SentimentTimelineResponse(BaseModel):
    """Audience sentiment timeline computed on read from persisted Phase 4 results."""

    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    timeline_mode: str
    timeline_available: bool
    currentness_status: str
    currentness_reasons: list[str] = Field(default_factory=list)
    verification_ran: bool = False
    min_sample: int
    position_basis: str
    timeline_end_seconds: Optional[float] = None
    approx_times_available: bool = False
    approx_times_basis: Optional[str] = None
    parameters: SentimentTimelineParametersOut
    buckets: list[SentimentTimelineBucketOut] = Field(default_factory=list)
    include_segments: bool = False
    segments: list[SentimentTimelineSegmentOut] = Field(default_factory=list)
    totals: SentimentTimelineTotalsOut
    run: SentimentTimelineRunOut
    warnings: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
