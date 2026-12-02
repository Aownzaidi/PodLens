"""SQLAlchemy ORM models for PodLens.

Entities:
    Video           - one row per analyzed YouTube video.
    Comment         - one row per collected comment (original + processed text).
    CommentAnalysis - one-to-one with Comment: spam/sentiment predictions.
    AnalysisResult  - one row per analysis run of a video (aggregate stats,
                      important comments, LLM outputs, status).
"""
from __future__ import annotations

import enum
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AnalysisStatus(str, enum.Enum):
    PENDING = "pending"
    COLLECTING = "collecting"
    PREPROCESSING = "preprocessing"
    SPAM_DETECTION = "spam_detection"
    SENTIMENT_ANALYSIS = "sentiment_analysis"
    GENERATING_INSIGHTS = "generating_insights"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class SentimentLabel(str, enum.Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    url: Mapped[str] = mapped_column(String(512), nullable=False)
    title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    channel_title: Mapped[str | None] = mapped_column(String(256), nullable=True)
    channel_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    thumbnail_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    view_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    like_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comment_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comments_disabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    collected_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    comments: Mapped[list["Comment"]] = relationship(
        "Comment", back_populates="video", cascade="all, delete-orphan"
    )
    analyses: Mapped[list["AnalysisResult"]] = relationship(
        "AnalysisResult", back_populates="video", cascade="all, delete-orphan"
    )
    transcripts: Mapped[list["Transcript"]] = relationship(
        "Transcript",
        back_populates="video",
        cascade="all, delete-orphan",
        order_by="Transcript.version_number.asc()",
    )
    transcript_preference: Mapped["VideoTranscriptPreference | None"] = relationship(
        "VideoTranscriptPreference",
        back_populates="video",
        uselist=False,
        cascade="all, delete-orphan",
    )


class Comment(Base):
    __tablename__ = "comments"
    __table_args__ = (
        UniqueConstraint("video_id", "youtube_comment_id", name="uq_comment_video_ytid"),
        Index("ix_comments_video_id", "video_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), nullable=False)
    youtube_comment_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    parent_youtube_comment_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_reply: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    author_display_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    author_channel_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    processed_text: Mapped[str] = mapped_column(Text, nullable=False)

    like_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    reply_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    published_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    collected_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    video: Mapped["Video"] = relationship("Video", back_populates="comments")
    analysis: Mapped["CommentAnalysis | None"] = relationship(
        "CommentAnalysis",
        back_populates="comment",
        uselist=False,
        cascade="all, delete-orphan",
    )
    transcript_matches: Mapped[list["CommentTranscriptMatch"]] = relationship(
        "CommentTranscriptMatch",
        back_populates="comment",
        cascade="all, delete-orphan",
    )


class CommentAnalysis(Base):
    __tablename__ = "comment_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    comment_id: Mapped[int] = mapped_column(
        ForeignKey("comments.id"), unique=True, nullable=False, index=True
    )

    # Spam detection (BERT-tiny)
    is_spam: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    spam_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    spam_model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Sentiment analysis (RoBERTa) - only populated for non-spam comments
    sentiment_label: Mapped[SentimentLabel | None] = mapped_column(
        Enum(SentimentLabel), nullable=True
    )
    sentiment_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    sentiment_model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Importance ranking
    importance_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_important: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    analyzed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    comment: Mapped["Comment"] = relationship("Comment", back_populates="analysis")


class AnalysisResult(Base):
    __tablename__ = "analysis_results"
    __table_args__ = (Index("ix_analysis_results_video_id", "video_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), nullable=False)

    status: Mapped[AnalysisStatus] = mapped_column(
        Enum(AnalysisStatus), default=AnalysisStatus.PENDING, nullable=False
    )
    current_stage: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON-encoded list[str]

    total_comments_collected: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_comments_analyzed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    spam_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    spam_percentage: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    positive_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    negative_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    neutral_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    important_comment_ids: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list[int]

    audience_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    discussion_themes: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list[str]
    future_topics: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list[str]
    insights_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    insights_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    video: Mapped["Video"] = relationship("Video", back_populates="analyses")
    module_a_runs: Mapped[list["ModuleARun"]] = relationship(
        "ModuleARun",
        back_populates="analysis",
        cascade="all, delete-orphan",
    )


# ---------------------------------------------------------------------------
# Module A — Podcast Content Intelligence (Additive Tables)
# ---------------------------------------------------------------------------

def _enum_values(enum_cls: type[enum.Enum]) -> list[str]:
    return [member.value for member in enum_cls]


class TranscriptSourceType(str, enum.Enum):
    YOUTUBE_CAPTIONS = "youtube_captions"
    WHISPER = "whisper"
    UPLOADED_SRT = "uploaded_srt"
    UPLOADED_VTT = "uploaded_vtt"
    UPLOADED_TXT = "uploaded_txt"


class TranscriptStatus(str, enum.Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class TranscriptSelectionMode(str, enum.Enum):
    AUTOMATIC = "automatic"
    MANUAL = "manual"


class AlignmentSource(str, enum.Enum):
    SEMANTIC = "semantic"
    EXPLICIT_TIMESTAMP = "explicit_timestamp"
    UNMATCHED = "unmatched"


class ModuleARunStatus(str, enum.Enum):
    PENDING = "pending"
    EXTRACTING_TRANSCRIPT = "extracting_transcript"
    EXTRACTING_TOPICS = "extracting_topics"
    ALIGNING_COMMENTS = "aligning_comments"
    COMPUTING_TIMELINE = "computing_timeline"
    COMPLETED = "completed"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class Transcript(Base):
    __tablename__ = "transcripts"
    __table_args__ = (
        UniqueConstraint("video_id", "version_number", name="uq_transcript_video_version"),
        CheckConstraint("version_number >= 1", name="ck_transcript_version_positive"),
        Index("ix_transcripts_video_id", "video_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), nullable=False)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    source_type: Mapped[TranscriptSourceType] = mapped_column(
        Enum(
            TranscriptSourceType,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=False,
            length=32,
        ),
        nullable=False,
    )
    language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    raw_content: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp_available: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    status: Mapped[TranscriptStatus] = mapped_column(
        Enum(
            TranscriptStatus,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=False,
            length=32,
        ),
        default=TranscriptStatus.AVAILABLE,
        nullable=False,
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    video: Mapped["Video"] = relationship("Video", back_populates="transcripts")
    segments: Mapped[list["TranscriptSegment"]] = relationship(
        "TranscriptSegment",
        back_populates="transcript",
        cascade="all, delete-orphan",
        order_by="TranscriptSegment.segment_index.asc()",
    )
    topics: Mapped[list["PodcastTopic"]] = relationship(
        "PodcastTopic",
        back_populates="transcript",
        cascade="all, delete-orphan",
        order_by="PodcastTopic.topic_index.asc()",
    )
    comment_matches: Mapped[list["CommentTranscriptMatch"]] = relationship(
        "CommentTranscriptMatch",
        back_populates="transcript",
        cascade="all, delete-orphan",
    )
    module_a_runs: Mapped[list["ModuleARun"]] = relationship(
        "ModuleARun",
        back_populates="transcript",
    )
    segment_embeddings: Mapped[list["TranscriptSegmentEmbedding"]] = relationship(
        "TranscriptSegmentEmbedding",
        back_populates="transcript",
        cascade="all, delete-orphan",
    )
    summaries: Mapped[list["TranscriptSummary"]] = relationship(
        "TranscriptSummary",
        back_populates="transcript",
        cascade="all, delete-orphan",
        order_by="TranscriptSummary.summary_version.asc()",
    )
    processing_runs: Mapped[list["TranscriptProcessingRun"]] = relationship(
        "TranscriptProcessingRun",
        back_populates="transcript",
        cascade="all, delete-orphan",
        order_by="TranscriptProcessingRun.id.asc()",
    )


class VideoTranscriptPreference(Base):
    __tablename__ = "video_transcript_preferences"
    __table_args__ = (
        CheckConstraint(
            "(selection_mode = 'automatic' AND selected_transcript_id IS NULL) OR "
            "(selection_mode = 'manual' AND selected_transcript_id IS NOT NULL)",
            name="ck_preference_mode_target",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id"), unique=True, nullable=False, index=True
    )
    selected_transcript_id: Mapped[int | None] = mapped_column(
        ForeignKey("transcripts.id"), nullable=True
    )
    selection_mode: Mapped[TranscriptSelectionMode] = mapped_column(
        Enum(
            TranscriptSelectionMode,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=False,
            length=16,
        ),
        default=TranscriptSelectionMode.AUTOMATIC,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow, nullable=False
    )

    video: Mapped["Video"] = relationship("Video", back_populates="transcript_preference")
    selected_transcript: Mapped["Transcript | None"] = relationship(
        "Transcript", foreign_keys=[selected_transcript_id]
    )


class PodcastTopic(Base):
    __tablename__ = "podcast_topics"
    __table_args__ = (
        UniqueConstraint("transcript_id", "topic_index", name="uq_topic_transcript_index"),
        CheckConstraint("topic_index >= 0", name="ck_topic_index_non_negative"),
        CheckConstraint("segment_count >= 0", name="ck_topic_segment_count_non_negative"),
        CheckConstraint(
            "(start_seconds IS NULL AND end_seconds IS NULL) OR "
            "(start_seconds IS NOT NULL AND end_seconds IS NOT NULL AND start_seconds >= 0 AND end_seconds >= start_seconds)",
            name="ck_topic_timestamps_valid",
        ),
        Index("ix_podcast_topics_transcript_id", "transcript_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transcript_id: Mapped[int] = mapped_column(ForeignKey("transcripts.id"), nullable=False)
    topic_index: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String(256), nullable=False)
    keywords_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    representative_excerpt: Mapped[str | None] = mapped_column(Text, nullable=True)
    start_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    end_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    segment_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    transcript: Mapped["Transcript"] = relationship("Transcript", back_populates="topics")
    segment_links: Mapped[list["TopicSegmentLink"]] = relationship(
        "TopicSegmentLink",
        back_populates="topic",
        cascade="all, delete-orphan",
    )
    segments: Mapped[list["TranscriptSegment"]] = relationship(
        "TranscriptSegment",
        secondary="topic_segment_links",
        back_populates="topics",
        viewonly=True,
    )


class TranscriptSegment(Base):
    __tablename__ = "transcript_segments"
    __table_args__ = (
        UniqueConstraint("transcript_id", "segment_index", name="uq_segment_transcript_index"),
        CheckConstraint("segment_index >= 0", name="ck_segment_index_non_negative"),
        CheckConstraint(
            "(start_seconds IS NULL AND end_seconds IS NULL) OR "
            "(start_seconds IS NOT NULL AND end_seconds IS NOT NULL AND start_seconds >= 0 AND end_seconds >= start_seconds)",
            name="ck_segment_timestamps_valid",
        ),
        Index("ix_transcript_segments_transcript_id", "transcript_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transcript_id: Mapped[int] = mapped_column(ForeignKey("transcripts.id"), nullable=False)
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    end_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)

    transcript: Mapped["Transcript"] = relationship("Transcript", back_populates="segments")
    topic_links: Mapped[list["TopicSegmentLink"]] = relationship(
        "TopicSegmentLink",
        back_populates="segment",
        cascade="all, delete-orphan",
    )
    topics: Mapped[list["PodcastTopic"]] = relationship(
        "PodcastTopic",
        secondary="topic_segment_links",
        back_populates="segments",
        viewonly=True,
    )
    comment_matches: Mapped[list["CommentTranscriptMatch"]] = relationship(
        "CommentTranscriptMatch",
        back_populates="segment",
        cascade="all, delete-orphan",
    )
    embeddings: Mapped[list["TranscriptSegmentEmbedding"]] = relationship(
        "TranscriptSegmentEmbedding",
        back_populates="segment",
        cascade="all, delete-orphan",
    )


class TopicSegmentLink(Base):
    __tablename__ = "topic_segment_links"
    __table_args__ = (
        Index("ix_topic_segment_links_topic_id", "topic_id"),
        Index("ix_topic_segment_links_segment_id", "segment_id"),
    )

    topic_id: Mapped[int] = mapped_column(
        ForeignKey("podcast_topics.id"), primary_key=True, nullable=False
    )
    segment_id: Mapped[int] = mapped_column(
        ForeignKey("transcript_segments.id"), primary_key=True, nullable=False
    )

    topic: Mapped["PodcastTopic"] = relationship(
        "PodcastTopic", back_populates="segment_links"
    )
    segment: Mapped["TranscriptSegment"] = relationship(
        "TranscriptSegment", back_populates="topic_links"
    )


class CommentTranscriptMatch(Base):
    __tablename__ = "comment_transcript_matches"
    __table_args__ = (
        UniqueConstraint("comment_id", "transcript_id", name="uq_match_comment_transcript"),
        CheckConstraint(
            "similarity_score >= -1.0 AND similarity_score <= 1.0",
            name="ck_match_similarity_range",
        ),
        CheckConstraint(
            "threshold_used >= 0.0 AND threshold_used <= 1.0",
            name="ck_match_threshold_range",
        ),
        CheckConstraint(
            "explicit_timestamp_seconds IS NULL OR explicit_timestamp_seconds >= 0.0",
            name="ck_match_explicit_ts_non_negative",
        ),
        CheckConstraint(
            "(is_matched = 0 AND alignment_source = 'unmatched' AND segment_id IS NULL) OR "
            "(is_matched = 1 AND alignment_source IN ('semantic', 'explicit_timestamp') AND segment_id IS NOT NULL)",
            name="ck_match_state_consistency",
        ),
        Index("ix_matches_comment_id", "comment_id"),
        Index("ix_matches_transcript_id", "transcript_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    comment_id: Mapped[int] = mapped_column(ForeignKey("comments.id"), nullable=False)
    transcript_id: Mapped[int] = mapped_column(ForeignKey("transcripts.id"), nullable=False)
    segment_id: Mapped[int | None] = mapped_column(
        ForeignKey("transcript_segments.id"), nullable=True, index=True
    )
    similarity_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    threshold_used: Mapped[float] = mapped_column(Float, default=0.35, nullable=False)
    is_matched: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    explicit_timestamp_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    alignment_source: Mapped[AlignmentSource] = mapped_column(
        Enum(
            AlignmentSource,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=False,
            length=32,
        ),
        default=AlignmentSource.UNMATCHED,
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    comment: Mapped["Comment"] = relationship("Comment", back_populates="transcript_matches")
    transcript: Mapped["Transcript"] = relationship("Transcript", back_populates="comment_matches")
    segment: Mapped["TranscriptSegment | None"] = relationship(
        "TranscriptSegment", back_populates="comment_matches"
    )


class ModuleARun(Base):
    __tablename__ = "module_a_runs"
    __table_args__ = (
        CheckConstraint("matched_count >= 0", name="ck_module_a_matched_non_negative"),
        CheckConstraint("unmatched_count >= 0", name="ck_module_a_unmatched_non_negative"),
        Index("ix_module_a_runs_analysis_id", "analysis_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analysis_results.id"), nullable=False)
    transcript_id: Mapped[int | None] = mapped_column(
        ForeignKey("transcripts.id"), nullable=True, index=True
    )
    status: Mapped[ModuleARunStatus] = mapped_column(
        Enum(
            ModuleARunStatus,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=False,
            length=32,
        ),
        default=ModuleARunStatus.PENDING,
        nullable=False,
    )
    matched_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    unmatched_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    timeline_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    analysis: Mapped["AnalysisResult"] = relationship(
        "AnalysisResult", back_populates="module_a_runs"
    )
    transcript: Mapped["Transcript | None"] = relationship(
        "Transcript", back_populates="module_a_runs"
    )


# ---------------------------------------------------------------------------
# Module A — Phase 3 Additive Tables (Embeddings, Summaries & Processing Runs)
# ---------------------------------------------------------------------------

class TranscriptSummaryStatus(str, enum.Enum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"


class TranscriptProcessingStatus(str, enum.Enum):
    PENDING = "pending"
    EMBEDDING = "embedding"
    CLUSTERING = "clustering"
    SUMMARIZING = "summarizing"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class TranscriptSegmentEmbedding(Base):
    """Compact float32 dense embedding cache per transcript segment, model & revision."""

    __tablename__ = "transcript_segment_embeddings"
    __table_args__ = (
        UniqueConstraint(
            "segment_id",
            "model_name",
            "model_revision",
            name="uq_seg_emb_segment_model_rev",
        ),
        CheckConstraint("embedding_dim > 0", name="ck_seg_emb_dim_positive"),
        Index(
            "ix_seg_emb_transcript_model_rev",
            "transcript_id",
            "model_name",
            "model_revision",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transcript_id: Mapped[int] = mapped_column(
        ForeignKey("transcripts.id"), nullable=False, index=True
    )
    segment_id: Mapped[int] = mapped_column(
        ForeignKey("transcript_segments.id"), nullable=False, index=True
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_revision: Mapped[str] = mapped_column(String(128), nullable=False)
    text_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    transcript: Mapped["Transcript"] = relationship(
        "Transcript", back_populates="segment_embeddings"
    )
    segment: Mapped["TranscriptSegment"] = relationship(
        "TranscriptSegment", back_populates="embeddings"
    )


class TranscriptSummary(Base):
    """Versioned transcript episode summaries with persistent chunk checkpoints."""

    __tablename__ = "transcript_summaries"
    __table_args__ = (
        UniqueConstraint(
            "transcript_id",
            "summary_version",
            name="uq_summary_transcript_version",
        ),
        CheckConstraint("summary_version >= 1", name="ck_summary_version_positive"),
        Index(
            "ix_summaries_lookup",
            "transcript_id",
            "content_hash",
            "model_name",
            "prompt_version",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transcript_id: Mapped[int] = mapped_column(
        ForeignKey("transcripts.id"), nullable=False, index=True
    )
    summary_version: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[TranscriptSummaryStatus] = mapped_column(
        Enum(
            TranscriptSummaryStatus,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=False,
            length=32,
        ),
        nullable=False,
    )
    summary_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    key_points_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    chunk_summaries_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    token_usage_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_force_reprocessed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow, nullable=False
    )

    transcript: Mapped["Transcript"] = relationship("Transcript", back_populates="summaries")


class TranscriptProcessingRun(Base):
    """Execution audit log for Phase 3 transcript processing (independent of analysis_results)."""

    __tablename__ = "transcript_processing_runs"
    __table_args__ = (
        CheckConstraint("topic_count >= 0", name="ck_proc_run_topic_count_non_negative"),
        Index("ix_proc_runs_transcript_status", "transcript_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transcript_id: Mapped[int] = mapped_column(
        ForeignKey("transcripts.id"), nullable=False, index=True
    )
    status: Mapped[TranscriptProcessingStatus] = mapped_column(
        Enum(
            TranscriptProcessingStatus,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=False,
            length=32,
        ),
        default=TranscriptProcessingStatus.PENDING,
        nullable=False,
    )
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    algorithm_version: Mapped[str] = mapped_column(String(64), nullable=False)
    config_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    topic_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    topics_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    summary_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    warnings_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    force_reprocess: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    transcript: Mapped["Transcript"] = relationship(
        "Transcript", back_populates="processing_runs"
    )
