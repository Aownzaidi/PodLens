"""SQLAlchemy ORM models for PodLens.

Entities:
    Video           - one row per analyzed YouTube video.
    Comment         - one row per collected comment (original + processed text).
    CommentAnalysis - one-to-one with Comment: spam/sentiment predictions.
    AnalysisResult  - one row per analysis run of a video (aggregate stats,
                      important comments, LLM outputs, status).
    User            - one row per account that may sign in (email+password and/or
                      Google OpenID). Standalone: nothing references it.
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
from sqlalchemy.sql.elements import ClauseElement


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _enum_values(enum_cls: type[enum.Enum]) -> list[str]:
    return [member.value for member in enum_cls]


class _LegacyCompatibleEnum(Enum):
    """Non-native VARCHAR Enum storing lowercase `.value` while reading/filtering legacy `.name` rows.

    Existing SQLite rows in `comment_analyses` and `analysis_results` store uppercase
    enum member names (`'POSITIVE'`, `'COMPLETED'`) written before `values_callable`
    was standardized. Keeping `values_callable=_enum_values` + `native_enum=False`
    ensures PostgreSQL compatibility while remaining backward-compatible with legacy
    SQLite records without modifying existing data.
    """

    cache_ok = True

    class Comparator(Enum.Comparator):
        def _expand_variants(self, value):
            if isinstance(value, enum.Enum):
                variants = [value.value]
                if value.name != value.value:
                    variants.append(value.name)
                return variants
            if isinstance(value, str):
                variants = [value]
                low = value.lower()
                up = value.upper()
                if low not in variants:
                    variants.append(low)
                if up not in variants:
                    variants.append(up)
                return variants
            return [value]

        def __eq__(self, other):
            if other is None or isinstance(other, ClauseElement):
                return super().__eq__(other)
            return self.in_(self._expand_variants(other))

        def __ne__(self, other):
            if other is None or isinstance(other, ClauseElement):
                return super().__ne__(other)
            return self.not_in(self._expand_variants(other))

        def in_(self, other):
            if isinstance(other, (list, tuple, set, frozenset)):
                expanded = []
                for item in other:
                    for variant in self._expand_variants(item):
                        if variant not in expanded:
                            expanded.append(variant)
                return super().in_(expanded)
            return super().in_(other)

        def not_in(self, other):
            if isinstance(other, (list, tuple, set, frozenset)):
                expanded = []
                for item in other:
                    for variant in self._expand_variants(item):
                        if variant not in expanded:
                            expanded.append(variant)
                return super().not_in(expanded)
            return super().not_in(other)

    comparator_factory = Comparator

    def __init__(self, *enums, **kwargs):
        kwargs.setdefault("values_callable", _enum_values)
        kwargs.setdefault("native_enum", False)
        kwargs.setdefault("create_constraint", False)
        kwargs.setdefault("length", 32)
        super().__init__(*enums, **kwargs)
        self._legacy_lookup: dict[str, enum.Enum] = {}
        if self.enum_class is not None:
            for member in self.enum_class:
                self._legacy_lookup[member.name] = member
                self._legacy_lookup[member.name.lower()] = member
                self._legacy_lookup[str(member.value).lower()] = member

    def _object_value_for_elem(self, elem):
        if elem in self._object_lookup:
            return self._object_lookup[elem]
        if isinstance(elem, str):
            stripped = elem.strip()
            if stripped in self._legacy_lookup:
                return self._legacy_lookup[stripped]
            lowered = stripped.lower()
            if lowered in self._legacy_lookup:
                return self._legacy_lookup[lowered]
        return super()._object_value_for_elem(elem)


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


#: Written into ``CommentAnalysis.sentiment_model_version`` for a comment that is
#: in another language. Such a comment is never spam and never gets a sentiment,
#: so that column is unused for it and records *why* the sentiment is missing --
#: which keeps the label out of the SentimentLabel enum, whose stored VARCHAR is
#: only as wide as its longest value and could not hold a longer one.
OTHER_LANGUAGE_MARKER = "other_language"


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
    user_videos: Mapped[list["UserVideo"]] = relationship(
        "UserVideo",
        back_populates="video",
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
    alignment_decisions: Mapped[list["CommentAlignmentDecision"]] = relationship(
        "CommentAlignmentDecision",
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
        _LegacyCompatibleEnum(SentimentLabel), nullable=True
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
    __table_args__ = (
        Index("ix_analysis_results_video_id", "video_id"),
        Index("ix_analysis_results_user_id", "user_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"), nullable=False)
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )

    status: Mapped[AnalysisStatus] = mapped_column(
        _LegacyCompatibleEnum(AnalysisStatus), default=AnalysisStatus.PENDING, nullable=False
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
    user: Mapped["User | None"] = relationship("User", back_populates="analyses")
    module_a_runs: Mapped[list["ModuleARun"]] = relationship(
        "ModuleARun",
        back_populates="analysis",
        cascade="all, delete-orphan",
    )


# ---------------------------------------------------------------------------
# Module A — Podcast Content Intelligence (Additive Tables)
# ---------------------------------------------------------------------------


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
    alignment_runs: Mapped[list["CommentAlignmentRun"]] = relationship(
        "CommentAlignmentRun",
        back_populates="transcript",
        cascade="all, delete-orphan",
        order_by="CommentAlignmentRun.id.asc()",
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
    alignment_segment_matches: Mapped[list["CommentAlignmentSegmentMatch"]] = relationship(
        "CommentAlignmentSegmentMatch",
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
            "(is_matched = FALSE AND alignment_source = 'unmatched' AND segment_id IS NULL) OR "
            "(is_matched = TRUE AND alignment_source IN ('semantic', 'explicit_timestamp') AND segment_id IS NOT NULL)",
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


# ---------------------------------------------------------------------------
# Module A — Phase 4 Stage 4 Additive Alignment Persistence & Caching Tables
# ---------------------------------------------------------------------------


class CommentAlignmentRunStatus(str, enum.Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    SEMANTIC_ONLY_COMPLETED = "semantic_only_completed"
    TIMESTAMP_ONLY_COMPLETED = "timestamp_only_completed"
    PARTIAL_TIMESTAMP_ONLY = "partial_timestamp_only"
    NO_ELIGIBLE_COMMENTS = "no_eligible_comments"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class CommentAlignmentRun(Base):
    """Authoritative Phase 4 alignment execution snapshot, compatibility & counters."""

    __tablename__ = "comment_alignment_runs"
    __table_args__ = (
        CheckConstraint("transcript_version_snapshot >= 1", name="ck_align_run_tx_ver_pos"),
        CheckConstraint("embedding_dimensions > 0", name="ck_align_run_emb_dim_pos"),
        CheckConstraint(
            "video_duration_seconds IS NULL OR video_duration_seconds > 0.0",
            name="ck_align_run_vid_dur_pos",
        ),
        CheckConstraint("total_comments >= 0", name="ck_align_run_total_nonneg"),
        CheckConstraint("eligible_comments >= 0", name="ck_align_run_eligible_nonneg"),
        CheckConstraint("matched_comments >= 0", name="ck_align_run_matched_nonneg"),
        CheckConstraint("unmatched_comments >= 0", name="ck_align_run_unmatched_nonneg"),
        CheckConstraint("excluded_comments >= 0", name="ck_align_run_excluded_nonneg"),
        CheckConstraint("failed_comments >= 0", name="ck_align_run_failed_nonneg"),
        CheckConstraint("semantic_match_count >= 0", name="ck_align_run_sem_cnt_nonneg"),
        CheckConstraint("timestamp_match_count >= 0", name="ck_align_run_ts_cnt_nonneg"),
        CheckConstraint("timestamp_only_match_count >= 0", name="ck_align_run_ts_only_nonneg"),
        CheckConstraint("conflict_count >= 0", name="ck_align_run_conflict_nonneg"),
        CheckConstraint("accepted_segment_match_count >= 0", name="ck_align_run_acc_seg_nonneg"),
        CheckConstraint("reused_comment_count >= 0", name="ck_align_run_reused_nonneg"),
        CheckConstraint("newly_processed_comment_count >= 0", name="ck_align_run_new_nonneg"),
        Index("ix_align_runs_transcript_created", "transcript_id", "id"),
        Index(
            "ix_align_runs_compat_status",
            "transcript_id",
            "alignment_compatibility_fingerprint",
            "status",
            "id",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transcript_id: Mapped[int] = mapped_column(
        ForeignKey("transcripts.id", ondelete="CASCADE"), nullable=False
    )
    transcript_version_snapshot: Mapped[int] = mapped_column(Integer, nullable=False)
    video_id_snapshot: Mapped[str] = mapped_column(String(32), nullable=False)
    selection_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    result_metadata_schema_version: Mapped[str] = mapped_column(String(32), nullable=False)

    status: Mapped[CommentAlignmentRunStatus] = mapped_column(
        Enum(
            CommentAlignmentRunStatus,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=False,
            length=32,
        ),
        nullable=False,
    )
    readiness_status: Mapped[str] = mapped_column(String(64), nullable=False)
    semantic_status: Mapped[str] = mapped_column(String(32), nullable=False)
    semantic_ready: Mapped[bool] = mapped_column(Boolean, nullable=False)
    timestamp_ready: Mapped[bool] = mapped_column(Boolean, nullable=False)
    is_degraded: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    cache_eligible: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    retry_recommended: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    force_reprocess: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    alignment_algorithm_version: Mapped[str] = mapped_column(String(64), nullable=False)
    preprocessing_version: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    embedding_model_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    embedding_dimensions: Mapped[int] = mapped_column(Integer, nullable=False)

    video_duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    transcript_segment_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    topic_attribution_status: Mapped[str] = mapped_column(String(32), nullable=False)
    topic_attribution_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_comment_snapshot_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    alignment_compatibility_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    configuration_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)

    total_comments: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    eligible_comments: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    matched_comments: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    unmatched_comments: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    excluded_comments: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_comments: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    semantic_match_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    timestamp_match_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    timestamp_only_match_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    conflict_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    accepted_segment_match_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    reused_comment_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    newly_processed_comment_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    warnings_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow, nullable=False
    )

    transcript: Mapped["Transcript"] = relationship(
        "Transcript", back_populates="alignment_runs"
    )
    decisions: Mapped[list["CommentAlignmentDecision"]] = relationship(
        "CommentAlignmentDecision",
        back_populates="alignment_run",
        cascade="all, delete-orphan",
        order_by="CommentAlignmentDecision.id.asc()",
    )


class CommentAlignmentDecision(Base):
    """Immutable per-comment alignment decision snapshot belonging to a run."""

    __tablename__ = "comment_alignment_decisions"
    __table_args__ = (
        UniqueConstraint("alignment_run_id", "comment_id", name="uq_align_decision_run_comment"),
        CheckConstraint(
            "spam_status IN ('spam', 'not_spam', 'unknown')",
            name="ck_align_decision_spam_status",
        ),
        CheckConstraint(
            "expected_match_count >= 0",
            name="ck_align_decision_expected_cnt_nonneg",
        ),
        CheckConstraint(
            "(is_matched = TRUE AND expected_match_count >= 1 AND "
            "outcome_status IN ('matched_semantic', 'matched_timestamp_only', 'matched_semantic_and_timestamp')) "
            "OR (is_matched = FALSE AND expected_match_count = 0 AND "
            "outcome_status IN ('unmatched', 'unresolved_conflict', 'excluded', 'failed'))",
            name="ck_align_decision_state_consistency",
        ),
        Index(
            "ix_align_decisions_cache_lookup",
            "transcript_id",
            "alignment_compatibility_fingerprint",
            "comment_id",
            "comment_content_hash",
            "cache_eligible",
            "id",
        ),
        Index("ix_align_decisions_comment_id", "comment_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alignment_run_id: Mapped[int] = mapped_column(
        ForeignKey("comment_alignment_runs.id", ondelete="CASCADE"), nullable=False
    )
    transcript_id: Mapped[int] = mapped_column(
        ForeignKey("transcripts.id", ondelete="CASCADE"), nullable=False
    )
    comment_id: Mapped[int] = mapped_column(
        ForeignKey("comments.id", ondelete="CASCADE"), nullable=False
    )
    youtube_comment_id_snapshot: Mapped[str] = mapped_column(String(64), nullable=False)
    comment_content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    alignment_compatibility_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)

    spam_status: Mapped[str] = mapped_column(String(16), nullable=False)
    outcome_status: Mapped[str] = mapped_column(String(40), nullable=False)
    is_matched: Mapped[bool] = mapped_column(Boolean, nullable=False)
    semantic_evaluated: Mapped[bool] = mapped_column(Boolean, nullable=False)
    cache_eligible: Mapped[bool] = mapped_column(Boolean, nullable=False)
    retry_recommended: Mapped[bool] = mapped_column(Boolean, nullable=False)
    evidence_conflict: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    rejection_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ambiguity_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expected_match_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    parsed_timestamps_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    timestamp_outcomes_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    diagnostic_candidates_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    warnings_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)

    reused_from_decision_id: Mapped[int | None] = mapped_column(
        ForeignKey("comment_alignment_decisions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    alignment_run: Mapped["CommentAlignmentRun"] = relationship(
        "CommentAlignmentRun", back_populates="decisions"
    )
    comment: Mapped["Comment"] = relationship(
        "Comment", back_populates="alignment_decisions"
    )
    segment_matches: Mapped[list["CommentAlignmentSegmentMatch"]] = relationship(
        "CommentAlignmentSegmentMatch",
        back_populates="decision",
        cascade="all, delete-orphan",
        order_by="CommentAlignmentSegmentMatch.rank.asc()",
    )


class CommentAlignmentSegmentMatch(Base):
    """Zero or more ranked accepted transcript segment matches per comment decision."""

    __tablename__ = "comment_alignment_segment_matches"
    __table_args__ = (
        UniqueConstraint(
            "decision_id",
            "segment_id",
            name="uq_align_seg_match_decision_segment",
        ),
        UniqueConstraint(
            "decision_id",
            "rank",
            name="uq_align_seg_match_decision_rank",
        ),
        CheckConstraint("rank >= 1", name="ck_align_seg_match_rank_pos"),
        CheckConstraint("segment_index_snapshot >= 0", name="ck_align_seg_match_idx_nonneg"),
        CheckConstraint(
            "similarity_score IS NULL OR (similarity_score >= -1.0 AND similarity_score <= 1.0)",
            name="ck_align_seg_match_sim_range",
        ),
        CheckConstraint(
            "raw_similarity_score IS NULL OR (raw_similarity_score >= -1.0 AND raw_similarity_score <= 1.0)",
            name="ck_align_seg_match_raw_sim_range",
        ),
        CheckConstraint(
            "threshold_used IS NULL OR (threshold_used >= 0.0 AND threshold_used <= 1.0)",
            name="ck_align_seg_match_thresh_range",
        ),
        CheckConstraint(
            "explicit_timestamp_seconds IS NULL OR explicit_timestamp_seconds >= 0.0",
            name="ck_align_seg_match_ts_nonneg",
        ),
        CheckConstraint(
            "timestamp_distance_seconds IS NULL OR timestamp_distance_seconds >= 0.0",
            name="ck_align_seg_match_dist_nonneg",
        ),
        CheckConstraint(
            "alignment_source IN ('semantic', 'explicit_timestamp')",
            name="ck_align_seg_match_source_valid",
        ),
        CheckConstraint(
            "(segment_start_seconds_snapshot IS NULL AND segment_end_seconds_snapshot IS NULL) OR "
            "(segment_start_seconds_snapshot IS NOT NULL AND segment_end_seconds_snapshot IS NOT NULL "
            "AND segment_start_seconds_snapshot >= 0.0 AND segment_end_seconds_snapshot >= segment_start_seconds_snapshot)",
            name="ck_align_seg_match_timing_pair",
        ),
        Index("ix_align_seg_matches_segment_id", "segment_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    decision_id: Mapped[int] = mapped_column(
        ForeignKey("comment_alignment_decisions.id", ondelete="CASCADE"), nullable=False
    )
    segment_id: Mapped[int] = mapped_column(
        ForeignKey("transcript_segments.id", ondelete="CASCADE"), nullable=False
    )
    segment_index_snapshot: Mapped[int] = mapped_column(Integer, nullable=False)
    segment_start_seconds_snapshot: Mapped[float | None] = mapped_column(Float, nullable=True)
    segment_end_seconds_snapshot: Mapped[float | None] = mapped_column(Float, nullable=True)

    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    similarity_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_similarity_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    threshold_used: Mapped[float | None] = mapped_column(Float, nullable=True)
    alignment_source: Mapped[str] = mapped_column(String(32), nullable=False)
    supporting_evidence_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)

    explicit_timestamp_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    explicit_timestamps_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    timestamp_resolution_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    timestamp_distance_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    overlapping_segment_ids_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)

    discussion_relation: Mapped[str | None] = mapped_column(String(40), nullable=True)
    evidence_group_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    topic_attribution_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    warnings_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    decision: Mapped["CommentAlignmentDecision"] = relationship(
        "CommentAlignmentDecision", back_populates="segment_matches"
    )
    segment: Mapped["TranscriptSegment"] = relationship(
        "TranscriptSegment", back_populates="alignment_segment_matches"
    )


class User(Base):
    """An account that may sign in to PodLens.

    Deliberately standalone: no foreign key points at this table and it points at
    nothing, so adding it changes no existing query and no existing row. Analyses
    stay un-owned -- authentication here gates *access* to the API, it does not
    introduce per-user data partitioning.

    Two sign-in methods share one row:
      * email + password -- ``password_hash`` holds a bcrypt digest.
      * Google OpenID     -- ``google_sub`` holds the provider's stable subject id.
    A Google-only account has ``password_hash`` NULL; a password-only account has
    ``google_sub`` NULL; an account that has used both has both, linked on first
    Google sign-in by matching the verified email.

    ``is_approved`` is the project-team gate: a new account can sign in and see
    its own status, but every /api/* route stays closed until someone approves it
    (scripts/approve_user.py, or an ADMIN_EMAILS entry which self-approves).
    """

    __tablename__ = "users"
    __table_args__ = (
        # Belt and braces next to the column-level unique=True: the lowercasing is
        # done in application code, so the constraint is what actually guarantees
        # one row per address.
        UniqueConstraint("email", name="uq_users_email"),
        UniqueConstraint("google_sub", name="uq_users_google_sub"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # Always stored lowercased (see app.services.auth_service.normalize_email), so a
    # plain equality lookup is a case-insensitive lookup without a functional index.
    email: Mapped[str] = mapped_column(String(320), nullable=False, index=True)
    name: Mapped[str | None] = mapped_column(String(200), nullable=True)

    # NULL for an account that has only ever signed in through Google.
    password_hash: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # NULL until the account's first Google sign-in.
    google_sub: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)

    is_approved: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Password-login throttling. Reset to (0, NULL) on every successful sign-in.
    failed_attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    interests: Mapped[list["UserInterest"]] = relationship(
        "UserInterest", back_populates="user", cascade="all, delete-orphan"
    )
    bookmarks: Mapped[list["UserBookmark"]] = relationship(
        "UserBookmark", back_populates="user", cascade="all, delete-orphan"
    )
    analyses: Mapped[list["AnalysisResult"]] = relationship(
        "AnalysisResult", back_populates="user"
    )
    user_videos: Mapped[list["UserVideo"]] = relationship(
        "UserVideo", back_populates="user", cascade="all, delete-orphan"
    )

    @property
    def role(self) -> str:
        return "admin" if self.is_admin else "user"


class YouTubeSearchCache(Base):
    """TTL cache for YouTube Data API discovery feeds, searches, and video metadata.

    Prevents exhausting the 10,000 units/day YouTube quota across repeated page loads
    and searches without maintaining a standalone static podcast catalog.
    """

    __tablename__ = "youtube_search_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cache_key: Mapped[str] = mapped_column(String(256), unique=True, index=True, nullable=False)
    cache_kind: Mapped[str] = mapped_column(String(32), nullable=False)  # "feed" | "search" | "video"
    results_json: Mapped[str] = mapped_column(Text, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime, index=True, nullable=False)


class UserInterest(Base):
    """Persistent discovery interest tags for signed-in users (guests use sessionStorage)."""

    __tablename__ = "user_interests"
    __table_args__ = (
        UniqueConstraint("user_id", "topic_tag", name="uq_user_interests_user_tag"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    topic_tag: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="interests")


class UserBookmark(Base):
    """Saved podcast video bookmarks for signed-in users."""

    __tablename__ = "user_bookmarks"
    __table_args__ = (
        UniqueConstraint("user_id", "video_id", name="uq_user_bookmarks_user_video"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    video_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    channel_title: Mapped[str | None] = mapped_column(String(256), nullable=True)
    thumbnail_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="bookmarks")


class UserVideo(Base):
    """Per-user ownership of analyzed podcast videos (isolates history & workspace data)."""

    __tablename__ = "user_videos"
    __table_args__ = (
        UniqueConstraint("user_id", "video_id", name="uq_user_videos_user_video"),
        Index("ix_user_videos_user_id", "user_id"),
        Index("ix_user_videos_video_id", "video_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    video_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("videos.id", ondelete="CASCADE"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="user_videos")
    video: Mapped["Video"] = relationship("Video", back_populates="user_videos")

