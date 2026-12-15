"""Typed annotation, split, and validation schemas for Phase 4 Stage 7 evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AnnotationCategory(str, Enum):
    DIRECT_SEMANTIC = "direct_semantic"
    PARAPHRASED = "paraphrased"
    EXPLICIT_TIMESTAMP = "explicit_timestamp"
    MULTIPLE_RELEVANT_SEGMENTS = "multiple_relevant_segments"
    GENERIC = "generic"
    SPAM = "spam"
    OFF_TOPIC = "off_topic"
    HARD_NEGATIVES = "hard_negatives"
    TXT_TRANSCRIPT = "txt_transcript"
    AMBIGUOUS_SARCASTIC_MULTILINGUAL = "ambiguous_sarcastic_multilingual"


# Target category counts (targets only, not guarantees; total = 140)
TARGET_CATEGORY_COUNTS: dict[str, int] = {
    AnnotationCategory.DIRECT_SEMANTIC.value: 15,
    AnnotationCategory.PARAPHRASED.value: 20,
    AnnotationCategory.EXPLICIT_TIMESTAMP.value: 20,
    AnnotationCategory.MULTIPLE_RELEVANT_SEGMENTS.value: 10,
    AnnotationCategory.GENERIC.value: 15,
    AnnotationCategory.SPAM.value: 10,
    AnnotationCategory.OFF_TOPIC.value: 15,
    AnnotationCategory.HARD_NEGATIVES.value: 15,
    AnnotationCategory.TXT_TRANSCRIPT.value: 10,
    AnnotationCategory.AMBIGUOUS_SARCASTIC_MULTILINGUAL.value: 10,
}

LEAKAGE_PREVENTION_RULE = (
    "Split strictly by PODCAST (video_id), never by comment. "
    "Held-out test podcast annotations must NEVER be inspected, queried, or referenced "
    "during threshold grid search, error analysis, or calibration on the dev set. "
    "Only after freezing the recommended configuration on dev podcasts is the held-out set evaluated once."
)


@dataclass(frozen=True)
class AnnotationItem:
    """Gold annotation record for a single (comment_id, transcript_id) pair."""

    comment_id: int
    video_id: str
    transcript_id: int
    transcript_version: int
    category: str
    gold_relevant_segment_ids: list[int] = field(default_factory=list)
    gold_primary_segment_id: int | None = None
    gold_topic_labels: list[str] = field(default_factory=list)
    gold_topic_ids: list[int] = field(default_factory=list)
    explicit_timestamp_seconds: float | None = None
    is_spam_or_noise: bool = False
    is_ambiguous: bool = False
    annotator_notes: str = ""


@dataclass(frozen=True)
class BlindTranscriptSegment:
    """Transcript segment shown to annotators (no predictions or scores)."""

    segment_id: int
    segment_index: int
    start_seconds: float | None
    end_seconds: float | None
    text: str


@dataclass(frozen=True)
class BlindCommentRow:
    """Unlabeled comment row shown to annotators (no predictions or scores)."""

    comment_id: int
    youtube_comment_id: str
    video_id: str
    transcript_id: int
    transcript_version: int
    comment_text: str


@dataclass(frozen=True)
class BlindAnnotationSheet:
    """Complete blind annotation packet for one podcast transcript."""

    video_id: str
    video_title: str | None
    transcript_id: int
    transcript_version: int
    source_type: str
    timestamp_available: bool
    segments: list[BlindTranscriptSegment]
    comments: list[BlindCommentRow]


@dataclass(frozen=True)
class AnnotationValidationReport:
    """Result of validating a filled annotation dataset."""

    valid: bool
    total_items: int
    category_counts: dict[str, int]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PodcastSplitDesign:
    """Podcast-level dev vs held-out test split contract."""

    dev_video_ids: list[str]
    held_out_video_ids: list[str]
    leakage_rule: str = LEAKAGE_PREVENTION_RULE
