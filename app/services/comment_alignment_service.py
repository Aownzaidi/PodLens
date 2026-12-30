"""Module A — Phase 4 Stage 2: Comment preparation, timestamp parsing & embedding integration.

Stage 2 responsibilities only:
- Non-destructive preparation of existing Comment / CommentAnalysis records.
- Deterministic extraction & validation of explicit YouTube-style timestamps.
- Conservative filtering of spam, empty, URL/mention/emoji-only & generic noise
  without discarding short technical acronyms (AI, ML, API, RAG, SQL, AWS) or negation.
- Structured SHA-256 content hashing for future Stage 4 incremental caching.
- Shared MiniLM comment encoding via EmbeddingService.encode_texts().
- Wrapper reusing Phase 3 EmbeddingService.embed_transcript_segments() & cache.

Explicitly deferred to Stage 3+: cosine matching, similarity thresholds, multi-segment
selection, topic attribution, match persistence, and alignment API endpoints.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, joinedload

from app.config import Settings, get_settings
from app.core.exceptions import (
    InvalidTranscriptSelectionError,
    ModelInferenceError,
    ModelNotAvailableError,
    TranscriptUnavailableError,
    VideoNotFoundError,
)
from app.database import repository
from app.database.connection import SessionLocal
from app.models.database_models import (
    Comment,
    PodcastTopic,
    TopicSegmentLink,
    Transcript,
    TranscriptSegment,
    TranscriptSelectionMode,
    TranscriptStatus,
)

if TYPE_CHECKING:
    from app.services.comment_matching import (
        AlignmentMatchingConfig,
        CommentAlignmentResult,
        TranscriptTopicAttributionMap,
    )
from app.services.embedding_service import (
    EmbeddingService,
    _resolve_hf_cached_commit,
    compute_segment_text_hash,
    get_shared_embedding_service,
)
from app.services import spam_rules
from app.services.topic_service import preprocess_segment_for_nlp
from app.services.transcript_intelligence_service import DirtySessionError
from app.utils.text_processing import clean_comment_text, replace_urls

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\S)@[A-Za-z0-9_.-]+")
_MULTISPACE_RE = re.compile(r"\s+")
_UNIT_NORM_TOLERANCE = 1e-3

# Captures colon-separated numeric expressions as whole tokens (including 4+ parts
# and optional leading minus sign when not immediately preceded by a digit range)
# so malformed tokens are never sliced into valid-looking substrings.
_TIMESTAMP_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_:])(?:(?<!\d)(?P<sign>-))?(?P<body>\d+(?::\d+){1,10})(?![A-Za-z0-9_]|:\d|\.\d|,\d)"
)

_CLOCK_SUFFIX_RE = re.compile(r"^\s*(?:a\.?m\.?|p\.?m\.?)\b", re.IGNORECASE)
_CLOCK_PREFIX_RE = re.compile(
    r"(?:\bwoke up at|\bwent to bed at|\bbedtime at|\blunch at|\bdinner at|\bbreakfast at|\bclock|\bat work at|\bschool at)\s*$",
    re.IGNORECASE,
)
_SCORE_OR_RATIO_PREFIX_RE = re.compile(
    r"(?:\bscoreline|\bscore(?:\s+(?:is|was|of))?|\baspect\s+ratio|\bratio(?:\s+of)?|\bodds(?:\s+of)?|\bresolution(?:\s+of)?)\s*:?\s*$",
    re.IGNORECASE,
)
_SCORE_OR_RATIO_SUFFIX_RE = re.compile(
    r"^\s*(?:scoreline|score|aspect\s+ratio|ratio|odds|resolution)\b",
    re.IGNORECASE,
)

# Whole-comment conservative generic praise / greeting / filler patterns.
# Never anchored partially inside substantive text.
_GENERIC_COMMENT_RE = re.compile(
    r"^(?:"
    r"first(?:\s+comment|\s+here)?|early(?:\s+crew)?|pinned"
    r"|(?:(?:so|very|really|super)\s+)?(?:great|good|nice|awesome|amazing|love|loved|cool|interesting|fantastic|excellent|wonderful|super|helpful|informative|brilliant|best|solid|fire|dope)(?:\s+(?:video|vid|podcast|episode|pod|show|ep|content|channel|work|job|one|stuff|talk|chat|discussion|interview|listen))?"
    r"|(?:thank you|thanks|thx|tysm|thank u)(?:\s+(?:so\s+much|guys|bro|man|for\s+(?:sharing|uploading|posting|this|making\s+this|the\s+(?:video|podcast|episode|talk))))?"
    r"|love\s+(?:it|this|you|you guys|this podcast|this channel|the show|this episode)"
    r"|following|subscribed|subbed|keep it up|keep going|well said|so true|facts|agreed|i agree|same|exactly|true|this|lol|lmao|haha+|yes+|yeah+|yep|nope|ok|okay|wow|nice one"
    r"|(?:hi|hello|hey)(?:\s+(?:everyone|everybody|all|guys|there))?(?:\s+from\s+[\w\s]{2,30})?"
    r"|watching\s+from\s+[\w\s]{2,30}"
    r")$"
)


# ---------------------------------------------------------------------------
# Part 7B revision (Step R2): rule-based relevance gate, pre-alignment only.
#
# Runs after all existing Stage 2 exclusions (spam/empty/url/mention/emoji/generic)
# and before the comment is marked semantic_eligible. Gate rules and thresholds below
# are FROZEN after dev-only tuning (see evaluation/relevance_gate_tuning.py and its
# report); do not hand-edit without re-running that tuning pass. Podcast-agnostic by
# design: no rule or lexicon below references any specific video/comment.
# ---------------------------------------------------------------------------

# near_empty: gate if <= this many non-function-word tokens remain.
# Frozen after dev-only tuning (evaluation/relevance_gate_tuning.py): N=1 was the
# recall-maximizing value with zero false blocks on dev must-not-gate categories.
_GATE_NEAR_EMPTY_MAX_TOKENS = 1

# praise_reaction_only: ignored when counting "remaining tokens" (pure function words).
_GATE_FUNCTION_WORDS = frozenset(
    {
        "a", "an", "the", "is", "it", "its", "this", "that", "so", "very", "really",
        "too", "much", "for", "of", "and", "to", "i", "you", "your", "my", "we", "our",
        "on", "in", "at", "with", "from", "all", "just", "me", "us",
    }
)

# praise_reaction_only lexicon: general reaction/praise/greeting tokens, not tied to
# any topic or video content.
_GATE_PRAISE_LEXICON = frozenset(
    {
        "good", "great", "nice", "awesome", "amazing", "love", "loved", "cool",
        "interesting", "fantastic", "excellent", "wonderful", "super", "helpful",
        "informative", "brilliant", "best", "solid", "fire", "dope", "thanks",
        "thank", "thx", "tysm", "wow", "perfect", "beautiful", "incredible",
        "inspiring", "inspiration", "appreciate", "appreciated", "grateful",
        "blessed", "powerful", "moving", "touching", "true", "agreed", "agree",
        "exactly", "same", "facts", "yes", "yeah", "yep", "ok", "okay",
        "podcast", "video", "episode", "conversation", "discussion", "information",
        "life", "people", "content", "channel", "work", "job", "one", "stuff",
        "talk", "chat", "show", "ep", "listen",
    }
)

_GATE_GUEST_META_REQUEST_RE = re.compile(
    r"\b(?:please\s+)?(?:bring|invite)\s+\w"
    r"|\bpodcast\s+with\s+\w"
    r"|\bnext\s+podcast\s+with\b"
    r"|\bplease\s+do\s+a\s+podcast\b",
    re.IGNORECASE,
)

_GATE_VIEWER_META_RE = re.compile(
    r"\bwho(?:'s|\s+is)\s+here\b"
    r"|\bimprove\s+my\s+(?:english|listening)\b"
    r"|\bpractice\s+my\s+(?:english|listening)\b",
    re.IGNORECASE,
)

# Overlap guard: a shared token must clear this IDF rarity bar (computed over the
# video's own transcript segments) to count toward the shared-rare-token guard,
# in addition to never being a domain-common word (regardless of IDF).
# Frozen after dev-only tuning: K=3 was the recall-maximizing value with zero false
# blocks on dev must-not-gate categories (see evaluation/relevance_gate_tuning_report.json).
_GATE_OVERLAP_MIN_SHARED_RARE_TOKENS = 3
_GATE_OVERLAP_IDF_RARE_THRESHOLD = 1.5

# Domain-common stoplist: words that are common across *any* podcast and must never
# by themselves count as "specific/rare" evidence of topical overlap, even if they
# happen to have a high raw IDF value within a single short transcript.
_GATE_OVERLAP_DOMAIN_STOPLIST = frozenset(
    {
        "podcast", "video", "episode", "conversation", "discussion", "information",
        "life", "people", "thanks", "thank", "love", "great", "good", "amazing",
        "helpful",
    }
)

# Part 7B revision Step R2.2 bugfix: standard English stopwords + the gate's own
# function-word list, both excluded from ever counting as "rare" for the shared-
# rare-token guard. The chosen IDF bar (_GATE_OVERLAP_IDF_RARE_THRESHOLD=1.5) is a
# smoothed-IDF threshold: idf=log((n+1)/(df+1))+1 >= 1.5 only requires a token to be
# absent from roughly the top ~40% most-frequent-document tokens, which is a very
# low bar by design -- it was always meant to be paired with stopword removal, so
# that only content words are ever compared against it. That stopword-removal step
# was missing (R2/R2.1 only filtered a small domain stoplist), which let ordinary
# function words such as "it", "so", "could", "please" register as "rare" purely
# because this is a short, sparse-vocabulary transcript, not because they carry
# topical content. Fixed by excluding sklearn's ENGLISH_STOP_WORDS and the gate's
# own _GATE_FUNCTION_WORDS from rare_tokens at index-build time (same place the
# domain stoplist and metadata-token exclusions already apply), plus a defensive
# filter at guard-check time so a future caller cannot bypass this by constructing
# a TranscriptRelevanceIndex directly. The IDF formula and threshold are correct in
# form (smoothed IDF; "rarer" direction is correctly ">="; document unit is the
# transcript segment) and were not changed.
_GATE_RARE_TOKEN_STOPWORDS = frozenset(ENGLISH_STOP_WORDS)

# Quote-overlap guard: a verbatim shared run of at least this many characters with
# the transcript (after lowercasing/whitespace-normalizing both sides) suppresses
# gating, since the commenter is quoting the transcript.
_GATE_QUOTE_MIN_CHARS = 20

_GATE_TOKEN_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class TranscriptRelevanceIndex:
    """Per-video lookup built once from transcript segment text, used only by the
    relevance gate's overlap guards. Never used for matching/ranking."""

    rare_tokens: frozenset[str]
    normalized_full_text: str


def _tokenize_for_gate(text: str) -> list[str]:
    return _GATE_TOKEN_RE.findall((text or "").lower())


def build_transcript_relevance_index(
    segment_texts: Sequence[str],
    *,
    video_title: str | None = None,
    channel_title: str | None = None,
) -> TranscriptRelevanceIndex:
    """Build the IDF-based rare-token set and normalized full text for the overlap guards.

    IDF is computed purely over this video's own transcript segments (document
    frequency per segment), so the index is podcast-agnostic and never depends on
    any other video's text.

    Part 7B revision Step R2.1: tokens appearing in this video's own ``video_title``
    or ``channel_title`` metadata are excluded from ``rare_tokens``, even if they are
    IDF-rare within the transcript. Host/guest/channel names are rare by construction
    (they recur throughout a transcript but are proper nouns, not topical content), so
    without this exclusion the shared_rare_token_guard was rescuing generic comments
    that merely named a person (e.g. a host or guest) rather than engaging with
    substantive content. Computed from this video's own metadata only -- never from
    any comment text -- so it introduces no leakage.
    """
    n_segments = len(segment_texts)
    if n_segments == 0:
        return TranscriptRelevanceIndex(rare_tokens=frozenset(), normalized_full_text="")

    metadata_tokens = frozenset(
        _tokenize_for_gate(video_title or "") + _tokenize_for_gate(channel_title or "")
    )

    doc_freq: dict[str, int] = {}
    for seg_text in segment_texts:
        seen_in_seg = set(_tokenize_for_gate(seg_text))
        for tok in seen_in_seg:
            doc_freq[tok] = doc_freq.get(tok, 0) + 1

    rare_tokens: set[str] = set()
    for tok, df in doc_freq.items():
        if (
            tok in _GATE_OVERLAP_DOMAIN_STOPLIST
            or tok in metadata_tokens
            or tok in _GATE_RARE_TOKEN_STOPWORDS
            or tok in _GATE_FUNCTION_WORDS
        ):
            continue
        idf = math.log((n_segments + 1) / (df + 1)) + 1.0
        if idf >= _GATE_OVERLAP_IDF_RARE_THRESHOLD:
            rare_tokens.add(tok)

    normalized_full_text = _MULTISPACE_RE.sub(" ", " ".join(segment_texts)).strip().lower()
    return TranscriptRelevanceIndex(
        rare_tokens=frozenset(rare_tokens), normalized_full_text=normalized_full_text
    )


def _gate_content_tokens_for_overlap(tokens: Sequence[str]) -> set[str]:
    """Content-only token set for the shared-rare-token guard: never counts a
    stopword/function word as evidence, regardless of its IDF within a given
    transcript (see _GATE_RARE_TOKEN_STOPWORDS docstring)."""
    return {
        t for t in set(tokens) if t not in _GATE_RARE_TOKEN_STOPWORDS and t not in _GATE_FUNCTION_WORDS
    }


def _gate_guard_shared_rare_tokens(tokens: Sequence[str], relevance_index: TranscriptRelevanceIndex) -> bool:
    content_tokens = _gate_content_tokens_for_overlap(tokens)
    shared = sum(1 for t in content_tokens if t in relevance_index.rare_tokens)
    return shared >= _GATE_OVERLAP_MIN_SHARED_RARE_TOKENS


def _gate_guard_quote_overlap(candidate_text: str, relevance_index: TranscriptRelevanceIndex) -> bool:
    normalized = _MULTISPACE_RE.sub(" ", candidate_text).strip().lower()
    transcript_text = relevance_index.normalized_full_text
    if len(normalized) < _GATE_QUOTE_MIN_CHARS or not transcript_text:
        return False
    for start in range(0, len(normalized) - _GATE_QUOTE_MIN_CHARS + 1):
        window = normalized[start : start + _GATE_QUOTE_MIN_CHARS]
        if window in transcript_text:
            return True
    return False


def _evaluate_relevance_gate_params(
    candidate_text: str,
    *,
    has_explicit_timestamp: bool,
    relevance_index: TranscriptRelevanceIndex | None,
    near_empty_max_tokens: int,
    min_shared_rare_tokens: int,
) -> tuple[str | None, str | None]:
    """Parameterized gate evaluation. Used directly by evaluation/relevance_gate_tuning.py
    to grid-search thresholds on dev only; production code should call
    evaluate_relevance_gate(), which pins the frozen tuned values below."""
    if has_explicit_timestamp:
        return None, "explicit_timestamp_guard"

    tokens = _tokenize_for_gate(candidate_text)
    content_tokens = [t for t in tokens if t not in _GATE_FUNCTION_WORDS]

    rule: str | None = None
    if len(content_tokens) <= near_empty_max_tokens:
        rule = "near_empty"
    elif content_tokens and all(t in _GATE_PRAISE_LEXICON for t in content_tokens):
        rule = "praise_reaction_only"
    elif _GATE_GUEST_META_REQUEST_RE.search(candidate_text):
        rule = "guest_meta_request"
    elif _GATE_VIEWER_META_RE.search(candidate_text):
        rule = "viewer_meta"

    if rule is None:
        return None, None

    if relevance_index is not None:
        overlap_content_tokens = _gate_content_tokens_for_overlap(tokens)
        shared = sum(1 for t in overlap_content_tokens if t in relevance_index.rare_tokens)
        if shared >= min_shared_rare_tokens:
            return None, "shared_rare_token_guard"
        if _gate_guard_quote_overlap(candidate_text, relevance_index):
            return None, "quote_overlap_guard"

    return rule, None


def evaluate_relevance_gate(
    candidate_text: str,
    *,
    has_explicit_timestamp: bool,
    relevance_index: TranscriptRelevanceIndex | None,
) -> tuple[str | None, str | None]:
    """Return (gate_reason, guard_that_suppressed). At most one of the two is non-None.

    gate_reason is one of: "near_empty", "praise_reaction_only", "guest_meta_request",
    "viewer_meta", or None if no rule fired. A guard firing always wins over a rule.
    Thresholds are the FROZEN dev-tuned values; see module docstring above.
    """
    return _evaluate_relevance_gate_params(
        candidate_text,
        has_explicit_timestamp=has_explicit_timestamp,
        relevance_index=relevance_index,
        near_empty_max_tokens=_GATE_NEAR_EMPTY_MAX_TOKENS,
        min_shared_rare_tokens=_GATE_OVERLAP_MIN_SHARED_RARE_TOKENS,
    )


# ---------------------------------------------------------------------------
# Stage 2 Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedTimestampRef:
    raw_text: str
    seconds: float | None
    source_start: int
    source_end: int
    syntax_valid: bool
    duration_valid: bool | None
    within_transcript_coverage: bool | None
    duration_status: str
    context_ambiguous: bool
    usable_for_alignment: bool
    boundary_tolerated: bool = False
    rejection_reason: str | None = None


@dataclass(frozen=True)
class PreparedComment:
    comment_id: int
    youtube_comment_id: str
    is_reply: bool
    parent_youtube_comment_id: str | None
    original_text: str
    processed_text: str | None
    semantic_text: str
    spam_status: str  # "spam" | "not_spam" | "other_language" | "unknown"
    is_generic: bool
    semantic_eligible: bool
    timestamp_eligible: bool
    parsed_timestamps: list[ParsedTimestampRef] = field(default_factory=list)
    usable_timestamps: list[ParsedTimestampRef] = field(default_factory=list)
    exclusion_reason: str | None = None
    warnings: list[str] = field(default_factory=list)
    comment_content_hash: str = ""
    gate_reason: str | None = None  # Part 7B revision Step R2: bare rule name, if gated


@dataclass(frozen=True)
class PreparedCommentEmbeddings:
    prepared_comments: list[PreparedComment]
    encoded_comment_ids: list[int]
    failed_comment_ids: list[int]
    embeddings: np.ndarray
    embedding_model_name: str
    embedding_model_revision: str | None
    embedding_dim: int
    eligible_count: int
    encoded_count: int
    excluded_count: int
    unknown_spam_count: int
    timestamp_eligible_count: int = 0
    warnings: list[str] = field(default_factory=list)
    status: str = "completed"  # "completed" | "no_eligible_comments" | "failed"
    error_message: str | None = None

    def vector_for_comment_id(self, comment_id: int) -> np.ndarray | None:
        """Return the prepared float32 vector view for comment_id without copying."""
        for row_idx, cid in enumerate(self.encoded_comment_ids):
            if cid == comment_id:
                return self.embeddings[row_idx]
        return None


@dataclass(frozen=True)
class SegmentTimingMetadata:
    """Validated segment identity and timing interval preserved independently of vector availability."""

    segment_id: int
    segment_index: int
    start_seconds: float | None
    end_seconds: float | None
    timing_valid: bool


@dataclass(frozen=True)
class PreparedTranscriptEmbeddings:
    transcript_id: int
    transcript_version: int | None
    segment_ids: list[int]
    segment_indices: list[int]
    segment_start_seconds: list[float | None]
    segment_end_seconds: list[float | None]
    embeddings: np.ndarray
    total_segments: int
    usable_segments: int
    cached_count: int
    newly_embedded_count: int
    embedding_model_name: str
    embedding_model_revision: str | None
    embedding_dim: int
    timestamp_available: bool
    coverage_start_seconds: float | None = None
    coverage_end_seconds: float | None = None
    warnings: list[str] = field(default_factory=list)
    status: str = "reused_cached"  # "reused_cached" | "newly_generated" | "unavailable" | "failed"
    error_message: str | None = None
    segment_timings: list[SegmentTimingMetadata] = field(default_factory=list)


@dataclass(frozen=True)
class PreparedAlignmentInputs:
    """Alignment-ready inputs distinguishing semantic matrix vs timestamp readiness.

    `ready_for_matching` mirrors `semantic_ready` (valid non-empty unit-normalized
    comment and transcript embedding matrices with compatible model metadata).
    `timestamp_ready` tracks whether independent positional timestamp candidates exist
    for a timestamped transcript, even if semantic encoding failed or had 0 eligible
    semantic comments.
    """

    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    comment_embeddings: PreparedCommentEmbeddings
    transcript_embeddings: PreparedTranscriptEmbeddings
    unknown_spam_count: int
    warnings: list[str] = field(default_factory=list)
    ready_for_matching: bool = False
    semantic_ready: bool = False
    timestamp_ready: bool = False
    readiness_status: str = "no_eligible_comments"
    video_duration_seconds: float | None = None


# ---------------------------------------------------------------------------
# Timestamp Extraction & Duration / Coverage Validation
# ---------------------------------------------------------------------------


def _url_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _URL_RE.finditer(text)]


def _overlaps_spans(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    for s_start, s_end in spans:
        if start < s_end and end > s_start:
            return True
    return False


def _detect_context_ambiguity(
    text: str, start: int, end: int, first_part: int, num_parts: int
) -> str | None:
    prefix = text[max(0, start - 28) : start]
    suffix = text[end : min(len(text), end + 24)]

    if _CLOCK_SUFFIX_RE.search(suffix):
        return "clock_time_context"
    if num_parts == 2 and 0 <= first_part <= 23 and _CLOCK_PREFIX_RE.search(prefix):
        return "clock_time_context"

    if num_parts == 2 and (
        _SCORE_OR_RATIO_PREFIX_RE.search(prefix) or _SCORE_OR_RATIO_SUFFIX_RE.search(suffix)
    ):
        return "score_or_ratio_context"
    return None


def _normalize_optional_duration(video_duration_seconds: float | None) -> tuple[float | None, bool]:
    """Validate authoritative video duration safely; return `(valid_seconds_or_None, was_invalid)`."""
    if video_duration_seconds is None:
        return None, False
    if isinstance(video_duration_seconds, bool):
        return None, True
    try:
        val = float(video_duration_seconds)
    except (TypeError, ValueError):
        return None, True
    if not math.isfinite(val) or val <= 0.0:
        return None, True
    return val, False


def _validate_coverage_bounds(
    transcript_coverage_start: float | None,
    transcript_coverage_end: float | None,
) -> tuple[float | None, float | None]:
    if transcript_coverage_start is None or transcript_coverage_end is None:
        return None, None
    if isinstance(transcript_coverage_start, bool) or isinstance(transcript_coverage_end, bool):
        return None, None
    try:
        c_start = float(transcript_coverage_start)
        c_end = float(transcript_coverage_end)
    except (TypeError, ValueError):
        return None, None
    if not (math.isfinite(c_start) and math.isfinite(c_end)) or c_start < 0.0 or c_end < c_start:
        return None, None
    return c_start, c_end


def _rejected_ts_ref(
    *,
    raw_token: str,
    seconds: float | None,
    start: int,
    end: int,
    syntax_valid: bool,
    context_ambiguous: bool,
    rejection_reason: str,
) -> ParsedTimestampRef:
    return ParsedTimestampRef(
        raw_text=raw_token,
        seconds=seconds,
        source_start=start,
        source_end=end,
        syntax_valid=syntax_valid,
        duration_valid=None,
        within_transcript_coverage=None,
        duration_status="not_applicable",
        context_ambiguous=context_ambiguous,
        usable_for_alignment=False,
        boundary_tolerated=False,
        rejection_reason=rejection_reason,
    )


def _parse_timestamp_internal(
    text: str | None,
    *,
    timestamp_available: bool = True,
    video_duration_seconds: float | None = None,
    transcript_coverage_start: float | None = None,
    transcript_coverage_end: float | None = None,
    max_timestamp_hours: int = 24,
    duration_tolerance_seconds: float = 2.0,
) -> tuple[list[ParsedTimestampRef], list[tuple[int, int]]]:
    """Parse explicit timestamps per occurrence and track spans safe for semantic stripping."""
    if not text:
        return [], []

    if isinstance(duration_tolerance_seconds, bool):
        raise ValueError("duration_tolerance_seconds must be a finite non-negative float.")
    tol = float(duration_tolerance_seconds)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(
            f"duration_tolerance_seconds must be finite and >= 0.0; got {duration_tolerance_seconds!r}."
        )

    urls = _url_spans(text)
    max_seconds = max(1, int(max_timestamp_hours)) * 3600
    valid_duration, _ = _normalize_optional_duration(video_duration_seconds)
    cov_start, cov_end = _validate_coverage_bounds(
        transcript_coverage_start, transcript_coverage_end
    )
    has_known_duration = valid_duration is not None
    has_coverage = cov_start is not None and cov_end is not None

    refs: list[ParsedTimestampRef] = []
    strip_spans: list[tuple[int, int]] = []
    seen_seconds: set[float] = set()

    for match in _TIMESTAMP_TOKEN_RE.finditer(text):
        start, end = match.span()
        if _overlaps_spans(start, end, urls):
            continue

        raw_token = match.group(0)
        sign = match.group("sign")
        body = match.group("body")

        if sign == "-":
            refs.append(
                _rejected_ts_ref(
                    raw_token=raw_token,
                    seconds=None,
                    start=start,
                    end=end,
                    syntax_valid=False,
                    context_ambiguous=False,
                    rejection_reason="negative_timestamp",
                )
            )
            continue

        parts = body.split(":")
        if len(parts) > 3:
            refs.append(
                _rejected_ts_ref(
                    raw_token=raw_token,
                    seconds=None,
                    start=start,
                    end=end,
                    syntax_valid=False,
                    context_ambiguous=False,
                    rejection_reason="too_many_components",
                )
            )
            continue

        parsed_seconds: float | None = None
        syntax_err: str | None = None
        first_val = int(parts[0])

        if len(parts) == 2:
            mins_str, secs_str = parts
            if len(secs_str) != 2:
                syntax_err = "malformed_seconds"
            elif len(mins_str) > 4:
                syntax_err = "exceeds_max_timestamp_hours"
            else:
                mins = int(mins_str)
                secs = int(secs_str)
                if secs < 0 or secs >= 60:
                    syntax_err = "invalid_seconds"
                else:
                    parsed_seconds = float(mins * 60 + secs)
        else:  # len(parts) == 3 (H:MM:SS)
            hrs_str, mins_str, secs_str = parts
            if len(secs_str) != 2 or len(mins_str) != 2:
                syntax_err = "malformed_time_components"
            elif len(hrs_str) > 3:
                syntax_err = "exceeds_max_timestamp_hours"
            else:
                hrs = int(hrs_str)
                mins = int(mins_str)
                secs = int(secs_str)
                if mins < 0 or mins >= 60:
                    syntax_err = "invalid_minutes"
                elif secs < 0 or secs >= 60:
                    syntax_err = "invalid_seconds"
                else:
                    parsed_seconds = float(hrs * 3600 + mins * 60 + secs)

        if syntax_err is not None or parsed_seconds is None:
            refs.append(
                _rejected_ts_ref(
                    raw_token=raw_token,
                    seconds=None,
                    start=start,
                    end=end,
                    syntax_valid=False,
                    context_ambiguous=False,
                    rejection_reason=syntax_err or "malformed_timestamp",
                )
            )
            continue

        if parsed_seconds > max_seconds:
            refs.append(
                _rejected_ts_ref(
                    raw_token=raw_token,
                    seconds=parsed_seconds,
                    start=start,
                    end=end,
                    syntax_valid=False,
                    context_ambiguous=False,
                    rejection_reason="exceeds_max_timestamp_hours",
                )
            )
            continue

        # Contextual ambiguity must be evaluated per occurrence BEFORE deduplication
        ambig_reason = _detect_context_ambiguity(text, start, end, first_val, len(parts))
        if ambig_reason is not None:
            refs.append(
                _rejected_ts_ref(
                    raw_token=raw_token,
                    seconds=parsed_seconds,
                    start=start,
                    end=end,
                    syntax_valid=True,
                    context_ambiguous=True,
                    rejection_reason=ambig_reason,
                )
            )
            continue

        # Valid non-ambiguous timestamp span -> eligible to strip cleanly from semantic_text
        strip_spans.append((start, end))

        if parsed_seconds in seen_seconds:
            continue
        seen_seconds.add(parsed_seconds)

        # Duration & transcript coverage classification (distinct & honest)
        duration_valid: bool | None = None
        within_cov: bool | None = None
        duration_status: str
        usable = False
        boundary_tolerated = False
        rejection_reason: str | None = None

        if has_known_duration:
            assert valid_duration is not None
            if parsed_seconds > valid_duration + tol:
                duration_valid = False
                within_cov = False if (timestamp_available and has_coverage) else None
                duration_status = "outside_video_duration"
                rejection_reason = "outside_video_duration"
            else:
                duration_valid = True
                used_vid_tol = parsed_seconds > valid_duration
                if not timestamp_available:
                    duration_status = "untimestamped_transcript"
                    rejection_reason = "untimestamped_transcript"
                elif has_coverage:
                    assert cov_start is not None and cov_end is not None
                    if parsed_seconds < cov_start - tol or parsed_seconds > cov_end + tol:
                        within_cov = False
                        duration_status = "outside_transcript_coverage"
                        rejection_reason = "outside_transcript_coverage"
                    else:
                        within_cov = True
                        used_cov_tol = parsed_seconds < cov_start or parsed_seconds > cov_end
                        boundary_tolerated = used_vid_tol or used_cov_tol
                        duration_status = (
                            "within_boundary_tolerance"
                            if boundary_tolerated
                            else "within_video_and_transcript"
                        )
                        usable = True
                else:
                    duration_status = "unknown_duration"
                    rejection_reason = "unknown_transcript_coverage"
        else:
            # Authoritative video duration unavailable (never coerce missing/invalid -> 0.0)
            if not timestamp_available:
                duration_status = "untimestamped_transcript"
                rejection_reason = "untimestamped_transcript"
            elif has_coverage:
                assert cov_start is not None and cov_end is not None
                if parsed_seconds < cov_start - tol or parsed_seconds > cov_end + tol:
                    within_cov = False
                    duration_status = "outside_transcript_coverage"
                    rejection_reason = "outside_transcript_coverage"
                else:
                    within_cov = True
                    boundary_tolerated = parsed_seconds < cov_start or parsed_seconds > cov_end
                    duration_status = (
                        "within_boundary_tolerance_duration_unknown"
                        if boundary_tolerated
                        else "within_transcript_coverage_duration_unknown"
                    )
                    usable = True
            else:
                duration_status = "unknown_duration"
                rejection_reason = "unknown_transcript_coverage"

        refs.append(
            ParsedTimestampRef(
                raw_text=raw_token,
                seconds=parsed_seconds,
                source_start=start,
                source_end=end,
                syntax_valid=True,
                duration_valid=duration_valid,
                within_transcript_coverage=within_cov,
                duration_status=duration_status,
                context_ambiguous=False,
                usable_for_alignment=usable,
                boundary_tolerated=boundary_tolerated,
                rejection_reason=rejection_reason,
            )
        )

    return refs, strip_spans


def parse_comment_timestamps(
    text: str | None,
    *,
    timestamp_available: bool = True,
    video_duration_seconds: float | None = None,
    transcript_coverage_start: float | None = None,
    transcript_coverage_end: float | None = None,
    max_timestamp_hours: int = 24,
    duration_tolerance_seconds: float = 2.0,
) -> list[ParsedTimestampRef]:
    """Extract and validate YouTube-style timestamps from raw comment text."""
    refs, _ = _parse_timestamp_internal(
        text,
        timestamp_available=timestamp_available,
        video_duration_seconds=video_duration_seconds,
        transcript_coverage_start=transcript_coverage_start,
        transcript_coverage_end=transcript_coverage_end,
        max_timestamp_hours=max_timestamp_hours,
        duration_tolerance_seconds=duration_tolerance_seconds,
    )
    return refs


# ---------------------------------------------------------------------------
# Deterministic Comment Content Hashing
# ---------------------------------------------------------------------------


#: Values the ``spam_status`` column accepts (CHECK constraint
#: ``ck_align_decision_spam_status`` plus the persistence validators in
#: alignment_repository). "other_language" is deliberately NOT one of them.
PERSISTED_SPAM_STATUSES = frozenset({"spam", "not_spam", "unknown"})


def hash_spam_status(spam_status: str, *, other_language: bool) -> str:
    """The spam state as it goes *into the content hash*, not into the column.

    An other-language comment is stored as ``not_spam`` because that is what the
    column allows, but its alignment decision is an exclusion. Without this the
    two states would share a hash and a comment that stopped being
    other-language would be served its stale excluded decision from the cache.

    Both callers that build the hash -- the preparer here and the currentness
    check in ``alignment_repository`` -- must go through this one function, or
    the live hash would never match the stored one.
    """
    if other_language and spam_status == "not_spam":
        return "not_spam+other_language"
    return spam_status


def compute_comment_content_hash(
    *,
    original_text: str,
    processed_text: str | None,
    spam_status: str,
    is_reply: bool = False,
    parent_youtube_comment_id: str | None = None,
    preprocessing_version: str = "prep-v1.0",
    filter_spam: bool = True,
    relevance_gate_enabled: bool = False,
) -> str:
    """Compute unambiguous structured SHA-256 hash over comment preparation inputs.

    Deliberately excludes transcript/video duration context so per-comment identity
    remains decoupled from transcript versions. ``relevance_gate_enabled`` is included
    (like ``filter_spam``) because it changes Stage 2 eligibility output even though the
    gate's overlap guards separately consult transcript text at the exclusion-decision
    level (see TranscriptRelevanceIndex) -- the resulting alignment_compatibility_fingerprint
    (not this hash) is what actually separates gated vs non-gated cached runs; this flag
    is included here too for defense-in-depth parity with filter_spam.
    """
    payload = {
        "v": str(preprocessing_version),
        "filter_spam": bool(filter_spam),
        "original_text": original_text if original_text is not None else "",
        "processed_text": processed_text,
        "spam_status": str(spam_status),
        "is_reply": bool(is_reply),
        "parent_youtube_comment_id": parent_youtube_comment_id,
    }
    # Gate OFF (the default) must reproduce every previously persisted content hash
    # exactly -- only add this key to the payload when the gate is actually enabled.
    if relevance_gate_enabled:
        payload["relevance_gate_enabled"] = True
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Non-Destructive Comment Preparation
# ---------------------------------------------------------------------------


def _remove_spans_cleanly(text: str, spans: Sequence[tuple[int, int]]) -> str:
    if not spans:
        return text
    ordered = sorted(spans)
    pieces: list[str] = []
    cursor = 0
    for s_start, s_end in ordered:
        chunk_before = text[cursor:s_start]
        # Avoid orphaned prepositions directly introducing a standalone timestamp
        chunk_before = re.sub(
            r"(?:(?<=^)|(?<=\s))(?:at|around|@)\s*$",
            "",
            chunk_before,
            flags=re.IGNORECASE,
        )
        pieces.append(chunk_before)
        cursor = s_end
        # Trim immediate separator dash/colon directly after removed timestamp
        while cursor < len(text) and text[cursor] in (" ", "\t"):
            cursor += 1
        if cursor < len(text) and text[cursor] in ("-", ":"):
            cursor += 1
    pieces.append(text[cursor:])
    joined = " ".join(pieces)
    # Remove punctuation immediately orphaned before punctuation (e.g. "at 12:34?" -> "?")
    joined = re.sub(r"\s+([?!.,;:])", r"\1", joined)
    return _MULTISPACE_RE.sub(" ", joined).strip(" -:\t\n\r")


def _strip_timestamps_safely(
    working_text: str,
    *,
    raw_source: str,
    max_timestamp_hours: int,
) -> str:
    """Identify timestamp tokens in working_text so standalone refs are cleanly removed."""
    _, work_spans = _parse_timestamp_internal(
        working_text,
        timestamp_available=True,
        max_timestamp_hours=max_timestamp_hours,
    )
    if not work_spans:
        return working_text
    # Ensure URL-only remnants are already absent; remove identified non-clock timestamp spans
    return _remove_spans_cleanly(working_text, work_spans)


def _has_meaningful_alnum(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def _has_alphabetic_content(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


def _core_phrase_for_generic_check(text: str) -> str:
    without_emoji = "".join(
        ch for ch in text if unicodedata.category(ch) not in ("So", "Sk", "Cf")
    )
    normalized = re.sub(r"[^\w\s']", " ", without_emoji.lower())
    return _MULTISPACE_RE.sub(" ", normalized).strip()


def _is_meaningful_single_alpha_token(candidate_text: str, alpha_chars: list[str]) -> bool:
    """Allow meaningful 1-alpha tokens (programming languages C/R/C++/C#, non-ASCII logographs)."""
    if len(alpha_chars) != 1:
        return len(alpha_chars) >= 2
    ch = alpha_chars[0]
    if ord(ch) > 0x7F:
        return True
    if "+" in candidate_text or "#" in candidate_text:
        return True
    stripped = candidate_text.strip(" \t?!.,:;()[]\"'")
    return stripped in ("C", "R")


def prepare_comment_for_alignment(
    comment: Comment,
    *,
    filter_spam: bool = True,
    preprocessing_version: str = "prep-v1.0",
    timestamp_available: bool = True,
    video_duration_seconds: float | None = None,
    transcript_coverage_start: float | None = None,
    transcript_coverage_end: float | None = None,
    max_timestamp_hours: int = 24,
    duration_tolerance_seconds: float = 2.0,
    relevance_gate_enabled: bool = False,
    relevance_index: "TranscriptRelevanceIndex | None" = None,
) -> PreparedComment:
    """Prepare one Comment record non-destructively for Stage 3 matching/encoding.

    Preserves Comment.original_text and Comment.processed_text untouched in DB.
    Never emits final match decisions or invents text or timestamps.

    ``relevance_gate_enabled``/``relevance_index`` (Part 7B revision Step R2) are
    additive: default False/None reproduces pre-R2 behavior exactly.
    """
    orig = comment.original_text or ""
    stored_proc = comment.processed_text
    warnings: list[str] = []

    _, invalid_duration = _normalize_optional_duration(video_duration_seconds)
    if invalid_duration:
        warnings.append(
            f"Ignoring invalid video_duration_seconds ({video_duration_seconds!r}); treating video duration as unknown."
        )

    analysis = comment.analysis
    other_language = False
    if analysis is None or analysis.is_spam is None:
        spam_status = "unknown"
        warnings.append("Spam classification unavailable; treated conservatively as unknown.")
    elif analysis.is_spam is True:
        spam_status = "spam"
    else:
        # An other-language comment is genuinely not spam, and `spam_status` is a
        # stored column with a CHECK constraint allowing only these three values,
        # so the language fact travels in `exclusion_reason` instead. The hash
        # below still separates the two, so a comment that changes between normal
        # and other-language is not served from a stale cached decision.
        spam_status = "not_spam"
        other_language = spam_rules.is_other_language(analysis)

    content_hash = compute_comment_content_hash(
        original_text=orig,
        processed_text=stored_proc,
        spam_status=hash_spam_status(spam_status, other_language=other_language),
        is_reply=bool(comment.is_reply),
        parent_youtube_comment_id=comment.parent_youtube_comment_id,
        preprocessing_version=preprocessing_version,
        filter_spam=filter_spam,
        relevance_gate_enabled=relevance_gate_enabled,
    )

    # Extract explicit timestamps from raw original_text before URL/cleanup stripping
    parsed_timestamps = parse_comment_timestamps(
        orig,
        timestamp_available=timestamp_available,
        video_duration_seconds=video_duration_seconds,
        transcript_coverage_start=transcript_coverage_start,
        transcript_coverage_end=transcript_coverage_end,
        max_timestamp_hours=max_timestamp_hours,
        duration_tolerance_seconds=duration_tolerance_seconds,
    )
    usable_timestamps = [t for t in parsed_timestamps if t.usable_for_alignment]

    if not timestamp_available and any(
        t.syntax_valid and not t.context_ambiguous for t in parsed_timestamps
    ):
        warnings.append(
            "Comment references timestamp(s) on an untimestamped transcript; positional alignment unavailable."
        )

    def _excluded(
        *,
        is_generic: bool = False,
        timestamp_eligible: bool = False,
        reason: str | None = None,
        gate_reason: str | None = None,
    ) -> PreparedComment:
        return PreparedComment(
            comment_id=comment.id,
            youtube_comment_id=comment.youtube_comment_id,
            is_reply=bool(comment.is_reply),
            parent_youtube_comment_id=comment.parent_youtube_comment_id,
            original_text=orig,
            processed_text=stored_proc,
            semantic_text="",
            spam_status=spam_status,
            is_generic=is_generic,
            semantic_eligible=False,
            timestamp_eligible=timestamp_eligible,
            parsed_timestamps=parsed_timestamps,
            usable_timestamps=usable_timestamps,
            exclusion_reason=reason,
            warnings=warnings,
            comment_content_hash=content_hash,
            gate_reason=gate_reason,
        )

    # Spam exclusion MUST run before timestamp-only eligibility
    if filter_spam and spam_status == "spam":
        return _excluded(timestamp_eligible=False, reason="confirmed_spam")

    # Other-language comments are excluded whatever the spam filter says: the
    # transcript they would be matched against is English. The reason is carried
    # by `rejection_reason` (String(64), no allowed-value list), since
    # `spam_status` may only hold spam / not_spam / unknown.
    if other_language:
        return _excluded(timestamp_eligible=False, reason="other_language")

    base_text = (
        stored_proc.strip()
        if (stored_proc is not None and stored_proc.strip())
        else clean_comment_text(orig)
    )
    if not base_text:
        had_urls = bool(_URL_RE.search(orig))
        return _excluded(reason="url_only" if had_urls else "empty")

    # Strip any remaining URL noise cleanly without mutating stored columns
    after_urls = _MULTISPACE_RE.sub(" ", replace_urls(base_text)).strip()
    if not after_urls:
        return _excluded(reason="url_only")

    # Strip @mention noise cleanly
    after_mentions = _MULTISPACE_RE.sub(" ", _MENTION_RE.sub(" ", after_urls)).strip()
    if not after_mentions:
        has_ts = bool(usable_timestamps)
        return _excluded(
            timestamp_eligible=has_ts,
            reason=None if has_ts else "mention_only",
        )

    # Remove standalone valid podcast timestamp refs from semantic text (keep prose intact)
    candidate_text = _strip_timestamps_safely(
        after_mentions,
        raw_source=orig,
        max_timestamp_hours=max_timestamp_hours,
    )
    has_ts = bool(usable_timestamps)
    if not candidate_text or not _has_meaningful_alnum(candidate_text):
        return _excluded(
            timestamp_eligible=has_ts,
            reason=None if has_ts else "emoji_or_punctuation_only",
        )

    if not _has_alphabetic_content(candidate_text):
        return _excluded(
            timestamp_eligible=has_ts,
            reason=None if has_ts else "non_lexical_or_numeric_only",
        )

    alpha_chars = [ch for ch in candidate_text if ch.isalpha()]
    if not _is_meaningful_single_alpha_token(candidate_text, alpha_chars):
        return _excluded(
            is_generic=True,
            timestamp_eligible=has_ts,
            reason=None if has_ts else "too_short_non_informative",
        )

    core_phrase = _core_phrase_for_generic_check(candidate_text)
    if core_phrase and _GENERIC_COMMENT_RE.fullmatch(core_phrase):
        return _excluded(
            is_generic=True,
            timestamp_eligible=has_ts,
            reason=None if has_ts else "generic_noise",
        )

    # Part 7B revision Step R2: rule-based relevance gate, OFF by default.
    if relevance_gate_enabled:
        gate_rule, _guard = evaluate_relevance_gate(
            candidate_text,
            has_explicit_timestamp=has_ts,
            relevance_index=relevance_index,
        )
        if gate_rule is not None:
            return _excluded(
                is_generic=True,
                timestamp_eligible=has_ts,
                reason=None if has_ts else f"gated_non_content:{gate_rule}",
                gate_reason=gate_rule,
            )

    return PreparedComment(
        comment_id=comment.id,
        youtube_comment_id=comment.youtube_comment_id,
        is_reply=bool(comment.is_reply),
        parent_youtube_comment_id=comment.parent_youtube_comment_id,
        original_text=orig,
        processed_text=stored_proc,
        semantic_text=candidate_text,
        spam_status=spam_status,
        is_generic=False,
        semantic_eligible=True,
        timestamp_eligible=has_ts,
        parsed_timestamps=parsed_timestamps,
        usable_timestamps=usable_timestamps,
        exclusion_reason=None,
        warnings=warnings,
        comment_content_hash=content_hash,
    )


# ---------------------------------------------------------------------------
# Comment & Transcript Embedding Preparation (Shared MiniLM Reuse)
# ---------------------------------------------------------------------------


def _assert_clean_caller_session(db: Session) -> None:
    """Reject caller sessions carrying pending uncommitted ORM mutations."""
    if db.new or db.dirty or db.deleted:
        raise DirtySessionError(
            "Caller-owned Session has pending uncommitted ORM changes; commit/rollback or isolate "
            "before invoking comment alignment preparation, or omit db to use session_factory."
        )


def _validate_unit_vector_matrix(
    matrix: object,
    *,
    expected_rows: int,
    expected_dim: int,
    label: str,
) -> np.ndarray:
    """Strictly validate shape, float32 dtype, finiteness, non-zero norm, and unit L2 normalization."""
    if (
        not isinstance(matrix, np.ndarray)
        or matrix.ndim != 2
        or matrix.shape != (expected_rows, expected_dim)
    ):
        raise ModelInferenceError(
            f"{label} embedding matrix has unexpected shape {getattr(matrix, 'shape', None)}; "
            f"expected ({expected_rows}, {expected_dim})."
        )
    if matrix.dtype != np.float32:
        matrix = matrix.astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        raise ModelInferenceError(f"{label} embeddings contain non-finite values (NaN/Inf).")
    if expected_rows > 0:
        norms = np.linalg.norm(matrix.astype(np.float64), axis=1)
        if not np.isfinite(norms).all():
            raise ModelInferenceError(f"{label} embedding L2 norms overflowed or produced non-finite values.")
        if np.any(norms <= 1e-6):
            raise ModelInferenceError(f"{label} embeddings contain zero/near-zero norm vector(s).")
        if np.any(np.abs(norms - 1.0) > _UNIT_NORM_TOLERANCE):
            bad_min = float(norms.min())
            bad_max = float(norms.max())
            raise ModelInferenceError(
                f"{label} embeddings are not unit-normalized within tolerance {_UNIT_NORM_TOLERANCE} "
                f"(observed L2 norm range [{bad_min:.6f}, {bad_max:.6f}])."
            )
    return matrix


def _nonblocking_revision(embedding_service: EmbeddingService) -> str | None:
    if getattr(embedding_service, "_resolved_revision", None):
        return str(embedding_service._resolved_revision)
    try:
        return _resolve_hf_cached_commit(
            embedding_service.model_name,
            getattr(embedding_service, "_requested_revision", "main"),
        )
    except Exception:
        return None


def prepare_comment_embeddings(
    prepared_comments: Sequence[PreparedComment],
    *,
    embedding_service: EmbeddingService,
    fail_on_error: bool = False,
) -> PreparedCommentEmbeddings:
    """Encode semantically eligible comments via the shared MiniLM EmbeddingService."""
    dim = embedding_service.expected_dim
    prepared_list = list(prepared_comments)
    eligible = [pc for pc in prepared_list if pc.semantic_eligible and pc.semantic_text]
    unknown_spam_count = sum(1 for pc in prepared_list if pc.spam_status == "unknown")
    timestamp_eligible_count = sum(1 for pc in prepared_list if pc.timestamp_eligible)
    excluded_count = len(prepared_list) - len(eligible)

    warnings: list[str] = []
    if unknown_spam_count > 0:
        warnings.append(
            f"{unknown_spam_count} comment(s) lack spam classification and remain marked unknown."
        )

    if not eligible:
        return PreparedCommentEmbeddings(
            prepared_comments=prepared_list,
            encoded_comment_ids=[],
            failed_comment_ids=[],
            embeddings=np.empty((0, dim), dtype=np.float32),
            embedding_model_name=embedding_service.model_name,
            embedding_model_revision=_nonblocking_revision(embedding_service),
            embedding_dim=dim,
            eligible_count=0,
            encoded_count=0,
            excluded_count=excluded_count,
            unknown_spam_count=unknown_spam_count,
            timestamp_eligible_count=timestamp_eligible_count,
            warnings=warnings,
            status="no_eligible_comments",
            error_message=None,
        )

    encoded_ids = [pc.comment_id for pc in eligible]
    texts = [pc.semantic_text for pc in eligible]

    try:
        raw_matrix = embedding_service.encode_texts(texts)
        matrix = _validate_unit_vector_matrix(
            raw_matrix,
            expected_rows=len(eligible),
            expected_dim=dim,
            label="Comment",
        )
        revision = embedding_service.resolve_revision()
    except (ModelNotAvailableError, ModelInferenceError, ValueError, RuntimeError) as exc:
        if fail_on_error:
            raise
        err_msg = str(exc)
        logger.warning("Comment embedding preparation failed: %s", err_msg)
        return PreparedCommentEmbeddings(
            prepared_comments=prepared_list,
            encoded_comment_ids=[],
            failed_comment_ids=encoded_ids,
            embeddings=np.empty((0, dim), dtype=np.float32),
            embedding_model_name=embedding_service.model_name,
            embedding_model_revision=_nonblocking_revision(embedding_service),
            embedding_dim=dim,
            eligible_count=len(eligible),
            encoded_count=0,
            excluded_count=excluded_count,
            unknown_spam_count=unknown_spam_count,
            timestamp_eligible_count=timestamp_eligible_count,
            warnings=warnings + [err_msg],
            status="failed",
            error_message=err_msg,
        )

    return PreparedCommentEmbeddings(
        prepared_comments=prepared_list,
        encoded_comment_ids=encoded_ids,
        failed_comment_ids=[],
        embeddings=matrix,
        embedding_model_name=embedding_service.model_name,
        embedding_model_revision=revision,
        embedding_dim=dim,
        eligible_count=len(eligible),
        encoded_count=len(encoded_ids),
        excluded_count=excluded_count,
        unknown_spam_count=unknown_spam_count,
        timestamp_eligible_count=timestamp_eligible_count,
        warnings=warnings,
        status="completed",
        error_message=None,
    )


def _extract_valid_segment_timings(
    segments: Sequence,
    *,
    timestamp_available: bool,
) -> tuple[dict[int, tuple[float | None, float | None]], float | None, float | None, list[str]]:
    """Validate finite non-negative ordered segment timing metadata without auto-inventing times."""
    by_seg_id: dict[int, tuple[float | None, float | None]] = {}
    warnings: list[str] = []
    if not timestamp_available:
        for seg in segments:
            by_seg_id[seg.id] = (None, None)
        return by_seg_id, None, None, warnings

    valid_pairs: list[tuple[float, float]] = []
    invalid_count = 0
    missing_count = 0
    for seg in segments:
        s_raw = seg.start_seconds
        e_raw = seg.end_seconds
        if s_raw is None or e_raw is None:
            by_seg_id[seg.id] = (None, None)
            missing_count += 1
            continue
        if isinstance(s_raw, bool) or isinstance(e_raw, bool):
            by_seg_id[seg.id] = (None, None)
            invalid_count += 1
            continue
        try:
            s_val = float(s_raw)
            e_val = float(e_raw)
        except (TypeError, ValueError):
            by_seg_id[seg.id] = (None, None)
            invalid_count += 1
            continue
        if (
            not (math.isfinite(s_val) and math.isfinite(e_val))
            or s_val < 0.0
            or e_val < s_val
        ):
            by_seg_id[seg.id] = (None, None)
            invalid_count += 1
            continue
        by_seg_id[seg.id] = (s_val, e_val)
        valid_pairs.append((s_val, e_val))

    if invalid_count > 0:
        warnings.append(
            f"Ignored {invalid_count} segment(s) with invalid/unordered timestamp bounds."
        )
    if missing_count > 0 and valid_pairs:
        warnings.append(
            f"{missing_count} segment(s) lack timing metadata on this timestamped transcript."
        )

    cov_start = min(p[0] for p in valid_pairs) if valid_pairs else None
    cov_end = max(p[1] for p in valid_pairs) if valid_pairs else None
    return by_seg_id, cov_start, cov_end, warnings


def _ensure_sqlite_physical_transaction(db: Session) -> bool:
    """Ensure SQLite has an active physical DEFERRED transaction on `db`.

    Under SQLAlchemy's default pysqlite dialect (`BEGIN (implicit)`), SELECT queries
    leave SQLite's C-level `sqlite3.Connection.in_transaction` as `False`. Calling
    nested `db.begin_nested()` (`SAVEPOINT` + `RELEASE SAVEPOINT`) without an active
    physical SQLite transaction causes `RELEASE SAVEPOINT` to commit immediately to disk.
    Issuing a deferred `BEGIN` only when `raw_conn.in_transaction` is `False` keeps
    nested savepoint cache writes under caller `commit()`/`rollback()` control without
    acquiring write locks prior to DML or issuing redundant `BEGIN` statements.
    """
    bind = db.get_bind()
    dialect_name = (getattr(getattr(bind, "dialect", None), "name", "") or "").lower()
    if not dialect_name.startswith("sqlite"):
        return False
    conn = db.connection()
    if not db.in_transaction() or not conn.in_transaction():
        return False
    raw_conn = getattr(conn.connection, "driver_connection", None) or getattr(
        conn.connection, "dbapi_connection", None
    )
    if raw_conn is not None and not getattr(raw_conn, "in_transaction", False):
        conn.exec_driver_sql("BEGIN")
        return True
    return False


def _has_all_cached_embeddings(
    db: Session,
    transcript_id: int,
    segments: Sequence,
    derived_by_id: dict[int, str],
    embedding_service: EmbeddingService,
) -> bool:
    rev = _nonblocking_revision(embedding_service)
    if not rev or not segments:
        return False
    expected_hashes = {
        seg.id: compute_segment_text_hash(derived_by_id.get(seg.id, seg.text))
        for seg in segments
    }
    with db.no_autoflush:
        return repository.is_embedding_cache_valid(
            db,
            transcript_id,
            model_name=embedding_service.model_name,
            model_revision=rev,
            embedding_dim=embedding_service.expected_dim,
            expected_hashes=expected_hashes,
        )


def prepare_transcript_embeddings_for_alignment(
    db: Session,
    transcript_id: int,
    *,
    embedding_service: EmbeddingService,
    enforce_clean_session: bool = True,
) -> PreparedTranscriptEmbeddings:
    """Reuse or generate compatible Phase 3 segment embeddings for alignment.

    Requires a clean caller session by default (`DirtySessionError` on pending ORM state),
    never writes alignment matches, never commits/rolls back caller sessions, and ensures
    any SQLite savepoint cache writes execute inside an active physical transaction so
    caller `rollback()` reverts un-committed cache rows cleanly.
    """
    if enforce_clean_session:
        _assert_clean_caller_session(db)

    dim = embedding_service.expected_dim
    with db.no_autoflush:
        transcript = repository.get_transcript_by_id(db, transcript_id)
        if transcript is None or transcript.status != TranscriptStatus.AVAILABLE:
            return PreparedTranscriptEmbeddings(
                transcript_id=transcript_id,
                transcript_version=transcript.version_number if transcript else None,
                segment_ids=[],
                segment_indices=[],
                segment_start_seconds=[],
                segment_end_seconds=[],
                embeddings=np.empty((0, dim), dtype=np.float32),
                total_segments=0,
                usable_segments=0,
                cached_count=0,
                newly_embedded_count=0,
                embedding_model_name=embedding_service.model_name,
                embedding_model_revision=_nonblocking_revision(embedding_service),
                embedding_dim=dim,
                timestamp_available=bool(transcript.timestamp_available) if transcript else False,
                status="unavailable",
                error_message=f"Transcript '{transcript_id}' is unavailable or does not exist.",
            )

        segments = repository.get_transcript_segments(db, transcript_id)

    ts_available = bool(transcript.timestamp_available)
    timings_by_seg, cov_start, cov_end, timing_warnings = _extract_valid_segment_timings(
        segments, timestamp_available=ts_available
    )
    segment_timings = [
        SegmentTimingMetadata(
            segment_id=int(seg.id),
            segment_index=int(seg.segment_index),
            start_seconds=timings_by_seg[seg.id][0],
            end_seconds=timings_by_seg[seg.id][1],
            timing_valid=(
                ts_available
                and timings_by_seg[seg.id][0] is not None
                and timings_by_seg[seg.id][1] is not None
            ),
        )
        for seg in segments
    ]

    derived_by_id: dict[int, str] = {}
    usable_segments = []
    for seg in segments:
        cleaned = preprocess_segment_for_nlp(seg.text)
        if cleaned:
            derived_by_id[seg.id] = cleaned
            usable_segments.append(seg)

    def _failed_result(
        *,
        status: str = "failed",
        error_message: str,
        cached_count: int = 0,
        newly_embedded_count: int = 0,
        revision: str | None = None,
        usable_override: int | None = None,
    ) -> PreparedTranscriptEmbeddings:
        return PreparedTranscriptEmbeddings(
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            segment_ids=[],
            segment_indices=[],
            segment_start_seconds=[],
            segment_end_seconds=[],
            embeddings=np.empty((0, dim), dtype=np.float32),
            total_segments=len(segments),
            usable_segments=(
                usable_override if usable_override is not None else len(usable_segments)
            ),
            cached_count=cached_count,
            newly_embedded_count=newly_embedded_count,
            embedding_model_name=embedding_service.model_name,
            embedding_model_revision=revision or _nonblocking_revision(embedding_service),
            embedding_dim=dim,
            timestamp_available=ts_available,
            coverage_start_seconds=cov_start,
            coverage_end_seconds=cov_end,
            warnings=timing_warnings,
            status=status,
            error_message=error_message,
            segment_timings=segment_timings,
        )

    if not segments or not usable_segments:
        return _failed_result(
            status="unavailable",
            usable_override=0,
            error_message="Transcript contains no usable text segments for alignment.",
        )

    try:
        if not _has_all_cached_embeddings(
            db, transcript_id, segments, derived_by_id, embedding_service
        ):
            _ensure_sqlite_physical_transaction(db)
        emb_result = embedding_service.embed_transcript_segments(
            db,
            transcript_id,
            texts_by_segment_id=derived_by_id,
            fail_on_batch_error=False,
        )
    except Exception as exc:
        err_msg = str(exc)
        logger.warning("Transcript embedding preparation failed for %s: %s", transcript_id, err_msg)
        if not db.is_active:
            err_msg = (
                f"{err_msg} (Database transaction became inactive and requires caller rollback.)"
            )
        return _failed_result(error_message=err_msg)

    if not db.is_active:
        base_err = "; ".join(emb_result.errors) or "Database write failed during transcript embedding caching."
        return _failed_result(
            cached_count=emb_result.cached_hits,
            newly_embedded_count=emb_result.newly_embedded,
            revision=emb_result.model_revision,
            error_message=(
                f"{base_err} (Database transaction became inactive and requires caller rollback.)"
            ),
        )

    if not emb_result.complete:
        err_msg = "; ".join(emb_result.errors) or (
            f"Incomplete transcript embeddings for transcript '{transcript_id}': "
            f"{len(emb_result.failed_segment_ids)} segment(s) failed."
        )
        return _failed_result(
            cached_count=emb_result.cached_hits,
            newly_embedded_count=emb_result.newly_embedded,
            revision=emb_result.model_revision,
            error_message=err_msg,
        )

    ordered_vecs: list[np.ndarray] = []
    for seg in usable_segments:
        vec = emb_result.vectors_by_segment_id.get(seg.id)
        if vec is None or not isinstance(vec, np.ndarray) or vec.shape != (dim,):
            return _failed_result(
                cached_count=emb_result.cached_hits,
                newly_embedded_count=emb_result.newly_embedded,
                revision=emb_result.model_revision,
                error_message=f"Invalid or missing embedding vector for usable segment '{seg.id}'.",
            )
        ordered_vecs.append(vec.astype(np.float32, copy=False))

    try:
        matrix = _validate_unit_vector_matrix(
            np.vstack(ordered_vecs).astype(np.float32, copy=False),
            expected_rows=len(usable_segments),
            expected_dim=dim,
            label="Transcript",
        )
    except ModelInferenceError as exc:
        return _failed_result(
            cached_count=emb_result.cached_hits,
            newly_embedded_count=emb_result.newly_embedded,
            revision=emb_result.model_revision,
            error_message=str(exc),
        )

    status = (
        "reused_cached"
        if emb_result.cached_hits == emb_result.total_segments and emb_result.newly_embedded == 0
        else "newly_generated"
    )
    return PreparedTranscriptEmbeddings(
        transcript_id=transcript.id,
        transcript_version=transcript.version_number,
        segment_ids=[seg.id for seg in usable_segments],
        segment_indices=[int(seg.segment_index) for seg in usable_segments],
        segment_start_seconds=[timings_by_seg[seg.id][0] for seg in usable_segments],
        segment_end_seconds=[timings_by_seg[seg.id][1] for seg in usable_segments],
        embeddings=matrix,
        total_segments=len(segments),
        usable_segments=len(usable_segments),
        cached_count=emb_result.cached_hits,
        newly_embedded_count=emb_result.newly_embedded,
        embedding_model_name=emb_result.model_name,
        embedding_model_revision=emb_result.model_revision,
        embedding_dim=emb_result.embedding_dim,
        timestamp_available=ts_available,
        coverage_start_seconds=cov_start,
        coverage_end_seconds=cov_end,
        warnings=timing_warnings,
        status=status,
        error_message=None,
        segment_timings=segment_timings,
    )


def load_transcript_topic_links(
    db: Session,
    transcript_id: int,
) -> "TranscriptTopicAttributionMap":
    """Read-only single-query loader mapping segment_id -> sorted PodcastTopic refs for transcript_id."""
    from app.services.comment_matching import (
        TopicAttributionRef,
        TranscriptTopicAttributionMap,
        compute_topic_attribution_fingerprint,
    )

    with db.no_autoflush:
        rows = db.execute(
            select(
                TopicSegmentLink.segment_id,
                PodcastTopic.id,
                PodcastTopic.topic_index,
                PodcastTopic.label,
                PodcastTopic.transcript_id,
            )
            .join(PodcastTopic, PodcastTopic.id == TopicSegmentLink.topic_id)
            .join(TranscriptSegment, TranscriptSegment.id == TopicSegmentLink.segment_id)
            .where(
                PodcastTopic.transcript_id == transcript_id,
                TranscriptSegment.transcript_id == transcript_id,
            )
            .order_by(
                TopicSegmentLink.segment_id.asc(),
                PodcastTopic.topic_index.asc(),
                PodcastTopic.id.asc(),
            )
        ).all()

    by_seg: dict[int, list[TopicAttributionRef]] = {}
    for seg_id, topic_id, topic_index, label, topic_tid in rows:
        by_seg.setdefault(int(seg_id), []).append(
            TopicAttributionRef(
                topic_id=int(topic_id),
                topic_index=int(topic_index),
                label=label,
                transcript_id=int(topic_tid),
            )
        )

    status = "loaded" if by_seg else "no_topics"
    return TranscriptTopicAttributionMap(
        transcript_id=int(transcript_id),
        topics_by_segment_id=by_seg,
        status=status,
        fingerprint=compute_topic_attribution_fingerprint(
            int(transcript_id), by_seg, status=status
        ),
    )


# ---------------------------------------------------------------------------
# Video-Scoped Read-Safe Loader & Preparation Coordinator
# ---------------------------------------------------------------------------


def load_video_comments_for_alignment(db: Session, internal_video_id: int) -> list[Comment]:
    """Fetch deterministic Comment rows for internal_video_id without autoflushing."""
    with db.no_autoflush:
        return list(
            db.execute(
                select(Comment)
                .options(joinedload(Comment.analysis))
                .where(Comment.video_id == internal_video_id)
                .order_by(Comment.id.asc())
            )
            .scalars()
            .all()
        )


def _derive_readiness(
    c_emb: PreparedCommentEmbeddings,
    t_emb: PreparedTranscriptEmbeddings,
) -> tuple[bool, bool, str, str | None]:
    """Determine independent semantic & timestamp readiness across all 6 Stage 2 states."""
    compat_error: str | None = None
    semantic_vectors_ok = (
        c_emb.status == "completed"
        and c_emb.encoded_count > 0
        and t_emb.status in ("reused_cached", "newly_generated")
        and t_emb.usable_segments > 0
    )
    if semantic_vectors_ok:
        if (
            c_emb.embedding_model_name != t_emb.embedding_model_name
            or c_emb.embedding_model_revision != t_emb.embedding_model_revision
            or c_emb.embedding_dim != t_emb.embedding_dim
        ):
            semantic_vectors_ok = False
            compat_error = (
                "Comment and transcript embeddings do not match in model identity/revision/dimension."
            )

    has_timed_coverage = (
        t_emb.timestamp_available
        and t_emb.coverage_start_seconds is not None
        and t_emb.coverage_end_seconds is not None
    )
    timestamp_ready = bool(has_timed_coverage and c_emb.timestamp_eligible_count > 0)

    if semantic_vectors_ok and timestamp_ready:
        return True, True, "semantic_and_timestamp_ready", compat_error
    if semantic_vectors_ok:
        return True, False, "semantic_only_ready", compat_error
    if timestamp_ready:
        return False, True, "timestamp_only_ready", compat_error
    if compat_error is not None or c_emb.status == "failed":
        return False, False, "comment_embedding_failed", compat_error
    if t_emb.status == "unavailable":
        return False, False, "transcript_embeddings_unavailable", compat_error
    if t_emb.status == "failed":
        return False, False, "transcript_embeddings_failed", compat_error
    return False, False, "no_eligible_comments", compat_error


class CommentAlignmentService:
    """Stage 2 preparation & Stage 3 in-memory matching coordinator (persistence deferred to Stage 4)."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService,
        preprocessing_version: str = "prep-v1.0",
        filter_spam: bool = True,
        max_timestamp_hours: int = 24,
        timestamp_duration_tolerance_seconds: float = 2.0,
        session_factory: Callable[[], Session] | None = SessionLocal,
        matching_config: "AlignmentMatchingConfig | None" = None,
    ) -> None:
        from app.services.comment_matching import AlignmentMatchingConfig

        self._embedding_service = embedding_service
        self._preprocessing_version = preprocessing_version
        self._filter_spam = bool(filter_spam)
        self._max_timestamp_hours = int(max_timestamp_hours)
        self._duration_tolerance_seconds = float(timestamp_duration_tolerance_seconds)
        self._session_factory = session_factory
        self._matching_config = matching_config or AlignmentMatchingConfig()

    @property
    def embedding_service(self) -> EmbeddingService:
        return self._embedding_service

    @property
    def matching_config(self) -> "AlignmentMatchingConfig":
        return self._matching_config

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        session_factory: Callable[[], Session] | None = SessionLocal,
    ) -> "CommentAlignmentService":
        from app.services.comment_matching import AlignmentMatchingConfig

        cfg = settings or get_settings()
        emb_svc = get_shared_embedding_service(
            model_name=cfg.embedding_model_name,
            model_revision=cfg.embedding_model_revision,
            expected_dim=cfg.embedding_dimensions,
            max_seq_length=cfg.embedding_max_seq_length,
            batch_size=cfg.embedding_batch_size,
            force_cpu=cfg.force_cpu,
            local_files_only=cfg.embedding_local_files_only,
        )
        return cls(
            embedding_service=emb_svc,
            preprocessing_version=cfg.alignment_preprocessing_version,
            filter_spam=cfg.alignment_filter_spam,
            max_timestamp_hours=cfg.alignment_max_timestamp_hours,
            timestamp_duration_tolerance_seconds=cfg.alignment_timestamp_duration_tolerance_seconds,
            session_factory=session_factory,
            matching_config=AlignmentMatchingConfig.from_settings(cfg),
        )

    def match_prepared_inputs(
        self,
        prepared_inputs: PreparedAlignmentInputs,
        *,
        db: Session | None = None,
        topic_links: "TranscriptTopicAttributionMap | Mapping[int, Sequence[Any]] | None" = None,
        include_topics: bool = True,
        matching_config: "AlignmentMatchingConfig | None" = None,
    ) -> "CommentAlignmentResult":
        """Execute Stage 3 in-memory matching over Stage 2 prepared inputs with optional read-only topics."""
        from app.services.comment_matching import (
            TranscriptTopicAttributionMap,
            match_prepared_inputs as _match_prepared_inputs_pure,
        )

        resolved_topics = topic_links
        if resolved_topics is None and include_topics:
            try:
                if db is not None:
                    _assert_clean_caller_session(db)
                    resolved_topics = load_transcript_topic_links(
                        db, prepared_inputs.transcript_id
                    )
                elif self._session_factory is not None:
                    owned = self._session_factory()
                    try:
                        resolved_topics = load_transcript_topic_links(
                            owned, prepared_inputs.transcript_id
                        )
                    finally:
                        owned.close()
            except SQLAlchemyError as exc:
                logger.warning(
                    "Read-only topic attribution lookup failed for transcript %s: %s",
                    prepared_inputs.transcript_id,
                    exc,
                )
                resolved_topics = TranscriptTopicAttributionMap(
                    transcript_id=prepared_inputs.transcript_id,
                    topics_by_segment_id={},
                    status="lookup_failed",
                    warnings=[
                        f"Topic attribution lookup failed ({exc}); matched without topic attribution."
                    ],
                )

        return _match_prepared_inputs_pure(
            prepared_inputs,
            topic_links=resolved_topics,
            config=matching_config or self._matching_config,
        )

    def prepare_comments_for_alignment_only(
        self,
        db: Session,
        *,
        video_id: str,
        transcript_id: int | None = None,
        video_duration_seconds: float | None = None,
        matching_config: "AlignmentMatchingConfig | None" = None,
    ) -> tuple[
        Any,
        Transcript,
        str,
        list[Any],
        list[PreparedComment],
        float | None,
        float | None,
        float | None,
        list[str],
    ]:
        """Resolve transcript + comments and run deterministic Stage 2 preprocessing WITHOUT model encoding."""
        effective_matching_config = matching_config or self._matching_config
        gate_enabled = bool(effective_matching_config.alignment_relevance_gate_enabled)
        with db.no_autoflush:
            video = repository.get_video_by_video_id(db, video_id)
            if video is None:
                raise VideoNotFoundError(f"Video '{video_id}' was not found.")

            if transcript_id is not None:
                transcript = repository.get_transcript_by_id(db, transcript_id)
                if transcript is None or transcript.video_id != video.id:
                    raise InvalidTranscriptSelectionError(
                        f"Transcript '{transcript_id}' does not exist for video '{video_id}'."
                    )
                if transcript.status != TranscriptStatus.AVAILABLE:
                    raise InvalidTranscriptSelectionError(
                        f"Transcript '{transcript.id}' is unavailable (status: '{transcript.status.value}')."
                    )
                selection_mode = TranscriptSelectionMode.MANUAL.value
            else:
                pref = repository.get_transcript_preference(db, video.id)
                selection_mode = (
                    pref.selection_mode.value
                    if pref is not None
                    else TranscriptSelectionMode.AUTOMATIC.value
                )
                transcript = repository.resolve_selected_transcript(db, video.id)
                if transcript is None:
                    raise TranscriptUnavailableError(
                        f"No available transcript found for video '{video_id}'."
                    )

            comments = load_video_comments_for_alignment(db, video.id)
            raw_segments = repository.get_transcript_segments(db, transcript.id)

        ts_available = bool(transcript.timestamp_available)
        _, cov_start, cov_end, timing_warnings = _extract_valid_segment_timings(
            raw_segments, timestamp_available=ts_available
        )
        valid_duration, invalid_dur = _normalize_optional_duration(video_duration_seconds)
        warnings = list(timing_warnings)
        if invalid_dur:
            warnings.append(
                f"Ignoring invalid video_duration_seconds ({video_duration_seconds!r}); treating video duration as unknown."
            )

        relevance_index = (
            build_transcript_relevance_index(
                [str(s.text) for s in raw_segments],
                video_title=video.title,
                channel_title=video.channel_title,
            )
            if gate_enabled
            else None
        )
        prepared_comments = [
            prepare_comment_for_alignment(
                comment,
                filter_spam=self._filter_spam,
                preprocessing_version=self._preprocessing_version,
                timestamp_available=ts_available,
                video_duration_seconds=valid_duration,
                transcript_coverage_start=cov_start,
                transcript_coverage_end=cov_end,
                max_timestamp_hours=self._max_timestamp_hours,
                duration_tolerance_seconds=self._duration_tolerance_seconds,
                relevance_gate_enabled=gate_enabled,
                relevance_index=relevance_index,
            )
            for comment in comments
        ]
        return (
            video,
            transcript,
            selection_mode,
            raw_segments,
            prepared_comments,
            cov_start,
            cov_end,
            valid_duration,
            warnings,
        )

    def prepare_alignment_inputs(
        self,
        video_id: str,
        *,
        db: Session | None = None,
        transcript_id: int | None = None,
        video_duration_seconds: float | None = None,
        matching_config: "AlignmentMatchingConfig | None" = None,
    ) -> PreparedAlignmentInputs:
        """Prepare aligned comment + transcript inputs without executing Stage 3 matching.

        Caller-owned sessions must have no pending uncommitted ORM changes (`DirtySessionError`).
        ``matching_config``, if given, overrides the service default only for its
        ``alignment_relevance_gate_enabled`` flag (Part 7B revision Step R2) -- no other
        field of it affects Stage 2 preparation.
        """
        if db is not None:
            _assert_clean_caller_session(db)
            return self._prepare_on_session(
                db,
                video_id=video_id,
                transcript_id=transcript_id,
                video_duration_seconds=video_duration_seconds,
                matching_config=matching_config,
            )
        if self._session_factory is None:
            raise RuntimeError(
                "CommentAlignmentService requires an active Session or session_factory."
            )
        owned = self._session_factory()
        try:
            res = self._prepare_on_session(
                owned,
                video_id=video_id,
                transcript_id=transcript_id,
                video_duration_seconds=video_duration_seconds,
                matching_config=matching_config,
            )
            if not owned.is_active:
                owned.rollback()
            else:
                owned.commit()
            return res
        except Exception:
            owned.rollback()
            raise
        finally:
            owned.close()

    def _prepare_on_session(
        self,
        db: Session,
        *,
        video_id: str,
        transcript_id: int | None,
        video_duration_seconds: float | None,
        matching_config: "AlignmentMatchingConfig | None" = None,
    ) -> PreparedAlignmentInputs:
        effective_matching_config = matching_config or self._matching_config
        gate_enabled = bool(effective_matching_config.alignment_relevance_gate_enabled)
        with db.no_autoflush:
            video = repository.get_video_by_video_id(db, video_id)
            if video is None:
                raise VideoNotFoundError(f"Video '{video_id}' was not found.")

            if transcript_id is not None:
                transcript = repository.get_transcript_by_id(db, transcript_id)
                if transcript is None or transcript.video_id != video.id:
                    raise InvalidTranscriptSelectionError(
                        f"Transcript '{transcript_id}' does not exist for video '{video_id}'."
                    )
                if transcript.status != TranscriptStatus.AVAILABLE:
                    raise InvalidTranscriptSelectionError(
                        f"Transcript '{transcript.id}' is unavailable (status: '{transcript.status.value}')."
                    )
                selection_mode = TranscriptSelectionMode.MANUAL.value
            else:
                pref = repository.get_transcript_preference(db, video.id)
                selection_mode = (
                    pref.selection_mode.value
                    if pref is not None
                    else TranscriptSelectionMode.AUTOMATIC.value
                )
                transcript = repository.resolve_selected_transcript(db, video.id)
                if transcript is None:
                    raise TranscriptUnavailableError(
                        f"No available transcript found for video '{video_id}'."
                    )

            comments = load_video_comments_for_alignment(db, video.id)
            raw_segments = repository.get_transcript_segments(db, transcript.id)

        # Prepare transcript segment embeddings (cache flushes are confined to approved Stage 3 helper)
        t_emb = prepare_transcript_embeddings_for_alignment(
            db,
            transcript.id,
            embedding_service=self._embedding_service,
            enforce_clean_session=False,
        )

        # Derive timing coverage even if embedding generation failed so valid timestamp candidates remain usable
        cov_start = t_emb.coverage_start_seconds
        cov_end = t_emb.coverage_end_seconds
        ts_available = bool(transcript.timestamp_available)
        if cov_start is None and ts_available:
            _, cov_start, cov_end, _ = _extract_valid_segment_timings(
                raw_segments, timestamp_available=ts_available
            )

        relevance_index = (
            build_transcript_relevance_index(
                [str(s.text) for s in raw_segments],
                video_title=video.title,
                channel_title=video.channel_title,
            )
            if gate_enabled
            else None
        )
        prepared_comments = [
            prepare_comment_for_alignment(
                comment,
                filter_spam=self._filter_spam,
                preprocessing_version=self._preprocessing_version,
                timestamp_available=ts_available,
                video_duration_seconds=video_duration_seconds,
                transcript_coverage_start=cov_start,
                transcript_coverage_end=cov_end,
                max_timestamp_hours=self._max_timestamp_hours,
                duration_tolerance_seconds=self._duration_tolerance_seconds,
                relevance_gate_enabled=gate_enabled,
                relevance_index=relevance_index,
            )
            for comment in comments
        ]

        c_emb = prepare_comment_embeddings(
            prepared_comments,
            embedding_service=self._embedding_service,
        )

        semantic_ready, timestamp_ready, readiness_status, compat_err = _derive_readiness(
            c_emb, t_emb
        )
        warnings = list(dict.fromkeys([*t_emb.warnings, *c_emb.warnings]))
        valid_duration, invalid_dur = _normalize_optional_duration(video_duration_seconds)
        if invalid_dur:
            warnings.append(
                f"Ignoring invalid video_duration_seconds ({video_duration_seconds!r}); treating video duration as unknown."
            )
        if t_emb.error_message and t_emb.error_message not in warnings:
            warnings.append(t_emb.error_message)
        if compat_err and compat_err not in warnings:
            warnings.append(compat_err)

        return PreparedAlignmentInputs(
            video_id=video_id,
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            selection_mode=selection_mode,
            comment_embeddings=c_emb,
            transcript_embeddings=t_emb,
            unknown_spam_count=c_emb.unknown_spam_count,
            warnings=warnings,
            ready_for_matching=semantic_ready,
            semantic_ready=semantic_ready,
            timestamp_ready=timestamp_ready,
            readiness_status=readiness_status,
            video_duration_seconds=valid_duration,
        )
