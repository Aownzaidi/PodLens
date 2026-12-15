"""Module A — Phase 4 Stage 3: Pure in-memory semantic matching, ranking & reconciliation.

Consumes approved Stage 2 ``PreparedAlignmentInputs`` and performs:
1. Strict prepared-input and unit-vector validation without mutating source matrices.
2. Configurable optional neighbor-window contextual smoothing (disabled at 0.0).
3. Batched true normalized cosine similarity with memory bounded by batch size.
4. Deterministic primary candidate ranking with background-margin, small/homogeneous
   transcript, and ambiguity rejection policies.
5. Multi-segment candidate selection with adjacent/shared-topic evidence grouping.
6. Explicit timestamp interval, boundary, overlap, gap-tolerance, and video-duration
   resolution, including timestamp-only execution without semantic embeddings.
7. Conservative semantic/timestamp evidence reconciliation and read-only topic attribution.

Zero database writes, zero model loading, and zero persistence are performed here.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from app.config import Settings
from app.core.exceptions import ModelInferenceError
from app.models.database_models import AlignmentSource

if TYPE_CHECKING:
    from app.services.comment_alignment_service import (
        ParsedTimestampRef,
        PreparedAlignmentInputs,
        PreparedComment,
    )

logger = logging.getLogger(__name__)

_UNIT_NORM_TOLERANCE = 1e-3
_COSINE_CLIP_EPSILON = 1e-4
_BOUNDARY_TIE_EPSILON = 1e-6
_NEIGHBOR_CONTEXT_MAX_TIMING_GAP_SECONDS = 30.0
_EVIDENCE_GROUP_MAX_GAP_SECONDS = 30.0


class AlignmentInputValidationError(ModelInferenceError, ValueError):
    """Raised when Stage 2 prepared inputs or Stage 3 matching config fail validation."""


# ---------------------------------------------------------------------------
# Stage 3 Configuration & Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlignmentMatchingConfig:
    """Validated in-memory Stage 3 matching configuration snapshot."""

    alignment_algorithm_version: str = "align-v1.0"
    alignment_min_similarity: float = 0.38
    alignment_secondary_min_similarity: float = 0.35
    alignment_secondary_ratio_threshold: float = 0.85
    alignment_max_matches_per_comment: int = 3
    alignment_min_background_margin: float = 0.08
    alignment_ambiguity_margin: float = 0.03
    alignment_neighbor_window_weight: float = 0.0
    alignment_explicit_ts_gap_tolerance_seconds: float = 10.0
    alignment_explicit_ts_semantic_floor: float = 0.15
    alignment_explicit_ts_disagree_margin: float = 0.25
    alignment_similarity_batch_size: int = 64
    alignment_relevance_gate_enabled: bool = False

    def __post_init__(self) -> None:
        ver = (self.alignment_algorithm_version or "").strip()
        if not ver:
            raise AlignmentInputValidationError("alignment_algorithm_version must not be empty.")
        object.__setattr__(self, "alignment_algorithm_version", ver)
        if self.alignment_relevance_gate_enabled and ver == "align-v1.0":
            raise AlignmentInputValidationError(
                "alignment_relevance_gate_enabled=True requires alignment_algorithm_version "
                "!= 'align-v1.0' (e.g. 'align-v1.1'), so gated and non-gated runs never share "
                "a compatibility fingerprint."
            )

        _check_finite_range(
            "alignment_min_similarity",
            self.alignment_min_similarity,
            0.0,
            1.0,
            allow_low=False,
        )
        _check_finite_range(
            "alignment_secondary_min_similarity",
            self.alignment_secondary_min_similarity,
            0.0,
            1.0,
            allow_low=False,
        )
        if self.alignment_secondary_min_similarity > self.alignment_min_similarity:
            raise AlignmentInputValidationError(
                "alignment_secondary_min_similarity "
                f"({self.alignment_secondary_min_similarity}) must not exceed "
                f"alignment_min_similarity ({self.alignment_min_similarity})."
            )
        _check_finite_range(
            "alignment_secondary_ratio_threshold",
            self.alignment_secondary_ratio_threshold,
            0.0,
            1.0,
            allow_low=False,
        )
        _check_bounded_int(
            "alignment_max_matches_per_comment",
            self.alignment_max_matches_per_comment,
            1,
            10,
        )
        _check_finite_range(
            "alignment_min_background_margin",
            self.alignment_min_background_margin,
            0.0,
            1.0,
            allow_low=True,
        )
        _check_finite_range(
            "alignment_ambiguity_margin",
            self.alignment_ambiguity_margin,
            0.0,
            1.0,
            allow_low=True,
        )
        _check_finite_range(
            "alignment_neighbor_window_weight",
            self.alignment_neighbor_window_weight,
            0.0,
            1.0,
            allow_low=True,
        )
        _check_finite_range(
            "alignment_explicit_ts_gap_tolerance_seconds",
            self.alignment_explicit_ts_gap_tolerance_seconds,
            0.0,
            300.0,
            allow_low=True,
        )
        _check_finite_range(
            "alignment_explicit_ts_semantic_floor",
            self.alignment_explicit_ts_semantic_floor,
            0.0,
            1.0,
            allow_low=True,
        )
        _check_finite_range(
            "alignment_explicit_ts_disagree_margin",
            self.alignment_explicit_ts_disagree_margin,
            0.0,
            2.0,
            allow_low=True,
        )
        _check_bounded_int(
            "alignment_similarity_batch_size",
            self.alignment_similarity_batch_size,
            1,
            4096,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "AlignmentMatchingConfig":
        return cls(
            alignment_algorithm_version=settings.alignment_algorithm_version,
            alignment_min_similarity=settings.alignment_min_similarity,
            alignment_secondary_min_similarity=settings.alignment_secondary_min_similarity,
            alignment_secondary_ratio_threshold=settings.alignment_secondary_ratio_threshold,
            alignment_max_matches_per_comment=settings.alignment_max_matches_per_comment,
            alignment_min_background_margin=settings.alignment_min_background_margin,
            alignment_ambiguity_margin=settings.alignment_ambiguity_margin,
            alignment_neighbor_window_weight=settings.alignment_neighbor_window_weight,
            alignment_explicit_ts_gap_tolerance_seconds=settings.alignment_explicit_ts_gap_tolerance_seconds,
            alignment_explicit_ts_semantic_floor=settings.alignment_explicit_ts_semantic_floor,
            alignment_explicit_ts_disagree_margin=settings.alignment_explicit_ts_disagree_margin,
            alignment_similarity_batch_size=settings.alignment_similarity_batch_size,
            alignment_relevance_gate_enabled=settings.alignment_relevance_gate_enabled,
        )

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "alignment_algorithm_version": self.alignment_algorithm_version,
            "alignment_min_similarity": self.alignment_min_similarity,
            "alignment_secondary_min_similarity": self.alignment_secondary_min_similarity,
            "alignment_secondary_ratio_threshold": self.alignment_secondary_ratio_threshold,
            "alignment_max_matches_per_comment": self.alignment_max_matches_per_comment,
            "alignment_min_background_margin": self.alignment_min_background_margin,
            "alignment_ambiguity_margin": self.alignment_ambiguity_margin,
            "alignment_neighbor_window_weight": self.alignment_neighbor_window_weight,
            "alignment_explicit_ts_gap_tolerance_seconds": self.alignment_explicit_ts_gap_tolerance_seconds,
            "alignment_explicit_ts_semantic_floor": self.alignment_explicit_ts_semantic_floor,
            "alignment_explicit_ts_disagree_margin": self.alignment_explicit_ts_disagree_margin,
            "alignment_similarity_batch_size": self.alignment_similarity_batch_size,
            "alignment_relevance_gate_enabled": self.alignment_relevance_gate_enabled,
        }


def _check_finite_range(
    name: str,
    value: float,
    low: float,
    high: float,
    *,
    allow_low: bool,
) -> None:
    if isinstance(value, bool):
        raise AlignmentInputValidationError(f"{name} must be a finite float; got {value!r}.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise AlignmentInputValidationError(f"{name} must be a finite float; got {value!r}.") from exc
    too_low = (val < low) if allow_low else (val <= low)
    if not math.isfinite(val) or too_low or val > high:
        op = ">=" if allow_low else ">"
        raise AlignmentInputValidationError(
            f"{name} must be finite, {op} {low}, and <= {high}; got {value!r}."
        )


def _check_bounded_int(name: str, value: int, low: int, high: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise AlignmentInputValidationError(f"{name} must be an integer; got {value!r}.")
    val = int(value)
    if val < low or val > high:
        raise AlignmentInputValidationError(
            f"{name} must be between {low} and {high}; got {value!r}."
        )


# ---------------------------------------------------------------------------
# Stage 3 Result Structures & Attribution Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TopicAttributionRef:
    topic_id: int
    topic_index: int | None = None
    label: str | None = None
    transcript_id: int | None = None


@dataclass(frozen=True)
class TranscriptTopicAttributionMap:
    """Validated read-only segment->topic mapping scoped to a single transcript."""

    transcript_id: int
    topics_by_segment_id: dict[int, list[TopicAttributionRef]] = field(default_factory=dict)
    status: str = "loaded"  # "loaded" | "no_topics" | "skipped" | "lookup_failed" | "cross_transcript_rejected"
    warnings: list[str] = field(default_factory=list)
    fingerprint: str | None = None


@dataclass(frozen=True)
class TimestampReferenceOutcome:
    """Per-reference explicit timestamp resolution & reconciliation provenance."""

    raw_text: str
    seconds: float | None
    segment_id: int | None = None
    segment_index: int | None = None
    status: str = "unresolved"  # "corroborated" | "positional_only" | "conflicting" | "ambiguous" | "unresolved"
    resolution_type: str | None = None
    distance_seconds: float | None = None
    similarity_score: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class DiagnosticSegmentCandidate:
    segment_id: int
    segment_index: int
    rank: int
    similarity_score: float | None
    raw_similarity_score: float | None
    start_seconds: float | None
    end_seconds: float | None
    source_hint: str
    explicit_timestamp_seconds: float | None = None
    timestamp_resolution_type: str | None = None
    timestamp_distance_seconds: float | None = None
    overlapping_segment_ids: list[int] = field(default_factory=list)
    topic_ids: list[int] = field(default_factory=list)
    note: str | None = None


@dataclass(frozen=True)
class SegmentMatchCandidate:
    segment_id: int
    segment_index: int
    rank: int
    similarity_score: float | None
    raw_similarity_score: float | None
    threshold_used: float | None
    alignment_source: str
    supporting_evidence: list[str]
    start_seconds: float | None
    end_seconds: float | None
    explicit_timestamp_seconds: float | None = None
    explicit_timestamps: list[float] = field(default_factory=list)
    timestamp_resolution_type: str | None = None
    timestamp_distance_seconds: float | None = None
    overlapping_segment_ids: list[int] = field(default_factory=list)
    discussion_relation: str | None = None
    evidence_group_id: int | None = None
    topic_ids: list[int] = field(default_factory=list)
    topics: list[TopicAttributionRef] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CommentAlignmentItem:
    comment_id: int
    youtube_comment_id: str
    comment_content_hash: str
    spam_status: str
    is_matched: bool
    outcome_status: str
    primary_match: SegmentMatchCandidate | None
    accepted_matches: list[SegmentMatchCandidate] = field(default_factory=list)
    rejection_reason: str | None = None
    ambiguity_status: str | None = None
    diagnostic_candidates: list[DiagnosticSegmentCandidate] = field(default_factory=list)
    parsed_timestamps: list["ParsedTimestampRef"] = field(default_factory=list)
    evidence_conflict: bool = False
    warnings: list[str] = field(default_factory=list)
    timestamp_outcomes: list[TimestampReferenceOutcome] = field(default_factory=list)
    semantic_evaluated: bool = True
    cache_eligible: bool = True
    retry_recommended: bool = False


@dataclass(frozen=True)
class CommentAlignmentResult:
    """In-memory Stage 3 alignment result with consistent comment-level accounting.

    Counter definitions:
    - `total_comments == len(items)`
    - `excluded_comments`: comments ineligible for both semantic & timestamp alignment
      (e.g. spam, empty, URL/mention/emoji-only, generic noise without timestamp).
    - `failed_comments`: eligible comments that failed semantic encoding/preparation
      without an independent usable timestamp rescue.
    - `matched_comments`: unique comments with `is_matched=True` (never inflated by
      multiple accepted segments per comment).
    - `unmatched_comments`: eligible comments not matched (threshold/margin/ambiguity/
      gap/conflict rejection).
    - `eligible_comments == matched_comments + unmatched_comments + failed_comments`
    - `total_comments == eligible_comments + excluded_comments`
    - `semantic_match_count`: matched comments having >= 1 accepted segment supported
      by semantic evidence.
    - `timestamp_match_count`: matched comments having >= 1 accepted segment supported
      by explicit timestamp evidence.
    - `timestamp_only_match_count`: subset of `timestamp_match_count` with zero semantic
      support in accepted matches.
    - `conflict_count`: items flagged with `evidence_conflict=True`.
    - `total_accepted_segment_matches`: total accepted `SegmentMatchCandidate` rows across
      all comments.
    """

    video_id: str
    transcript_id: int
    transcript_version: int
    selection_mode: str
    embedding_model_name: str
    embedding_model_revision: str | None
    alignment_algorithm_version: str
    configuration_snapshot: dict[str, Any]
    semantic_ready: bool
    timestamp_ready: bool
    readiness_status: str
    topic_attribution_status: str
    total_comments: int
    eligible_comments: int
    matched_comments: int
    unmatched_comments: int
    excluded_comments: int
    failed_comments: int
    semantic_match_count: int
    timestamp_match_count: int
    timestamp_only_match_count: int
    conflict_count: int
    total_accepted_segment_matches: int
    status: str
    warnings: list[str] = field(default_factory=list)
    items: list[CommentAlignmentItem] = field(default_factory=list)
    topic_links_fingerprint: str | None = None
    semantic_status: str = "completed"
    is_degraded: bool = False
    cache_eligible: bool = True
    retry_recommended: bool = False


# ---------------------------------------------------------------------------
# Internal Normalized Segment Representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SegmentMeta:
    segment_id: int
    segment_index: int
    start_seconds: float | None
    end_seconds: float | None
    timing_valid: bool
    embed_row: int | None


@dataclass
class _ResolvedTimestampSegment:
    meta: _SegmentMeta
    explicit_timestamps: list[float]
    resolution_type: str
    distance_seconds: float
    overlapping_segment_ids: list[int]
    warnings: list[str]
    diagnostic_score: float | None = None


@dataclass
class _SemanticDecision:
    accepted: list[SegmentMatchCandidate]
    diagnostic: list[DiagnosticSegmentCandidate]
    rejection_reason: str | None
    ambiguity_status: str | None
    warnings: list[str]
    scores_by_seg_id: dict[int, float]
    raw_scores_by_seg_id: dict[int, float]
    top_seg_id: int | None
    top_score: float | None


# ---------------------------------------------------------------------------
# Strict Matrix Validation & Batched Normalized Cosine Similarity
# ---------------------------------------------------------------------------


def _validate_and_normalize_matrix(
    matrix: object,
    *,
    expected_rows: int,
    expected_dim: int,
    label: str,
) -> np.ndarray:
    """Validate finite floating matrix within unit-norm tolerance and return normalized float64 copy.

    Never modifies the caller's source matrix in place.
    """
    if (
        not isinstance(matrix, np.ndarray)
        or matrix.ndim != 2
        or matrix.shape != (expected_rows, expected_dim)
    ):
        raise AlignmentInputValidationError(
            f"{label} embedding matrix has unexpected shape {getattr(matrix, 'shape', None)}; "
            f"expected ({expected_rows}, {expected_dim})."
        )
    if matrix.dtype not in (np.float32, np.float64):
        raise AlignmentInputValidationError(
            f"{label} embedding matrix has invalid dtype {matrix.dtype!r}; expected float32 or float64."
        )
    if expected_rows == 0:
        return np.empty((0, expected_dim), dtype=np.float64)

    arr64 = np.array(matrix, dtype=np.float64, copy=True)
    if not np.isfinite(arr64).all():
        raise AlignmentInputValidationError(f"{label} embeddings contain non-finite values (NaN/Inf).")
    norms = np.linalg.norm(arr64, axis=1)
    if not np.isfinite(norms).all():
        raise AlignmentInputValidationError(f"{label} embedding norms contain non-finite values.")
    if np.any(norms <= 1e-6):
        raise AlignmentInputValidationError(f"{label} embeddings contain zero/near-zero norm vector(s).")
    if np.any(np.abs(norms - 1.0) > _UNIT_NORM_TOLERANCE):
        raise AlignmentInputValidationError(
            f"{label} embeddings are not unit-normalized within tolerance {_UNIT_NORM_TOLERANCE} "
            f"(observed range [{float(norms.min()):.6f}, {float(norms.max()):.6f}])."
        )
    arr64 /= norms[:, np.newaxis]
    return arr64


def _is_contiguous_timing_neighbor(
    center_idx: int,
    neighbor_idx: int,
    *,
    center_start: float | None,
    center_end: float | None,
    neighbor_start: float | None,
    neighbor_end: float | None,
    timestamp_available: bool,
    max_timing_gap_seconds: float,
) -> bool:
    """Verify real temporal continuity before blending consecutive segment indices."""
    if abs(center_idx - neighbor_idx) != 1:
        return False
    if not timestamp_available:
        return True
    if not (
        _is_valid_interval(center_start, center_end)
        and _is_valid_interval(neighbor_start, neighbor_end)
    ):
        return False
    assert center_start is not None and center_end is not None
    assert neighbor_start is not None and neighbor_end is not None
    if neighbor_idx == center_idx - 1:
        if neighbor_end > center_end + _BOUNDARY_TIE_EPSILON and neighbor_start > center_start + _BOUNDARY_TIE_EPSILON:
            return False
        gap = max(0.0, center_start - neighbor_end)
    else:
        if neighbor_end + _BOUNDARY_TIE_EPSILON < center_start:
            return False
        gap = max(0.0, neighbor_start - center_end)
    return gap <= max_timing_gap_seconds + _BOUNDARY_TIE_EPSILON


def build_neighbor_context_vectors(
    segment_unit_vectors: np.ndarray,
    segment_indices: Sequence[int],
    *,
    weight: float,
    segment_start_seconds: Sequence[float | None] | None = None,
    segment_end_seconds: Sequence[float | None] | None = None,
    timestamp_available: bool = False,
    max_timing_gap_seconds: float = _NEIGHBOR_CONTEXT_MAX_TIMING_GAP_SECONDS,
) -> np.ndarray | None:
    """Build unit-normalized neighbor-smoothed transcript vectors when weight > 0.0.

    Returns ``None`` when ``weight == 0.0`` so direct cosine path executes unchanged.
    Uses genuine index neighbors (`idx - 1` and `idx + 1`) strictly within the same
    transcript; missing indices, invalid timestamps on timestamped transcripts, and
    consecutive segments separated by a large real timing gap (> max_timing_gap_seconds)
    are never smoothed across.
    """
    if weight <= 0.0 or segment_unit_vectors.shape[0] == 0:
        return None
    if timestamp_available and (
        segment_start_seconds is None
        or segment_end_seconds is None
        or len(segment_start_seconds) != len(segment_indices)
        or len(segment_end_seconds) != len(segment_indices)
    ):
        return np.array(segment_unit_vectors, dtype=np.float64, copy=True)

    row_by_index = {int(idx): row for row, idx in enumerate(segment_indices)}
    ctx = np.array(segment_unit_vectors, dtype=np.float64, copy=True)
    for row, idx_val in enumerate(segment_indices):
        idx = int(idx_val)
        c_start = segment_start_seconds[row] if segment_start_seconds is not None else None
        c_end = segment_end_seconds[row] if segment_end_seconds is not None else None
        accum = np.array(segment_unit_vectors[row], dtype=np.float64, copy=True)
        for cand_idx in (idx - 1, idx + 1):
            n_row = row_by_index.get(cand_idx)
            if n_row is None:
                continue
            n_start = segment_start_seconds[n_row] if segment_start_seconds is not None else None
            n_end = segment_end_seconds[n_row] if segment_end_seconds is not None else None
            if _is_contiguous_timing_neighbor(
                idx,
                cand_idx,
                center_start=c_start,
                center_end=c_end,
                neighbor_start=n_start,
                neighbor_end=n_end,
                timestamp_available=timestamp_available,
                max_timing_gap_seconds=max_timing_gap_seconds,
            ):
                accum += weight * segment_unit_vectors[n_row]

        norm = float(np.linalg.norm(accum))
        if math.isfinite(norm) and norm > 1e-6:
            ctx[row] = accum / norm
        else:
            ctx[row] = segment_unit_vectors[row]
    return ctx


def iter_batched_cosine_similarity(
    comment_embeddings: np.ndarray,
    segment_embeddings: np.ndarray,
    *,
    batch_size: int = 64,
    context_segment_embeddings: np.ndarray | None = None,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray | None]]:
    """Yield `(start_row, end_row, raw_scores_batch, ctx_scores_batch_or_None)`.

    Memory for intermediate similarity tiles stays bounded at O(batch_size * num_segments).
    Source matrices are never mutated.
    """
    _check_bounded_int("batch_size", batch_size, 1, 4096)
    if not isinstance(comment_embeddings, np.ndarray) or comment_embeddings.ndim != 2:
        raise AlignmentInputValidationError("comment_embeddings must be a 2D NumPy array.")
    if not isinstance(segment_embeddings, np.ndarray) or segment_embeddings.ndim != 2:
        raise AlignmentInputValidationError("segment_embeddings must be a 2D NumPy array.")

    n_comments, c_dim = comment_embeddings.shape
    n_segments, s_dim = segment_embeddings.shape
    if c_dim != s_dim or c_dim <= 0:
        raise AlignmentInputValidationError(
            f"Embedding dimensions do not match or are empty: comments={c_dim}, segments={s_dim}."
        )

    seg_unit = _validate_and_normalize_matrix(
        segment_embeddings, expected_rows=n_segments, expected_dim=s_dim, label="Transcript"
    )
    seg_unit_T = seg_unit.T

    ctx_unit_T: np.ndarray | None = None
    if context_segment_embeddings is not None:
        ctx_unit = _validate_and_normalize_matrix(
            context_segment_embeddings,
            expected_rows=n_segments,
            expected_dim=s_dim,
            label="Transcript context",
        )
        ctx_unit_T = ctx_unit.T

    if n_comments == 0 or n_segments == 0:
        return

    for start in range(0, n_comments, batch_size):
        end = min(start + batch_size, n_comments)
        c_batch = _validate_and_normalize_matrix(
            comment_embeddings[start:end],
            expected_rows=end - start,
            expected_dim=c_dim,
            label="Comment batch",
        )
        raw_batch = c_batch @ seg_unit_T
        _validate_cosine_tile(raw_batch, "raw cosine")
        raw_batch = np.clip(raw_batch, -1.0, 1.0)

        ctx_batch: np.ndarray | None = None
        if ctx_unit_T is not None:
            ctx_batch = c_batch @ ctx_unit_T
            _validate_cosine_tile(ctx_batch, "context cosine")
            ctx_batch = np.clip(ctx_batch, -1.0, 1.0)

        yield start, end, raw_batch, ctx_batch


def _validate_cosine_tile(tile: np.ndarray, label: str) -> None:
    if not np.isfinite(tile).all():
        raise AlignmentInputValidationError(f"{label} similarity matrix contains NaN/Inf.")
    if tile.size > 0:
        min_val = float(tile.min())
        max_val = float(tile.max())
        if min_val < -1.0 - _COSINE_CLIP_EPSILON or max_val > 1.0 + _COSINE_CLIP_EPSILON:
            raise AlignmentInputValidationError(
                f"{label} similarity values exceeded valid unit-cosine tolerance "
                f"[{min_val:.6f}, {max_val:.6f}]."
            )


# ---------------------------------------------------------------------------
# Prepared-Input & Topic Map Validation
# ---------------------------------------------------------------------------


def _build_validated_segment_metadata(
    prepared_inputs: "PreparedAlignmentInputs",
) -> tuple[list[_SegmentMeta], dict[int, _SegmentMeta], list[int]]:
    """Build deterministic segment metadata from Stage 2 timing metadata + vector rows."""
    t_emb = prepared_inputs.transcript_embeddings
    n_vec = len(t_emb.segment_ids)
    if (
        len(t_emb.segment_indices) != n_vec
        or len(t_emb.segment_start_seconds) != n_vec
        or len(t_emb.segment_end_seconds) != n_vec
    ):
        raise AlignmentInputValidationError(
            "PreparedTranscriptEmbeddings segment_ids, segment_indices, start_seconds, "
            "and end_seconds lists must have equal lengths."
        )

    embed_row_by_seg_id: dict[int, int] = {}
    for row, seg_id in enumerate(t_emb.segment_ids):
        if seg_id in embed_row_by_seg_id:
            raise AlignmentInputValidationError(
                f"Duplicate segment_id '{seg_id}' in PreparedTranscriptEmbeddings.segment_ids."
            )
        embed_row_by_seg_id[seg_id] = row

    seen_embed_indices: set[int] = set()
    for row, idx_val in enumerate(t_emb.segment_indices):
        idx = int(idx_val)
        if idx < 0:
            raise AlignmentInputValidationError(
                f"Negative segment_index '{idx}' for segment '{t_emb.segment_ids[row]}'."
            )
        if idx in seen_embed_indices:
            raise AlignmentInputValidationError(
                f"Duplicate segment_index '{idx}' in PreparedTranscriptEmbeddings.segment_indices."
            )
        seen_embed_indices.add(idx)

    metas: list[_SegmentMeta] = []
    by_id: dict[int, _SegmentMeta] = {}
    seen_indices: set[int] = set()

    if getattr(t_emb, "segment_timings", None):
        for st in t_emb.segment_timings:
            if st.segment_id in by_id:
                raise AlignmentInputValidationError(
                    f"Duplicate segment_id '{st.segment_id}' in segment_timings."
                )
            if st.segment_index < 0 or st.segment_index in seen_indices:
                raise AlignmentInputValidationError(
                    f"Invalid or duplicate segment_index '{st.segment_index}' in segment_timings."
                )
            seen_indices.add(st.segment_index)
            timing_valid = _is_valid_interval(st.start_seconds, st.end_seconds) and bool(
                st.timing_valid
            )
            meta = _SegmentMeta(
                segment_id=int(st.segment_id),
                segment_index=int(st.segment_index),
                start_seconds=float(st.start_seconds) if timing_valid else None,
                end_seconds=float(st.end_seconds) if timing_valid else None,
                timing_valid=timing_valid,
                embed_row=embed_row_by_seg_id.get(int(st.segment_id)),
            )
            metas.append(meta)
            by_id[meta.segment_id] = meta

        for row, seg_id in enumerate(t_emb.segment_ids):
            meta = by_id.get(seg_id)
            if meta is None:
                raise AlignmentInputValidationError(
                    f"Embedded segment_id '{seg_id}' is missing from segment_timings."
                )
            if meta.segment_index != int(t_emb.segment_indices[row]):
                raise AlignmentInputValidationError(
                    f"Segment index mismatch for segment '{seg_id}': "
                    f"{t_emb.segment_indices[row]} != {meta.segment_index}."
                )
    else:
        for row, seg_id in enumerate(t_emb.segment_ids):
            s_raw = t_emb.segment_start_seconds[row]
            e_raw = t_emb.segment_end_seconds[row]
            idx = int(t_emb.segment_indices[row])
            timing_valid = _is_valid_interval(s_raw, e_raw)
            meta = _SegmentMeta(
                segment_id=int(seg_id),
                segment_index=idx,
                start_seconds=float(s_raw) if timing_valid else None,
                end_seconds=float(e_raw) if timing_valid else None,
                timing_valid=timing_valid,
                embed_row=row,
            )
            metas.append(meta)
            by_id[meta.segment_id] = meta

    metas.sort(key=lambda m: (m.segment_index, m.segment_id))
    return metas, by_id, list(t_emb.segment_ids)


def _is_valid_interval(start_s: float | None, end_s: float | None) -> bool:
    if start_s is None or end_s is None:
        return False
    if isinstance(start_s, bool) or isinstance(end_s, bool):
        return False
    try:
        s_val = float(start_s)
        e_val = float(end_s)
    except (TypeError, ValueError):
        return False
    return math.isfinite(s_val) and math.isfinite(e_val) and s_val >= 0.0 and e_val >= s_val


def _validate_prepared_alignment_inputs(
    prepared_inputs: "PreparedAlignmentInputs",
) -> tuple[bool, list[_SegmentMeta], dict[int, _SegmentMeta], dict[int, int]]:
    """Validate Stage 2 PreparedAlignmentInputs invariants before Stage 3 computation."""
    if not (prepared_inputs.video_id or "").strip():
        raise AlignmentInputValidationError("PreparedAlignmentInputs.video_id must not be empty.")
    if int(prepared_inputs.transcript_id) <= 0:
        raise AlignmentInputValidationError(
            f"Invalid transcript_id {prepared_inputs.transcript_id!r}."
        )
    if int(prepared_inputs.transcript_version) < 1:
        raise AlignmentInputValidationError(
            f"Invalid transcript_version {prepared_inputs.transcript_version!r}."
        )

    c_emb = prepared_inputs.comment_embeddings
    t_emb = prepared_inputs.transcript_embeddings
    if int(t_emb.transcript_id) != int(prepared_inputs.transcript_id):
        raise AlignmentInputValidationError(
            f"PreparedTranscriptEmbeddings.transcript_id ({t_emb.transcript_id}) does not match "
            f"PreparedAlignmentInputs.transcript_id ({prepared_inputs.transcript_id})."
        )

    prepared_by_id: dict[int, PreparedComment] = {}
    for pc in c_emb.prepared_comments:
        if pc.comment_id in prepared_by_id:
            raise AlignmentInputValidationError(
                f"Duplicate comment_id '{pc.comment_id}' in prepared_comments."
            )
        prepared_by_id[pc.comment_id] = pc

    metas, seg_by_id, embedded_seg_ids = _build_validated_segment_metadata(prepared_inputs)

    encoded_row_by_cid: dict[int, int] = {}
    failed_set = set(c_emb.failed_comment_ids)
    for row, cid in enumerate(c_emb.encoded_comment_ids):
        if cid in encoded_row_by_cid:
            raise AlignmentInputValidationError(
                f"Duplicate comment_id '{cid}' in encoded_comment_ids."
            )
        pc = prepared_by_id.get(cid)
        if pc is None:
            raise AlignmentInputValidationError(
                f"Encoded comment_id '{cid}' does not exist in prepared_comments."
            )
        if not pc.semantic_eligible:
            raise AlignmentInputValidationError(
                f"Ineligible comment_id '{cid}' present in encoded_comment_ids."
            )
        if cid in failed_set:
            raise AlignmentInputValidationError(
                f"Comment_id '{cid}' appears in both encoded_comment_ids and failed_comment_ids."
            )
        encoded_row_by_cid[cid] = row

    semantic_enabled = bool(prepared_inputs.semantic_ready)
    if semantic_enabled:
        if c_emb.status != "completed":
            raise AlignmentInputValidationError(
                f"semantic_ready=True requires comment_embeddings.status=='completed', got {c_emb.status!r}."
            )
        if t_emb.status not in ("reused_cached", "newly_generated"):
            raise AlignmentInputValidationError(
                f"semantic_ready=True requires valid transcript embeddings status, got {t_emb.status!r}."
            )
        if not c_emb.encoded_comment_ids or not embedded_seg_ids:
            raise AlignmentInputValidationError(
                "semantic_ready=True requires non-empty comment and transcript segment embeddings."
            )
        if c_emb.embedding_dim <= 0 or c_emb.embedding_dim != t_emb.embedding_dim:
            raise AlignmentInputValidationError(
                f"Incompatible embedding dimensions: comment={c_emb.embedding_dim}, "
                f"transcript={t_emb.embedding_dim}."
            )
        if not (c_emb.embedding_model_name or "").strip() or (
            c_emb.embedding_model_name != t_emb.embedding_model_name
        ):
            raise AlignmentInputValidationError(
                f"Incompatible embedding model names: comment={c_emb.embedding_model_name!r}, "
                f"transcript={t_emb.embedding_model_name!r}."
            )
        if (
            not (c_emb.embedding_model_revision or "").strip()
            or not (t_emb.embedding_model_revision or "").strip()
            or c_emb.embedding_model_revision != t_emb.embedding_model_revision
        ):
            raise AlignmentInputValidationError(
                f"Incompatible or unpinned embedding model revisions: "
                f"comment={c_emb.embedding_model_revision!r}, "
                f"transcript={t_emb.embedding_model_revision!r}."
            )
        _validate_and_normalize_matrix(
            c_emb.embeddings,
            expected_rows=len(c_emb.encoded_comment_ids),
            expected_dim=c_emb.embedding_dim,
            label="Comment",
        )
        _validate_and_normalize_matrix(
            t_emb.embeddings,
            expected_rows=len(embedded_seg_ids),
            expected_dim=t_emb.embedding_dim,
            label="Transcript",
        )

    return semantic_enabled, metas, seg_by_id, encoded_row_by_cid


def compute_topic_attribution_fingerprint(
    transcript_id: int,
    topics_by_seg_id: Mapping[int, Sequence[TopicAttributionRef]],
    *,
    status: str,
) -> str | None:
    """Compute a deterministic compatibility fingerprint over normalized topic associations.

    Covers only data used by Stage 3 topic attribution and topic-aware ambiguity checks:
    `transcript_id`, sorted `segment_id`, and per-segment sorted `(topic_id, topic_index, label)`.
    Excludes dynamic runtime strings and warnings. Returns None when topics were skipped
    or topic lookup failed (neither should populate a topic-verified cache key).
    """
    if status in ("skipped", "lookup_failed"):
        return None
    payload = {
        "v": "topic-compat-v1",
        "transcript_id": int(transcript_id),
        "segments": [
            [
                int(seg_id),
                [
                    [int(t.topic_id), t.topic_index, t.label]
                    for t in topics_by_seg_id[seg_id]
                ],
            ]
            for seg_id in sorted(topics_by_seg_id.keys())
        ],
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_topic_links(
    prepared_inputs: "PreparedAlignmentInputs",
    topic_links: TranscriptTopicAttributionMap | Mapping[int, Sequence[Any]] | None,
) -> tuple[dict[int, list[TopicAttributionRef]], str, list[str], str | None]:
    """Validate and deduplicate read-only segment->topic mappings within the target transcript."""
    if topic_links is None:
        return {}, "skipped", [], None

    target_tid = int(prepared_inputs.transcript_id)
    warnings: list[str] = []
    rejected_cross_transcript = False

    if isinstance(topic_links, TranscriptTopicAttributionMap):
        if int(topic_links.transcript_id) != target_tid:
            return (
                {},
                "cross_transcript_rejected",
                [
                    f"Rejected topic attribution map belonging to transcript '{topic_links.transcript_id}' "
                    f"while matching transcript '{target_tid}'."
                ],
                None,
            )
        raw_map: Mapping[int, Sequence[Any]] = topic_links.topics_by_segment_id
        base_status = topic_links.status
        warnings.extend(topic_links.warnings)
    else:
        raw_map = topic_links
        base_status = "loaded"

    out: dict[int, list[TopicAttributionRef]] = {}
    for seg_id_raw, entries in raw_map.items():
        seg_id = int(seg_id_raw)
        seen_tids: set[int] = set()
        normalized: list[TopicAttributionRef] = []
        for entry in entries:
            if isinstance(entry, TopicAttributionRef):
                if entry.transcript_id is not None and int(entry.transcript_id) != target_tid:
                    rejected_cross_transcript = True
                    continue
                ref = TopicAttributionRef(
                    topic_id=int(entry.topic_id),
                    topic_index=int(entry.topic_index) if entry.topic_index is not None else None,
                    label=entry.label,
                    transcript_id=target_tid,
                )
            elif isinstance(entry, Mapping):
                entry_tid = entry.get("transcript_id")
                if entry_tid is not None and int(entry_tid) != target_tid:
                    rejected_cross_transcript = True
                    continue
                ref = TopicAttributionRef(
                    topic_id=int(entry["topic_id"]),
                    topic_index=(
                        int(entry["topic_index"])
                        if entry.get("topic_index") is not None
                        else None
                    ),
                    label=entry.get("label"),
                    transcript_id=target_tid,
                )
            else:
                ref = TopicAttributionRef(topic_id=int(entry), transcript_id=target_tid)

            if ref.topic_id not in seen_tids:
                seen_tids.add(ref.topic_id)
                normalized.append(ref)

        normalized.sort(
            key=lambda r: (
                r.topic_index if r.topic_index is not None else 10**9,
                r.topic_id,
            )
        )
        if normalized:
            out[seg_id] = normalized

    if rejected_cross_transcript:
        warnings.append(
            f"Rejected cross-transcript topic association(s) that did not match transcript '{target_tid}'."
        )
        status = "cross_transcript_rejected" if not out else base_status
    elif base_status == "lookup_failed":
        status = "lookup_failed"
    elif not out:
        status = "no_topics"
    else:
        status = "loaded"

    fingerprint = compute_topic_attribution_fingerprint(
        target_tid, out, status=status
    )
    return out, status, warnings, fingerprint


# ---------------------------------------------------------------------------
# Semantic Primary Ranking, Rejection, Ambiguity & Multi-Segment Selection
# ---------------------------------------------------------------------------


def _compute_transcript_homogeneity(seg_unit: np.ndarray) -> float | None:
    """Estimate segment-level cosine cohesion cleanly without extra model calls."""
    m = seg_unit.shape[0]
    if m <= 1:
        return 1.0
    if m == 2:
        return float(np.clip(seg_unit[0] @ seg_unit[1], -1.0, 1.0))
    mean_vec = np.mean(seg_unit, axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if not math.isfinite(norm) or norm <= 1e-6:
        return 0.0
    centroid = mean_vec / norm
    cohesions = seg_unit @ centroid
    return float(np.median(cohesions))


def _evaluate_semantic_for_comment(
    scores: np.ndarray,
    raw_scores: np.ndarray,
    *,
    embedded_metas: Sequence[_SegmentMeta],
    seg_unit: np.ndarray,
    transcript_cohesion: float | None,
    topics_by_seg_id: Mapping[int, Sequence[TopicAttributionRef]],
    cfg: AlignmentMatchingConfig,
) -> _SemanticDecision:
    m = len(embedded_metas)
    if m == 0:
        return _SemanticDecision(
            accepted=[],
            diagnostic=[],
            rejection_reason="no_usable_segments",
            ambiguity_status=None,
            warnings=[],
            scores_by_seg_id={},
            raw_scores_by_seg_id={},
            top_seg_id=None,
            top_score=None,
        )

    seg_ids_arr = np.array([meta.segment_id for meta in embedded_metas], dtype=np.int64)
    seg_idx_arr = np.array([meta.segment_index for meta in embedded_metas], dtype=np.int64)
    order = np.lexsort((seg_ids_arr, seg_idx_arr, -scores))

    scores_by_seg_id = {
        embedded_metas[j].segment_id: float(scores[j]) for j in range(m)
    }
    raw_scores_by_seg_id = {
        embedded_metas[j].segment_id: float(raw_scores[j]) for j in range(m)
    }

    diag_limit = min(m, max(3, cfg.alignment_max_matches_per_comment))
    diagnostics: list[DiagnosticSegmentCandidate] = []
    for diag_rank, pos in enumerate(order[:diag_limit], start=1):
        meta = embedded_metas[int(pos)]
        diagnostics.append(
            DiagnosticSegmentCandidate(
                segment_id=meta.segment_id,
                segment_index=meta.segment_index,
                rank=diag_rank,
                similarity_score=float(scores[int(pos)]),
                raw_similarity_score=float(raw_scores[int(pos)]),
                start_seconds=meta.start_seconds,
                end_seconds=meta.end_seconds,
                source_hint="semantic",
                topic_ids=[t.topic_id for t in topics_by_seg_id.get(meta.segment_id, ())],
            )
        )

    top_pos = int(order[0])
    top_meta = embedded_metas[top_pos]
    s1 = float(scores[top_pos])
    warnings: list[str] = []

    def _reject(reason: str, *, ambig: str | None = None) -> _SemanticDecision:
        return _SemanticDecision(
            accepted=[],
            diagnostic=diagnostics,
            rejection_reason=reason,
            ambiguity_status=ambig,
            warnings=warnings,
            scores_by_seg_id=scores_by_seg_id,
            raw_scores_by_seg_id=raw_scores_by_seg_id,
            top_seg_id=top_meta.segment_id,
            top_score=s1,
        )

    if s1 < cfg.alignment_min_similarity:
        return _reject("below_similarity_threshold")

    # Background margin & small/homogeneous transcript policy
    conservative_threshold = min(
        1.0, cfg.alignment_min_similarity + cfg.alignment_min_background_margin
    )
    homogeneous_fallback = False
    if m == 1:
        warnings.append("single_usable_segment_transcript")
        if s1 < conservative_threshold:
            return _reject("insufficient_background_margin")
    else:
        bg_median = float(np.median(scores))
        bg_margin = s1 - bg_median
        if bg_margin < cfg.alignment_min_background_margin:
            is_homogeneous_transcript = (
                transcript_cohesion is not None and transcript_cohesion >= 0.78
            )
            if m == 2 and is_homogeneous_transcript and s1 >= conservative_threshold:
                homogeneous_fallback = True
                warnings.append("two_segment_homogeneous_fallback")
            elif m >= 3 and is_homogeneous_transcript and s1 >= conservative_threshold:
                homogeneous_fallback = True
                warnings.append("homogeneous_transcript_fallback")
            else:
                return _reject("insufficient_background_margin")

    # Ambiguity check on runner-up
    ambiguity_status: str | None = None
    ambiguity_notes_for_top: list[str] = []
    if m >= 2 and cfg.alignment_ambiguity_margin > 0.0:
        second_pos = int(order[1])
        second_meta = embedded_metas[second_pos]
        s2 = float(scores[second_pos])
        score_gap = s1 - s2
        if score_gap < cfg.alignment_ambiguity_margin:
            relation = _classify_pair_relation(
                top_meta,
                second_meta,
                seg_unit[top_pos],
                seg_unit[second_pos],
                topics_by_seg_id=topics_by_seg_id,
            )
            if relation == "adjacent_supporting":
                ambiguity_status = "adjacent_supporting_evidence"
            elif relation == "same_topic_repeated":
                ambiguity_status = "same_topic_repeated_evidence"
            elif relation == "similar_content_repeated":
                ambiguity_status = "similar_content_repeated_evidence"
            else:
                near_band_ceiling = min(
                    1.0,
                    cfg.alignment_min_similarity
                    + max(cfg.alignment_ambiguity_margin * 2.0, 0.05),
                )
                if s1 < near_band_ceiling:
                    warnings.append("near_threshold_cross_discussion_ambiguity")
                    return _reject(
                        "ambiguous_semantic_match",
                        ambig="unresolved_cross_topic_ambiguity",
                    )
                ambiguity_status = "separate_discussions"
                ambiguity_notes_for_top.append("close_separate_discussion_candidate")

    # Select primary + secondary multi-segment candidates
    chosen_positions: list[int] = [top_pos]
    chosen_relations: list[str] = ["primary"]
    chosen_ids: set[int] = {top_meta.segment_id}

    if cfg.alignment_max_matches_per_comment > 1 and s1 > 0.0:
        for pos in order[1:]:
            if len(chosen_positions) >= cfg.alignment_max_matches_per_comment:
                break
            p_int = int(pos)
            cand_meta = embedded_metas[p_int]
            if cand_meta.segment_id in chosen_ids:
                continue
            cand_score = float(scores[p_int])
            if cand_score < cfg.alignment_secondary_min_similarity:
                break
            if (cand_score / s1) < cfg.alignment_secondary_ratio_threshold:
                break
            rel = _classify_pair_relation(
                top_meta,
                cand_meta,
                seg_unit[top_pos],
                seg_unit[p_int],
                topics_by_seg_id=topics_by_seg_id,
            )
            chosen_positions.append(p_int)
            chosen_relations.append(rel)
            chosen_ids.add(cand_meta.segment_id)

    threshold_used = conservative_threshold if (m == 1 or homogeneous_fallback) else cfg.alignment_min_similarity
    accepted: list[SegmentMatchCandidate] = []
    for idx, (pos, rel) in enumerate(zip(chosen_positions, chosen_relations), start=1):
        meta = embedded_metas[pos]
        t_refs = list(topics_by_seg_id.get(meta.segment_id, ()))
        cand_warnings = list(ambiguity_notes_for_top) if idx == 1 else []
        accepted.append(
            SegmentMatchCandidate(
                segment_id=meta.segment_id,
                segment_index=meta.segment_index,
                rank=idx,
                similarity_score=float(scores[pos]),
                raw_similarity_score=float(raw_scores[pos]),
                threshold_used=(
                    threshold_used if idx == 1 else cfg.alignment_secondary_min_similarity
                ),
                alignment_source=AlignmentSource.SEMANTIC.value,
                supporting_evidence=[AlignmentSource.SEMANTIC.value],
                start_seconds=meta.start_seconds,
                end_seconds=meta.end_seconds,
                discussion_relation=rel,
                topic_ids=[t.topic_id for t in t_refs],
                topics=t_refs,
                warnings=cand_warnings,
            )
        )

    return _SemanticDecision(
        accepted=accepted,
        diagnostic=diagnostics,
        rejection_reason=None,
        ambiguity_status=ambiguity_status,
        warnings=warnings,
        scores_by_seg_id=scores_by_seg_id,
        raw_scores_by_seg_id=raw_scores_by_seg_id,
        top_seg_id=top_meta.segment_id,
        top_score=s1,
    )


def _classify_pair_relation(
    first: _SegmentMeta,
    second: _SegmentMeta,
    first_vec: np.ndarray,
    second_vec: np.ndarray,
    *,
    topics_by_seg_id: Mapping[int, Sequence[TopicAttributionRef]],
) -> str:
    if abs(first.segment_index - second.segment_index) == 1:
        return "adjacent_supporting"
    t1 = {t.topic_id for t in topics_by_seg_id.get(first.segment_id, ())}
    t2 = {t.topic_id for t in topics_by_seg_id.get(second.segment_id, ())}
    if t1 and t2 and (t1 & t2):
        return "same_topic_repeated"
    seg_sim = float(np.clip(first_vec @ second_vec, -1.0, 1.0))
    if seg_sim >= 0.65:
        return "similar_content_repeated"
    return "separate_discussions"


# ---------------------------------------------------------------------------
# Explicit Timestamp Interval, Boundary, Overlap & Gap Resolution
# ---------------------------------------------------------------------------


def _resolve_comment_timestamps(
    comment: "PreparedComment",
    *,
    timed_segments: Sequence[_SegmentMeta],
    max_valid_end: float | None,
    video_duration_seconds: float | None,
    scores_by_seg_id: Mapping[int, float] | None,
    sem_accepted_ids: set[int] | None,
    cfg: AlignmentMatchingConfig,
) -> tuple[list[_ResolvedTimestampSegment], list[str], str | None, dict[float, TimestampReferenceOutcome]]:
    """Resolve eligible parsed timestamps deterministically against timed transcript segments.

    Exact containment ([start, end), exact_final_endpoint, exact_zero_duration, overlapping_interval)
    works for both semantic and timestamp-only comments. Uncovered gaps within
    `alignment_explicit_ts_gap_tolerance_seconds` NEVER snap on proximity alone; snapping requires
    an accepted semantic candidate in the tied nearest set.
    """
    if not comment.timestamp_eligible or not comment.usable_timestamps:
        return [], [], None, {}

    if not timed_segments or max_valid_end is None:
        outcomes_none = {
            float(ts_ref.seconds): TimestampReferenceOutcome(
                raw_text=ts_ref.raw_text,
                seconds=float(ts_ref.seconds),
                status="unresolved",
                reason="no_timed_segments",
            )
            for ts_ref in comment.usable_timestamps
            if ts_ref.usable_for_alignment and ts_ref.seconds is not None and not ts_ref.context_ambiguous
        }
        return [], ["no_timed_segments_available"], "no_timed_segments", outcomes_none

    resolved_by_seg: dict[int, _ResolvedTimestampSegment] = {}
    ordered_seg_ids: list[int] = []
    warnings: list[str] = []
    last_failure_reason: str | None = None
    ref_outcomes_by_sec: dict[float, TimestampReferenceOutcome] = {}
    accepted_sem_set = sem_accepted_ids or set()

    for ts_ref in comment.usable_timestamps:
        if not ts_ref.usable_for_alignment or ts_ref.seconds is None or ts_ref.context_ambiguous:
            continue
        t = float(ts_ref.seconds)

        # 1) Normal half-open intervals [start, end) with start < end
        half_open_hits = [
            seg
            for seg in timed_segments
            if seg.start_seconds is not None
            and seg.end_seconds is not None
            and seg.end_seconds > seg.start_seconds
            and seg.start_seconds <= t < seg.end_seconds
        ]

        exact_hits: list[_SegmentMeta] = []
        resolution_type = "exact_interval"

        if half_open_hits:
            exact_hits = half_open_hits
            resolution_type = "exact_interval"
        else:
            # 2) Final valid transcript endpoint (inclusive on final valid end)
            if abs(t - max_valid_end) <= _BOUNDARY_TIE_EPSILON:
                final_hits = [
                    seg
                    for seg in timed_segments
                    if seg.end_seconds is not None
                    and abs(seg.end_seconds - max_valid_end) <= _BOUNDARY_TIE_EPSILON
                ]
                if final_hits:
                    exact_hits = final_hits
                    resolution_type = "exact_final_endpoint"

            # 3) Zero-duration segments [start == end] if no containing interval matched
            if not exact_hits:
                zero_hits = [
                    seg
                    for seg in timed_segments
                    if seg.start_seconds is not None
                    and seg.end_seconds is not None
                    and seg.end_seconds == seg.start_seconds
                    and abs(t - seg.start_seconds) <= _BOUNDARY_TIE_EPSILON
                ]
                if zero_hits:
                    exact_hits = zero_hits
                    resolution_type = "exact_zero_duration"

        if exact_hits:
            if len(exact_hits) == 1:
                chosen = exact_hits[0]
                overlap_ids: list[int] = []
                cand_warnings: list[str] = []
            else:
                resolution_type = "overlapping_interval"
                overlap_ids = [s.segment_id for s in exact_hits]
                chosen = _choose_overlapping_segment(
                    exact_hits,
                    t=t,
                    scores_by_seg_id=scores_by_seg_id,
                )
                cand_warnings = ["timestamp_matched_overlapping_segments"]
                warnings.append("timestamp_matched_overlapping_segments")

            _record_resolved_ts(
                resolved_by_seg=resolved_by_seg,
                ordered_seg_ids=ordered_seg_ids,
                meta=chosen,
                ts_seconds=t,
                resolution_type=resolution_type,
                distance_seconds=0.0,
                overlap_ids=overlap_ids,
                cand_warnings=cand_warnings,
            )
            ref_outcomes_by_sec[t] = TimestampReferenceOutcome(
                raw_text=ts_ref.raw_text,
                seconds=t,
                segment_id=chosen.segment_id,
                segment_index=chosen.segment_index,
                status="positional_only",
                resolution_type=resolution_type,
                distance_seconds=0.0,
                similarity_score=(
                    scores_by_seg_id.get(chosen.segment_id) if scores_by_seg_id else None
                ),
                reason=None,
            )
            continue

        # 4) No containing interval: check authoritative duration guard BEFORE snapping
        if video_duration_seconds is not None and t > video_duration_seconds:
            last_failure_reason = "beyond_video_duration_no_snap"
            warnings.append("timestamp_beyond_authoritative_video_duration")
            ref_outcomes_by_sec[t] = TimestampReferenceOutcome(
                raw_text=ts_ref.raw_text,
                seconds=t,
                status="unresolved",
                reason="beyond_video_duration_no_snap",
            )
            continue

        # 5) Check conservative gap tolerance snapping (NEVER snap without accepted semantic support)
        tol = cfg.alignment_explicit_ts_gap_tolerance_seconds
        gap_candidates: list[tuple[float, _SegmentMeta]] = []
        for seg in timed_segments:
            assert seg.start_seconds is not None and seg.end_seconds is not None
            dist = _interval_distance(t, seg.start_seconds, seg.end_seconds)
            if 0.0 < dist <= tol + _BOUNDARY_TIE_EPSILON:
                gap_candidates.append((dist, seg))

        if not gap_candidates:
            last_failure_reason = "timestamp_gap_outside_tolerance"
            warnings.append("timestamp_outside_gap_tolerance")
            ref_outcomes_by_sec[t] = TimestampReferenceOutcome(
                raw_text=ts_ref.raw_text,
                seconds=t,
                status="unresolved",
                reason="timestamp_gap_outside_tolerance",
            )
            continue

        min_dist = min(dist for dist, _ in gap_candidates)
        nearest = [seg for dist, seg in gap_candidates if abs(dist - min_dist) <= _BOUNDARY_TIE_EPSILON]

        if scores_by_seg_id is None:
            gap_reason = (
                "ambiguous_timestamp_gap_tie"
                if len(nearest) > 1
                else "unresolved_timestamp_gap_without_semantic_support"
            )
            last_failure_reason = gap_reason
            warnings.append(gap_reason)
            ref_outcomes_by_sec[t] = TimestampReferenceOutcome(
                raw_text=ts_ref.raw_text,
                seconds=t,
                status="ambiguous" if len(nearest) > 1 else "unresolved",
                distance_seconds=min_dist,
                reason=gap_reason,
            )
            continue

        # Substantive comment with semantic evaluation: require accepted semantic criteria on nearest candidate(s)
        winner, snap_fail_reason = _choose_semantically_corroborated_gap_segment(
            nearest,
            scores_by_seg_id=scores_by_seg_id,
            sem_accepted_ids=accepted_sem_set,
            cfg=cfg,
        )
        if winner is None:
            last_failure_reason = snap_fail_reason
            warnings.append(snap_fail_reason)
            ref_outcomes_by_sec[t] = TimestampReferenceOutcome(
                raw_text=ts_ref.raw_text,
                seconds=t,
                status="ambiguous" if snap_fail_reason == "ambiguous_timestamp_gap_tie" else "unresolved",
                distance_seconds=min_dist,
                similarity_score=(
                    scores_by_seg_id.get(nearest[0].segment_id)
                    if len(nearest) == 1
                    else None
                ),
                reason=snap_fail_reason,
            )
            continue

        cand_warn = (
            "timestamp_gap_tie_resolved_by_semantics"
            if len(nearest) > 1
            else "timestamp_snapped_within_gap_tolerance"
        )
        _record_resolved_ts(
            resolved_by_seg=resolved_by_seg,
            ordered_seg_ids=ordered_seg_ids,
            meta=winner,
            ts_seconds=t,
            resolution_type="snapped_gap",
            distance_seconds=min_dist,
            overlap_ids=[s.segment_id for s in nearest] if len(nearest) > 1 else [],
            cand_warnings=[cand_warn],
        )
        warnings.append(cand_warn)
        ref_outcomes_by_sec[t] = TimestampReferenceOutcome(
            raw_text=ts_ref.raw_text,
            seconds=t,
            segment_id=winner.segment_id,
            segment_index=winner.segment_index,
            status="corroborated",
            resolution_type="snapped_gap",
            distance_seconds=min_dist,
            similarity_score=scores_by_seg_id.get(winner.segment_id),
            reason=None,
        )

    resolved_list = [resolved_by_seg[sid] for sid in ordered_seg_ids]
    return resolved_list, list(dict.fromkeys(warnings)), last_failure_reason, ref_outcomes_by_sec


def _interval_distance(t: float, start_s: float, end_s: float) -> float:
    if t < start_s:
        return start_s - t
    if t > end_s:
        return t - end_s
    return 0.0


def _choose_overlapping_segment(
    hits: Sequence[_SegmentMeta],
    *,
    t: float,
    scores_by_seg_id: Mapping[int, float] | None,
) -> _SegmentMeta:
    if scores_by_seg_id:
        scored = [
            (
                -(scores_by_seg_id[s.segment_id] if s.segment_id in scores_by_seg_id else -2.0),
                abs(t - float(s.start_seconds or 0.0)),
                float(s.end_seconds or 0.0) - float(s.start_seconds or 0.0),
                s.segment_index,
                s.segment_id,
                s,
            )
            for s in hits
        ]
        scored.sort()
        return scored[0][-1]

    deterministic = [
        (
            abs(t - float(s.start_seconds or 0.0)),
            float(s.end_seconds or 0.0) - float(s.start_seconds or 0.0),
            s.segment_index,
            s.segment_id,
            s,
        )
        for s in hits
    ]
    deterministic.sort()
    return deterministic[0][-1]


def _choose_semantically_corroborated_gap_segment(
    nearest: Sequence[_SegmentMeta],
    *,
    scores_by_seg_id: Mapping[int, float],
    sem_accepted_ids: set[int],
    cfg: AlignmentMatchingConfig,
) -> tuple[_SegmentMeta | None, str]:
    """Require accepted semantic matching criteria on the nearest gap segment (never weak floors)."""
    if len(nearest) == 1:
        seg = nearest[0]
        if seg.segment_id in sem_accepted_ids:
            return seg, ""
        return None, "unresolved_timestamp_gap_weak_semantic_support"

    scored = sorted(
        (
            (float(scores_by_seg_id[seg.segment_id]), seg)
            for seg in nearest
            if seg.segment_id in scores_by_seg_id
        ),
        key=lambda item: (-item[0], item[1].segment_index, item[1].segment_id),
    )
    if len(scored) < 2:
        return None, "ambiguous_timestamp_gap_tie"
    best_score, best_seg = scored[0]
    second_score = scored[1][0]
    if best_seg.segment_id not in sem_accepted_ids:
        return None, "ambiguous_timestamp_gap_tie"
    margin_needed = max(cfg.alignment_ambiguity_margin, 1e-6)
    if (best_score - second_score) < margin_needed:
        return None, "ambiguous_timestamp_gap_tie"
    return best_seg, ""


def _record_resolved_ts(
    *,
    resolved_by_seg: dict[int, _ResolvedTimestampSegment],
    ordered_seg_ids: list[int],
    meta: _SegmentMeta,
    ts_seconds: float,
    resolution_type: str,
    distance_seconds: float,
    overlap_ids: list[int],
    cand_warnings: list[str],
) -> None:
    existing = resolved_by_seg.get(meta.segment_id)
    if existing is None:
        resolved_by_seg[meta.segment_id] = _ResolvedTimestampSegment(
            meta=meta,
            explicit_timestamps=[ts_seconds],
            resolution_type=resolution_type,
            distance_seconds=distance_seconds,
            overlapping_segment_ids=list(overlap_ids),
            warnings=list(cand_warnings),
        )
        ordered_seg_ids.append(meta.segment_id)
        return

    if ts_seconds not in existing.explicit_timestamps:
        existing.explicit_timestamps.append(ts_seconds)
    # Prefer exact interval precedence if multiple refs land in the same segment
    if existing.resolution_type == "snapped_gap" and resolution_type != "snapped_gap":
        existing.resolution_type = resolution_type
        existing.distance_seconds = distance_seconds
    for w in cand_warnings:
        if w not in existing.warnings:
            existing.warnings.append(w)


# ---------------------------------------------------------------------------
# Evidence Reconciliation & Topic Attribution Grouping
# ---------------------------------------------------------------------------


def _build_timestamp_outcomes(
    comment: "PreparedComment",
    *,
    resolved_outcomes_by_sec: Mapping[float, TimestampReferenceOutcome],
    override_status_by_sec: Mapping[float, tuple[str, str | None]] | None = None,
    use_timestamp_path: bool,
    scores_map: Mapping[int, float] | None,
) -> list[TimestampReferenceOutcome]:
    """Build deterministic per-reference timestamp provenance across all parsed candidates."""
    outcomes: list[TimestampReferenceOutcome] = []
    overrides = override_status_by_sec or {}
    for ts_ref in comment.parsed_timestamps:
        if ts_ref.context_ambiguous:
            outcomes.append(
                TimestampReferenceOutcome(
                    raw_text=ts_ref.raw_text,
                    seconds=ts_ref.seconds,
                    status="ambiguous",
                    reason=ts_ref.rejection_reason or "ambiguous_context",
                )
            )
            continue
        if not ts_ref.usable_for_alignment or ts_ref.seconds is None:
            outcomes.append(
                TimestampReferenceOutcome(
                    raw_text=ts_ref.raw_text,
                    seconds=ts_ref.seconds,
                    status="unresolved",
                    reason=ts_ref.rejection_reason or "not_usable_for_alignment",
                )
            )
            continue

        sec = float(ts_ref.seconds)
        if not use_timestamp_path:
            outcomes.append(
                TimestampReferenceOutcome(
                    raw_text=ts_ref.raw_text,
                    seconds=sec,
                    status="unresolved",
                    reason="timestamp_path_unavailable",
                )
            )
            continue

        base = resolved_outcomes_by_sec.get(sec)
        if base is None:
            outcomes.append(
                TimestampReferenceOutcome(
                    raw_text=ts_ref.raw_text,
                    seconds=sec,
                    status="unresolved",
                    reason="unresolved_timestamp",
                )
            )
            continue

        if sec in overrides:
            new_status, new_reason = overrides[sec]
            score = (
                scores_map.get(base.segment_id)
                if (scores_map is not None and base.segment_id is not None)
                else base.similarity_score
            )
            outcomes.append(
                TimestampReferenceOutcome(
                    raw_text=ts_ref.raw_text,
                    seconds=sec,
                    segment_id=base.segment_id,
                    segment_index=base.segment_index,
                    status=new_status,
                    resolution_type=base.resolution_type,
                    distance_seconds=base.distance_seconds,
                    similarity_score=score,
                    reason=new_reason if new_reason is not None else base.reason,
                )
            )
        else:
            outcomes.append(
                TimestampReferenceOutcome(
                    raw_text=ts_ref.raw_text,
                    seconds=sec,
                    segment_id=base.segment_id,
                    segment_index=base.segment_index,
                    status=base.status,
                    resolution_type=base.resolution_type,
                    distance_seconds=base.distance_seconds,
                    similarity_score=base.similarity_score,
                    reason=base.reason,
                )
            )
    return outcomes


def _reconcile_comment_evidence(
    comment: "PreparedComment",
    *,
    sem_decision: _SemanticDecision | None,
    ts_resolved: Sequence[_ResolvedTimestampSegment],
    ts_warnings: Sequence[str],
    ts_failure_reason: str | None,
    ts_outcomes_by_sec: Mapping[float, TimestampReferenceOutcome],
    use_timestamp_path: bool,
    comment_failed: bool,
    semantic_unavailable_reason: str | None,
    topic_lookup_failed: bool,
    topics_by_seg_id: Mapping[int, Sequence[TopicAttributionRef]],
    cfg: AlignmentMatchingConfig,
) -> CommentAlignmentItem:
    warnings: list[str] = list(dict.fromkeys([*comment.warnings, *ts_warnings]))
    if sem_decision is not None:
        for w in sem_decision.warnings:
            if w not in warnings:
                warnings.append(w)

    # Hard spam guard: confirmed spam excluded under filter_spam must NEVER match
    if comment.exclusion_reason == "confirmed_spam" or (
        not comment.semantic_eligible and not comment.timestamp_eligible
    ):
        ts_out_excl = _build_timestamp_outcomes(
            comment,
            resolved_outcomes_by_sec=ts_outcomes_by_sec,
            use_timestamp_path=False,
            scores_map=None,
        )
        return CommentAlignmentItem(
            comment_id=comment.comment_id,
            youtube_comment_id=comment.youtube_comment_id,
            comment_content_hash=comment.comment_content_hash,
            spam_status=comment.spam_status,
            is_matched=False,
            outcome_status="excluded",
            primary_match=None,
            accepted_matches=[],
            rejection_reason=comment.exclusion_reason or "excluded",
            parsed_timestamps=list(comment.parsed_timestamps),
            warnings=warnings,
            timestamp_outcomes=ts_out_excl,
            semantic_evaluated=False,
            cache_eligible=not topic_lookup_failed,
            retry_recommended=topic_lookup_failed,
        )

    # Timestamp-only or failed semantic encoding path
    if sem_decision is None:
        ts_out_no_sem = _build_timestamp_outcomes(
            comment,
            resolved_outcomes_by_sec=ts_outcomes_by_sec,
            use_timestamp_path=use_timestamp_path,
            scores_map=None,
        )
        if ts_resolved:
            sem_failed_flag = bool(comment.semantic_eligible and comment_failed)
            if comment_failed or semantic_unavailable_reason:
                warnings.append("semantic_matching_unavailable_used_explicit_timestamp")
            accepted = _build_timestamp_only_candidates(
                ts_resolved,
                max_matches=cfg.alignment_max_matches_per_comment,
                scores_by_seg_id=None,
                raw_scores_by_seg_id=None,
                topics_by_seg_id=topics_by_seg_id,
                warnings_out=warnings,
            )
            _assign_evidence_groups(accepted)
            needs_retry = sem_failed_flag or topic_lookup_failed
            return CommentAlignmentItem(
                comment_id=comment.comment_id,
                youtube_comment_id=comment.youtube_comment_id,
                comment_content_hash=comment.comment_content_hash,
                spam_status=comment.spam_status,
                is_matched=True,
                outcome_status="matched_timestamp_only",
                primary_match=accepted[0],
                accepted_matches=accepted,
                rejection_reason=None,
                parsed_timestamps=list(comment.parsed_timestamps),
                warnings=warnings,
                timestamp_outcomes=ts_out_no_sem,
                semantic_evaluated=False,
                cache_eligible=not needs_retry,
                retry_recommended=needs_retry,
            )

        if comment.semantic_eligible and comment_failed:
            return CommentAlignmentItem(
                comment_id=comment.comment_id,
                youtube_comment_id=comment.youtube_comment_id,
                comment_content_hash=comment.comment_content_hash,
                spam_status=comment.spam_status,
                is_matched=False,
                outcome_status="failed",
                primary_match=None,
                accepted_matches=[],
                rejection_reason=semantic_unavailable_reason or "comment_embedding_failed",
                parsed_timestamps=list(comment.parsed_timestamps),
                warnings=warnings,
                timestamp_outcomes=ts_out_no_sem,
                semantic_evaluated=False,
                cache_eligible=False,
                retry_recommended=True,
            )

        return CommentAlignmentItem(
            comment_id=comment.comment_id,
            youtube_comment_id=comment.youtube_comment_id,
            comment_content_hash=comment.comment_content_hash,
            spam_status=comment.spam_status,
            is_matched=False,
            outcome_status="unmatched",
            primary_match=None,
            accepted_matches=[],
            rejection_reason=(
                ts_failure_reason or semantic_unavailable_reason or "no_usable_timestamps"
            ),
            parsed_timestamps=list(comment.parsed_timestamps),
            warnings=warnings,
            timestamp_outcomes=ts_out_no_sem,
            semantic_evaluated=False,
            cache_eligible=not topic_lookup_failed,
            retry_recommended=topic_lookup_failed,
        )

    # Both semantic vectors AND (optionally) explicit timestamps are present
    sem_accepted = list(sem_decision.accepted)
    sem_by_seg = {cand.segment_id: cand for cand in sem_accepted}
    scores_map = sem_decision.scores_by_seg_id
    raw_scores_map = sem_decision.raw_scores_by_seg_id

    if not ts_resolved:
        ts_out_sem_only = _build_timestamp_outcomes(
            comment,
            resolved_outcomes_by_sec=ts_outcomes_by_sec,
            use_timestamp_path=use_timestamp_path,
            scores_map=scores_map,
        )
        if not sem_accepted:
            return CommentAlignmentItem(
                comment_id=comment.comment_id,
                youtube_comment_id=comment.youtube_comment_id,
                comment_content_hash=comment.comment_content_hash,
                spam_status=comment.spam_status,
                is_matched=False,
                outcome_status="unmatched",
                primary_match=None,
                accepted_matches=[],
                rejection_reason=sem_decision.rejection_reason or "unmatched",
                ambiguity_status=sem_decision.ambiguity_status,
                diagnostic_candidates=sem_decision.diagnostic,
                parsed_timestamps=list(comment.parsed_timestamps),
                warnings=warnings,
                timestamp_outcomes=ts_out_sem_only,
                semantic_evaluated=True,
                cache_eligible=not topic_lookup_failed,
                retry_recommended=topic_lookup_failed,
            )

        _assign_evidence_groups(sem_accepted)
        return CommentAlignmentItem(
            comment_id=comment.comment_id,
            youtube_comment_id=comment.youtube_comment_id,
            comment_content_hash=comment.comment_content_hash,
            spam_status=comment.spam_status,
            is_matched=True,
            outcome_status="matched_semantic",
            primary_match=sem_accepted[0],
            accepted_matches=sem_accepted,
            ambiguity_status=sem_decision.ambiguity_status,
            diagnostic_candidates=sem_decision.diagnostic,
            parsed_timestamps=list(comment.parsed_timestamps),
            warnings=warnings,
            timestamp_outcomes=ts_out_sem_only,
            semantic_evaluated=True,
            cache_eligible=not topic_lookup_failed,
            retry_recommended=topic_lookup_failed,
        )

    # Per-reference conflict & corroboration classification
    top_seg_id = sem_decision.top_seg_id
    top_score = sem_decision.top_score
    strong_semantic_peak = bool(sem_accepted) or (
        top_score is not None and top_score >= cfg.alignment_min_similarity
    )
    corroborated_ts: list[_ResolvedTimestampSegment] = []
    positional_ts: list[_ResolvedTimestampSegment] = []
    conflicting_ts: list[_ResolvedTimestampSegment] = []
    override_by_sec: dict[float, tuple[str, str | None]] = {}

    for ts_seg in ts_resolved:
        sid = ts_seg.meta.segment_id
        ts_score = scores_map.get(sid)
        is_conflict = (
            strong_semantic_peak
            and top_seg_id is not None
            and top_score is not None
            and sid not in sem_by_seg
            and sid != top_seg_id
            and ts_score is not None
            and ts_score < cfg.alignment_explicit_ts_semantic_floor
            and (top_score - ts_score) >= cfg.alignment_explicit_ts_disagree_margin
        )
        if is_conflict:
            conflicting_ts.append(ts_seg)
            for sec in ts_seg.explicit_timestamps:
                override_by_sec[sec] = (
                    "conflicting",
                    "whole_comment_semantic_disagreement_unaccepted",
                )
        elif (
            sid in sem_by_seg
            or sid == top_seg_id
            or (ts_score is not None and ts_score >= cfg.alignment_explicit_ts_semantic_floor)
        ):
            corroborated_ts.append(ts_seg)
            for sec in ts_seg.explicit_timestamps:
                override_by_sec[sec] = ("corroborated", None)
        else:
            positional_ts.append(ts_seg)
            for sec in ts_seg.explicit_timestamps:
                override_by_sec[sec] = (
                    "positional_only",
                    "weak_or_neutral_whole_comment_semantics",
                )

    ts_out_full = _build_timestamp_outcomes(
        comment,
        resolved_outcomes_by_sec=ts_outcomes_by_sec,
        override_status_by_sec=override_by_sec,
        use_timestamp_path=use_timestamp_path,
        scores_map=scores_map,
    )

    non_conflicting_ts = corroborated_ts + positional_ts
    # Preserve conservative unresolved outcome when ALL resolved timestamps conflict
    if conflicting_ts and not non_conflicting_ts:
        conflict_diags = list(sem_decision.diagnostic)
        for idx_offset, ts_seg in enumerate(conflicting_ts, start=len(conflict_diags) + 1):
            sid = ts_seg.meta.segment_id
            conflict_diags.append(
                DiagnosticSegmentCandidate(
                    segment_id=sid,
                    segment_index=ts_seg.meta.segment_index,
                    rank=idx_offset,
                    similarity_score=scores_map.get(sid),
                    raw_similarity_score=raw_scores_map.get(sid),
                    start_seconds=ts_seg.meta.start_seconds,
                    end_seconds=ts_seg.meta.end_seconds,
                    source_hint=AlignmentSource.EXPLICIT_TIMESTAMP.value,
                    explicit_timestamp_seconds=ts_seg.explicit_timestamps[0],
                    timestamp_resolution_type=ts_seg.resolution_type,
                    timestamp_distance_seconds=ts_seg.distance_seconds,
                    overlapping_segment_ids=list(ts_seg.overlapping_segment_ids),
                    topic_ids=[t.topic_id for t in topics_by_seg_id.get(sid, ())],
                    note="conflicting_explicit_timestamp_candidate",
                )
            )
        warnings.append(
            "Semantic match disagrees strongly with explicit timestamp candidate(s); marked unresolved_conflict."
        )
        return CommentAlignmentItem(
            comment_id=comment.comment_id,
            youtube_comment_id=comment.youtube_comment_id,
            comment_content_hash=comment.comment_content_hash,
            spam_status=comment.spam_status,
            is_matched=False,
            outcome_status="unresolved_conflict",
            primary_match=None,
            accepted_matches=[],
            rejection_reason="semantic_timestamp_conflict",
            ambiguity_status=sem_decision.ambiguity_status,
            diagnostic_candidates=conflict_diags,
            parsed_timestamps=list(comment.parsed_timestamps),
            evidence_conflict=True,
            warnings=warnings,
            timestamp_outcomes=ts_out_full,
            semantic_evaluated=True,
            cache_eligible=not topic_lookup_failed,
            retry_recommended=topic_lookup_failed,
        )

    # Partial conflict: isolate & reject conflicting timestamp while retaining valid evidence
    item_diags = list(sem_decision.diagnostic)
    partial_conflict = bool(conflicting_ts)
    if partial_conflict:
        for idx_offset, ts_seg in enumerate(conflicting_ts, start=len(item_diags) + 1):
            sid = ts_seg.meta.segment_id
            item_diags.append(
                DiagnosticSegmentCandidate(
                    segment_id=sid,
                    segment_index=ts_seg.meta.segment_index,
                    rank=idx_offset,
                    similarity_score=scores_map.get(sid),
                    raw_similarity_score=raw_scores_map.get(sid),
                    start_seconds=ts_seg.meta.start_seconds,
                    end_seconds=ts_seg.meta.end_seconds,
                    source_hint=AlignmentSource.EXPLICIT_TIMESTAMP.value,
                    explicit_timestamp_seconds=ts_seg.explicit_timestamps[0],
                    timestamp_resolution_type=ts_seg.resolution_type,
                    timestamp_distance_seconds=ts_seg.distance_seconds,
                    overlapping_segment_ids=list(ts_seg.overlapping_segment_ids),
                    topic_ids=[t.topic_id for t in topics_by_seg_id.get(sid, ())],
                    note="partially_conflicting_explicit_timestamp_excluded",
                )
            )
        warnings.append("partial_timestamp_conflict_isolated")

    # Reconcile accepted semantic & non-conflicting timestamp candidates deterministically
    ts_by_seg = {ts_seg.meta.segment_id: ts_seg for ts_seg in non_conflicting_ts}
    merged: list[SegmentMatchCandidate] = []
    seen_sids: set[int] = set()

    def _merge_cand(sem_cand: SegmentMatchCandidate, ts_seg: _ResolvedTimestampSegment) -> SegmentMatchCandidate:
        return SegmentMatchCandidate(
            segment_id=sem_cand.segment_id,
            segment_index=sem_cand.segment_index,
            rank=0,
            similarity_score=sem_cand.similarity_score,
            raw_similarity_score=sem_cand.raw_similarity_score,
            threshold_used=sem_cand.threshold_used,
            alignment_source=sem_cand.alignment_source,
            supporting_evidence=[
                AlignmentSource.SEMANTIC.value,
                AlignmentSource.EXPLICIT_TIMESTAMP.value,
            ],
            start_seconds=sem_cand.start_seconds,
            end_seconds=sem_cand.end_seconds,
            explicit_timestamp_seconds=ts_seg.explicit_timestamps[0],
            explicit_timestamps=list(ts_seg.explicit_timestamps),
            timestamp_resolution_type=ts_seg.resolution_type,
            timestamp_distance_seconds=ts_seg.distance_seconds,
            overlapping_segment_ids=list(ts_seg.overlapping_segment_ids),
            discussion_relation=sem_cand.discussion_relation,
            topic_ids=list(sem_cand.topic_ids),
            topics=list(sem_cand.topics),
            warnings=list(dict.fromkeys([*sem_cand.warnings, *ts_seg.warnings])),
        )

    def _ts_only_cand(ts_seg: _ResolvedTimestampSegment) -> SegmentMatchCandidate:
        sid = ts_seg.meta.segment_id
        t_refs = list(topics_by_seg_id.get(sid, ()))
        return SegmentMatchCandidate(
            segment_id=sid,
            segment_index=ts_seg.meta.segment_index,
            rank=0,
            similarity_score=scores_map.get(sid),
            raw_similarity_score=raw_scores_map.get(sid),
            threshold_used=None,
            alignment_source=AlignmentSource.EXPLICIT_TIMESTAMP.value,
            supporting_evidence=[AlignmentSource.EXPLICIT_TIMESTAMP.value],
            start_seconds=ts_seg.meta.start_seconds,
            end_seconds=ts_seg.meta.end_seconds,
            explicit_timestamp_seconds=ts_seg.explicit_timestamps[0],
            explicit_timestamps=list(ts_seg.explicit_timestamps),
            timestamp_resolution_type=ts_seg.resolution_type,
            timestamp_distance_seconds=ts_seg.distance_seconds,
            overlapping_segment_ids=list(ts_seg.overlapping_segment_ids),
            discussion_relation="explicit_timestamp_anchor",
            topic_ids=[t.topic_id for t in t_refs],
            topics=t_refs,
            warnings=list(ts_seg.warnings),
        )

    for sem_cand in sem_accepted:
        if sem_cand.segment_id in ts_by_seg and sem_cand.segment_id not in seen_sids:
            merged.append(_merge_cand(sem_cand, ts_by_seg[sem_cand.segment_id]))
            seen_sids.add(sem_cand.segment_id)

    if sem_accepted and sem_accepted[0].segment_id not in seen_sids:
        merged.append(sem_accepted[0])
        seen_sids.add(sem_accepted[0].segment_id)

    for ts_seg in non_conflicting_ts:
        sid = ts_seg.meta.segment_id
        if sid not in seen_sids:
            merged.append(_ts_only_cand(ts_seg))
            seen_sids.add(sid)

    for sem_cand in sem_accepted[1:]:
        if sem_cand.segment_id not in seen_sids:
            merged.append(sem_cand)
            seen_sids.add(sem_cand.segment_id)

    if len(merged) > cfg.alignment_max_matches_per_comment:
        truncated_count = len(merged) - cfg.alignment_max_matches_per_comment
        warnings.append(
            f"candidates_truncated_to_max_matches:{truncated_count}"
        )
        merged = merged[: cfg.alignment_max_matches_per_comment]

    accepted_ranked = _assign_contiguous_ranks(merged)
    _assign_evidence_groups(accepted_ranked)

    has_sem = any(
        AlignmentSource.SEMANTIC.value in cand.supporting_evidence for cand in accepted_ranked
    )
    has_ts = any(
        AlignmentSource.EXPLICIT_TIMESTAMP.value in cand.supporting_evidence
        for cand in accepted_ranked
    )
    if has_sem and has_ts:
        outcome_status = "matched_semantic_and_timestamp"
    elif has_sem:
        outcome_status = "matched_semantic"
    else:
        outcome_status = "matched_timestamp_only"

    return CommentAlignmentItem(
        comment_id=comment.comment_id,
        youtube_comment_id=comment.youtube_comment_id,
        comment_content_hash=comment.comment_content_hash,
        spam_status=comment.spam_status,
        is_matched=True,
        outcome_status=outcome_status,
        primary_match=accepted_ranked[0],
        accepted_matches=accepted_ranked,
        ambiguity_status=sem_decision.ambiguity_status,
        diagnostic_candidates=item_diags,
        parsed_timestamps=list(comment.parsed_timestamps),
        evidence_conflict=partial_conflict,
        warnings=warnings,
        timestamp_outcomes=ts_out_full,
        semantic_evaluated=True,
        cache_eligible=not topic_lookup_failed,
        retry_recommended=topic_lookup_failed,
    )


def _build_timestamp_only_candidates(
    ts_resolved: Sequence[_ResolvedTimestampSegment],
    *,
    max_matches: int,
    scores_by_seg_id: Mapping[int, float] | None,
    raw_scores_by_seg_id: Mapping[int, float] | None,
    topics_by_seg_id: Mapping[int, Sequence[TopicAttributionRef]],
    warnings_out: list[str],
) -> list[SegmentMatchCandidate]:
    limited = list(ts_resolved[:max_matches])
    if len(ts_resolved) > max_matches:
        truncated_count = len(ts_resolved) - max_matches
        warnings_out.append(f"timestamp_candidates_truncated_to_max_matches:{truncated_count}")

    out: list[SegmentMatchCandidate] = []
    for rank, ts_seg in enumerate(limited, start=1):
        sid = ts_seg.meta.segment_id
        t_refs = list(topics_by_seg_id.get(sid, ()))
        out.append(
            SegmentMatchCandidate(
                segment_id=sid,
                segment_index=ts_seg.meta.segment_index,
                rank=rank,
                similarity_score=scores_by_seg_id.get(sid) if scores_by_seg_id else None,
                raw_similarity_score=raw_scores_by_seg_id.get(sid) if raw_scores_by_seg_id else None,
                threshold_used=None,
                alignment_source=AlignmentSource.EXPLICIT_TIMESTAMP.value,
                supporting_evidence=[AlignmentSource.EXPLICIT_TIMESTAMP.value],
                start_seconds=ts_seg.meta.start_seconds,
                end_seconds=ts_seg.meta.end_seconds,
                explicit_timestamp_seconds=ts_seg.explicit_timestamps[0],
                explicit_timestamps=list(ts_seg.explicit_timestamps),
                timestamp_resolution_type=ts_seg.resolution_type,
                timestamp_distance_seconds=ts_seg.distance_seconds,
                overlapping_segment_ids=list(ts_seg.overlapping_segment_ids),
                discussion_relation="explicit_timestamp_anchor",
                topic_ids=[t.topic_id for t in t_refs],
                topics=t_refs,
                warnings=list(ts_seg.warnings),
            )
        )
    return out


def _assign_contiguous_ranks(
    candidates: Sequence[SegmentMatchCandidate],
) -> list[SegmentMatchCandidate]:
    ranked: list[SegmentMatchCandidate] = []
    for rank, cand in enumerate(candidates, start=1):
        ranked.append(
            SegmentMatchCandidate(
                segment_id=cand.segment_id,
                segment_index=cand.segment_index,
                rank=rank,
                similarity_score=cand.similarity_score,
                raw_similarity_score=cand.raw_similarity_score,
                threshold_used=cand.threshold_used,
                alignment_source=cand.alignment_source,
                supporting_evidence=list(cand.supporting_evidence),
                start_seconds=cand.start_seconds,
                end_seconds=cand.end_seconds,
                explicit_timestamp_seconds=cand.explicit_timestamp_seconds,
                explicit_timestamps=list(cand.explicit_timestamps),
                timestamp_resolution_type=cand.timestamp_resolution_type,
                timestamp_distance_seconds=cand.timestamp_distance_seconds,
                overlapping_segment_ids=list(cand.overlapping_segment_ids),
                discussion_relation=cand.discussion_relation,
                evidence_group_id=cand.evidence_group_id,
                topic_ids=list(cand.topic_ids),
                topics=list(cand.topics),
                warnings=list(cand.warnings),
            )
        )
    return ranked


def _candidates_form_local_supporting_group(
    a: SegmentMatchCandidate,
    b: SegmentMatchCandidate,
    *,
    max_gap_seconds: float = _EVIDENCE_GROUP_MAX_GAP_SECONDS,
) -> bool:
    """Group ONLY genuinely contiguous adjacent supporting segments; never merge distant topics."""
    if abs(a.segment_index - b.segment_index) > 1:
        return False
    if a.segment_index == b.segment_index:
        return True
    first, second = (a, b) if a.segment_index < b.segment_index else (b, a)
    if (
        first.start_seconds is not None
        and first.end_seconds is not None
        and second.start_seconds is not None
        and second.end_seconds is not None
    ):
        gap = max(0.0, second.start_seconds - first.end_seconds)
        if second.end_seconds + _BOUNDARY_TIE_EPSILON < first.start_seconds:
            return False
        return gap <= max_gap_seconds + _BOUNDARY_TIE_EPSILON
    return True


def _assign_evidence_groups(
    candidates: list[SegmentMatchCandidate],
) -> None:
    """Assign local contiguous supporting-evidence group IDs without merging distant topic repeats."""
    if not candidates:
        return
    n = len(candidates)
    group_ids = [0] * n
    next_gid = 1

    for i in range(n):
        if group_ids[i] != 0:
            continue
        group_ids[i] = next_gid
        stack = [i]
        while stack:
            cur = stack.pop()
            for j in range(n):
                if group_ids[j] != 0:
                    continue
                if _candidates_form_local_supporting_group(candidates[cur], candidates[j]):
                    group_ids[j] = next_gid
                    stack.append(j)
        next_gid += 1

    for i, gid in enumerate(group_ids):
        c = candidates[i]
        candidates[i] = SegmentMatchCandidate(
            segment_id=c.segment_id,
            segment_index=c.segment_index,
            rank=c.rank,
            similarity_score=c.similarity_score,
            raw_similarity_score=c.raw_similarity_score,
            threshold_used=c.threshold_used,
            alignment_source=c.alignment_source,
            supporting_evidence=list(c.supporting_evidence),
            start_seconds=c.start_seconds,
            end_seconds=c.end_seconds,
            explicit_timestamp_seconds=c.explicit_timestamp_seconds,
            explicit_timestamps=list(c.explicit_timestamps),
            timestamp_resolution_type=c.timestamp_resolution_type,
            timestamp_distance_seconds=c.timestamp_distance_seconds,
            overlapping_segment_ids=list(c.overlapping_segment_ids),
            discussion_relation=c.discussion_relation,
            evidence_group_id=gid,
            topic_ids=list(c.topic_ids),
            topics=list(c.topics),
            warnings=list(c.warnings),
        )


# ---------------------------------------------------------------------------
# Stage 3 Matching Entrypoint
# ---------------------------------------------------------------------------


def match_prepared_inputs(
    prepared_inputs: "PreparedAlignmentInputs",
    *,
    topic_links: TranscriptTopicAttributionMap | Mapping[int, Sequence[Any]] | None = None,
    settings: Settings | None = None,
    config: AlignmentMatchingConfig | None = None,
) -> CommentAlignmentResult:
    """Execute in-memory Stage 3 matching over approved Stage 2 PreparedAlignmentInputs."""
    if config is not None:
        cfg = config
    elif settings is not None:
        cfg = AlignmentMatchingConfig.from_settings(settings)
    else:
        cfg = AlignmentMatchingConfig()

    semantic_enabled, metas, seg_by_id, encoded_row_by_cid = (
        _validate_prepared_alignment_inputs(prepared_inputs)
    )
    topics_by_seg_id, topic_status, topic_warnings, topic_fingerprint = _normalize_topic_links(
        prepared_inputs, topic_links
    )

    c_emb = prepared_inputs.comment_embeddings
    t_emb = prepared_inputs.transcript_embeddings
    timed_segments = sorted(
        (m for m in metas if m.timing_valid and m.start_seconds is not None and m.end_seconds is not None),
        key=lambda m: (float(m.start_seconds or 0.0), float(m.end_seconds or 0.0), m.segment_index, m.segment_id),
    )
    max_valid_end = (
        max(float(m.end_seconds) for m in timed_segments if m.end_seconds is not None)
        if timed_segments
        else None
    )
    use_timestamp_path = bool(
        prepared_inputs.timestamp_ready and t_emb.timestamp_available and timed_segments
    )
    video_duration = getattr(prepared_inputs, "video_duration_seconds", None)

    semantic_decisions_by_cid: dict[int, _SemanticDecision] = {}
    if semantic_enabled:
        embedded_metas = [seg_by_id[sid] for sid in t_emb.segment_ids]
        seg_unit = _validate_and_normalize_matrix(
            t_emb.embeddings,
            expected_rows=len(embedded_metas),
            expected_dim=t_emb.embedding_dim,
            label="Transcript",
        )
        ctx_vecs = build_neighbor_context_vectors(
            seg_unit,
            t_emb.segment_indices,
            weight=cfg.alignment_neighbor_window_weight,
            segment_start_seconds=t_emb.segment_start_seconds,
            segment_end_seconds=t_emb.segment_end_seconds,
            timestamp_available=bool(t_emb.timestamp_available),
        )
        transcript_cohesion = _compute_transcript_homogeneity(seg_unit)
        eval_seg_unit = ctx_vecs if ctx_vecs is not None else seg_unit

        for start, end, raw_batch, ctx_batch in iter_batched_cosine_similarity(
            c_emb.embeddings,
            t_emb.embeddings,
            batch_size=cfg.alignment_similarity_batch_size,
            context_segment_embeddings=ctx_vecs,
        ):
            score_batch = ctx_batch if ctx_batch is not None else raw_batch
            for offset in range(end - start):
                row_idx = start + offset
                cid = c_emb.encoded_comment_ids[row_idx]
                semantic_decisions_by_cid[cid] = _evaluate_semantic_for_comment(
                    score_batch[offset],
                    raw_batch[offset],
                    embedded_metas=embedded_metas,
                    seg_unit=eval_seg_unit,
                    transcript_cohesion=transcript_cohesion,
                    topics_by_seg_id=topics_by_seg_id,
                    cfg=cfg,
                )

    semantic_unavailable_reason = _resolve_semantic_unavailable_reason(prepared_inputs)
    failed_cid_set = set(c_emb.failed_comment_ids)
    topic_lookup_failed = topic_status == "lookup_failed"

    items: list[CommentAlignmentItem] = []
    for pc in c_emb.prepared_comments:
        sem_dec = semantic_decisions_by_cid.get(pc.comment_id)
        if use_timestamp_path:
            scores_for_ts = sem_dec.scores_by_seg_id if sem_dec is not None else None
            sem_acc_ids = (
                {c.segment_id for c in sem_dec.accepted}
                if sem_dec is not None
                else None
            )
            ts_resolved, ts_warnings, ts_fail, ts_outcomes_by_sec = _resolve_comment_timestamps(
                pc,
                timed_segments=timed_segments,
                max_valid_end=max_valid_end,
                video_duration_seconds=video_duration,
                scores_by_seg_id=scores_for_ts,
                sem_accepted_ids=sem_acc_ids,
                cfg=cfg,
            )
        else:
            ts_resolved, ts_warnings, ts_fail, ts_outcomes_by_sec = [], [], None, {}

        is_failed = (pc.comment_id in failed_cid_set) or (
            pc.semantic_eligible
            and not semantic_enabled
            and semantic_unavailable_reason != "no_usable_segments"
        )
        item = _reconcile_comment_evidence(
            pc,
            sem_decision=sem_dec,
            ts_resolved=ts_resolved,
            ts_warnings=ts_warnings,
            ts_failure_reason=ts_fail,
            ts_outcomes_by_sec=ts_outcomes_by_sec,
            use_timestamp_path=use_timestamp_path,
            comment_failed=is_failed,
            semantic_unavailable_reason=semantic_unavailable_reason,
            topic_lookup_failed=topic_lookup_failed,
            topics_by_seg_id=topics_by_seg_id,
            cfg=cfg,
        )
        items.append(item)

    excluded_count = sum(1 for it in items if it.outcome_status == "excluded")
    failed_count = sum(1 for it in items if it.outcome_status == "failed")
    matched_count = sum(1 for it in items if it.is_matched)
    unmatched_count = sum(
        1 for it in items if it.outcome_status in ("unmatched", "unresolved_conflict")
    )
    eligible_count = len(items) - excluded_count
    semantic_match_count = sum(
        1
        for it in items
        if it.is_matched
        and any(AlignmentSource.SEMANTIC.value in m.supporting_evidence for m in it.accepted_matches)
    )
    timestamp_match_count = sum(
        1
        for it in items
        if it.is_matched
        and any(
            AlignmentSource.EXPLICIT_TIMESTAMP.value in m.supporting_evidence
            for m in it.accepted_matches
        )
    )
    timestamp_only_match_count = sum(
        1
        for it in items
        if it.is_matched
        and all(AlignmentSource.SEMANTIC.value not in m.supporting_evidence for m in it.accepted_matches)
    )
    conflict_count = sum(1 for it in items if it.evidence_conflict)
    total_segment_matches = sum(len(it.accepted_matches) for it in items)

    semantic_status = _derive_semantic_status(
        prepared_inputs,
        semantic_enabled=semantic_enabled,
        failed_cid_set=failed_cid_set,
    )
    result_status, is_degraded = _derive_result_status(
        prepared_inputs,
        semantic_enabled=semantic_enabled,
        semantic_status=semantic_status,
        use_timestamp_path=use_timestamp_path,
        topic_status=topic_status,
        total_comments=len(items),
        eligible_count=eligible_count,
        failed_count=failed_count,
    )
    retry_recommended = is_degraded or any(it.retry_recommended for it in items)
    cache_eligible = not retry_recommended

    combined_warnings = list(dict.fromkeys([*prepared_inputs.warnings, *topic_warnings]))
    if not semantic_enabled and use_timestamp_path:
        if semantic_status == "failed":
            combined_warnings.append(
                "Executed partial timestamp-only path after semantic processing failure; retry recommended."
            )
        else:
            combined_warnings.append("Executed timestamp-only matching path without semantic embeddings.")

    return CommentAlignmentResult(
        video_id=prepared_inputs.video_id,
        transcript_id=prepared_inputs.transcript_id,
        transcript_version=prepared_inputs.transcript_version,
        selection_mode=prepared_inputs.selection_mode,
        embedding_model_name=t_emb.embedding_model_name or c_emb.embedding_model_name,
        embedding_model_revision=t_emb.embedding_model_revision or c_emb.embedding_model_revision,
        alignment_algorithm_version=cfg.alignment_algorithm_version,
        configuration_snapshot=cfg.to_snapshot(),
        semantic_ready=prepared_inputs.semantic_ready,
        timestamp_ready=prepared_inputs.timestamp_ready,
        readiness_status=prepared_inputs.readiness_status,
        topic_attribution_status=topic_status,
        total_comments=len(items),
        eligible_comments=eligible_count,
        matched_comments=matched_count,
        unmatched_comments=unmatched_count,
        excluded_comments=excluded_count,
        failed_comments=failed_count,
        semantic_match_count=semantic_match_count,
        timestamp_match_count=timestamp_match_count,
        timestamp_only_match_count=timestamp_only_match_count,
        conflict_count=conflict_count,
        total_accepted_segment_matches=total_segment_matches,
        status=result_status,
        warnings=combined_warnings,
        items=items,
        topic_links_fingerprint=topic_fingerprint,
        semantic_status=semantic_status,
        is_degraded=is_degraded,
        cache_eligible=cache_eligible,
        retry_recommended=retry_recommended,
    )


def _resolve_semantic_unavailable_reason(prepared_inputs: "PreparedAlignmentInputs") -> str | None:
    if prepared_inputs.semantic_ready:
        return None
    t_status = prepared_inputs.transcript_embeddings.status
    c_status = prepared_inputs.comment_embeddings.status
    if t_status == "unavailable":
        return "no_usable_segments"
    if t_status == "failed":
        return "transcript_embeddings_failed"
    if c_status == "failed" or prepared_inputs.readiness_status == "comment_embedding_failed":
        return "comment_embedding_failed"
    return "semantic_embeddings_unavailable"


def _derive_semantic_status(
    prepared_inputs: "PreparedAlignmentInputs",
    *,
    semantic_enabled: bool,
    failed_cid_set: set[int],
) -> str:
    if semantic_enabled:
        return "completed"
    c_status = prepared_inputs.comment_embeddings.status
    t_status = prepared_inputs.transcript_embeddings.status
    if (
        c_status == "failed"
        or t_status == "failed"
        or prepared_inputs.readiness_status == "comment_embedding_failed"
        or bool(failed_cid_set)
    ):
        return "failed"
    if t_status == "unavailable":
        return "unavailable"
    return "no_eligible_comments"


def _derive_result_status(
    prepared_inputs: "PreparedAlignmentInputs",
    *,
    semantic_enabled: bool,
    semantic_status: str,
    use_timestamp_path: bool,
    topic_status: str,
    total_comments: int,
    eligible_count: int,
    failed_count: int,
) -> tuple[str, bool]:
    has_degradation = (
        semantic_status == "failed"
        or failed_count > 0
        or topic_status == "lookup_failed"
    )
    if semantic_enabled and use_timestamp_path:
        return "completed", has_degradation
    if semantic_enabled:
        return "semantic_only_completed", has_degradation
    if use_timestamp_path:
        if semantic_status == "failed" or failed_count > 0:
            return "partial_timestamp_only", True
        return "timestamp_only_completed", has_degradation
    if prepared_inputs.transcript_embeddings.status == "unavailable":
        return "unavailable", has_degradation
    if semantic_status == "failed" or failed_count > 0:
        return "failed", True
    if total_comments == 0 or eligible_count == 0:
        return "no_eligible_comments", has_degradation
    return "unavailable", has_degradation
