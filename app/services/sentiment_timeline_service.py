"""Module A - Phase 5 Stage 2: timestamp-based audience sentiment aggregation (pure).

Compute-on-read. No new database tables: a timeline is derived from a persisted Phase 4
alignment run plus the Phase 1-2 sentiment labels already stored on ``comment_analyses``.

Design decisions fixed for Phase 5 (binding):

* Only ACCEPTED alignment matches are aggregated (semantic or explicit timestamp).
  Excluded, rejected, unmatched and failed comments are never aggregated; their counts
  are reported separately.
* A comment matched to several segments counts ONCE, at its rank-1 segment only.
* Transcripts without timestamps still produce a timeline, in ``estimated_relative``
  mode, which must never be presented as real time.

Positional source per mode -- deliberately different, and both are reported:

``TimelineMode.TIMESTAMP``
    Placement uses the alignment run's own snapshot columns,
    ``segment_start_seconds_snapshot`` / ``segment_end_seconds_snapshot`` on
    ``comment_alignment_segment_matches``. Those were revalidated against the live
    transcript inside the persistence transaction, so a timeline stays tied to the run
    that produced it even if the transcript has since changed. Segments that received no
    aggregated comment have no snapshot; they are reported with ``n_comments == 0`` and
    their timing is taken from the live transcript segment purely for display
    (``timing_source == "transcript_segment"``). That fallback can never affect a metric,
    because such segments contribute no comments.

``TimelineMode.ESTIMATED_RELATIVE``
    Placement uses a 0-1 axis built from the live transcript segments. The default basis
    is cumulative text length: speech rate is roughly constant, so characters elapsed is
    a better proxy for time elapsed than segment ordinal. On the current evaluation data
    the two bases give similar positions (segment counts RR2bORcvzKs 206 TXT,
    rKpltaOMFdc 109 TXT, oX7OduG1YmI 99 SRT, RmLj4B4xkfY 8 TXT, with Part 7B A4 measuring
    mean segment length between 433 and 495 characters on all four), so the choice rests
    on the principle rather than on a measured difference in this corpus.

This module is intentionally free of ``app.database`` imports and performs no I/O, so
every rule above is unit-testable without a database or a model load. Segment inputs are
duck-typed (see :class:`SegmentInput`) and sentiment labels are normalised from either a
``SentimentLabel`` enum member or a raw string (see :func:`normalize_sentiment_label`).
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, Sequence

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

#: ``comment_alignment_decisions.outcome_status`` values that mean "accepted".
#: Mirrors ck_align_decision_state_consistency in app/models/database_models.py.
ACCEPTED_OUTCOME_STATUSES = frozenset(
    {
        "matched_semantic",
        "matched_timestamp_only",
        "matched_semantic_and_timestamp",
    }
)

#: ``outcome_status`` values that mean "not matched".
NOT_MATCHED_OUTCOME_STATUSES = frozenset(
    {
        "unmatched",
        "unresolved_conflict",
        "excluded",
        "failed",
    }
)

SENTIMENT_POSITIVE = "positive"
SENTIMENT_NEGATIVE = "negative"
SENTIMENT_NEUTRAL = "neutral"
KNOWN_SENTIMENT_LABELS = frozenset(
    {SENTIMENT_POSITIVE, SENTIMENT_NEGATIVE, SENTIMENT_NEUTRAL}
)

GATED_REJECTION_PREFIX = "gated_non_content:"
GENERIC_NOISE_REASON = "generic_noise"

POSITION_BASIS_TEXT_LENGTH = "cumulative_text_length"
POSITION_BASIS_SEGMENT_INDEX = "segment_index"
VALID_POSITION_BASES = frozenset(
    {POSITION_BASIS_TEXT_LENGTH, POSITION_BASIS_SEGMENT_INDEX}
)

# Currentness statuses. The first five are produced by the existing Phase 4 read-only
# helper (app/api/comment_alignment.py::_compute_currentness_ro) and are reused verbatim.
CURRENTNESS_CURRENT_VERIFIED = "current_verified"
CURRENTNESS_STALE = "stale"
CURRENTNESS_PROCESSING = "processing"
CURRENTNESS_UNAVAILABLE = "unavailable"
CURRENTNESS_COMPATIBILITY_UNVERIFIED = "compatibility_unverified"
#: Phase 5 addition. A timeline served without source-currentness verification cannot
#: claim to be current: it has not checked whether comments, spam states, segments or
#: topics changed since the run. ``compatibility_unverified`` is NOT reused here because
#: it means something narrower (the embedding revision could not be resolved without
#: loading the model).
CURRENTNESS_CURRENT_UNVERIFIED = "current_unverified"
REASON_NOT_VERIFIED = "source_currentness_not_verified"

TIMING_SOURCE_RUN_SNAPSHOT = "run_snapshot"
TIMING_SOURCE_TRANSCRIPT_SEGMENT = "transcript_segment"


class TimelineMode(str, enum.Enum):
    TIMESTAMP = "timestamp"
    ESTIMATED_RELATIVE = "estimated_relative"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


class SegmentLike(Protocol):
    """Duck-typed transcript segment. ``TranscriptSegment`` satisfies this."""

    id: int
    segment_index: int
    start_seconds: float | None
    end_seconds: float | None
    text: str


@dataclass(frozen=True)
class SegmentInput:
    """Plain stand-in for a transcript segment (used by tests and callers)."""

    id: int
    segment_index: int
    text: str = ""
    start_seconds: float | None = None
    end_seconds: float | None = None


@dataclass(frozen=True)
class TimelineDecisionRow:
    """One persisted alignment decision, with its rank-1 match left-joined.

    Produced by ``app.database.alignment_repository.get_timeline_decision_rows``. The
    match columns are ``None`` for decisions that were not accepted, which is what lets a
    single query serve both the aggregation and the excluded/unmatched breakdown.
    """

    comment_id: int
    outcome_status: str
    is_matched: bool
    rejection_reason: str | None = None
    spam_status: str | None = None

    segment_id: int | None = None
    segment_index_snapshot: int | None = None
    segment_start_seconds_snapshot: float | None = None
    segment_end_seconds_snapshot: float | None = None
    alignment_source: str | None = None

    sentiment_label: Any = None
    sentiment_confidence: float | None = None
    is_reply: bool = False
    like_count: int = 0


@dataclass(frozen=True)
class TimelineRunMeta:
    """Run-level metadata echoed into the timeline. All optional for pure tests."""

    run_id: int | None = None
    run_status: str | None = None
    transcript_id: int | None = None
    transcript_version: int | None = None
    selection_mode: str | None = None
    video_duration_seconds: float | None = None
    relevance_gate_enabled: bool | None = None
    alignment_compatibility_fingerprint: str | None = None
    alignment_algorithm_version: str | None = None
    preprocessing_version: str | None = None
    embedding_model_name: str | None = None
    embedding_model_revision: str | None = None
    counters: Mapping[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SegmentPosition:
    segment_id: int
    segment_index: int
    position_rel_start: float
    position_rel_end: float
    start_seconds: float | None = None
    end_seconds: float | None = None
    timing_source: str | None = None

    @property
    def position_rel_mid(self) -> float:
        return (self.position_rel_start + self.position_rel_end) / 2.0

    @property
    def seconds_mid(self) -> float | None:
        if self.start_seconds is None or self.end_seconds is None:
            return None
        return (float(self.start_seconds) + float(self.end_seconds)) / 2.0


@dataclass(frozen=True)
class SentimentCounts:
    positive: int = 0
    negative: int = 0
    neutral: int = 0
    unlabeled: int = 0

    @property
    def n_scored(self) -> int:
        return self.positive + self.negative + self.neutral

    @property
    def n_total(self) -> int:
        return self.n_scored + self.unlabeled

    def merged_with(self, other: "SentimentCounts") -> "SentimentCounts":
        return SentimentCounts(
            positive=self.positive + other.positive,
            negative=self.negative + other.negative,
            neutral=self.neutral + other.neutral,
            unlabeled=self.unlabeled + other.unlabeled,
        )


@dataclass(frozen=True)
class SentimentMetrics:
    """Derived presentation metrics. All are ``None`` when ``low_sample`` is true."""

    low_sample: bool
    percent_positive: float | None = None
    percent_negative: float | None = None
    percent_neutral: float | None = None
    net_sentiment: float | None = None
    mean_sentiment_confidence: float | None = None


@dataclass(frozen=True)
class ConfidencePool:
    """Raw, UNMASKED sentiment-confidence inputs for one aggregation unit.

    Internal plumbing, not a presentation metric. Low-sample masking applies only to
    :class:`SentimentMetrics`; the pooled inputs must stay raw so a bucket can compute its
    own mean over every contributing row. Rebuilding a bucket's pool from its segments'
    *masked* means would silently drop every low-sample segment's rows and would also
    assume ``n == n_scored``, which is false whenever a scored row has no confidence.

    ``n`` counts only rows that had a label AND a finite confidence, so it can legitimately
    be smaller than ``SentimentCounts.n_scored``.

    Must not be serialised as a public metric unless masked appropriately.
    """

    total: float = 0.0
    n: int = 0

    def merged_with(self, other: "ConfidencePool") -> "ConfidencePool":
        return ConfidencePool(total=self.total + other.total, n=self.n + other.n)

    @property
    def mean(self) -> float | None:
        return (self.total / self.n) if self.n > 0 else None


@dataclass(frozen=True)
class SegmentAggregate:
    segment_id: int
    segment_index: int
    position_rel_start: float
    position_rel_end: float
    start_seconds: float | None
    end_seconds: float | None
    timing_source: str | None
    is_placeable: bool
    n_comments: int
    counts: SentimentCounts
    metrics: SentimentMetrics
    source_breakdown: Mapping[str, int]
    reply_count: int
    like_sum: int
    #: Raw unmasked confidence inputs. Internal; see :class:`ConfidencePool`.
    confidence_pool: ConfidencePool = field(default_factory=ConfidencePool)


@dataclass(frozen=True)
class BucketAggregate:
    bucket_index: int
    bucket_start: float
    bucket_end: float
    segment_ids: tuple[int, ...]
    n_comments: int
    counts: SentimentCounts
    metrics: SentimentMetrics
    source_breakdown: Mapping[str, int]
    reply_count: int
    like_sum: int
    approx_start_seconds: float | None = None
    approx_end_seconds: float | None = None


@dataclass(frozen=True)
class TimelineTotals:
    total_decisions: int = 0
    aggregated_comments: int = 0
    not_aggregated: Mapping[str, int] = field(default_factory=dict)
    excluded_breakdown: Mapping[str, int] = field(default_factory=dict)
    unlabeled_sentiment_count: int = 0
    reply_count: int = 0
    like_sum: int = 0
    # Diagnostics. Each counts comments that were accepted but could not be placed.
    dropped_no_rank1_match: int = 0
    dropped_inconsistent_decision: int = 0
    dropped_unknown_segment_comments: int = 0
    dropped_unplaceable_comments: int = 0
    dropped_unplaceable_segments: int = 0
    run_counters: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class AppliedBucketParameters:
    mode: TimelineMode
    applied: Mapping[str, Any]
    ignored: Mapping[str, Any]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SentimentTimeline:
    timeline_mode: TimelineMode
    timeline_available: bool
    currentness_status: str
    currentness_reasons: tuple[str, ...]
    buckets: tuple[BucketAggregate, ...]
    segments: tuple[SegmentAggregate, ...]
    totals: TimelineTotals
    parameters: AppliedBucketParameters
    run: TimelineRunMeta
    min_sample: int
    position_basis: str
    timeline_end_seconds: float | None
    approx_times_available: bool
    approx_times_basis: str | None
    warnings: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def normalize_sentiment_label(value: Any) -> str | None:
    """Return ``"positive"`` / ``"negative"`` / ``"neutral"``, or ``None``.

    Accepts a ``SentimentLabel`` enum member (defined in
    ``app/models/database_models.py``; deliberately not imported here so this module
    stays dependency-free) or a raw string. The enum's *values* are lowercase while
    SQLAlchemy persists its *names* in uppercase, because ``sentiment_label`` is mapped
    with a plain ``Enum(SentimentLabel)`` and no ``values_callable`` -- unlike the
    transcript enums. Both spellings therefore have to round-trip here.

    Anything unrecognised returns ``None`` and is counted as ``unlabeled`` rather than
    raising: a timeline must never fail because of one odd label.
    """
    if value is None:
        return None
    raw = getattr(value, "value", value)
    if not isinstance(raw, str):
        raw = str(raw)
    candidate = raw.strip().lower()
    if candidate in KNOWN_SENTIMENT_LABELS:
        return candidate
    return None


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Mode, positions and metrics
# ---------------------------------------------------------------------------


def resolve_timeline_mode(
    *, timestamp_available: bool, segments: Sequence[SegmentLike | SegmentInput]
) -> TimelineMode:
    """``TIMESTAMP`` only when the flag is set *and* some segment carries real timing."""
    if not timestamp_available:
        return TimelineMode.ESTIMATED_RELATIVE
    for seg in segments:
        if seg.start_seconds is not None and seg.end_seconds is not None:
            return TimelineMode.TIMESTAMP
    return TimelineMode.ESTIMATED_RELATIVE


def segment_positions(
    segments: Sequence[SegmentLike | SegmentInput],
    *,
    basis: str = POSITION_BASIS_TEXT_LENGTH,
) -> dict[int, SegmentPosition]:
    """Map ``segment_id`` to its position on the 0-1 relative axis.

    ``basis`` is ``"cumulative_text_length"`` (default) or ``"segment_index"``. When the
    total text length is zero the length basis degenerates, so each segment falls back to
    the midpoint of an equal share, ``(i + 0.5) / n``.
    """
    if basis not in VALID_POSITION_BASES:
        raise ValueError(
            f"Unknown position basis {basis!r}; expected one of {sorted(VALID_POSITION_BASES)}."
        )

    ordered = sorted(segments, key=lambda s: (int(s.segment_index), int(s.id)))
    n = len(ordered)
    out: dict[int, SegmentPosition] = {}
    if n == 0:
        return out

    lengths = [len(getattr(seg, "text", "") or "") for seg in ordered]
    total_length = float(sum(lengths))
    use_length = basis == POSITION_BASIS_TEXT_LENGTH and total_length > 0.0

    cumulative = 0.0
    for i, seg in enumerate(ordered):
        if use_length:
            start_rel = cumulative / total_length
            cumulative += float(lengths[i])
            end_rel = cumulative / total_length
        elif basis == POSITION_BASIS_SEGMENT_INDEX:
            start_rel = i / n
            end_rel = (i + 1) / n
        else:
            # Degenerate length basis: equal shares centred on the segment.
            start_rel = i / n
            end_rel = (i + 1) / n

        has_timing = seg.start_seconds is not None and seg.end_seconds is not None
        out[int(seg.id)] = SegmentPosition(
            segment_id=int(seg.id),
            segment_index=int(seg.segment_index),
            position_rel_start=min(1.0, max(0.0, start_rel)),
            position_rel_end=min(1.0, max(0.0, end_rel)),
            start_seconds=float(seg.start_seconds) if has_timing else None,
            end_seconds=float(seg.end_seconds) if has_timing else None,
            timing_source=TIMING_SOURCE_TRANSCRIPT_SEGMENT if has_timing else None,
        )
    return out


def net_sentiment(positive: int, negative: int, n_scored: int) -> float | None:
    """``(positive - negative) / n_scored`` in ``[-1, 1]``; ``None`` when nothing scored.

    An all-neutral bucket scores ``0.0`` (measured and balanced). ``None`` means not
    measured, and the two must never be conflated.
    """
    if n_scored <= 0:
        return None
    return (int(positive) - int(negative)) / float(n_scored)


def _metrics_for(
    counts: SentimentCounts,
    *,
    min_sample: int,
    confidence_sum: float,
    confidence_n: int,
) -> SentimentMetrics:
    if counts.n_scored < max(1, int(min_sample)):
        return SentimentMetrics(low_sample=True)
    scored = float(counts.n_scored)
    mean_conf = (confidence_sum / confidence_n) if confidence_n > 0 else None
    return SentimentMetrics(
        low_sample=False,
        percent_positive=counts.positive / scored * 100.0,
        percent_negative=counts.negative / scored * 100.0,
        percent_neutral=counts.neutral / scored * 100.0,
        net_sentiment=net_sentiment(counts.positive, counts.negative, counts.n_scored),
        mean_sentiment_confidence=mean_conf,
    )


def approx_times(
    position_rel: float, video_duration_seconds: float | None
) -> float | None:
    """Approximate seconds for a relative position, or ``None`` when duration is unknown.

    The only persisted video duration is ``comment_alignment_runs.video_duration_seconds``
    and it is nullable, so this frequently returns ``None``. Callers must surface the
    result under an ``approx_*`` key, never as ``start_seconds``.
    """
    if video_duration_seconds is None:
        return None
    try:
        duration = float(video_duration_seconds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(duration) or duration <= 0.0:
        return None
    return min(1.0, max(0.0, float(position_rel))) * duration


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------


def classify_decision_row(row: TimelineDecisionRow) -> str:
    """Return why a row is or is not aggregatable.

    One of: ``"aggregate"``, ``"inconsistent"``, ``"no_rank1_match"``, ``"not_matched"``.

    ``outcome_status`` is the source of truth, cross-checked against ``is_matched``. The
    database already constrains the pair to agree, so a disagreement means corrupted or
    hand-edited data: such a row is never aggregated and never silently dropped.
    """
    status = str(row.outcome_status or "")
    accepted = status in ACCEPTED_OUTCOME_STATUSES
    not_matched = status in NOT_MATCHED_OUTCOME_STATUSES
    matched_flag = bool(row.is_matched)

    if accepted and not matched_flag:
        return "inconsistent"
    if not_matched and matched_flag:
        return "inconsistent"
    if not accepted and not not_matched:
        return "inconsistent"
    if not accepted:
        return "not_matched"
    if row.segment_id is None:
        return "no_rank1_match"
    return "aggregate"


def _excluded_bucket_for(row: TimelineDecisionRow) -> str:
    if str(row.spam_status or "") == "spam":
        return "spam"
    reason = str(row.rejection_reason or "")
    if reason.startswith(GATED_REJECTION_PREFIX):
        return "gated_non_content"
    if reason == GENERIC_NOISE_REASON:
        return "generic_noise"
    return "other"


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


@dataclass
class _Accumulator:
    positive: int = 0
    negative: int = 0
    neutral: int = 0
    unlabeled: int = 0
    reply_count: int = 0
    like_sum: int = 0
    confidence_sum: float = 0.0
    confidence_n: int = 0
    sources: dict[str, int] = field(default_factory=dict)

    def add(self, row: TimelineDecisionRow) -> None:
        label = normalize_sentiment_label(row.sentiment_label)
        if label == SENTIMENT_POSITIVE:
            self.positive += 1
        elif label == SENTIMENT_NEGATIVE:
            self.negative += 1
        elif label == SENTIMENT_NEUTRAL:
            self.neutral += 1
        else:
            self.unlabeled += 1
        if label is not None and row.sentiment_confidence is not None:
            try:
                conf = float(row.sentiment_confidence)
            except (TypeError, ValueError):
                conf = None  # type: ignore[assignment]
            if conf is not None and math.isfinite(conf):
                self.confidence_sum += conf
                self.confidence_n += 1
        if bool(row.is_reply):
            self.reply_count += 1
        self.like_sum += _coerce_int(row.like_count, 0)
        src = str(row.alignment_source or "unknown")
        self.sources[src] = self.sources.get(src, 0) + 1

    def merge(self, other: "_Accumulator") -> None:
        self.positive += other.positive
        self.negative += other.negative
        self.neutral += other.neutral
        self.unlabeled += other.unlabeled
        self.reply_count += other.reply_count
        self.like_sum += other.like_sum
        self.confidence_sum += other.confidence_sum
        self.confidence_n += other.confidence_n
        for k, v in other.sources.items():
            self.sources[k] = self.sources.get(k, 0) + v

    @property
    def counts(self) -> SentimentCounts:
        return SentimentCounts(
            positive=self.positive,
            negative=self.negative,
            neutral=self.neutral,
            unlabeled=self.unlabeled,
        )

    @property
    def n_comments(self) -> int:
        return self.counts.n_total


@dataclass(frozen=True)
class AggregationResult:
    segments: tuple[SegmentAggregate, ...]
    totals: TimelineTotals


def build_segment_aggregates(
    rows: Iterable[TimelineDecisionRow],
    positions: Mapping[int, SegmentPosition],
    *,
    mode: TimelineMode,
    min_sample: int,
    run_counters: Mapping[str, int] | None = None,
) -> AggregationResult:
    """Aggregate accepted rows per segment, counting each comment once at its rank-1.

    Drop order is deliberate and each step has its own diagnostic counter, so no comment
    can disappear silently:

    1. ``dropped_inconsistent_decision`` -- ``outcome_status`` and ``is_matched`` disagree.
    2. ``dropped_no_rank1_match`` -- accepted but no rank-1 row exists.
    3. ``dropped_unknown_segment_comments`` -- the rank-1 ``segment_id`` is not in the
       current transcript. Reachable whenever the timeline is served without currentness
       verification and the transcript has since changed. Never raises.
    4. ``dropped_unplaceable_comments`` -- ``TIMESTAMP`` mode and the match carries no
       timing snapshot, so it has no position on the time axis.
    """
    per_segment: dict[int, _Accumulator] = {}
    snapshot_timing: dict[int, tuple[float, float]] = {}
    not_aggregated: dict[str, int] = {}
    excluded_breakdown: dict[str, int] = {}

    total_decisions = 0
    aggregated = 0
    dropped_inconsistent = 0
    dropped_no_rank1 = 0
    dropped_unknown_segment = 0
    dropped_unplaceable = 0

    for row in rows:
        total_decisions += 1
        verdict = classify_decision_row(row)

        if verdict == "inconsistent":
            dropped_inconsistent += 1
            continue
        if verdict == "not_matched":
            status = str(row.outcome_status or "")
            not_aggregated[status] = not_aggregated.get(status, 0) + 1
            if status == "excluded":
                bucket = _excluded_bucket_for(row)
                excluded_breakdown[bucket] = excluded_breakdown.get(bucket, 0) + 1
            continue
        if verdict == "no_rank1_match":
            dropped_no_rank1 += 1
            continue

        seg_id = int(row.segment_id)  # type: ignore[arg-type]
        if seg_id not in positions:
            dropped_unknown_segment += 1
            continue

        snap_start = row.segment_start_seconds_snapshot
        snap_end = row.segment_end_seconds_snapshot
        if mode is TimelineMode.TIMESTAMP:
            if snap_start is None or snap_end is None:
                dropped_unplaceable += 1
                continue
            snapshot_timing[seg_id] = (float(snap_start), float(snap_end))

        per_segment.setdefault(seg_id, _Accumulator()).add(row)
        aggregated += 1

    segment_aggregates: list[SegmentAggregate] = []
    dropped_unplaceable_segments = 0
    for seg_id, pos in sorted(
        positions.items(), key=lambda kv: (kv[1].segment_index, kv[0])
    ):
        acc = per_segment.get(seg_id, _Accumulator())
        start_s: float | None = pos.start_seconds
        end_s: float | None = pos.end_seconds
        timing_source = pos.timing_source
        if seg_id in snapshot_timing:
            start_s, end_s = snapshot_timing[seg_id]
            timing_source = TIMING_SOURCE_RUN_SNAPSHOT

        if mode is TimelineMode.TIMESTAMP:
            is_placeable = start_s is not None and end_s is not None
        else:
            is_placeable = True
        if not is_placeable:
            dropped_unplaceable_segments += 1

        segment_aggregates.append(
            SegmentAggregate(
                segment_id=seg_id,
                segment_index=pos.segment_index,
                position_rel_start=pos.position_rel_start,
                position_rel_end=pos.position_rel_end,
                start_seconds=start_s,
                end_seconds=end_s,
                timing_source=timing_source,
                is_placeable=is_placeable,
                n_comments=acc.n_comments,
                counts=acc.counts,
                metrics=_metrics_for(
                    acc.counts,
                    min_sample=min_sample,
                    confidence_sum=acc.confidence_sum,
                    confidence_n=acc.confidence_n,
                ),
                source_breakdown=dict(acc.sources),
                reply_count=acc.reply_count,
                like_sum=acc.like_sum,
                confidence_pool=ConfidencePool(
                    total=acc.confidence_sum, n=acc.confidence_n
                ),
            )
        )

    totals = TimelineTotals(
        total_decisions=total_decisions,
        aggregated_comments=aggregated,
        not_aggregated=not_aggregated,
        excluded_breakdown=excluded_breakdown,
        unlabeled_sentiment_count=sum(a.unlabeled for a in per_segment.values()),
        reply_count=sum(a.reply_count for a in per_segment.values()),
        like_sum=sum(a.like_sum for a in per_segment.values()),
        dropped_no_rank1_match=dropped_no_rank1,
        dropped_inconsistent_decision=dropped_inconsistent,
        dropped_unknown_segment_comments=dropped_unknown_segment,
        dropped_unplaceable_comments=dropped_unplaceable,
        dropped_unplaceable_segments=dropped_unplaceable_segments,
        run_counters=dict(run_counters or {}),
    )
    return AggregationResult(segments=tuple(segment_aggregates), totals=totals)


# ---------------------------------------------------------------------------
# Bucketing
# ---------------------------------------------------------------------------


def resolve_bucket_parameters(
    *,
    mode: TimelineMode,
    bucket_seconds: float | None = None,
    bucket_count: int | None = None,
    default_bucket_seconds: float = 60.0,
    default_bucket_count: int = 20,
    max_buckets: int = 200,
) -> AppliedBucketParameters:
    """Apply the parameter matching ``mode`` and report the other as ignored.

    Never raises for a wrong-mode parameter: both are accepted, one is applied, and the
    other is echoed under ``ignored`` with a warning so the caller can see exactly what
    the server did.
    """
    applied: dict[str, Any] = {}
    ignored: dict[str, Any] = {}
    warnings: list[str] = []

    if mode is TimelineMode.TIMESTAMP:
        value = default_bucket_seconds if bucket_seconds is None else float(bucket_seconds)
        if not math.isfinite(value) or value <= 0.0:
            warnings.append(
                f"bucket_seconds={bucket_seconds!r} is not a positive finite number; "
                f"using {default_bucket_seconds}."
            )
            value = float(default_bucket_seconds)
        applied["bucket_seconds"] = value
        if bucket_count is not None:
            ignored["bucket_count"] = int(bucket_count)
            warnings.append(
                "bucket_count was ignored: timeline_mode is 'timestamp', which buckets "
                "by bucket_seconds."
            )
    else:
        value_i = default_bucket_count if bucket_count is None else int(bucket_count)
        if value_i < 1:
            warnings.append(
                f"bucket_count={bucket_count!r} is below 1; using {default_bucket_count}."
            )
            value_i = int(default_bucket_count)
        if value_i > max_buckets:
            warnings.append(
                f"bucket_count={value_i} exceeds the maximum of {max_buckets}; clamped."
            )
            value_i = int(max_buckets)
        applied["bucket_count"] = value_i
        if bucket_seconds is not None:
            ignored["bucket_seconds"] = float(bucket_seconds)
            warnings.append(
                "bucket_seconds was ignored: timeline_mode is 'estimated_relative', "
                "which has no real time axis and buckets into bucket_count equal parts."
            )

    return AppliedBucketParameters(
        mode=mode, applied=applied, ignored=ignored, warnings=tuple(warnings)
    )


def apply_estimated_bucket_clamp(
    parameters: AppliedBucketParameters,
    *,
    placeable_segment_count: int,
) -> AppliedBucketParameters:
    """Clamp ``bucket_count`` to the number of placeable segments.

    In ``ESTIMATED_RELATIVE`` mode each segment is placed by its midpoint on the 0-1
    progress axis, so at most ``placeable_segment_count`` buckets can ever receive a
    segment. Asking for more produces **structurally empty** buckets: a chart then reads
    "no comments here" where the truth is "no transcript segment here". An 8-segment
    transcript at the default ``bucket_count=20`` leaves 12 such buckets.

    Clamping down is safe -- it only merges neighbouring progress ranges -- and the
    requested value is recorded in ``applied`` so the response never implies it was used.
    ``TIMESTAMP`` mode is deliberately untouched: there the axis is real time, so an
    empty bucket genuinely means "no comments in this minute", which is information.
    """
    if parameters.mode is not TimelineMode.ESTIMATED_RELATIVE:
        return parameters
    placeable = int(placeable_segment_count)
    if placeable < 1:
        return parameters
    requested = int(parameters.applied.get("bucket_count", 0))
    if requested <= placeable:
        return parameters

    applied = dict(parameters.applied)
    applied["bucket_count"] = placeable
    applied["requested_bucket_count"] = requested
    return AppliedBucketParameters(
        mode=parameters.mode,
        applied=applied,
        ignored=dict(parameters.ignored),
        warnings=parameters.warnings
        + (
            f"bucket_count={requested} exceeds the {placeable} placeable transcript "
            f"segment(s); clamped to {placeable} so no bucket is structurally empty.",
        ),
    )


def apply_timestamp_bucket_cap(
    parameters: AppliedBucketParameters,
    *,
    timeline_end_seconds: float | None,
    max_buckets: int = 200,
) -> AppliedBucketParameters:
    """Widen ``bucket_seconds`` when the requested width would exceed ``max_buckets``.

    ``ESTIMATED_RELATIVE`` mode is already capped in :func:`resolve_bucket_parameters`,
    because there the bucket count is the parameter. In ``TIMESTAMP`` mode the count is
    ``ceil(timeline_end_seconds / bucket_seconds)``, so it cannot be checked until the
    time axis is known: ``bucket_seconds=5`` on a two-hour episode is 1,440 buckets.
    The replacement width is the smallest one that still fits, ``end / max_buckets``,
    and it is recorded in ``applied`` so the response never implies the requested width
    was used.
    """
    if parameters.mode is not TimelineMode.TIMESTAMP:
        return parameters
    end = timeline_end_seconds
    if end is None or not math.isfinite(float(end)) or float(end) <= 0.0:
        return parameters
    cap = max(1, int(max_buckets))
    width = float(parameters.applied.get("bucket_seconds", 60.0))
    if width <= 0.0:
        return parameters
    if math.ceil(float(end) / width) <= cap:
        return parameters

    widened = float(end) / cap
    # end/cap can still round to cap+1 buckets in binary floating point
    # (1000/3 -> 3.0000000000000004), so nudge up to the next representable
    # width until ceil() agrees with the cap bucket_aggregates will apply.
    guard = 0
    while math.ceil(float(end) / widened) > cap and guard < 64:
        widened = math.nextafter(widened, math.inf)
        guard += 1
    applied = dict(parameters.applied)
    applied["bucket_seconds"] = widened
    applied["requested_bucket_seconds"] = width
    return AppliedBucketParameters(
        mode=parameters.mode,
        applied=applied,
        ignored=dict(parameters.ignored),
        warnings=parameters.warnings
        + (
            f"bucket_seconds={width:g} would produce more than max_buckets={cap} buckets "
            f"over a {float(end):g}s timeline; widened to {widened:g}s.",
        ),
    )


def resolve_timeline_end_seconds(
    segment_aggregates: Sequence[SegmentAggregate],
    *,
    video_duration_seconds: float | None = None,
) -> float | None:
    """Length of the time axis for ``TIMESTAMP`` mode.

    Prefers the run's ``video_duration_seconds`` so the timeline spans the whole episode.
    That column is nullable, so the fallback is the largest snapshot end second among the
    placeable segments.
    """
    if video_duration_seconds is not None:
        try:
            duration = float(video_duration_seconds)
        except (TypeError, ValueError):
            duration = float("nan")
        if math.isfinite(duration) and duration > 0.0:
            return duration
    ends = [
        float(s.end_seconds)
        for s in segment_aggregates
        if s.is_placeable and s.end_seconds is not None
    ]
    if not ends:
        return None
    return max(ends)


def bucket_aggregates(
    segment_aggregates: Sequence[SegmentAggregate],
    *,
    mode: TimelineMode,
    parameters: AppliedBucketParameters,
    min_sample: int,
    timeline_end_seconds: float | None = None,
    video_duration_seconds: float | None = None,
) -> tuple[BucketAggregate, ...]:
    """Place each segment in the bucket containing its midpoint. No splitting.

    A midpoint landing exactly on a bucket boundary belongs to the **later** bucket,
    because assignment is ``floor``. With 60-second buckets a segment whose midpoint is
    exactly 60.0 s is in bucket 1, not bucket 0. The rule is arbitrary but must be fixed,
    or a segment on a boundary would move between renders.

    In ``TIMESTAMP`` mode buckets start at 0 seconds, so timelines are comparable across
    videos even when a transcript starts late.
    """
    if mode is TimelineMode.TIMESTAMP:
        width = float(parameters.applied.get("bucket_seconds", 60.0))
        end = timeline_end_seconds
        if end is None or end <= 0.0:
            return ()
        n_buckets = max(1, int(math.ceil(end / width)))
        edges = [(i * width, min((i + 1) * width, end)) for i in range(n_buckets)]

        def _bucket_of(seg: SegmentAggregate) -> int | None:
            mid = _segment_mid_seconds(seg)
            if mid is None:
                return None
            return min(n_buckets - 1, max(0, int(math.floor(mid / width))))

    else:
        n_buckets = int(parameters.applied.get("bucket_count", 20))
        n_buckets = max(1, n_buckets)
        step = 1.0 / n_buckets
        edges = [(i * step, (i + 1) * step) for i in range(n_buckets)]
        edges[-1] = (edges[-1][0], 1.0)

        def _bucket_of(seg: SegmentAggregate) -> int | None:
            mid = (seg.position_rel_start + seg.position_rel_end) / 2.0
            return min(n_buckets - 1, max(0, int(math.floor(mid * n_buckets))))

    accs: list[_Accumulator] = [_Accumulator() for _ in range(n_buckets)]
    members: list[list[int]] = [[] for _ in range(n_buckets)]

    for seg in segment_aggregates:
        if not seg.is_placeable:
            continue
        idx = _bucket_of(seg)
        if idx is None:
            continue
        members[idx].append(seg.segment_id)
        if seg.n_comments == 0:
            continue
        acc = _Accumulator(
            positive=seg.counts.positive,
            negative=seg.counts.negative,
            neutral=seg.counts.neutral,
            unlabeled=seg.counts.unlabeled,
            reply_count=seg.reply_count,
            like_sum=seg.like_sum,
            sources=dict(seg.source_breakdown),
            # Raw unmasked pool, never the segment's presented (possibly masked) mean:
            # a low-sample segment still contributes all of its rows to its bucket.
            confidence_sum=seg.confidence_pool.total,
            confidence_n=seg.confidence_pool.n,
        )
        accs[idx].merge(acc)

    out: list[BucketAggregate] = []
    for i, acc in enumerate(accs):
        counts = acc.counts
        start, stop = edges[i]
        if mode is TimelineMode.TIMESTAMP:
            approx_start = approx_end = None
        else:
            approx_start = approx_times(start, video_duration_seconds)
            approx_end = approx_times(stop, video_duration_seconds)
        out.append(
            BucketAggregate(
                bucket_index=i,
                bucket_start=start,
                bucket_end=stop,
                segment_ids=tuple(members[i]),
                n_comments=counts.n_total,
                counts=counts,
                metrics=_metrics_for(
                    counts,
                    min_sample=min_sample,
                    confidence_sum=acc.confidence_sum,
                    confidence_n=acc.confidence_n,
                ),
                source_breakdown=dict(acc.sources),
                reply_count=acc.reply_count,
                like_sum=acc.like_sum,
                approx_start_seconds=approx_start,
                approx_end_seconds=approx_end,
            )
        )
    return tuple(out)


def _segment_mid_seconds(seg: SegmentAggregate) -> float | None:
    if seg.start_seconds is None or seg.end_seconds is None:
        return None
    return (float(seg.start_seconds) + float(seg.end_seconds)) / 2.0


# ---------------------------------------------------------------------------
# Currentness
# ---------------------------------------------------------------------------


def resolve_currentness_status(
    *,
    base_status: str,
    verification_ran: bool,
    reasons: Sequence[str] = (),
) -> tuple[str, tuple[str, ...]]:
    """Downgrade ``current_verified`` to ``current_unverified`` when nothing was verified.

    Serving a timeline without re-checking the source comments, spam states, segments and
    topics means staleness cannot be detected, so the response must not claim currency.
    Every other status already reflects evidence that was actually gathered and passes
    through unchanged.
    """
    out_reasons = tuple(reasons)
    if verification_ran:
        return str(base_status), out_reasons
    if str(base_status) == CURRENTNESS_CURRENT_VERIFIED:
        if REASON_NOT_VERIFIED not in out_reasons:
            out_reasons = out_reasons + (REASON_NOT_VERIFIED,)
        return CURRENTNESS_CURRENT_UNVERIFIED, out_reasons
    return str(base_status), out_reasons


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build_timeline(
    *,
    rows: Iterable[TimelineDecisionRow],
    segments: Sequence[SegmentLike | SegmentInput],
    timestamp_available: bool,
    run: TimelineRunMeta | None = None,
    base_currentness_status: str = CURRENTNESS_CURRENT_VERIFIED,
    currentness_reasons: Sequence[str] = (),
    verification_ran: bool = False,
    min_sample: int = 3,
    position_basis: str = POSITION_BASIS_TEXT_LENGTH,
    bucket_seconds: float | None = None,
    bucket_count: int | None = None,
    default_bucket_seconds: float = 60.0,
    default_bucket_count: int = 20,
    max_buckets: int = 200,
) -> SentimentTimeline:
    """Build the complete timeline. Pure: no I/O, no DB, no model load."""
    run_meta = run or TimelineRunMeta()
    rows = list(rows)

    mode = resolve_timeline_mode(
        timestamp_available=timestamp_available, segments=segments
    )
    positions = segment_positions(segments, basis=position_basis)
    aggregation = build_segment_aggregates(
        rows,
        positions,
        mode=mode,
        min_sample=min_sample,
        run_counters=run_meta.counters,
    )
    parameters = resolve_bucket_parameters(
        mode=mode,
        bucket_seconds=bucket_seconds,
        bucket_count=bucket_count,
        default_bucket_seconds=default_bucket_seconds,
        default_bucket_count=default_bucket_count,
        max_buckets=max_buckets,
    )
    end_seconds = (
        resolve_timeline_end_seconds(
            aggregation.segments,
            video_duration_seconds=run_meta.video_duration_seconds,
        )
        if mode is TimelineMode.TIMESTAMP
        else None
    )
    # Both corrections depend on something only known after aggregation: the timestamp
    # cap on the resolved time axis, the estimated clamp on how many segments can
    # actually be placed. Each is a no-op in the other mode.
    parameters = apply_timestamp_bucket_cap(
        parameters, timeline_end_seconds=end_seconds, max_buckets=max_buckets
    )
    parameters = apply_estimated_bucket_clamp(
        parameters,
        placeable_segment_count=sum(
            1 for s in aggregation.segments if s.is_placeable
        ),
    )
    buckets = bucket_aggregates(
        aggregation.segments,
        mode=mode,
        parameters=parameters,
        min_sample=min_sample,
        timeline_end_seconds=end_seconds,
        video_duration_seconds=run_meta.video_duration_seconds,
    )

    status, reasons = resolve_currentness_status(
        base_status=base_currentness_status,
        verification_ran=verification_ran,
        reasons=currentness_reasons,
    )

    warnings: list[str] = list(parameters.warnings)
    extra_reasons: list[str] = []
    if str(run_meta.run_status or "") == "no_eligible_comments":
        extra_reasons.append("run_had_no_eligible_comments")
    if str(run_meta.run_status or "") == "timestamp_only_completed":
        warnings.append(
            "Semantic matching was unavailable for this run; the timeline is built from "
            "explicit-timestamp matches only."
        )
    if mode is TimelineMode.ESTIMATED_RELATIVE:
        warnings.append(
            "timeline_mode is 'estimated_relative': positions are relative transcript "
            "positions, not real times."
        )
    if aggregation.totals.dropped_unknown_segment_comments:
        warnings.append(
            f"{aggregation.totals.dropped_unknown_segment_comments} accepted comment(s) "
            "reference a segment that is not in the current transcript and were excluded."
        )
    if aggregation.totals.dropped_inconsistent_decision:
        warnings.append(
            f"{aggregation.totals.dropped_inconsistent_decision} decision(s) have an "
            "inconsistent outcome_status/is_matched pair and were excluded."
        )

    approx_available = (
        mode is TimelineMode.ESTIMATED_RELATIVE
        and approx_times(1.0, run_meta.video_duration_seconds) is not None
    )

    available = run_meta.run_id is not None
    if not available:
        # Without a run there is nothing to aggregate, and a zero-filled bucket
        # skeleton would read as "no comments here" rather than "not analysed yet".
        # totals is still returned so the caller can see the (empty) accounting.
        buckets = ()
        segment_aggregates: tuple[SegmentAggregate, ...] = ()
    else:
        segment_aggregates = aggregation.segments

    return SentimentTimeline(
        timeline_mode=mode,
        timeline_available=available,
        currentness_status=status,
        currentness_reasons=reasons,
        buckets=buckets,
        segments=segment_aggregates,
        totals=aggregation.totals,
        parameters=parameters,
        run=run_meta,
        min_sample=int(min_sample),
        position_basis=position_basis,
        timeline_end_seconds=end_seconds,
        approx_times_available=approx_available,
        approx_times_basis=(
            "video_duration_x_relative_text_position" if approx_available else None
        ),
        warnings=tuple(warnings),
        reasons=tuple(extra_reasons),
    )
