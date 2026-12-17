"""Phase 5 Stage 2: pure aggregation tests for the sentiment timeline service.

Three tests at the end are DB-backed and exercise the read-only repository helper
``get_timeline_decision_rows`` on a disposable SQLite file. Everything else is pure:
no database, no model load, no network.
"""
from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.models.database_models import (
    Base,
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAlignmentRunStatus,
    CommentAlignmentSegmentMatch,
    CommentAnalysis,
    SentimentLabel,
    Transcript,
    TranscriptSegment,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
)
from app.services.sentiment_timeline_service import (
    CURRENTNESS_COMPATIBILITY_UNVERIFIED,
    CURRENTNESS_CURRENT_UNVERIFIED,
    CURRENTNESS_CURRENT_VERIFIED,
    CURRENTNESS_PROCESSING,
    CURRENTNESS_STALE,
    CURRENTNESS_UNAVAILABLE,
    POSITION_BASIS_SEGMENT_INDEX,
    POSITION_BASIS_TEXT_LENGTH,
    REASON_NOT_VERIFIED,
    AppliedBucketParameters,
    SegmentInput,
    TimelineDecisionRow,
    TimelineMode,
    TimelineRunMeta,
    apply_estimated_bucket_clamp,
    apply_timestamp_bucket_cap,
    build_segment_aggregates,
    build_timeline,
    bucket_aggregates,
    classify_decision_row,
    net_sentiment,
    normalize_sentiment_label,
    resolve_bucket_parameters,
    resolve_currentness_status,
    resolve_timeline_end_seconds,
    resolve_timeline_mode,
    segment_positions,
)

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _seg(seg_id: int, index: int, *, text: str = "x" * 400, start=None, end=None):
    return SegmentInput(
        id=seg_id, segment_index=index, text=text, start_seconds=start, end_seconds=end
    )


def _timed_segments(n: int = 3, *, width: float = 60.0):
    return [
        _seg(100 + i, i, start=i * width, end=(i + 1) * width) for i in range(n)
    ]


def _untimed_segments(n: int = 3, *, texts=None):
    if texts is None:
        return [_seg(100 + i, i) for i in range(n)]
    return [_seg(100 + i, i, text=texts[i]) for i in range(n)]


def _row(
    comment_id: int,
    *,
    outcome_status: str = "matched_semantic",
    is_matched: bool = True,
    segment_id: int | None = 100,
    sentiment=SentimentLabel.POSITIVE,
    confidence: float | None = 0.9,
    start=None,
    end=None,
    source: str | None = "semantic",
    is_reply: bool = False,
    like_count: int = 0,
    rejection_reason: str | None = None,
    spam_status: str | None = "not_spam",
    segment_index_snapshot: int | None = 0,
) -> TimelineDecisionRow:
    return TimelineDecisionRow(
        comment_id=comment_id,
        outcome_status=outcome_status,
        is_matched=is_matched,
        rejection_reason=rejection_reason,
        spam_status=spam_status,
        segment_id=segment_id,
        segment_index_snapshot=segment_index_snapshot,
        segment_start_seconds_snapshot=start,
        segment_end_seconds_snapshot=end,
        alignment_source=source,
        sentiment_label=sentiment,
        sentiment_confidence=confidence,
        is_reply=is_reply,
        like_count=like_count,
    )


def _aggregate(rows, segments, *, mode=TimelineMode.ESTIMATED_RELATIVE, min_sample=3):
    positions = segment_positions(segments)
    return build_segment_aggregates(
        rows, positions, mode=mode, min_sample=min_sample
    )


# ---------------------------------------------------------------------------
# Top-1 and eligibility
# ---------------------------------------------------------------------------


def test_comment_with_several_matches_is_counted_once_at_rank_1():
    """The repository projects only rank-1, so one decision yields exactly one count."""
    segments = _untimed_segments(3)
    rows = [_row(1, segment_id=101)]
    res = _aggregate(rows, segments)

    by_id = {s.segment_id: s for s in res.segments}
    assert by_id[101].n_comments == 1
    assert by_id[100].n_comments == 0
    assert by_id[102].n_comments == 0
    assert res.totals.aggregated_comments == 1


@pytest.mark.parametrize(
    "status", ["unmatched", "unresolved_conflict", "excluded", "failed"]
)
def test_non_accepted_outcomes_are_never_aggregated(status):
    segments = _untimed_segments(2)
    rows = [_row(1, outcome_status=status, is_matched=False, segment_id=None)]
    res = _aggregate(rows, segments)

    assert res.totals.aggregated_comments == 0
    assert res.totals.not_aggregated == {status: 1}
    assert all(s.n_comments == 0 for s in res.segments)


def test_spam_excluded_row_is_in_excluded_breakdown_not_in_a_bucket():
    segments = _untimed_segments(2)
    rows = [
        _row(
            1,
            outcome_status="excluded",
            is_matched=False,
            segment_id=None,
            spam_status="spam",
        )
    ]
    res = _aggregate(rows, segments)

    assert res.totals.excluded_breakdown == {"spam": 1}
    assert res.totals.aggregated_comments == 0


def test_gated_row_is_classified_as_gated_non_content():
    segments = _untimed_segments(2)
    rows = [
        _row(
            1,
            outcome_status="excluded",
            is_matched=False,
            segment_id=None,
            rejection_reason="gated_non_content:guest_meta_request",
        ),
        _row(
            2,
            outcome_status="excluded",
            is_matched=False,
            segment_id=None,
            rejection_reason="generic_noise",
        ),
        _row(
            3,
            outcome_status="excluded",
            is_matched=False,
            segment_id=None,
            rejection_reason="something_else",
        ),
    ]
    res = _aggregate(rows, segments)

    assert res.totals.excluded_breakdown == {
        "gated_non_content": 1,
        "generic_noise": 1,
        "other": 1,
    }


def test_every_decision_is_accounted_for_exactly_once():
    segments = _untimed_segments(2)
    rows = [
        _row(1, segment_id=100),
        _row(2, outcome_status="unmatched", is_matched=False, segment_id=None),
        _row(3, outcome_status="excluded", is_matched=False, segment_id=None),
        _row(4, outcome_status="matched_semantic", is_matched=True, segment_id=None),
        _row(5, outcome_status="matched_semantic", is_matched=False, segment_id=100),
        _row(6, segment_id=999),
    ]
    res = _aggregate(rows, segments)
    t = res.totals

    accounted = (
        t.aggregated_comments
        + sum(t.not_aggregated.values())
        + t.dropped_no_rank1_match
        + t.dropped_inconsistent_decision
        + t.dropped_unknown_segment_comments
        + t.dropped_unplaceable_comments
    )
    assert t.total_decisions == 6
    assert accounted == 6


def test_accepted_without_rank1_match_increments_dropped_no_rank1_match():
    segments = _untimed_segments(2)
    rows = [_row(1, outcome_status="matched_semantic", is_matched=True, segment_id=None)]
    res = _aggregate(rows, segments)

    assert res.totals.dropped_no_rank1_match == 1
    assert res.totals.aggregated_comments == 0


def test_empty_run_produces_valid_empty_aggregation():
    """A no_eligible_comments run is still a valid, empty timeline."""
    segments = _untimed_segments(3)
    res = _aggregate([], segments)

    assert res.totals.total_decisions == 0
    assert res.totals.aggregated_comments == 0
    assert len(res.segments) == 3
    assert all(s.n_comments == 0 and s.metrics.low_sample for s in res.segments)


# ---------------------------------------------------------------------------
# Inconsistent decisions (addition 1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("outcome_status", "is_matched"),
    [
        ("matched_semantic", False),
        ("matched_timestamp_only", False),
        ("unmatched", True),
        ("excluded", True),
        ("not_a_real_status", True),
        ("not_a_real_status", False),
    ],
)
def test_inconsistent_decision_is_not_aggregated_and_is_counted(
    outcome_status, is_matched
):
    segments = _untimed_segments(2)
    rows = [
        _row(1, outcome_status=outcome_status, is_matched=is_matched, segment_id=100)
    ]
    res = _aggregate(rows, segments)

    assert classify_decision_row(rows[0]) == "inconsistent"
    assert res.totals.dropped_inconsistent_decision == 1
    assert res.totals.aggregated_comments == 0
    assert res.totals.not_aggregated == {}
    assert all(s.n_comments == 0 for s in res.segments)


# ---------------------------------------------------------------------------
# Unknown segment (addition 3)
# ---------------------------------------------------------------------------


def test_unknown_segment_id_is_counted_and_never_raises():
    """Reachable when verify_currentness=false and the transcript changed."""
    segments = _untimed_segments(2)
    rows = [_row(1, segment_id=100), _row(2, segment_id=424242)]
    res = _aggregate(rows, segments)

    assert res.totals.dropped_unknown_segment_comments == 1
    assert res.totals.aggregated_comments == 1
    assert {s.segment_id for s in res.segments} == {100, 101}


def test_build_timeline_warns_about_unknown_segments():
    segments = _untimed_segments(2)
    tl = build_timeline(
        rows=[_row(1, segment_id=999)],
        segments=segments,
        timestamp_available=False,
        run=TimelineRunMeta(run_id=7, run_status="completed"),
    )
    assert tl.totals.dropped_unknown_segment_comments == 1
    assert any("not in the current transcript" in w for w in tl.warnings)


# ---------------------------------------------------------------------------
# Sentiment maths
# ---------------------------------------------------------------------------


def test_net_sentiment_all_positive_and_all_negative():
    assert net_sentiment(5, 0, 5) == pytest.approx(1.0)
    assert net_sentiment(0, 5, 5) == pytest.approx(-1.0)


def test_net_sentiment_all_neutral_is_zero_not_none():
    value = net_sentiment(0, 0, 4)
    assert value == pytest.approx(0.0)
    assert value is not None


def test_net_sentiment_with_nothing_scored_is_none():
    assert net_sentiment(0, 0, 0) is None


def test_unlabeled_rows_are_excluded_from_n_scored_but_counted():
    segments = _untimed_segments(1)
    rows = [
        _row(1, segment_id=100, sentiment=SentimentLabel.POSITIVE),
        _row(2, segment_id=100, sentiment=SentimentLabel.NEGATIVE),
        _row(3, segment_id=100, sentiment=SentimentLabel.NEUTRAL),
        _row(4, segment_id=100, sentiment=None, confidence=None),
    ]
    res = _aggregate(rows, segments, min_sample=1)
    seg = res.segments[0]

    assert seg.counts.unlabeled == 1
    assert seg.counts.n_scored == 3
    assert seg.n_comments == 4
    assert res.totals.unlabeled_sentiment_count == 1
    assert seg.metrics.net_sentiment == pytest.approx(0.0)


def test_percentages_sum_to_one_hundred():
    segments = _untimed_segments(1)
    rows = [
        _row(1, segment_id=100, sentiment=SentimentLabel.POSITIVE),
        _row(2, segment_id=100, sentiment=SentimentLabel.POSITIVE),
        _row(3, segment_id=100, sentiment=SentimentLabel.NEGATIVE),
        _row(4, segment_id=100, sentiment=SentimentLabel.NEUTRAL),
    ]
    seg = _aggregate(rows, segments, min_sample=1).segments[0]
    total = (
        seg.metrics.percent_positive
        + seg.metrics.percent_negative
        + seg.metrics.percent_neutral
    )
    assert total == pytest.approx(100.0)
    assert seg.metrics.percent_positive == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Label normalisation (addition 2)
# ---------------------------------------------------------------------------


def test_normalize_sentiment_label_accepts_enum_member_and_both_string_cases():
    assert normalize_sentiment_label(SentimentLabel.POSITIVE) == "positive"
    assert normalize_sentiment_label("POSITIVE") == "positive"
    assert normalize_sentiment_label("positive") == "positive"
    assert normalize_sentiment_label("  NeUtRaL  ") == "neutral"
    assert normalize_sentiment_label(None) is None
    assert normalize_sentiment_label("not_a_label") is None
    assert normalize_sentiment_label(123) is None


# ---------------------------------------------------------------------------
# Low sample
# ---------------------------------------------------------------------------


def test_low_sample_masks_derived_metrics_only():
    segments = _untimed_segments(1)
    rows = [
        _row(1, segment_id=100, sentiment=SentimentLabel.POSITIVE),
        _row(2, segment_id=100, sentiment=SentimentLabel.NEGATIVE),
    ]
    seg = _aggregate(rows, segments, min_sample=3).segments[0]

    assert seg.metrics.low_sample is True
    assert seg.metrics.percent_positive is None
    assert seg.metrics.net_sentiment is None
    assert seg.metrics.mean_sentiment_confidence is None
    # Counts survive masking.
    assert seg.n_comments == 2
    assert seg.counts.positive == 1
    assert seg.counts.negative == 1


def test_min_sample_of_one_masks_nothing():
    segments = _untimed_segments(1)
    rows = [_row(1, segment_id=100)]
    seg = _aggregate(rows, segments, min_sample=1).segments[0]

    assert seg.metrics.low_sample is False
    assert seg.metrics.net_sentiment == pytest.approx(1.0)
    assert seg.metrics.mean_sentiment_confidence == pytest.approx(0.9)


def test_reply_count_and_like_sum_are_reported():
    segments = _untimed_segments(1)
    rows = [
        _row(1, segment_id=100, is_reply=True, like_count=5),
        _row(2, segment_id=100, is_reply=False, like_count=10),
    ]
    res = _aggregate(rows, segments, min_sample=1)
    seg = res.segments[0]

    assert seg.reply_count == 1
    assert seg.like_sum == 15
    assert res.totals.reply_count == 1
    assert res.totals.like_sum == 15


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------


def test_cumulative_length_positions_are_monotonic_and_span_zero_to_one():
    segments = _untimed_segments(3, texts=["a" * 100, "b" * 300, "c" * 100])
    pos = segment_positions(segments, basis=POSITION_BASIS_TEXT_LENGTH)
    ordered = [pos[s.id] for s in segments]

    assert ordered[0].position_rel_start == pytest.approx(0.0)
    assert ordered[-1].position_rel_end == pytest.approx(1.0)
    assert ordered[0].position_rel_end == pytest.approx(0.2)
    assert ordered[1].position_rel_end == pytest.approx(0.8)
    for a, b in zip(ordered, ordered[1:]):
        assert a.position_rel_end == pytest.approx(b.position_rel_start)


def test_segment_index_basis_gives_equal_shares():
    segments = _untimed_segments(4, texts=["a" * 10, "b" * 900, "c" * 10, "d" * 10])
    pos = segment_positions(segments, basis=POSITION_BASIS_SEGMENT_INDEX)
    ordered = [pos[s.id] for s in segments]

    for i, p in enumerate(ordered):
        assert p.position_rel_start == pytest.approx(i / 4)
        assert p.position_rel_end == pytest.approx((i + 1) / 4)


def test_zero_total_text_length_falls_back_to_equal_shares():
    segments = _untimed_segments(3, texts=["", "", ""])
    pos = segment_positions(segments, basis=POSITION_BASIS_TEXT_LENGTH)
    ordered = [pos[s.id] for s in segments]

    assert ordered[0].position_rel_start == pytest.approx(0.0)
    assert ordered[1].position_rel_start == pytest.approx(1 / 3)
    assert ordered[-1].position_rel_end == pytest.approx(1.0)


def test_single_segment_spans_the_whole_axis():
    pos = segment_positions([_seg(100, 0, text="hello")])
    only = pos[100]
    assert only.position_rel_start == pytest.approx(0.0)
    assert only.position_rel_end == pytest.approx(1.0)


def test_unknown_position_basis_raises():
    with pytest.raises(ValueError):
        segment_positions([_seg(100, 0)], basis="astrology")


# ---------------------------------------------------------------------------
# Mode resolution
# ---------------------------------------------------------------------------


def test_timeline_mode_resolution():
    timed = _timed_segments(2)
    untimed = _untimed_segments(2)

    assert (
        resolve_timeline_mode(timestamp_available=False, segments=timed)
        is TimelineMode.ESTIMATED_RELATIVE
    )
    assert (
        resolve_timeline_mode(timestamp_available=True, segments=timed)
        is TimelineMode.TIMESTAMP
    )
    assert (
        resolve_timeline_mode(timestamp_available=True, segments=untimed)
        is TimelineMode.ESTIMATED_RELATIVE
    )


# ---------------------------------------------------------------------------
# Bucketing
# ---------------------------------------------------------------------------


def test_timestamp_buckets_start_at_zero_and_use_segment_midpoint():
    # One segment 0-60 (mid 30 -> bucket 0), one 90-150 (mid 120 -> bucket 2).
    segments = [_seg(100, 0, start=0.0, end=60.0), _seg(101, 1, start=90.0, end=150.0)]
    rows = [
        _row(1, segment_id=100, start=0.0, end=60.0),
        _row(2, segment_id=101, start=90.0, end=150.0),
    ]
    res = _aggregate(rows, segments, mode=TimelineMode.TIMESTAMP, min_sample=1)
    params = resolve_bucket_parameters(mode=TimelineMode.TIMESTAMP, bucket_seconds=60.0)
    buckets = bucket_aggregates(
        res.segments,
        mode=TimelineMode.TIMESTAMP,
        parameters=params,
        min_sample=1,
        timeline_end_seconds=150.0,
    )

    assert [b.bucket_start for b in buckets] == [0.0, 60.0, 120.0]
    assert buckets[0].n_comments == 1
    assert buckets[1].n_comments == 0
    assert buckets[2].n_comments == 1


def test_midpoint_exactly_on_a_boundary_goes_to_the_later_bucket():
    """Documented tie-break: assignment is floor, so a midpoint of exactly 60.0 s
    belongs to bucket 1, not bucket 0."""
    segments = [_seg(100, 0, start=30.0, end=90.0)]  # midpoint exactly 60.0
    rows = [_row(1, segment_id=100, start=30.0, end=90.0)]
    res = _aggregate(rows, segments, mode=TimelineMode.TIMESTAMP, min_sample=1)
    params = resolve_bucket_parameters(mode=TimelineMode.TIMESTAMP, bucket_seconds=60.0)
    buckets = bucket_aggregates(
        res.segments,
        mode=TimelineMode.TIMESTAMP,
        parameters=params,
        min_sample=1,
        timeline_end_seconds=120.0,
    )

    assert buckets[0].n_comments == 0
    assert buckets[1].n_comments == 1
    assert buckets[1].segment_ids == (100,)


def test_estimated_bucketing_clamps_the_final_position_into_the_last_bucket():
    segments = _untimed_segments(4)
    rows = [_row(i + 1, segment_id=100 + i) for i in range(4)]
    res = _aggregate(rows, segments, min_sample=1)
    params = resolve_bucket_parameters(
        mode=TimelineMode.ESTIMATED_RELATIVE, bucket_count=4
    )
    buckets = bucket_aggregates(
        res.segments,
        mode=TimelineMode.ESTIMATED_RELATIVE,
        parameters=params,
        min_sample=1,
    )

    assert len(buckets) == 4
    assert buckets[-1].bucket_end == pytest.approx(1.0)
    assert sum(b.n_comments for b in buckets) == 4
    assert all(b.n_comments == 1 for b in buckets)


def test_bucket_confidence_pools_raw_rows_from_low_sample_segments():
    """Masking is presentation-only: a low-sample segment still contributes every row.

    Three segments with 2 comments each are all low_sample at min_sample=3, but pooled
    into one bucket they make 6 scored rows, so the bucket is NOT low_sample and its mean
    confidence is the mean over all 6 rows -- not None, and not a mean over whichever
    segments happened to escape masking.
    """
    segments = _untimed_segments(3)
    confs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    rows = []
    for i in range(3):
        for j in range(2):
            rows.append(
                _row(
                    i * 2 + j + 1,
                    segment_id=100 + i,
                    sentiment=SentimentLabel.POSITIVE,
                    confidence=confs[i * 2 + j],
                )
            )
    res = _aggregate(rows, segments, min_sample=3)

    assert all(s.metrics.low_sample for s in res.segments)
    assert all(s.metrics.mean_sentiment_confidence is None for s in res.segments)
    # The raw pool survives masking.
    assert [s.confidence_pool.n for s in res.segments] == [2, 2, 2]

    params = resolve_bucket_parameters(
        mode=TimelineMode.ESTIMATED_RELATIVE, bucket_count=1
    )
    buckets = bucket_aggregates(
        res.segments,
        mode=TimelineMode.ESTIMATED_RELATIVE,
        parameters=params,
        min_sample=3,
    )
    assert len(buckets) == 1
    bucket = buckets[0]
    assert bucket.n_comments == 6
    assert bucket.metrics.low_sample is False
    assert bucket.metrics.mean_sentiment_confidence == pytest.approx(
        sum(confs) / len(confs)
    )


def test_bucket_confidence_mean_ignores_scored_rows_without_a_confidence():
    """confidence_n may be smaller than n_scored; the mean must use only real values."""
    segments = _untimed_segments(1)
    rows = [
        _row(1, segment_id=100, sentiment=SentimentLabel.POSITIVE, confidence=0.8),
        _row(2, segment_id=100, sentiment=SentimentLabel.NEGATIVE, confidence=0.4),
        _row(3, segment_id=100, sentiment=SentimentLabel.NEUTRAL, confidence=None),
    ]
    res = _aggregate(rows, segments, min_sample=3)
    seg = res.segments[0]

    assert seg.counts.n_scored == 3
    assert seg.confidence_pool.n == 2  # strictly fewer than n_scored
    assert seg.metrics.mean_sentiment_confidence == pytest.approx(0.6)

    params = resolve_bucket_parameters(
        mode=TimelineMode.ESTIMATED_RELATIVE, bucket_count=1
    )
    bucket = bucket_aggregates(
        res.segments,
        mode=TimelineMode.ESTIMATED_RELATIVE,
        parameters=params,
        min_sample=3,
    )[0]
    assert bucket.counts.n_scored == 3
    assert bucket.metrics.mean_sentiment_confidence == pytest.approx(0.6)


def test_unlabeled_rows_never_enter_the_confidence_pool():
    segments = _untimed_segments(1)
    rows = [
        _row(1, segment_id=100, sentiment=SentimentLabel.POSITIVE, confidence=0.9),
        _row(2, segment_id=100, sentiment=None, confidence=0.1),
    ]
    seg = _aggregate(rows, segments, min_sample=1).segments[0]

    assert seg.confidence_pool.n == 1
    assert seg.metrics.mean_sentiment_confidence == pytest.approx(0.9)


def test_segment_with_null_timing_in_timestamp_mode_is_unplaceable():
    segments = [_seg(100, 0, start=0.0, end=60.0), _seg(101, 1)]
    rows = [
        _row(1, segment_id=100, start=0.0, end=60.0),
        _row(2, segment_id=101, start=None, end=None),
    ]
    res = _aggregate(rows, segments, mode=TimelineMode.TIMESTAMP, min_sample=1)

    assert res.totals.dropped_unplaceable_comments == 1
    assert res.totals.dropped_unplaceable_segments == 1
    assert res.totals.aggregated_comments == 1
    by_id = {s.segment_id: s for s in res.segments}
    assert by_id[101].is_placeable is False


def test_timeline_end_prefers_duration_then_falls_back_to_max_snapshot_end():
    segments = [_seg(100, 0, start=0.0, end=60.0)]
    rows = [_row(1, segment_id=100, start=0.0, end=95.0)]
    res = _aggregate(rows, segments, mode=TimelineMode.TIMESTAMP, min_sample=1)

    assert resolve_timeline_end_seconds(
        res.segments, video_duration_seconds=600.0
    ) == pytest.approx(600.0)
    # Falls back to the snapshot end (95.0), not the live segment end (60.0).
    assert resolve_timeline_end_seconds(
        res.segments, video_duration_seconds=None
    ) == pytest.approx(95.0)


def test_timestamp_placement_uses_the_run_snapshot_not_the_live_segment():
    """Addition 4: a changed live segment must not move a persisted match."""
    segments = [_seg(100, 0, start=0.0, end=10.0)]  # live timing says bucket 0
    rows = [_row(1, segment_id=100, start=300.0, end=360.0)]  # snapshot says bucket 5
    res = _aggregate(rows, segments, mode=TimelineMode.TIMESTAMP, min_sample=1)
    seg = res.segments[0]

    assert seg.start_seconds == pytest.approx(300.0)
    assert seg.timing_source == "run_snapshot"

    params = resolve_bucket_parameters(mode=TimelineMode.TIMESTAMP, bucket_seconds=60.0)
    buckets = bucket_aggregates(
        res.segments,
        mode=TimelineMode.TIMESTAMP,
        parameters=params,
        min_sample=1,
        timeline_end_seconds=360.0,
    )
    assert buckets[5].n_comments == 1


# ---------------------------------------------------------------------------
# Parameters and currentness
# ---------------------------------------------------------------------------


def test_wrong_mode_parameters_are_ignored_with_a_warning_not_an_error():
    ts = resolve_bucket_parameters(
        mode=TimelineMode.TIMESTAMP, bucket_seconds=30.0, bucket_count=99
    )
    assert ts.applied == {"bucket_seconds": 30.0}
    assert ts.ignored == {"bucket_count": 99}
    assert ts.warnings and "bucket_count was ignored" in ts.warnings[0]

    est = resolve_bucket_parameters(
        mode=TimelineMode.ESTIMATED_RELATIVE, bucket_seconds=30.0, bucket_count=12
    )
    assert est.applied == {"bucket_count": 12}
    assert est.ignored == {"bucket_seconds": 30.0}
    assert est.warnings and "bucket_seconds was ignored" in est.warnings[0]


def test_bucket_count_is_clamped_to_the_maximum():
    out = resolve_bucket_parameters(
        mode=TimelineMode.ESTIMATED_RELATIVE, bucket_count=100_000, max_buckets=200
    )
    assert out.applied == {"bucket_count": 200}
    assert any("clamped" in w for w in out.warnings)


def test_currentness_downgrades_to_unverified_when_verification_did_not_run():
    status, reasons = resolve_currentness_status(
        base_status=CURRENTNESS_CURRENT_VERIFIED, verification_ran=False
    )
    assert status == CURRENTNESS_CURRENT_UNVERIFIED
    assert REASON_NOT_VERIFIED in reasons

    status, _ = resolve_currentness_status(
        base_status=CURRENTNESS_CURRENT_VERIFIED, verification_ran=True
    )
    assert status == CURRENTNESS_CURRENT_VERIFIED


@pytest.mark.parametrize(
    "base",
    [
        CURRENTNESS_STALE,
        CURRENTNESS_PROCESSING,
        CURRENTNESS_UNAVAILABLE,
        CURRENTNESS_COMPATIBILITY_UNVERIFIED,
    ],
)
def test_other_currentness_statuses_pass_through_unchanged(base):
    for verified in (True, False):
        status, _ = resolve_currentness_status(
            base_status=base, verification_ran=verified
        )
        assert status == base


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def test_build_timeline_estimated_mode_warns_and_reports_no_real_times():
    tl = build_timeline(
        rows=[_row(1, segment_id=100)],
        segments=_untimed_segments(2),
        timestamp_available=False,
        run=TimelineRunMeta(run_id=1, run_status="completed"),
        min_sample=1,
        bucket_count=2,
    )
    assert tl.timeline_mode is TimelineMode.ESTIMATED_RELATIVE
    assert tl.timeline_available is True
    assert tl.timeline_end_seconds is None
    assert tl.approx_times_available is False
    assert any("not real times" in w for w in tl.warnings)
    assert all(b.approx_start_seconds is None for b in tl.buckets)


def test_build_timeline_adds_approx_times_only_when_duration_is_known():
    tl = build_timeline(
        rows=[_row(1, segment_id=100)],
        segments=_untimed_segments(2),
        timestamp_available=False,
        run=TimelineRunMeta(run_id=1, video_duration_seconds=600.0),
        min_sample=1,
        bucket_count=2,
    )
    assert tl.approx_times_available is True
    assert tl.approx_times_basis == "video_duration_x_relative_text_position"
    assert tl.buckets[0].approx_start_seconds == pytest.approx(0.0)
    assert tl.buckets[-1].approx_end_seconds == pytest.approx(600.0)


def test_build_timeline_flags_no_eligible_comments_and_timestamp_only_runs():
    empty = build_timeline(
        rows=[],
        segments=_untimed_segments(2),
        timestamp_available=False,
        run=TimelineRunMeta(run_id=3, run_status="no_eligible_comments"),
    )
    assert empty.timeline_available is True
    assert "run_had_no_eligible_comments" in empty.reasons

    ts_only = build_timeline(
        rows=[],
        segments=_untimed_segments(2),
        timestamp_available=False,
        run=TimelineRunMeta(run_id=4, run_status="timestamp_only_completed"),
    )
    assert any("Semantic matching was unavailable" in w for w in ts_only.warnings)


def test_build_timeline_without_a_run_is_unavailable():
    tl = build_timeline(
        rows=[], segments=_untimed_segments(2), timestamp_available=False
    )
    assert tl.timeline_available is False


# ---------------------------------------------------------------------------
# DB-backed: the read-only repository helper
# ---------------------------------------------------------------------------


def _make_db(tmp_path: Path, name: str = "timeline.db"):
    db_path = tmp_path / name
    engine = create_engine(
        f"sqlite:///{db_path}", connect_args={"check_same_thread": False}, future=True
    )
    Base.metadata.create_all(engine)
    return db_path, engine, sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True
    )


def _seed_run(SessionFactory, *, with_analysis_for_all: bool = True) -> int:
    now = datetime.now(timezone.utc)
    with SessionFactory() as db:
        v = Video(video_id="tlVid000001", url="https://x", collected_at=now)
        db.add(v)
        db.flush()
        t = Transcript(
            video_id=v.id,
            version_number=1,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            status=TranscriptStatus.AVAILABLE,
            timestamp_available=True,
            raw_content="raw",
            created_at=now,
        )
        db.add(t)
        db.flush()
        seg_ids: list[int] = []
        for i in range(3):
            s = TranscriptSegment(
                transcript_id=t.id,
                segment_index=i,
                start_seconds=60.0 * i,
                end_seconds=60.0 * (i + 1),
                text=f"segment text {i}",
            )
            db.add(s)
            db.flush()
            seg_ids.append(int(s.id))

        run = CommentAlignmentRun(
            transcript_id=t.id,
            transcript_version_snapshot=1,
            video_id_snapshot="tlVid000001",
            selection_mode="auto",
            result_metadata_schema_version="v1",
            status=CommentAlignmentRunStatus.COMPLETED,
            readiness_status="ready",
            semantic_status="ready",
            semantic_ready=True,
            timestamp_ready=True,
            alignment_algorithm_version="align-v1.0",
            preprocessing_version="prep-v1.0",
            embedding_model_name="m",
            embedding_dimensions=8,
            transcript_segment_fingerprint="segfp",
            topic_attribution_status="skipped",
            source_comment_snapshot_fingerprint="srcfp",
            alignment_compatibility_fingerprint="compatfp",
            configuration_snapshot_json="{}",
            created_at=now,
        )
        db.add(run)
        db.flush()

        specs = [
            ("accepted", "matched_semantic", True, 3, SentimentLabel.POSITIVE),
            ("rejected", "unmatched", False, 0, SentimentLabel.NEGATIVE),
            ("no_analysis", "matched_semantic", True, 1, None),
        ]
        for i, (tag, outcome, matched, n_matches, label) in enumerate(specs):
            c = Comment(
                video_id=v.id,
                youtube_comment_id=f"tl_c_{i}",
                original_text=f"comment {tag}",
                processed_text=f"comment {tag}",
                like_count=i,
                collected_at=now,
            )
            db.add(c)
            db.flush()
            if label is not None or with_analysis_for_all:
                if tag != "no_analysis":
                    db.add(
                        CommentAnalysis(
                            comment_id=c.id,
                            is_spam=False,
                            spam_confidence=0.01,
                            sentiment_label=label,
                            sentiment_confidence=0.75,
                        )
                    )
            d = CommentAlignmentDecision(
                alignment_run_id=run.id,
                transcript_id=t.id,
                comment_id=c.id,
                youtube_comment_id_snapshot=f"tl_c_{i}",
                comment_content_hash="h" * 64,
                alignment_compatibility_fingerprint="compatfp",
                spam_status="not_spam",
                outcome_status=outcome,
                is_matched=matched,
                semantic_evaluated=True,
                cache_eligible=True,
                retry_recommended=False,
                expected_match_count=n_matches,
            )
            db.add(d)
            db.flush()
            # Ranks 1..n on distinct segments (decision+segment and decision+rank are
            # both unique). Rank 1 is always the first segment.
            for rank in range(1, n_matches + 1):
                sid = seg_ids[rank - 1]
                db.add(
                    CommentAlignmentSegmentMatch(
                        decision_id=d.id,
                        segment_id=sid,
                        segment_index_snapshot=rank - 1,
                        segment_start_seconds_snapshot=60.0 * (rank - 1),
                        segment_end_seconds_snapshot=60.0 * rank,
                        rank=rank,
                        similarity_score=0.9 / rank,
                        alignment_source="semantic",
                    )
                )
        db.commit()
        return int(run.id)


def test_sentiment_label_stores_lowercase_and_reads_legacy_uppercase_as_enum(tmp_path: Path):
    """Standardized Enum uses values_callable=_enum_values (lowercase on write) while
    remaining backward-compatible with legacy uppercase rows stored in existing SQLite DBs."""
    db_path, engine, SessionFactory = _make_db(tmp_path, "enum_storage.db")
    run_id = _seed_run(SessionFactory)
    engine.dispose()

    raw = sqlite3.connect(db_path)
    stored = [
        r[0]
        for r in raw.execute(
            "SELECT sentiment_label FROM comment_analyses WHERE sentiment_label IS NOT NULL"
        )
    ]
    assert "positive" in stored and "POSITIVE" not in stored

    # Inject a legacy uppercase row directly in SQLite to ensure read compatibility.
    raw.execute(
        "UPDATE comment_analyses SET sentiment_label = 'POSITIVE' WHERE sentiment_label = 'positive'"
    )
    raw.commit()
    raw.close()

    from app.database.alignment_repository import get_timeline_decision_rows

    engine2 = create_engine(f"sqlite:///{db_path}", future=True)
    SF2 = sessionmaker(bind=engine2, future=True)
    with SF2() as db:
        rows = get_timeline_decision_rows(db, alignment_run_id=run_id)
    engine2.dispose()

    labels = [r.sentiment_label for r in rows if r.sentiment_label is not None]
    assert SentimentLabel.POSITIVE in labels
    assert all(normalize_sentiment_label(x) in {"positive", "negative"} for x in labels)


def test_helper_returns_one_row_per_decision_with_only_rank_1(tmp_path: Path):
    db_path, engine, SessionFactory = _make_db(tmp_path, "rank1.db")
    run_id = _seed_run(SessionFactory)

    from app.database.alignment_repository import get_timeline_decision_rows

    with SessionFactory() as db:
        rows = get_timeline_decision_rows(db, alignment_run_id=run_id)
        total_matches = db.query(CommentAlignmentSegmentMatch).count()
    engine.dispose()

    assert len(rows) == 3  # one per decision, not one per match
    assert total_matches > 3  # the fixture really does store rank > 1
    by_outcome = {r.outcome_status: r for r in rows}
    assert by_outcome["unmatched"].segment_id is None
    assert by_outcome["unmatched"].segment_start_seconds_snapshot is None
    accepted = [r for r in rows if r.outcome_status == "matched_semantic"]
    assert all(r.segment_id is not None for r in accepted)
    assert all(r.segment_start_seconds_snapshot == pytest.approx(0.0) for r in accepted)


def test_helper_outer_joins_missing_comment_analysis(tmp_path: Path):
    db_path, engine, SessionFactory = _make_db(tmp_path, "no_analysis.db")
    run_id = _seed_run(SessionFactory)

    from app.database.alignment_repository import get_timeline_decision_rows

    with SessionFactory() as db:
        rows = get_timeline_decision_rows(db, alignment_run_id=run_id)
    engine.dispose()

    missing = [r for r in rows if r.sentiment_label is None]
    assert len(missing) == 1
    positions = segment_positions([_seg(r.segment_id or 1, 0) for r in missing])
    res = build_segment_aggregates(
        missing, positions, mode=TimelineMode.ESTIMATED_RELATIVE, min_sample=1
    )
    assert res.totals.unlabeled_sentiment_count == 1


# ---------------------------------------------------------------------------
# Timestamp-mode bucket cap (Stage 3)
# ---------------------------------------------------------------------------


def test_bucket_cap_widens_bucket_seconds_when_the_count_would_exceed_the_cap():
    params = resolve_bucket_parameters(
        mode=TimelineMode.TIMESTAMP, bucket_seconds=5.0, max_buckets=200
    )
    capped = apply_timestamp_bucket_cap(
        params, timeline_end_seconds=7200.0, max_buckets=200
    )
    assert capped.applied["requested_bucket_seconds"] == 5.0
    assert capped.applied["bucket_seconds"] >= 36.0
    assert math.ceil(7200.0 / capped.applied["bucket_seconds"]) <= 200
    assert any("widened" in w for w in capped.warnings)


def test_bucket_cap_leaves_a_width_within_the_cap_untouched():
    params = resolve_bucket_parameters(
        mode=TimelineMode.TIMESTAMP, bucket_seconds=60.0, max_buckets=200
    )
    capped = apply_timestamp_bucket_cap(
        params, timeline_end_seconds=600.0, max_buckets=200
    )
    assert capped is params
    assert "requested_bucket_seconds" not in capped.applied


def test_bucket_cap_is_a_no_op_in_estimated_mode():
    params = resolve_bucket_parameters(
        mode=TimelineMode.ESTIMATED_RELATIVE, bucket_count=20, max_buckets=200
    )
    assert (
        apply_timestamp_bucket_cap(params, timeline_end_seconds=7200.0, max_buckets=5)
        is params
    )


def test_bucket_cap_is_a_no_op_without_a_time_axis():
    params = resolve_bucket_parameters(
        mode=TimelineMode.TIMESTAMP, bucket_seconds=5.0, max_buckets=200
    )
    assert apply_timestamp_bucket_cap(params, timeline_end_seconds=None, max_buckets=5) is params
    assert apply_timestamp_bucket_cap(params, timeline_end_seconds=0.0, max_buckets=5) is params


@pytest.mark.parametrize(
    "end_seconds,cap", [(1000.0, 3), (7200.0, 200), (3607.0, 7), (99.5, 4), (1.0, 1)]
)
def test_widened_width_never_produces_more_buckets_than_the_cap(end_seconds, cap):
    """Guards the floating-point edge: end/cap can round to cap+1 buckets."""
    params = resolve_bucket_parameters(
        mode=TimelineMode.TIMESTAMP, bucket_seconds=0.001, max_buckets=cap
    )
    capped = apply_timestamp_bucket_cap(
        params, timeline_end_seconds=end_seconds, max_buckets=cap
    )
    width = capped.applied["bucket_seconds"]
    assert math.ceil(end_seconds / width) <= cap


def test_build_timeline_applies_the_cap_end_to_end():
    segments = _timed_segments(3, width=60.0)
    rows = [_row(1, segment_id=100, start=0.0, end=60.0)]
    timeline = build_timeline(
        rows=rows,
        segments=segments,
        timestamp_available=True,
        run=TimelineRunMeta(run_id=1, video_duration_seconds=7200.0),
        bucket_seconds=5.0,
        max_buckets=10,
        min_sample=1,
    )
    assert len(timeline.buckets) <= 10
    assert timeline.parameters.applied["requested_bucket_seconds"] == 5.0
    assert timeline.parameters.applied["bucket_seconds"] == 720.0
    assert any("widened" in w for w in timeline.warnings)


# ---------------------------------------------------------------------------
# Estimated-mode bucket clamp (Stage 5)
# ---------------------------------------------------------------------------


def test_estimated_bucket_count_is_clamped_to_the_placeable_segment_count():
    params = resolve_bucket_parameters(
        mode=TimelineMode.ESTIMATED_RELATIVE, bucket_count=20, max_buckets=200
    )
    clamped = apply_estimated_bucket_clamp(params, placeable_segment_count=8)
    assert clamped.applied["bucket_count"] == 8
    assert clamped.applied["requested_bucket_count"] == 20
    assert any("structurally empty" in w for w in clamped.warnings)


def test_estimated_bucket_clamp_leaves_a_fitting_count_untouched():
    params = resolve_bucket_parameters(
        mode=TimelineMode.ESTIMATED_RELATIVE, bucket_count=8, max_buckets=200
    )
    assert apply_estimated_bucket_clamp(params, placeable_segment_count=8) is params
    assert apply_estimated_bucket_clamp(params, placeable_segment_count=99) is params


def test_estimated_bucket_clamp_is_a_no_op_in_timestamp_mode():
    """Timestamp mode keeps empty buckets: an empty minute is real information."""
    params = resolve_bucket_parameters(
        mode=TimelineMode.TIMESTAMP, bucket_seconds=60.0, max_buckets=200
    )
    assert apply_estimated_bucket_clamp(params, placeable_segment_count=1) is params


def test_estimated_bucket_clamp_is_a_no_op_without_placeable_segments():
    params = resolve_bucket_parameters(
        mode=TimelineMode.ESTIMATED_RELATIVE, bucket_count=20, max_buckets=200
    )
    assert apply_estimated_bucket_clamp(params, placeable_segment_count=0) is params


def test_eight_segment_estimated_timeline_has_no_structurally_empty_bucket():
    """The RmLj4B4xkfY shape: 8 segments, default bucket_count=20."""
    segments = _untimed_segments(8)
    rows = [_row(i + 1, segment_id=100 + i) for i in range(8)]
    timeline = build_timeline(
        rows=rows,
        segments=segments,
        timestamp_available=False,
        run=TimelineRunMeta(run_id=1, run_status="semantic_only_completed"),
        bucket_count=20,
        min_sample=1,
    )
    assert len(timeline.buckets) == 8
    assert timeline.parameters.applied["requested_bucket_count"] == 20
    assert any("structurally empty" in w for w in timeline.warnings)
    # Every bucket now holds at least one segment, so an empty bucket could only mean
    # "no comments landed here", never "no transcript segment exists here".
    assert all(b.segment_ids for b in timeline.buckets)
    assert sum(b.n_comments for b in timeline.buckets) == 8


def test_estimated_clamp_does_not_lose_any_comment():
    segments = _untimed_segments(3)
    rows = [_row(1, segment_id=100), _row(2, segment_id=101), _row(3, segment_id=102)]
    timeline = build_timeline(
        rows=rows,
        segments=segments,
        timestamp_available=False,
        run=TimelineRunMeta(run_id=1),
        bucket_count=50,
        min_sample=1,
    )
    assert len(timeline.buckets) == 3
    assert sum(b.n_comments for b in timeline.buckets) == 3
    assert timeline.totals.aggregated_comments == 3
