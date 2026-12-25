"""Module A Phase 5 Stage 3: Audience Sentiment Timeline API.

One read-only endpoint, ``GET /api/videos/{video_id}/sentiment-timeline``, that computes
the timeline on read from the persisted Phase 4 alignment results plus the Phase 1-2
sentiment labels. No new tables, no writes, no embedding-model load on either path.

Design points that are easy to get wrong and are therefore pinned by tests:

* ``timeline_available`` is true whenever a clean completed alignment run exists, even
  when ``currentness_status`` is ``processing`` or ``stale``. A stale timeline is still
  the best available answer and the status says so; the field is false only when there
  is no clean run at all.
* With ``verify_currentness=false`` the endpoint cannot detect stale source data, so it
  never returns ``current_verified``. It returns ``current_unverified`` with the reason
  ``source_currentness_not_verified``.
* Neither path loads model weights. The cheap path never touches the embedding service;
  the verifying path calls the Phase 4 helper, which resolves the model revision with
  ``allow_model_load=False``.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.auth import require_approved_user
from app.api.schemas import (
    SentimentTimelineBucketOut,
    SentimentTimelineCountsOut,
    SentimentTimelineMetricsOut,
    SentimentTimelineParametersOut,
    SentimentTimelineResponse,
    SentimentTimelineRunOut,
    SentimentTimelineSegmentOut,
    SentimentTimelineTotalsOut,
)
from app.config import Settings
from app.database import repository
from app.database.alignment_repository import (
    get_latest_alignment_run,
    get_latest_clean_completed_alignment_run,
    get_timeline_decision_rows,
)
from app.database.connection import get_db
from app.models.database_models import CommentAlignmentRun, Transcript
from app.services import sentiment_timeline_service as timeline_service
from app.services.alignment_orchestration_service import (
    _begin_consistent_deferred_read_tx,
    _engine_lock_key_from_session_factory,
)
from app.services.sentiment_timeline_service import (
    BucketAggregate,
    SegmentAggregate,
    SegmentInput,
    SentimentCounts,
    SentimentMetrics,
    SentimentTimeline,
    TimelineRunMeta,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Sentiment Timeline"])


def _counts_out(counts: SentimentCounts) -> SentimentTimelineCountsOut:
    return SentimentTimelineCountsOut(
        positive=counts.positive,
        negative=counts.negative,
        neutral=counts.neutral,
        unlabeled=counts.unlabeled,
        n_scored=counts.n_scored,
        n_total=counts.n_total,
    )


def _metrics_out(metrics: SentimentMetrics) -> SentimentTimelineMetricsOut:
    return SentimentTimelineMetricsOut(
        low_sample=metrics.low_sample,
        percent_positive=metrics.percent_positive,
        percent_negative=metrics.percent_negative,
        percent_neutral=metrics.percent_neutral,
        net_sentiment=metrics.net_sentiment,
        mean_sentiment_confidence=metrics.mean_sentiment_confidence,
    )


def _segment_out(seg: SegmentAggregate) -> SentimentTimelineSegmentOut:
    # confidence_pool is deliberately NOT serialised: it is the raw unmasked pool used
    # to build bucket means, and publishing it would leak low-sample segment confidence
    # that `metrics` masks.
    return SentimentTimelineSegmentOut(
        segment_id=seg.segment_id,
        segment_index=seg.segment_index,
        position_rel_start=seg.position_rel_start,
        position_rel_end=seg.position_rel_end,
        start_seconds=seg.start_seconds,
        end_seconds=seg.end_seconds,
        timing_source=seg.timing_source,
        is_placeable=seg.is_placeable,
        n_comments=seg.n_comments,
        counts=_counts_out(seg.counts),
        metrics=_metrics_out(seg.metrics),
        source_breakdown=dict(seg.source_breakdown),
        reply_count=seg.reply_count,
        like_sum=seg.like_sum,
    )


def _bucket_out(bucket: BucketAggregate) -> SentimentTimelineBucketOut:
    return SentimentTimelineBucketOut(
        bucket_index=bucket.bucket_index,
        bucket_start=bucket.bucket_start,
        bucket_end=bucket.bucket_end,
        segment_ids=list(bucket.segment_ids),
        n_comments=bucket.n_comments,
        counts=_counts_out(bucket.counts),
        metrics=_metrics_out(bucket.metrics),
        source_breakdown=dict(bucket.source_breakdown),
        reply_count=bucket.reply_count,
        like_sum=bucket.like_sum,
        approx_start_seconds=bucket.approx_start_seconds,
        approx_end_seconds=bucket.approx_end_seconds,
    )


def _run_meta_from_run(run: CommentAlignmentRun | None) -> TimelineRunMeta:
    """Project a persisted run onto the service's run metadata.

    Every field comes from the run row, never from live settings, so the response
    describes the run the timeline was actually built from -- including
    ``relevance_gate_enabled``, which is read from the run's configuration snapshot.
    """
    if run is None:
        return TimelineRunMeta()

    from app.api.comment_alignment import _safe_json_loads

    snapshot = _safe_json_loads(run.configuration_snapshot_json, {}) or {}
    gate = snapshot.get("alignment_relevance_gate_enabled")

    counters = {
        "total_comments": int(run.total_comments or 0),
        "eligible_comments": int(run.eligible_comments or 0),
        "matched_comments": int(run.matched_comments or 0),
        "unmatched_comments": int(run.unmatched_comments or 0),
        "excluded_comments": int(run.excluded_comments or 0),
        "failed_comments": int(run.failed_comments or 0),
        "semantic_match_count": int(run.semantic_match_count or 0),
        "timestamp_match_count": int(run.timestamp_match_count or 0),
        "timestamp_only_match_count": int(run.timestamp_only_match_count or 0),
        "conflict_count": int(run.conflict_count or 0),
        "accepted_segment_match_count": int(run.accepted_segment_match_count or 0),
    }
    return TimelineRunMeta(
        run_id=int(run.id),
        run_status=run.status.value,
        transcript_id=int(run.transcript_id),
        transcript_version=int(run.transcript_version_snapshot),
        selection_mode=str(run.selection_mode),
        video_duration_seconds=run.video_duration_seconds,
        relevance_gate_enabled=None if gate is None else bool(gate),
        alignment_compatibility_fingerprint=run.alignment_compatibility_fingerprint,
        alignment_algorithm_version=str(run.alignment_algorithm_version),
        preprocessing_version=str(run.preprocessing_version),
        embedding_model_name=str(run.embedding_model_name),
        embedding_model_revision=run.embedding_model_revision,
        counters=counters,
    )


def _run_out(meta: TimelineRunMeta) -> SentimentTimelineRunOut:
    return SentimentTimelineRunOut(
        run_id=meta.run_id,
        run_status=meta.run_status,
        transcript_id=meta.transcript_id,
        transcript_version=meta.transcript_version,
        selection_mode=meta.selection_mode,
        video_duration_seconds=meta.video_duration_seconds,
        relevance_gate_enabled=meta.relevance_gate_enabled,
        alignment_compatibility_fingerprint=meta.alignment_compatibility_fingerprint,
        alignment_algorithm_version=meta.alignment_algorithm_version,
        preprocessing_version=meta.preprocessing_version,
        embedding_model_name=meta.embedding_model_name,
        embedding_model_revision=meta.embedding_model_revision,
    )


def _timeline_to_response(
    timeline: SentimentTimeline,
    *,
    video_id: str,
    transcript_id: int,
    transcript_version: int,
    selection_mode: str,
    verification_ran: bool,
    include_segments: bool,
) -> SentimentTimelineResponse:
    totals = timeline.totals
    return SentimentTimelineResponse(
        video_id=video_id,
        transcript_id=transcript_id,
        transcript_version=transcript_version,
        selection_mode=selection_mode,
        timeline_mode=timeline.timeline_mode.value,
        timeline_available=timeline.timeline_available,
        currentness_status=timeline.currentness_status,
        currentness_reasons=list(timeline.currentness_reasons),
        verification_ran=verification_ran,
        min_sample=timeline.min_sample,
        position_basis=timeline.position_basis,
        timeline_end_seconds=timeline.timeline_end_seconds,
        approx_times_available=timeline.approx_times_available,
        approx_times_basis=timeline.approx_times_basis,
        parameters=SentimentTimelineParametersOut(
            mode=timeline.parameters.mode.value,
            applied=dict(timeline.parameters.applied),
            ignored=dict(timeline.parameters.ignored),
            warnings=list(timeline.parameters.warnings),
        ),
        buckets=[_bucket_out(b) for b in timeline.buckets],
        # Per-segment detail is opt-in: a 200-segment transcript would otherwise
        # dominate every response even though the buckets are what gets rendered.
        segments=(
            [_segment_out(s) for s in timeline.segments] if include_segments else []
        ),
        include_segments=include_segments,
        totals=SentimentTimelineTotalsOut(
            total_decisions=totals.total_decisions,
            aggregated_comments=totals.aggregated_comments,
            not_aggregated=dict(totals.not_aggregated),
            excluded_breakdown=dict(totals.excluded_breakdown),
            unlabeled_sentiment_count=totals.unlabeled_sentiment_count,
            reply_count=totals.reply_count,
            like_sum=totals.like_sum,
            dropped_no_rank1_match=totals.dropped_no_rank1_match,
            dropped_inconsistent_decision=totals.dropped_inconsistent_decision,
            dropped_unknown_segment_comments=totals.dropped_unknown_segment_comments,
            dropped_unplaceable_comments=totals.dropped_unplaceable_comments,
            dropped_unplaceable_segments=totals.dropped_unplaceable_segments,
            run_counters=dict(totals.run_counters),
        ),
        run=_run_out(timeline.run),
        warnings=list(timeline.warnings),
        reasons=list(timeline.reasons),
    )


def _segment_inputs(db: Session, transcript: Transcript, *, rows=None) -> list[SegmentInput]:
    """Project the current transcript segments onto the service's pure input type.

    Reuses the request's already-loaded segments when it has them, so a timeline
    read does not select the same segment set twice.
    """
    rows = (
        rows.segments_for_transcript(transcript.id)
        if rows is not None
        else repository.get_transcript_segments(db, transcript.id)
    )
    return [
        SegmentInput(
            id=int(seg.id),
            segment_index=int(seg.segment_index),
            text=str(seg.text or ""),
            start_seconds=seg.start_seconds,
            end_seconds=seg.end_seconds,
        )
        for seg in rows
    ]


def _resolve_currentness(
    db: Session,
    *,
    video_pk: int,
    transcript: Transcript,
    clean_run: CommentAlignmentRun | None,
    latest_attempt: CommentAlignmentRun | None,
    lock_key: tuple[str, int],
    settings: Settings,
    verify: bool,
    rows=None,
) -> tuple[str, list[str], bool, bool]:
    """Return ``(base_status, reasons, status_is_evidence_based, full_check_ran)``.

    The cheap path runs only the shared prelude, which needs no extra DB reads and no
    embedding service. A prelude verdict (processing, unavailable, stale from a newer
    failed attempt) is already evidence and must not be downgraded, but it is not the
    full source-data check, so the two flags differ: the first guards the downgrade,
    the second is what the response reports as ``verification_ran``.
    """
    from app.database import repository as _repo
    from app.api.comment_alignment import (
        _compute_currentness_ro,
        currentness_prelude_ro,
    )

    early = currentness_prelude_ro(
        clean_run=clean_run,
        latest_attempt=latest_attempt,
        lock_key=lock_key,
    )
    if early is not None:
        status, reasons = early
        return status, list(reasons), True, False

    if not verify:
        return timeline_service.CURRENTNESS_CURRENT_VERIFIED, [], False, False

    status, reasons = _compute_currentness_ro(
        db,
        video_pk=video_pk,
        transcript=transcript,
        clean_run=clean_run,
        latest_attempt=latest_attempt,
        lock_key=lock_key,
        settings=settings,
        rows=rows,
    )
    return status, list(reasons), True, True


@router.get(
    "/videos/{video_id}/sentiment-timeline",
    response_model=SentimentTimelineResponse,
)
def get_sentiment_timeline(
    video_id: str,
    transcript_id: Optional[int] = Query(default=None, ge=1),
    bucket_seconds: Optional[float] = Query(default=None, ge=5, le=1800),
    bucket_count: Optional[int] = Query(default=None, ge=1, le=200),
    min_sample: Optional[int] = Query(default=None, ge=1, le=100),
    position_basis: str = Query(default=timeline_service.POSITION_BASIS_TEXT_LENGTH),
    verify_currentness: Optional[bool] = Query(default=None),
    include_segments: bool = Query(default=False),
    db: Session = Depends(get_db),
    user=Depends(require_approved_user),
):
    """Audience sentiment timeline for a video, computed on read.

    Query bounds: ``bucket_seconds`` 5-1800 s (below 5 s a bucket is narrower than a
    single transcript segment, so every bucket would hold at most one segment; above
    30 minutes a timeline is a single bar). ``bucket_count`` 1-200 and ``min_sample``
    1-100. ``bucket_count``'s ceiling matches the shipped
    ``sentiment_timeline_max_buckets`` default, so a value inside the bound is still
    clamped further whenever that setting is lowered -- see ``parameters.applied``.

    ``include_segments`` is off by default: per-segment aggregates are the unit the
    buckets are built from, but a long transcript has hundreds of them, so they are
    returned only on request.

    Parameter handling:

    * ``bucket_seconds`` applies in ``timestamp`` mode and ``bucket_count`` in
      ``estimated_relative`` mode. Passing the one that does not match the resolved
      ``timeline_mode`` is **not** an error: it is echoed under
      ``parameters.ignored`` with a warning, and the matching one is applied. Note
      that this tolerance is about *relevance*, not *validity* -- an out-of-range
      value of the ignored parameter is still rejected with 422 by the usual input
      validation, because the server will not accept a value it would never accept
      in the other mode either.
    * In ``timestamp`` mode the bucket count is ``ceil(timeline_end_seconds /
      bucket_seconds)``. When that exceeds ``sentiment_timeline_max_buckets`` the
      width is widened to the smallest one that fits, and both the applied width and
      the requested one appear in ``parameters.applied``.
    * In ``estimated_relative`` mode ``bucket_count`` is clamped to the number of
      placeable transcript segments, because no segment midpoint can land in a bucket
      beyond that -- asking for 20 buckets over an 8-segment transcript would leave 12
      **structurally empty** buckets that a chart would read as "no comments" rather
      than "no transcript segment". ``requested_bucket_count`` records the original.
      ``timestamp`` mode is not clamped: there an empty bucket means "no comments in
      this stretch of the episode", which is real information.
    * ``verify_currentness`` defaults to the configured value (off). When off, the
      response reports ``current_unverified`` rather than ``current_verified``,
      because stale source data cannot be detected without the check. Neither
      setting loads embedding-model weights.
    """
    from app.api.comment_alignment import (
        _ca_error_guard,
        _get_effective_settings,
        _resolve_access_and_transcript_ro,
        _session_factory_for_db,
        _validate_video_id,
    )
    from app.database.alignment_repository import RequestRowCache

    video_id = _validate_video_id(video_id)
    if position_basis not in (
        timeline_service.POSITION_BASIS_TEXT_LENGTH,
        timeline_service.POSITION_BASIS_SEGMENT_INDEX,
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Unsupported position_basis '{position_basis}'. Expected "
                f"'{timeline_service.POSITION_BASIS_TEXT_LENGTH}' or "
                f"'{timeline_service.POSITION_BASIS_SEGMENT_INDEX}'."
            ),
        )

    with _ca_error_guard(video_id):
        settings = _get_effective_settings()
        session_factory = _session_factory_for_db(db)
        _begin_consistent_deferred_read_tx(db)
        video_pk, tx, selection_mode = _resolve_access_and_transcript_ro(
            db, user, video_id, transcript_id=transcript_id
        )
        tx_id = int(tx.id)
        tx_ver = int(tx.version_number)
        lock_key = (_engine_lock_key_from_session_factory(session_factory), tx_id)

        # Segments are needed by _segment_inputs on every timeline read, so loading
        # them for validation too costs nothing extra and saves a second read.
        row_cache = RequestRowCache(
            db, transcript_id=tx_id, video_pk=video_pk, transcript=tx,
            eager_membership=True,
        )
        clean_run = get_latest_clean_completed_alignment_run(db, tx_id, rows=row_cache)
        latest_attempt = get_latest_alignment_run(db, tx_id)

        verify = (
            bool(settings.sentiment_timeline_verify_currentness_default)
            if verify_currentness is None
            else bool(verify_currentness)
        )
        base_status, reasons, status_is_evidence_based, verification_ran = _resolve_currentness(
            db,
            video_pk=video_pk,
            transcript=tx,
            clean_run=clean_run,
            latest_attempt=latest_attempt,
            lock_key=lock_key,
            settings=settings,
            verify=verify,
            rows=row_cache,
        )

        rows = (
            get_timeline_decision_rows(db, alignment_run_id=int(clean_run.id))
            if clean_run is not None
            else []
        )
        segments = _segment_inputs(db, tx, rows=row_cache)
        run_meta = _run_meta_from_run(clean_run)

        timeline = timeline_service.build_timeline(
            rows=rows,
            segments=segments,
            timestamp_available=bool(tx.timestamp_available),
            run=run_meta,
            base_currentness_status=base_status,
            currentness_reasons=reasons,
            verification_ran=status_is_evidence_based,
            min_sample=(
                int(settings.sentiment_timeline_min_sample)
                if min_sample is None
                else int(min_sample)
            ),
            position_basis=position_basis,
            bucket_seconds=bucket_seconds,
            bucket_count=bucket_count,
            default_bucket_seconds=float(
                settings.sentiment_timeline_default_bucket_seconds
            ),
            default_bucket_count=int(settings.sentiment_timeline_default_bucket_count),
            max_buckets=int(settings.sentiment_timeline_max_buckets),
        )

        out = _timeline_to_response(
            timeline,
            video_id=video_id,
            transcript_id=tx_id,
            transcript_version=tx_ver,
            selection_mode=selection_mode,
            verification_ran=verification_ran,
            include_segments=include_segments,
        )
        db.rollback()
        return out
