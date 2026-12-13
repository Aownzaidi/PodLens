"""Module A — Phase 4 Stage 4: Incremental cache planning & persistence integration foundation.

Coordinates deterministic Stage 2 preparation (without upfront comment encoding),
read-only cache planning, delta-only MiniLM encoding & matching, full collection
re-assembly, and short-lived atomic SQLite persistence.

Does NOT implement Stage 5 active job lifecycle, locking, cancellation, or API routes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np
from sqlalchemy.exc import SQLAlchemyError

from app.core.exceptions import AlignmentPersistenceError
from app.database.alignment_repository import (
    AlignmentCachePlan,
    PersistedAlignmentRecord,
    build_alignment_cache_plan,
    get_verified_exact_repeat_run,
    save_comment_alignment_result,
)
from app.models.database_models import AlignmentSource
from app.services.alignment_compatibility import (
    compute_alignment_compatibility_fingerprint,
    compute_source_comment_snapshot_fingerprint,
    compute_transcript_segment_fingerprint,
    resolve_immutable_model_revision,
)
from app.services.comment_alignment_service import (
    CommentAlignmentService,
    PreparedAlignmentInputs,
    PreparedComment,
    PreparedCommentEmbeddings,
    PreparedTranscriptEmbeddings,
    SegmentTimingMetadata,
    _derive_readiness,
    _extract_valid_segment_timings,
    load_transcript_topic_links,
    prepare_comment_embeddings,
    prepare_transcript_embeddings_for_alignment,
)
from app.services.comment_matching import (
    AlignmentMatchingConfig,
    CommentAlignmentItem,
    CommentAlignmentResult,
    TranscriptTopicAttributionMap,
    match_prepared_inputs,
)
from app.services.topic_service import preprocess_segment_for_nlp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IncrementalAlignmentExecutionResult:
    persisted: PersistedAlignmentRecord
    cache_plan: AlignmentCachePlan
    encoded_delta_count: int
    used_full_snapshot_hit: bool


def merge_cached_and_delta_alignment_results(
    *,
    video_id: str,
    transcript_id: int,
    transcript_version: int,
    selection_mode: str,
    embedding_model_name: str,
    embedding_model_revision: str | None,
    matching_config: AlignmentMatchingConfig,
    prepared_comments: Sequence[PreparedComment],
    reused_items_by_comment_id: Mapping[int, CommentAlignmentItem],
    delta_result: CommentAlignmentResult | None,
    topic_attribution_status: str,
    topic_links_fingerprint: str | None,
    has_usable_transcript_text: bool,
    timestamp_available: bool,
    has_timed_coverage: bool,
    extra_warnings: Sequence[str] = (),
) -> CommentAlignmentResult:
    """Merge cached and delta ``CommentAlignmentItem`` objects cleanly preserving snapshot order."""
    if reused_items_by_comment_id and embedding_model_revision is None:
        raise AlignmentPersistenceError(
            "Cannot merge cached alignment decisions when current immutable embedding_model_revision is unresolved."
        )
    delta_by_cid: dict[int, CommentAlignmentItem] = {}
    if delta_result is not None:
        for it in delta_result.items:
            cid = int(it.comment_id)
            if cid in delta_by_cid:
                raise AlignmentPersistenceError(
                    f"Duplicate comment_id '{cid}' returned by delta matching result."
                )
            delta_by_cid[cid] = it

    merged_items: list[CommentAlignmentItem] = []
    seen_cids: set[int] = set()
    for pc in prepared_comments:
        cid = int(pc.comment_id)
        if cid in seen_cids:
            raise AlignmentPersistenceError(f"Duplicate comment_id '{cid}' in source snapshot.")
        seen_cids.add(cid)

        in_reused = cid in reused_items_by_comment_id
        in_delta = cid in delta_by_cid
        if in_reused and in_delta:
            raise AlignmentPersistenceError(
                f"Comment '{cid}' appeared in both cached reuse and delta evaluation."
            )
        if not in_reused and not in_delta:
            raise AlignmentPersistenceError(
                f"Comment '{cid}' missing from merged alignment outcomes."
            )
        merged_items.append(reused_items_by_comment_id[cid] if in_reused else delta_by_cid[cid])

    excluded_count = sum(1 for it in merged_items if it.outcome_status == "excluded")
    failed_count = sum(1 for it in merged_items if it.outcome_status == "failed")
    matched_count = sum(1 for it in merged_items if it.is_matched)
    unmatched_count = sum(
        1 for it in merged_items if it.outcome_status in ("unmatched", "unresolved_conflict")
    )
    eligible_count = len(merged_items) - excluded_count
    semantic_match_count = sum(
        1
        for it in merged_items
        if it.is_matched
        and any(AlignmentSource.SEMANTIC.value in m.supporting_evidence for m in it.accepted_matches)
    )
    timestamp_match_count = sum(
        1
        for it in merged_items
        if it.is_matched
        and any(
            AlignmentSource.EXPLICIT_TIMESTAMP.value in m.supporting_evidence
            for m in it.accepted_matches
        )
    )
    timestamp_only_match_count = sum(
        1
        for it in merged_items
        if it.is_matched
        and all(AlignmentSource.SEMANTIC.value not in m.supporting_evidence for m in it.accepted_matches)
    )
    conflict_count = sum(1 for it in merged_items if it.evidence_conflict)
    total_segment_matches = sum(len(it.accepted_matches) for it in merged_items)

    any_sem_evaluated = any(it.semantic_evaluated for it in merged_items)
    has_sem_failure = (
        failed_count > 0
        or (delta_result is not None and delta_result.semantic_status == "failed")
        or any(
            it.retry_recommended and not it.semantic_evaluated and it.outcome_status == "matched_timestamp_only"
            for it in merged_items
        )
    )
    has_eligible_ts = any(pc.timestamp_eligible for pc in prepared_comments)
    timestamp_ready = bool(timestamp_available and has_timed_coverage and has_eligible_ts)
    semantic_ready = bool(any_sem_evaluated and has_usable_transcript_text and not has_sem_failure)

    if not has_usable_transcript_text:
        semantic_status = "unavailable"
    elif has_sem_failure:
        semantic_status = "failed"
    elif any_sem_evaluated:
        semantic_status = "completed"
    else:
        semantic_status = "no_eligible_comments"

    topic_failed = topic_attribution_status == "lookup_failed"
    is_degraded = bool(
        has_sem_failure
        or topic_failed
        or any(it.retry_recommended for it in merged_items)
        or (delta_result is not None and delta_result.is_degraded)
    )
    retry_recommended = is_degraded
    cache_eligible = bool(not is_degraded and embedding_model_revision is not None)

    if not has_usable_transcript_text and not timestamp_ready:
        status = "unavailable"
    elif len(merged_items) == 0 or (eligible_count == 0 and failed_count == 0):
        status = "no_eligible_comments"
    elif any_sem_evaluated and timestamp_ready:
        status = "completed"
    elif any_sem_evaluated:
        status = "semantic_only_completed"
    elif timestamp_ready or timestamp_match_count > 0:
        status = "partial_timestamp_only" if has_sem_failure else "timestamp_only_completed"
    elif has_sem_failure:
        status = "failed"
    else:
        status = "unavailable"

    if semantic_ready and timestamp_ready:
        readiness_status = "semantic_and_timestamp_ready"
    elif semantic_ready:
        readiness_status = "semantic_only_ready"
    elif timestamp_ready:
        readiness_status = "timestamp_only_ready"
    elif has_sem_failure:
        readiness_status = "comment_embedding_failed"
    elif not has_usable_transcript_text:
        readiness_status = "transcript_embeddings_unavailable"
    else:
        readiness_status = "no_eligible_comments"

    merged_warnings: list[str] = list(extra_warnings)
    if delta_result is not None:
        merged_warnings.extend(delta_result.warnings)
    dedup_warnings = list(dict.fromkeys(merged_warnings))

    return CommentAlignmentResult(
        video_id=video_id,
        transcript_id=transcript_id,
        transcript_version=transcript_version,
        selection_mode=selection_mode,
        embedding_model_name=embedding_model_name,
        embedding_model_revision=embedding_model_revision,
        alignment_algorithm_version=matching_config.alignment_algorithm_version,
        configuration_snapshot=matching_config.to_snapshot(),
        semantic_ready=semantic_ready,
        timestamp_ready=timestamp_ready,
        readiness_status=readiness_status,
        topic_attribution_status=topic_attribution_status,
        total_comments=len(merged_items),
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
        status=status,
        warnings=dedup_warnings,
        items=merged_items,
        topic_links_fingerprint=topic_links_fingerprint,
        semantic_status=semantic_status,
        is_degraded=is_degraded,
        cache_eligible=cache_eligible,
        retry_recommended=retry_recommended,
    )


def align_and_persist_incremental(
    service: CommentAlignmentService,
    video_id: str,
    *,
    transcript_id: int | None = None,
    video_duration_seconds: float | None = None,
    include_topics: bool = True,
    force_reprocess: bool = False,
    persist_on_full_cache_hit: bool = False,
    matching_config: AlignmentMatchingConfig | None = None,
) -> IncrementalAlignmentExecutionResult:
    """Execute Stage 4B cache-aware delta alignment and persist atomically.

    Sequence:
    1. Short read-only DB fetch & Stage 2 text preparation/hashing (zero model encoding).
    2. Resolve lightweight immutable embedding revision & compute compatibility hashes.
    3. Query committed cache plan read-only.
    4. Short-circuit complete identical snapshot hits cleanly unless ``force_reprocess`` or
       ``persist_on_full_cache_hit`` requests a new persisted run.
    5. Encode & match ONLY ``cache_plan.delta_comments`` outside any DB write lock.
    6. Merge reused + delta outcomes, recompute full counters, and atomically persist via
       ``save_comment_alignment_result()`` (SQLite ``BEGIN IMMEDIATE`` + snapshot validation).
    """
    if service._session_factory is None:
        raise AlignmentPersistenceError(
            "align_and_persist_incremental requires a service.session_factory for short-lived sessions."
        )

    started_at = datetime.now(timezone.utc)
    cfg = matching_config or service.matching_config
    emb_svc = service.embedding_service
    emb_max_seq = int(getattr(emb_svc, "_max_seq_length", 256))
    emb_batch = int(getattr(emb_svc, "_batch_size", 32))
    emb_force_cpu = bool(getattr(emb_svc, "_force_cpu", True))

    # Step 1 & 2: Read-only prep + topic loading + cache plan (no write lock held!)
    ro_db = service._session_factory()
    try:
        (
            _video,
            transcript,
            selection_mode,
            raw_segments,
            prepared_comments,
            cov_start,
            cov_end,
            valid_duration,
            prep_warnings,
        ) = service.prepare_comments_for_alignment_only(
            ro_db,
            video_id=video_id,
            transcript_id=transcript_id,
            video_duration_seconds=video_duration_seconds,
            matching_config=cfg,
        )

        if include_topics:
            try:
                topic_map = load_transcript_topic_links(ro_db, transcript.id)
            except SQLAlchemyError as exc:
                logger.warning("Topic lookup failed during Stage 4B cache planning: %s", exc)
                topic_map = TranscriptTopicAttributionMap(
                    transcript_id=transcript.id,
                    topics_by_segment_id={},
                    status="lookup_failed",
                    warnings=[
                        f"Topic attribution lookup failed ({exc}); matched without topic attribution."
                    ],
                )
        else:
            topic_map = None

        topic_status = topic_map.status if topic_map is not None else "skipped"
        topic_fp = topic_map.fingerprint if topic_map is not None else None

        ts_available = bool(transcript.timestamp_available)
        seg_fp, fp_cov_start, fp_cov_end = compute_transcript_segment_fingerprint(
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            timestamp_available=ts_available,
            segments=raw_segments,
        )
        src_fp = compute_source_comment_snapshot_fingerprint(
            [(pc.comment_id, pc.comment_content_hash) for pc in prepared_comments]
        )

        resolved_rev = resolve_immutable_model_revision(emb_svc, allow_model_load=False)
        compat_fp: str | None = None
        if resolved_rev is not None:
            compat_fp = compute_alignment_compatibility_fingerprint(
                transcript_id=transcript.id,
                transcript_version=transcript.version_number,
                transcript_segment_fingerprint=seg_fp,
                timestamp_available=ts_available,
                coverage_start_seconds=fp_cov_start,
                coverage_end_seconds=fp_cov_end,
                video_duration_seconds=valid_duration,
                max_timestamp_hours=service._max_timestamp_hours,
                timestamp_duration_tolerance_seconds=service._duration_tolerance_seconds,
                embedding_model_name=emb_svc.model_name,
                embedding_model_revision=resolved_rev,
                embedding_dimensions=emb_svc.expected_dim,
                embedding_max_seq_length=emb_max_seq,
                embedding_batch_size=emb_batch,
                embedding_force_cpu=emb_force_cpu,
                preprocessing_version=service._preprocessing_version,
                filter_spam=service._filter_spam,
                matching_config=cfg,
                topic_attribution_status=topic_status,
                topic_attribution_fingerprint=topic_fp,
            )

        # Short-circuit exact compatible repeat BEFORE per-comment chunk planning when safe
        if (
            not force_reprocess
            and not persist_on_full_cache_hit
            and compat_fp is not None
        ):
            exact_hit = get_verified_exact_repeat_run(
                ro_db,
                transcript_id=transcript.id,
                transcript_version=transcript.version_number,
                video_id=video_id,
                selection_mode=selection_mode,
                alignment_compatibility_fingerprint=compat_fp,
                source_comment_snapshot_fingerprint=src_fp,
                prepared_comments=prepared_comments,
            )
            if exact_hit is not None:
                existing_run, reconstructed = exact_hit
                fast_plan = AlignmentCachePlan(
                    transcript_id=int(transcript.id),
                    alignment_compatibility_fingerprint=compat_fp,
                    force_reprocess=False,
                    reused_items_by_comment_id={
                        int(it.comment_id): it for it in reconstructed.items
                    },
                    compatible_reusable_count=len(prepared_comments),
                )
                record = PersistedAlignmentRecord(
                    run_id=int(existing_run.id),
                    transcript_id=int(existing_run.transcript_id),
                    transcript_version=int(existing_run.transcript_version_snapshot),
                    video_id=str(existing_run.video_id_snapshot),
                    status=existing_run.status.value,
                    is_degraded=bool(existing_run.is_degraded),
                    cache_eligible=bool(existing_run.cache_eligible),
                    retry_recommended=bool(existing_run.retry_recommended),
                    force_reprocess=bool(existing_run.force_reprocess),
                    alignment_compatibility_fingerprint=str(
                        existing_run.alignment_compatibility_fingerprint
                    ),
                    transcript_segment_fingerprint=str(
                        existing_run.transcript_segment_fingerprint
                    ),
                    source_comment_snapshot_fingerprint=str(
                        existing_run.source_comment_snapshot_fingerprint
                    ),
                    topic_attribution_status=str(existing_run.topic_attribution_status),
                    topic_attribution_fingerprint=existing_run.topic_attribution_fingerprint,
                    reused_comment_count=len(prepared_comments),
                    newly_processed_comment_count=0,
                    total_comments=int(existing_run.total_comments),
                    matched_comments=int(existing_run.matched_comments),
                    accepted_segment_match_count=int(existing_run.accepted_segment_match_count),
                    result=reconstructed,
                )
                return IncrementalAlignmentExecutionResult(
                    persisted=record,
                    cache_plan=fast_plan,
                    encoded_delta_count=0,
                    used_full_snapshot_hit=True,
                )

        cache_plan = build_alignment_cache_plan(
            ro_db,
            transcript_id=transcript.id,
            prepared_comments=prepared_comments,
            alignment_compatibility_fingerprint=compat_fp,
            force_reprocess=force_reprocess,
        )
    finally:
        ro_db.close()

    # Step 3: If unresolved revision blocked initial cache plan, try resolving via model load
    if resolved_rev is None:
        resolved_rev = resolve_immutable_model_revision(emb_svc, allow_model_load=True)
        compat_fp = compute_alignment_compatibility_fingerprint(
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            transcript_segment_fingerprint=seg_fp,
            timestamp_available=ts_available,
            coverage_start_seconds=fp_cov_start,
            coverage_end_seconds=fp_cov_end,
            video_duration_seconds=valid_duration,
            max_timestamp_hours=service._max_timestamp_hours,
            timestamp_duration_tolerance_seconds=service._duration_tolerance_seconds,
            embedding_model_name=emb_svc.model_name,
            embedding_model_revision=resolved_rev,
            embedding_dimensions=emb_svc.expected_dim,
            embedding_max_seq_length=emb_max_seq,
            embedding_batch_size=emb_batch,
            embedding_force_cpu=emb_force_cpu,
            preprocessing_version=service._preprocessing_version,
            filter_spam=service._filter_spam,
            matching_config=cfg,
            topic_attribution_status=topic_status,
            topic_attribution_fingerprint=topic_fp,
        )
        if resolved_rev is not None and not force_reprocess:
            plan_db = service._session_factory()
            try:
                if not persist_on_full_cache_hit:
                    exact_hit = get_verified_exact_repeat_run(
                        plan_db,
                        transcript_id=transcript.id,
                        transcript_version=transcript.version_number,
                        video_id=video_id,
                        selection_mode=selection_mode,
                        alignment_compatibility_fingerprint=compat_fp,
                        source_comment_snapshot_fingerprint=src_fp,
                        prepared_comments=prepared_comments,
                    )
                    if exact_hit is not None:
                        existing_run, reconstructed = exact_hit
                        fast_plan = AlignmentCachePlan(
                            transcript_id=int(transcript.id),
                            alignment_compatibility_fingerprint=compat_fp,
                            force_reprocess=False,
                            reused_items_by_comment_id={
                                int(it.comment_id): it for it in reconstructed.items
                            },
                            compatible_reusable_count=len(prepared_comments),
                        )
                        record = PersistedAlignmentRecord(
                            run_id=int(existing_run.id),
                            transcript_id=int(existing_run.transcript_id),
                            transcript_version=int(existing_run.transcript_version_snapshot),
                            video_id=str(existing_run.video_id_snapshot),
                            status=existing_run.status.value,
                            is_degraded=bool(existing_run.is_degraded),
                            cache_eligible=bool(existing_run.cache_eligible),
                            retry_recommended=bool(existing_run.retry_recommended),
                            force_reprocess=bool(existing_run.force_reprocess),
                            alignment_compatibility_fingerprint=str(
                                existing_run.alignment_compatibility_fingerprint
                            ),
                            transcript_segment_fingerprint=str(
                                existing_run.transcript_segment_fingerprint
                            ),
                            source_comment_snapshot_fingerprint=str(
                                existing_run.source_comment_snapshot_fingerprint
                            ),
                            topic_attribution_status=str(existing_run.topic_attribution_status),
                            topic_attribution_fingerprint=existing_run.topic_attribution_fingerprint,
                            reused_comment_count=len(prepared_comments),
                            newly_processed_comment_count=0,
                            total_comments=int(existing_run.total_comments),
                            matched_comments=int(existing_run.matched_comments),
                            accepted_segment_match_count=int(
                                existing_run.accepted_segment_match_count
                            ),
                            result=reconstructed,
                        )
                        return IncrementalAlignmentExecutionResult(
                            persisted=record,
                            cache_plan=fast_plan,
                            encoded_delta_count=0,
                            used_full_snapshot_hit=True,
                        )
                cache_plan = build_alignment_cache_plan(
                    plan_db,
                    transcript_id=transcript.id,
                    prepared_comments=prepared_comments,
                    alignment_compatibility_fingerprint=compat_fp,
                    force_reprocess=force_reprocess,
                )
            finally:
                plan_db.close()

    assert compat_fp is not None
    usable_segs = [s for s in raw_segments if preprocess_segment_for_nlp(s.text)]
    has_usable_transcript_text = len(usable_segs) > 0

    def _compute_compat_fp(rev: str | None) -> str:
        return compute_alignment_compatibility_fingerprint(
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            transcript_segment_fingerprint=seg_fp,
            timestamp_available=ts_available,
            coverage_start_seconds=fp_cov_start,
            coverage_end_seconds=fp_cov_end,
            video_duration_seconds=valid_duration,
            max_timestamp_hours=service._max_timestamp_hours,
            timestamp_duration_tolerance_seconds=service._duration_tolerance_seconds,
            embedding_model_name=emb_svc.model_name,
            embedding_model_revision=rev,
            embedding_dimensions=emb_svc.expected_dim,
            embedding_max_seq_length=emb_max_seq,
            embedding_batch_size=emb_batch,
            embedding_force_cpu=emb_force_cpu,
            preprocessing_version=service._preprocessing_version,
            filter_spam=service._filter_spam,
            matching_config=cfg,
            topic_attribution_status=topic_status,
            topic_attribution_fingerprint=topic_fp,
        )

    def _run_delta_subset(
        delta_subset: Sequence[PreparedComment],
    ) -> tuple[CommentAlignmentResult | None, int, list[str]]:
        if not delta_subset:
            return None, 0, []
        subset_needs_sem = any(pc.semantic_eligible and pc.semantic_text for pc in delta_subset)
        run_warnings: list[str] = []
        encoded_cnt = 0
        if subset_needs_sem:
            t_db = service._session_factory()
            try:
                t_emb = prepare_transcript_embeddings_for_alignment(
                    t_db,
                    transcript.id,
                    embedding_service=emb_svc,
                    enforce_clean_session=True,
                )
                if t_db.is_active:
                    t_db.commit()
                else:
                    t_db.rollback()
            except Exception:
                t_db.rollback()
                raise
            finally:
                t_db.close()
            c_emb = prepare_comment_embeddings(delta_subset, embedding_service=emb_svc)
            encoded_cnt = int(c_emb.encoded_count)
        else:
            timings_by_seg, _, _, _ = _extract_valid_segment_timings(
                raw_segments, timestamp_available=ts_available
            )
            seg_timings = [
                SegmentTimingMetadata(
                    segment_id=int(s.id),
                    segment_index=int(s.segment_index),
                    start_seconds=timings_by_seg[s.id][0],
                    end_seconds=timings_by_seg[s.id][1],
                    timing_valid=bool(
                        ts_available
                        and timings_by_seg[s.id][0] is not None
                        and timings_by_seg[s.id][1] is not None
                    ),
                )
                for s in raw_segments
            ]
            t_emb = PreparedTranscriptEmbeddings(
                transcript_id=transcript.id,
                transcript_version=transcript.version_number,
                segment_ids=[],
                segment_indices=[],
                segment_start_seconds=[],
                segment_end_seconds=[],
                embeddings=np.empty((0, emb_svc.expected_dim), dtype=np.float32),
                total_segments=len(raw_segments),
                usable_segments=len(usable_segs),
                cached_count=0,
                newly_embedded_count=0,
                embedding_model_name=emb_svc.model_name,
                embedding_model_revision=resolved_rev,
                embedding_dim=emb_svc.expected_dim,
                timestamp_available=ts_available,
                coverage_start_seconds=fp_cov_start,
                coverage_end_seconds=fp_cov_end,
                status="reused_cached" if has_usable_transcript_text else "unavailable",
                segment_timings=seg_timings,
            )
            c_emb = PreparedCommentEmbeddings(
                prepared_comments=list(delta_subset),
                encoded_comment_ids=[],
                failed_comment_ids=[],
                embeddings=np.empty((0, emb_svc.expected_dim), dtype=np.float32),
                embedding_model_name=emb_svc.model_name,
                embedding_model_revision=resolved_rev,
                embedding_dim=emb_svc.expected_dim,
                eligible_count=0,
                encoded_count=0,
                excluded_count=len(delta_subset),
                unknown_spam_count=sum(1 for pc in delta_subset if pc.spam_status == "unknown"),
                timestamp_eligible_count=sum(1 for pc in delta_subset if pc.timestamp_eligible),
                status="no_eligible_comments",
            )

        sem_ready, ts_ready, read_status, compat_err = _derive_readiness(c_emb, t_emb)
        if compat_err:
            run_warnings.append(compat_err)
        delta_prep = PreparedAlignmentInputs(
            video_id=video_id,
            transcript_id=transcript.id,
            transcript_version=transcript.version_number,
            selection_mode=selection_mode,
            comment_embeddings=c_emb,
            transcript_embeddings=t_emb,
            unknown_spam_count=c_emb.unknown_spam_count,
            warnings=list(dict.fromkeys([*t_emb.warnings, *c_emb.warnings])),
            ready_for_matching=sem_ready,
            semantic_ready=sem_ready,
            timestamp_ready=ts_ready,
            readiness_status=read_status,
            video_duration_seconds=valid_duration,
        )
        res = match_prepared_inputs(delta_prep, topic_links=topic_map, config=cfg)
        return res, encoded_cnt, run_warnings

    # Step 4: Prepare & match ONLY delta_comments (zero encoding if empty or ts-only!)
    extra_warnings = list(prep_warnings)
    if topic_map is not None:
        extra_warnings.extend(topic_map.warnings)

    delta_result, encoded_delta_count, delta_warnings = _run_delta_subset(cache_plan.delta_comments)
    extra_warnings.extend(delta_warnings)

    # Guard against post-load model revision changes invalidating earlier cached items:
    effective_rev = (
        getattr(emb_svc, "_resolved_revision", None)
        or (
            delta_result.embedding_model_revision
            if delta_result is not None and delta_result.embedding_model_revision is not None
            else None
        )
        or resolved_rev
    )
    if effective_rev != resolved_rev:
        new_compat_fp = _compute_compat_fp(effective_rev) if effective_rev is not None else None
        if cache_plan.reused_items_by_comment_id:
            rebuild_db = service._session_factory()
            try:
                rebuilt_plan = build_alignment_cache_plan(
                    rebuild_db,
                    transcript_id=transcript.id,
                    prepared_comments=prepared_comments,
                    alignment_compatibility_fingerprint=new_compat_fp,
                    force_reprocess=force_reprocess,
                )
            finally:
                rebuild_db.close()
            cache_plan = rebuilt_plan
            delta_result, extra_encoded, rebuilt_warnings = _run_delta_subset(
                cache_plan.delta_comments
            )
            encoded_delta_count += extra_encoded
            extra_warnings.extend(rebuilt_warnings)
            if delta_result is not None and delta_result.embedding_model_revision is not None:
                effective_rev = delta_result.embedding_model_revision
                new_compat_fp = _compute_compat_fp(effective_rev)
        resolved_rev = effective_rev
        compat_fp = new_compat_fp if new_compat_fp is not None else _compute_compat_fp(effective_rev)

    merged_result = merge_cached_and_delta_alignment_results(
        video_id=video_id,
        transcript_id=transcript.id,
        transcript_version=transcript.version_number,
        selection_mode=selection_mode,
        embedding_model_name=emb_svc.model_name,
        embedding_model_revision=effective_rev,
        matching_config=cfg,
        prepared_comments=prepared_comments,
        reused_items_by_comment_id=cache_plan.reused_items_by_comment_id,
        delta_result=delta_result,
        topic_attribution_status=topic_status,
        topic_links_fingerprint=topic_fp,
        has_usable_transcript_text=has_usable_transcript_text,
        timestamp_available=ts_available,
        has_timed_coverage=(fp_cov_start is not None and fp_cov_end is not None),
        extra_warnings=extra_warnings,
    )

    persisted = save_comment_alignment_result(
        merged_result,
        transcript_segment_fingerprint=seg_fp,
        source_comment_snapshot_fingerprint=src_fp,
        alignment_compatibility_fingerprint=compat_fp,
        preprocessing_version=service._preprocessing_version,
        embedding_dimensions=emb_svc.expected_dim,
        embedding_batch_size=emb_batch,
        embedding_max_seq_length=emb_max_seq,
        embedding_force_cpu=emb_force_cpu,
        filter_spam=service._filter_spam,
        max_timestamp_hours=service._max_timestamp_hours,
        timestamp_duration_tolerance_seconds=service._duration_tolerance_seconds,
        video_duration_seconds=valid_duration,
        force_reprocess=force_reprocess,
        reused_decision_ids_by_comment_id=cache_plan.reused_source_decision_ids_by_comment_id,
        started_at=started_at,
        session_factory=service._session_factory,
    )
    return IncrementalAlignmentExecutionResult(
        persisted=persisted,
        cache_plan=cache_plan,
        encoded_delta_count=encoded_delta_count,
        used_full_snapshot_hit=False,
    )
