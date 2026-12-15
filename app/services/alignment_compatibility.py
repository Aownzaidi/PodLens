"""Module A — Phase 4 Stage 4: Deterministic compatibility & snapshot fingerprinting.

Provides canonical structured JSON SHA-256 serialization (with strict NaN/Inf rejection),
transcript segment timing/identity hashing, source comment snapshot hashing, global alignment
compatibility fingerprinting, and lightweight immutable model-revision resolution.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from app.core.exceptions import CorruptedAlignmentPersistenceError
from app.services.comment_alignment_service import _extract_valid_segment_timings
from app.services.comment_matching import (
    _EVIDENCE_GROUP_MAX_GAP_SECONDS,
    _NEIGHBOR_CONTEXT_MAX_TIMING_GAP_SECONDS,
    AlignmentMatchingConfig,
)
from app.services.embedding_service import (
    EmbeddingService,
    _resolve_hf_cached_commit,
    compute_segment_text_hash,
)

ALIGNMENT_COMPAT_SCHEMA_VERSION = "align-compat-v1"
TRANSCRIPT_SEG_FP_VERSION = "seg-fp-v1"
SOURCE_SNAPSHOT_FP_VERSION = "src-snap-v1"
RESULT_METADATA_SCHEMA_VERSION = "align-meta-v1"

# Audited fixed Stage 3 policy constants included in compatibility hashing
_STAGE3_HOMOGENEITY_COHESION_THRESHOLD = 0.78
_STAGE3_SIMILAR_SEGMENT_COSINE_THRESHOLD = 0.65


def validate_finite_json_value(value: Any, *, path: str = "root") -> Any:
    """Recursively ensure all numerical values in JSON payloads are strictly finite."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CorruptedAlignmentPersistenceError(
                f"Non-finite float value {value!r} encountered at '{path}'."
            )
        return value
    if isinstance(value, (list, tuple)):
        return [
            validate_finite_json_value(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise CorruptedAlignmentPersistenceError(
                    f"JSON object key must be str at '{path}', got {type(k).__name__}."
                )
            out[k] = validate_finite_json_value(v, path=f"{path}.{k}")
        return out
    raise CorruptedAlignmentPersistenceError(
        f"Unsupported non-JSON value type {type(value).__name__!r} at '{path}'."
    )


def canonical_json_dumps(payload: Any) -> str:
    """Serialize validated JSON deterministically with strict NaN/Infinity rejection."""
    checked = validate_finite_json_value(payload)
    return json.dumps(checked, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def canonical_json_sha256(payload: Any) -> str:
    """Compute canonical SHA-256 hex digest over structured JSON with strict finiteness."""
    raw = canonical_json_dumps(payload)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _raw_timing_state_marker(raw_val: object) -> str | None:
    if raw_val is None:
        return None
    if isinstance(raw_val, bool):
        return "invalid_bool"
    try:
        v = float(raw_val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "invalid_non_numeric"
    if not math.isfinite(v):
        return "invalid_non_finite"
    if v < 0.0:
        return "invalid_negative"
    return "finite_non_negative"


def compute_transcript_segment_fingerprint(
    *,
    transcript_id: int,
    transcript_version: int,
    timestamp_available: bool,
    segments: Sequence,
) -> tuple[str, float | None, float | None]:
    """Compute deterministic segment identity, ordering, text, and timing fingerprint.

    Returns ``(fingerprint_hex, coverage_start_seconds, coverage_end_seconds)``.
    Recreated segment IDs, modified text, or modified timing bounds all invalidate
    the resulting hash cleanly. Preserves ``None`` vs ``0.0`` and never fabricates timings.
    """
    ordered = sorted(segments, key=lambda s: (int(s.segment_index), int(s.id)))
    seen_ids: set[int] = set()
    seen_indices: set[int] = set()
    for seg in ordered:
        sid = int(seg.id)
        sidx = int(seg.segment_index)
        if sid in seen_ids:
            raise CorruptedAlignmentPersistenceError(
                f"Duplicate segment_id '{sid}' in transcript '{transcript_id}'."
            )
        if sidx in seen_indices or sidx < 0:
            raise CorruptedAlignmentPersistenceError(
                f"Invalid or duplicate segment_index '{sidx}' in transcript '{transcript_id}'."
            )
        seen_ids.add(sid)
        seen_indices.add(sidx)

    ts_avail = bool(timestamp_available)
    timings_by_seg, cov_start, cov_end, _ = _extract_valid_segment_timings(
        ordered, timestamp_available=ts_avail
    )

    seg_records: list[list[Any]] = []
    for seg in ordered:
        sid = int(seg.id)
        s_valid, e_valid = timings_by_seg.get(sid, (None, None))
        is_valid = bool(ts_avail and s_valid is not None and e_valid is not None)
        timing_state = (
            "valid"
            if is_valid
            else (
                "untimestamped"
                if not ts_avail
                else f"invalid_or_missing:{_raw_timing_state_marker(seg.start_seconds)}/{_raw_timing_state_marker(seg.end_seconds)}"
            )
        )
        seg_records.append(
            [
                sid,
                int(seg.segment_index),
                timing_state,
                float(s_valid) if is_valid and s_valid is not None else None,
                float(e_valid) if is_valid and e_valid is not None else None,
                compute_segment_text_hash(seg.text or ""),
            ]
        )

    payload = {
        "v": TRANSCRIPT_SEG_FP_VERSION,
        "transcript_id": int(transcript_id),
        "transcript_version": int(transcript_version),
        "timestamp_available": ts_avail,
        "coverage_start_seconds": float(cov_start) if cov_start is not None else None,
        "coverage_end_seconds": float(cov_end) if cov_end is not None else None,
        "segments": seg_records,
    }
    return canonical_json_sha256(payload), cov_start, cov_end


def compute_source_comment_snapshot_fingerprint(
    comment_hashes: Sequence[tuple[int, str]],
    *,
    scope: str = "all_video_comments",
) -> str:
    """Compute deterministic fingerprint over sorted ``(comment_id, comment_content_hash)`` pairs."""
    seen: set[int] = set()
    normalized: list[list[Any]] = []
    for cid_raw, chash_raw in sorted(comment_hashes, key=lambda pair: int(pair[0])):
        cid = int(cid_raw)
        if cid in seen:
            raise CorruptedAlignmentPersistenceError(
                f"Duplicate comment_id '{cid}' in source comment snapshot."
            )
        seen.add(cid)
        chash = str(chash_raw or "").strip()
        if not chash:
            raise CorruptedAlignmentPersistenceError(
                f"Missing comment_content_hash for comment '{cid}'."
            )
        normalized.append([cid, chash])

    return canonical_json_sha256(
        {
            "v": SOURCE_SNAPSHOT_FP_VERSION,
            "scope": scope,
            "comments": normalized,
        }
    )


def resolve_immutable_model_revision(
    embedding_service: EmbeddingService,
    *,
    allow_model_load: bool = False,
) -> str | None:
    """Resolve the pinned immutable embedding model revision without unnecessary model loads.

    Checks already-loaded ``_resolved_revision`` first, then local HF cache refs/snapshots.
    Only initializes model weights when ``allow_model_load=True``. Returns ``None`` when
    the immutable revision cannot be verified reliably so callers default to cache miss.
    """
    resolved = getattr(embedding_service, "_resolved_revision", None)
    if resolved and str(resolved).strip():
        return str(resolved).strip()

    try:
        cached = _resolve_hf_cached_commit(
            embedding_service.model_name,
            getattr(embedding_service, "_requested_revision", "main"),
        )
        if cached and str(cached).strip() and getattr(embedding_service, "_loader_override", None) is None:
            return str(cached).strip()
    except Exception:
        cached = None

    if allow_model_load:
        try:
            rev = embedding_service.resolve_revision()
            return str(rev).strip() if rev else None
        except Exception:
            return None

    return None


def compute_alignment_compatibility_fingerprint(
    *,
    transcript_id: int,
    transcript_version: int,
    transcript_segment_fingerprint: str,
    timestamp_available: bool,
    coverage_start_seconds: float | None,
    coverage_end_seconds: float | None,
    video_duration_seconds: float | None,
    max_timestamp_hours: int,
    timestamp_duration_tolerance_seconds: float,
    embedding_model_name: str,
    embedding_model_revision: str | None,
    embedding_dimensions: int,
    embedding_max_seq_length: int,
    embedding_batch_size: int,
    embedding_force_cpu: bool,
    preprocessing_version: str,
    filter_spam: bool,
    matching_config: AlignmentMatchingConfig,
    topic_attribution_status: str,
    topic_attribution_fingerprint: str | None,
) -> str:
    """Compute canonical SHA-256 compatibility key covering all output-affecting alignment inputs.

    Excludes runtime-only settings proven output-invariant (``alignment_similarity_batch_size``,
    ``embedding_local_files_only`` given identical resolved model revision) and excludes
    ``source_comment_snapshot_fingerprint`` so adding a comment does not invalidate unchanged
    cached comments. Includes conservative numerical execution inputs (``embedding_batch_size``,
    ``embedding_force_cpu``, ``embedding_max_seq_length``) so float batching/device differences
    cannot silently reuse threshold-sensitive cache hits.
    """
    if video_duration_seconds is not None:
        if isinstance(video_duration_seconds, bool) or not math.isfinite(float(video_duration_seconds)):
            raise CorruptedAlignmentPersistenceError(
                f"Invalid video_duration_seconds {video_duration_seconds!r} for compatibility hash."
            )
        dur_val: float | None = float(video_duration_seconds)
    else:
        dur_val = None

    payload = {
        "v": ALIGNMENT_COMPAT_SCHEMA_VERSION,
        "transcript": {
            "transcript_id": int(transcript_id),
            "transcript_version": int(transcript_version),
            "transcript_segment_fingerprint": str(transcript_segment_fingerprint),
            "timestamp_available": bool(timestamp_available),
            "coverage_start_seconds": float(coverage_start_seconds) if coverage_start_seconds is not None else None,
            "coverage_end_seconds": float(coverage_end_seconds) if coverage_end_seconds is not None else None,
        },
        "duration": {
            "video_duration_seconds": dur_val,
            "max_timestamp_hours": int(max_timestamp_hours),
            "timestamp_duration_tolerance_seconds": float(timestamp_duration_tolerance_seconds),
        },
        "embedding": {
            "model_name": str(embedding_model_name),
            "model_revision": str(embedding_model_revision) if embedding_model_revision is not None else None,
            "dimensions": int(embedding_dimensions),
            "max_seq_length": int(embedding_max_seq_length),
            "batch_size": int(embedding_batch_size),
            "force_cpu": bool(embedding_force_cpu),
            "segment_preprocessing_policy": "topic_service_preprocess_segment_for_nlp_v1",
        },
        "comment_preprocessing": {
            "preprocessing_version": str(preprocessing_version),
            "filter_spam": bool(filter_spam),
        },
        "matching": {
            "alignment_algorithm_version": matching_config.alignment_algorithm_version,
            "relevance_gate_enabled": bool(matching_config.alignment_relevance_gate_enabled),
            "min_similarity": float(matching_config.alignment_min_similarity),
            "secondary_min_similarity": float(matching_config.alignment_secondary_min_similarity),
            "secondary_ratio_threshold": float(matching_config.alignment_secondary_ratio_threshold),
            "max_matches_per_comment": int(matching_config.alignment_max_matches_per_comment),
            "min_background_margin": float(matching_config.alignment_min_background_margin),
            "ambiguity_margin": float(matching_config.alignment_ambiguity_margin),
            "neighbor_window_weight": float(matching_config.alignment_neighbor_window_weight),
            "explicit_ts_gap_tolerance_seconds": float(
                matching_config.alignment_explicit_ts_gap_tolerance_seconds
            ),
            "explicit_ts_semantic_floor": float(
                matching_config.alignment_explicit_ts_semantic_floor
            ),
            "explicit_ts_disagree_margin": float(
                matching_config.alignment_explicit_ts_disagree_margin
            ),
            # Fixed audited policy constants affecting Stage 3 outputs:
            "homogeneity_cohesion_threshold": _STAGE3_HOMOGENEITY_COHESION_THRESHOLD,
            "similar_segment_cosine_threshold": _STAGE3_SIMILAR_SEGMENT_COSINE_THRESHOLD,
            "neighbor_max_timing_gap_seconds": float(_NEIGHBOR_CONTEXT_MAX_TIMING_GAP_SECONDS),
            "evidence_group_max_gap_seconds": float(_EVIDENCE_GROUP_MAX_GAP_SECONDS),
            "topic_ambiguity_policy": "same_topic_repeated_v1",
            "evidence_group_policy": "local_contiguous_v1",
        },
        "topics": {
            "topic_attribution_status": str(topic_attribution_status),
            "topic_attribution_fingerprint": (
                str(topic_attribution_fingerprint)
                if topic_attribution_fingerprint is not None
                else None
            ),
        },
    }
    return canonical_json_sha256(payload)
