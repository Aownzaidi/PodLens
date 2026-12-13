"""Module A — Phase 4 Stage 3 focused unit tests: pure numerical cosine similarity,
ranking, rejection, ambiguity, multi-segment selection, neighbor context, timestamp
interval/gap resolution, evidence reconciliation, and topic attribution.

Covers Stage 3 test scenarios A–H deterministically offline without loading real
transformer models or mutating any database.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.models.database_models import AlignmentSource
from app.services.comment_alignment_service import (
    ParsedTimestampRef,
    PreparedAlignmentInputs,
    PreparedComment,
    PreparedCommentEmbeddings,
    PreparedTranscriptEmbeddings,
    SegmentTimingMetadata,
    parse_comment_timestamps,
    prepare_comment_for_alignment,
)
from app.services.comment_matching import (
    AlignmentInputValidationError,
    AlignmentMatchingConfig,
    CommentAlignmentResult,
    TopicAttributionRef,
    TranscriptTopicAttributionMap,
    build_neighbor_context_vectors,
    iter_batched_cosine_similarity,
    match_prepared_inputs,
)


def _unit_vec(dim: int, weights: dict[int, float], *, scale: float = 1.0) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for idx, val in weights.items():
        v[idx] = float(val)
    norm = float(np.linalg.norm(v))
    assert norm > 0.0
    v = (v / norm).astype(np.float32) * float(scale)
    return v.astype(np.float32)


def _norm_combo(dim: int, pairs: list[tuple[int, float]]) -> np.ndarray:
    return _unit_vec(dim, {idx: w for idx, w in pairs})


def _make_pc(
    cid: int,
    original_text: str = "Informative discussion about retrieval.",
    *,
    semantic_text: str | None = None,
    spam_status: str = "not_spam",
    is_generic: bool = False,
    semantic_eligible: bool = True,
    timestamp_available: bool = True,
    video_duration_seconds: float | None = 600.0,
    coverage_start: float | None = 0.0,
    coverage_end: float | None = 300.0,
    exclusion_reason: str | None = None,
    parsed_timestamps: list[ParsedTimestampRef] | None = None,
    usable_timestamps: list[ParsedTimestampRef] | None = None,
    timestamp_eligible: bool | None = None,
) -> PreparedComment:
    if parsed_timestamps is None:
        parsed_timestamps = parse_comment_timestamps(
            original_text,
            timestamp_available=timestamp_available,
            video_duration_seconds=video_duration_seconds,
            transcript_coverage_start=coverage_start,
            transcript_coverage_end=coverage_end,
        )
    if usable_timestamps is None:
        usable_timestamps = [t for t in parsed_timestamps if t.usable_for_alignment]
    ts_elig = (
        bool(usable_timestamps) and spam_status != "spam"
        if timestamp_eligible is None
        else timestamp_eligible
    )
    sem_txt = original_text if semantic_text is None else semantic_text
    if not semantic_eligible:
        sem_txt = ""
    return PreparedComment(
        comment_id=cid,
        youtube_comment_id=f"yt-{cid}",
        is_reply=False,
        parent_youtube_comment_id=None,
        original_text=original_text,
        processed_text=original_text,
        semantic_text=sem_txt,
        spam_status=spam_status,
        is_generic=is_generic,
        semantic_eligible=semantic_eligible,
        timestamp_eligible=ts_elig,
        parsed_timestamps=parsed_timestamps,
        usable_timestamps=usable_timestamps,
        exclusion_reason=exclusion_reason,
        warnings=[],
        comment_content_hash=f"hash-{cid}",
    )


def _make_prepared_inputs(
    *,
    comments: list[PreparedComment],
    encoded_ids: list[int] | None = None,
    failed_ids: list[int] | None = None,
    comment_matrix: np.ndarray | None = None,
    segment_specs: list[tuple[int, int, float | None, float | None]] | None = None,
    segment_matrix: np.ndarray | None = None,
    segment_timings: list[SegmentTimingMetadata] | None = None,
    dim: int = 8,
    comment_status: str = "completed",
    transcript_status: str = "reused_cached",
    comment_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    transcript_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    comment_revision: str | None = "rev-pinned-1",
    transcript_revision: str | None = "rev-pinned-1",
    timestamp_available: bool = True,
    coverage_start: float | None = 0.0,
    coverage_end: float | None = 300.0,
    video_duration_seconds: float | None = 600.0,
    semantic_ready: bool | None = None,
    timestamp_ready: bool | None = None,
    transcript_id: int = 10,
    embedded_transcript_id: int | None = None,
) -> PreparedAlignmentInputs:
    if segment_specs is None:
        segment_specs = [
            (101, 0, 0.0, 20.0),
            (102, 1, 20.0, 40.0),
            (103, 2, 40.0, 60.0),
            (104, 3, 60.0, 80.0),
        ]
    if encoded_ids is None:
        encoded_ids = [c.comment_id for c in comments if c.semantic_eligible and c.comment_id not in (failed_ids or [])]
    if comment_matrix is None:
        comment_matrix = (
            np.vstack([_unit_vec(dim, {0: 1.0}) for _ in encoded_ids]).astype(np.float32)
            if encoded_ids
            else np.empty((0, dim), dtype=np.float32)
        )
    if segment_matrix is None:
        segment_matrix = (
            np.vstack([_unit_vec(dim, {i % dim: 1.0}) for i in range(len(segment_specs))]).astype(np.float32)
            if segment_specs
            else np.empty((0, dim), dtype=np.float32)
        )
    if segment_timings is None:
        segment_timings = [
            SegmentTimingMetadata(
                segment_id=sid,
                segment_index=sidx,
                start_seconds=s0,
                end_seconds=s1,
                timing_valid=bool(timestamp_available and s0 is not None and s1 is not None),
            )
            for sid, sidx, s0, s1 in segment_specs
        ]

    c_emb = PreparedCommentEmbeddings(
        prepared_comments=comments,
        encoded_comment_ids=encoded_ids,
        failed_comment_ids=failed_ids or [],
        embeddings=comment_matrix,
        embedding_model_name=comment_model_name,
        embedding_model_revision=comment_revision,
        embedding_dim=dim,
        eligible_count=sum(1 for c in comments if c.semantic_eligible),
        encoded_count=len(encoded_ids),
        excluded_count=sum(1 for c in comments if not c.semantic_eligible),
        unknown_spam_count=sum(1 for c in comments if c.spam_status == "unknown"),
        timestamp_eligible_count=sum(1 for c in comments if c.timestamp_eligible),
        status=comment_status,
    )
    t_emb = PreparedTranscriptEmbeddings(
        transcript_id=embedded_transcript_id if embedded_transcript_id is not None else transcript_id,
        transcript_version=1,
        segment_ids=[s[0] for s in segment_specs] if transcript_status in ("reused_cached", "newly_generated") else [],
        segment_indices=[s[1] for s in segment_specs] if transcript_status in ("reused_cached", "newly_generated") else [],
        segment_start_seconds=[s[2] for s in segment_specs] if transcript_status in ("reused_cached", "newly_generated") else [],
        segment_end_seconds=[s[3] for s in segment_specs] if transcript_status in ("reused_cached", "newly_generated") else [],
        embeddings=segment_matrix if transcript_status in ("reused_cached", "newly_generated") else np.empty((0, dim), dtype=np.float32),
        total_segments=len(segment_specs),
        usable_segments=len(segment_specs) if transcript_status in ("reused_cached", "newly_generated") else 0,
        cached_count=len(segment_specs) if transcript_status == "reused_cached" else 0,
        newly_embedded_count=len(segment_specs) if transcript_status == "newly_generated" else 0,
        embedding_model_name=transcript_model_name,
        embedding_model_revision=transcript_revision,
        embedding_dim=dim,
        timestamp_available=timestamp_available,
        coverage_start_seconds=coverage_start,
        coverage_end_seconds=coverage_end,
        status=transcript_status,
        segment_timings=segment_timings,
    )

    if semantic_ready is None:
        semantic_ready = (
            comment_status == "completed"
            and len(encoded_ids) > 0
            and transcript_status in ("reused_cached", "newly_generated")
            and len(t_emb.segment_ids) > 0
        )
    if timestamp_ready is None:
        timestamp_ready = bool(
            timestamp_available
            and coverage_start is not None
            and coverage_end is not None
            and any(c.timestamp_eligible for c in comments)
        )

    readiness_status = (
        "semantic_and_timestamp_ready"
        if semantic_ready and timestamp_ready
        else ("semantic_only_ready" if semantic_ready else ("timestamp_only_ready" if timestamp_ready else "no_eligible_comments"))
    )
    return PreparedAlignmentInputs(
        video_id="vid_stage3_01",
        transcript_id=transcript_id,
        transcript_version=1,
        selection_mode="automatic",
        comment_embeddings=c_emb,
        transcript_embeddings=t_emb,
        unknown_spam_count=c_emb.unknown_spam_count,
        ready_for_matching=semantic_ready,
        semantic_ready=semantic_ready,
        timestamp_ready=timestamp_ready,
        readiness_status=readiness_status,
        video_duration_seconds=video_duration_seconds,
    )


def _assert_accounting(res: CommentAlignmentResult) -> None:
    assert res.total_comments == len(res.items)
    assert res.total_comments == (
        res.excluded_comments
        + res.failed_comments
        + res.unmatched_comments
        + res.matched_comments
    )
    assert res.eligible_comments == res.total_comments - res.excluded_comments
    assert res.timestamp_only_match_count <= res.timestamp_match_count <= res.matched_comments
    assert res.semantic_match_count <= res.matched_comments
    assert res.total_accepted_segment_matches == sum(len(i.accepted_matches) for i in res.items)
    assert res.conflict_count == sum(1 for i in res.items if i.evidence_conflict)


# ---------------------------------------------------------------------------
# Configuration Validation (Scenario 93)
# ---------------------------------------------------------------------------


def test_stage3_configuration_defaults_overrides_and_validation(monkeypatch):
    s = Settings(_env_file=None)
    assert s.alignment_algorithm_version == "align-v1.0"
    assert s.alignment_min_similarity == pytest.approx(0.38)
    assert s.alignment_secondary_min_similarity == pytest.approx(0.35)
    assert s.alignment_secondary_ratio_threshold == pytest.approx(0.85)
    assert s.alignment_max_matches_per_comment == 3
    assert s.alignment_min_background_margin == pytest.approx(0.08)
    assert s.alignment_ambiguity_margin == pytest.approx(0.03)
    assert s.alignment_neighbor_window_weight == pytest.approx(0.0)
    assert s.alignment_explicit_ts_gap_tolerance_seconds == pytest.approx(10.0)
    assert s.alignment_explicit_ts_semantic_floor == pytest.approx(0.15)
    assert s.alignment_explicit_ts_disagree_margin == pytest.approx(0.25)
    assert s.alignment_similarity_batch_size == 64

    monkeypatch.setenv("ALIGNMENT_MIN_SIMILARITY", "0.45")
    monkeypatch.setenv("ALIGNMENT_SECONDARY_MIN_SIMILARITY", "0.40")
    monkeypatch.setenv("ALIGNMENT_SIMILARITY_BATCH_SIZE", "32")
    monkeypatch.setenv("ALIGNMENT_MAX_MATCHES_PER_COMMENT", "4")
    s_ov = Settings(_env_file=None)
    assert s_ov.alignment_min_similarity == pytest.approx(0.45)
    assert s_ov.alignment_secondary_min_similarity == pytest.approx(0.40)
    assert s_ov.alignment_similarity_batch_size == 32
    assert s_ov.alignment_max_matches_per_comment == 4

    with pytest.raises(ValueError, match="alignment_min_similarity"):
        Settings(_env_file=None, alignment_min_similarity=float("nan"))
    with pytest.raises(ValueError, match="alignment_min_similarity"):
        Settings(_env_file=None, alignment_min_similarity=float("inf"))
    with pytest.raises(ValueError, match="alignment_min_similarity"):
        Settings(_env_file=None, alignment_min_similarity=0.0)
    with pytest.raises(ValueError, match="alignment_secondary_min_similarity"):
        Settings(
            _env_file=None,
            alignment_min_similarity=0.40,
            alignment_secondary_min_similarity=0.45,
        )
    with pytest.raises(ValueError, match="alignment_secondary_ratio_threshold"):
        Settings(_env_file=None, alignment_secondary_ratio_threshold=1.2)
    with pytest.raises(ValueError, match="alignment_max_matches_per_comment"):
        Settings(_env_file=None, alignment_max_matches_per_comment=0)
    with pytest.raises(ValueError, match="alignment_similarity_batch_size"):
        Settings(_env_file=None, alignment_similarity_batch_size=0)
    with pytest.raises(ValueError, match="alignment_min_background_margin"):
        Settings(_env_file=None, alignment_min_background_margin=-0.01)
    with pytest.raises(ValueError, match="alignment_neighbor_window_weight"):
        Settings(_env_file=None, alignment_neighbor_window_weight=1.5)
    with pytest.raises(ValueError, match="alignment_explicit_ts_gap_tolerance_seconds"):
        Settings(_env_file=None, alignment_explicit_ts_gap_tolerance_seconds=-1.0)

    with pytest.raises(AlignmentInputValidationError, match="nan|finite"):
        AlignmentMatchingConfig(alignment_min_similarity=float("nan"))


# ---------------------------------------------------------------------------
# A. Numerical Correctness & Prepared-Input Validation (Scenarios 1 - 14)
# ---------------------------------------------------------------------------


def test_numerical_cosine_correctness_normalization_batching_ties_and_immutability():
    # 1-5: Identical, orthogonal, opposite, intermediate angles, approx-unit normalization
    s_vecs = np.vstack(
        [
            _unit_vec(4, {0: 1.0}, scale=1.0008),  # passes tolerance, unscaled dot > 1.0
            _unit_vec(4, {1: 1.0}, scale=0.9993),  # orthogonal to e0
            _unit_vec(4, {0: -1.0}),  # opposite to e0
            _norm_combo(4, [(0, 1.0), (1, 1.0)]),  # 45 deg -> 1/sqrt(2) with e0
            _norm_combo(4, [(0, 1.0), (1, math.sqrt(3.0))]),  # 60 deg -> 0.5 with e0
        ]
    ).astype(np.float32)
    c_vecs = np.vstack(
        [
            _unit_vec(4, {0: 1.0}, scale=1.0008),
            _unit_vec(4, {0: -1.0}),
        ]
    ).astype(np.float32)

    # Mark source matrices non-writable (Scenario 14)
    s_vecs.setflags(write=False)
    c_vecs.setflags(write=False)
    c_copy = np.array(c_vecs, copy=True)
    s_copy = np.array(s_vecs, copy=True)

    tiles = list(iter_batched_cosine_similarity(c_vecs, s_vecs, batch_size=1))
    assert len(tiles) == 2
    row0 = tiles[0][2][0]
    assert row0[0] == pytest.approx(1.0, abs=1e-6)  # true cosine even with scale=1.0008
    assert row0[1] == pytest.approx(0.0, abs=1e-6)
    assert row0[2] == pytest.approx(-1.0, abs=1e-6)
    assert row0[3] == pytest.approx(math.sqrt(0.5), abs=1e-6)
    assert row0[4] == pytest.approx(0.5, abs=1e-6)

    # Batched vs unbatched equivalence (Scenario 6)
    unbatched = list(iter_batched_cosine_similarity(c_vecs, s_vecs, batch_size=64))
    assert len(unbatched) == 1
    np.testing.assert_allclose(row0, unbatched[0][2][0], atol=1e-12)
    np.testing.assert_allclose(tiles[1][2][0], unbatched[0][2][1], atol=1e-12)

    assert np.array_equal(c_vecs, c_copy)
    assert np.array_equal(s_vecs, s_copy)

    # 8 & 9: Empty matrices cleanly yield no tiles
    assert list(iter_batched_cosine_similarity(np.empty((0, 4), np.float32), s_vecs)) == []
    assert list(iter_batched_cosine_similarity(c_vecs, np.empty((0, 4), np.float32))) == []


def test_deterministic_tie_breaking_and_input_validation_errors():
    # Scenario 7: Equal cosine scores break ties ascending by segment_index then segment_id
    # Use identical vectors on non-contiguous indices (5 vs 2) -> index 2 must win rank 1!
    c1 = _make_pc(1, "Query")
    segs = [
        (500, 5, 50.0, 60.0),
        (200, 2, 20.0, 30.0),
        (300, 3, 30.0, 40.0),
        (400, 4, 40.0, 50.0),
    ]
    seg_mat = np.vstack(
        [
            _unit_vec(8, {0: 1.0}),  # seg 500 (idx 5)
            _unit_vec(8, {0: 1.0}),  # seg 200 (idx 2)
            _unit_vec(8, {3: 1.0}),  # unrelated
            _unit_vec(8, {4: 1.0}),  # unrelated
        ]
    ).astype(np.float32)
    c_mat = _unit_vec(8, {0: 1.0}).reshape(1, 8)
    c_mat.setflags(write=False)
    seg_mat.setflags(write=False)

    prep = _make_prepared_inputs(
        comments=[c1],
        segment_specs=segs,
        comment_matrix=c_mat,
        segment_matrix=seg_mat,
        dim=8,
    )
    res = match_prepared_inputs(prep)
    _assert_accounting(res)
    assert res.matched_comments == 1
    accepted = res.items[0].accepted_matches
    assert [m.segment_id for m in accepted] == [200, 500]
    assert [m.rank for m in accepted] == [1, 2]

    # Scenarios 10-13: Strict contract validation errors
    # 10: Mismatched dimensions
    bad_dim = _make_prepared_inputs(
        comments=[c1],
        comment_matrix=_unit_vec(6, {0: 1.0}).reshape(1, 6),
        dim=6,
    )
    bad_dim.transcript_embeddings.embeddings.shape  # 8 != 6 won't even construct; override via SimpleNamespace
    with pytest.raises(AlignmentInputValidationError, match="shape|dimension"):
        prep_bad_dim = PreparedAlignmentInputs(
            **{
                **prep.__dict__,
                "comment_embeddings": PreparedCommentEmbeddings(
                    **{
                        **prep.comment_embeddings.__dict__,
                        "embedding_dim": 6,
                        "embeddings": _unit_vec(6, {0: 1.0}).reshape(1, 6),
                    }
                ),
            }
        )
        match_prepared_inputs(prep_bad_dim)

    # 11: Incompatible embedding revision when semantic_ready=True
    prep_bad_rev = _make_prepared_inputs(
        comments=[c1],
        comment_revision="rev-a",
        transcript_revision="rev-b",
        semantic_ready=True,
    )
    with pytest.raises(AlignmentInputValidationError, match="revision"):
        match_prepared_inputs(prep_bad_rev)

    # 12: Non-finite / non-unit vector rejection
    nan_mat = np.array([[float("nan")] + [0.0] * 7], dtype=np.float32)
    prep_nan = _make_prepared_inputs(
        comments=[c1],
        comment_matrix=nan_mat,
        semantic_ready=True,
    )
    with pytest.raises(AlignmentInputValidationError, match="non-finite"):
        match_prepared_inputs(prep_nan)

    bad_norm_mat = np.array([[2.0] + [0.0] * 7], dtype=np.float32)
    prep_bad_norm = _make_prepared_inputs(
        comments=[c1],
        comment_matrix=bad_norm_mat,
        semantic_ready=True,
    )
    with pytest.raises(AlignmentInputValidationError, match="unit-normalized"):
        match_prepared_inputs(prep_bad_norm)

    # 13: Duplicate identity / wrong transcript_id
    prep_dup_cid = _make_prepared_inputs(
        comments=[c1, _make_pc(2, "Two")],
        encoded_ids=[1, 1],
        comment_matrix=np.vstack([_unit_vec(8, {0: 1.0}), _unit_vec(8, {1: 1.0})]),
    )
    with pytest.raises(AlignmentInputValidationError, match="Duplicate comment_id"):
        match_prepared_inputs(prep_dup_cid)

    prep_wrong_tid = _make_prepared_inputs(
        comments=[c1],
        transcript_id=10,
        embedded_transcript_id=99,
    )
    with pytest.raises(AlignmentInputValidationError, match="transcript_id"):
        match_prepared_inputs(prep_wrong_tid)


# ---------------------------------------------------------------------------
# B & C. Semantic Ranking, Rejection, Small/Homogeneous, Ambiguity & Multi-Match (15 - 39)
# ---------------------------------------------------------------------------


def test_semantic_matching_rejection_small_homogeneous_ambiguity_and_multi_segment():
    dim = 16
    segs = [(i + 1, i, float(i * 20), float((i + 1) * 20)) for i in range(6)]
    # Orthogonal segments 0..5 + segs setup for focused comments
    seg_mat = np.vstack([_unit_vec(dim, {i: 1.0}) for i in range(6)]).astype(np.float32)

    # Comments:
    # 1 (strong match -> seg 0 at cos=0.80)
    c1 = _make_pc(1, "RAG retrieval latency optimization", timestamp_available=False)
    v1 = _norm_combo(dim, [(0, 0.8), (10, 0.6)])  # cos(seg0) = 0.80, median=0.0 -> PASS

    # 2 (below threshold -> cos=0.30 with seg 0)
    c2 = _make_pc(2, "Random question about unrelated cooking", timestamp_available=False)
    v2 = _norm_combo(dim, [(0, 0.30), (11, math.sqrt(1.0 - 0.30**2))])

    # 3 (insufficient background margin: broad scores ~0.40..0.44 across all 6 orthogonal segments)
    c3 = _make_pc(3, "Broad discussion of technology ideas", timestamp_available=False)
    # 6 equal components ~ 1/sqrt(6) = 0.408 -> slight weight bump on dim 0 to 0.43, others 0.39
    v3 = _norm_combo(dim, [(0, 0.43), (1, 0.40), (2, 0.40), (3, 0.40), (4, 0.39), (5, 0.39)])

    # 4 (near-threshold cross-discussion ambiguity: non-adjacent seg 0 & seg 4 both ~0.41 vs bg=0.0)
    c4 = _make_pc(4, "Ambiguous point between two sections", timestamp_available=False)
    v4 = _norm_combo(dim, [(0, 0.415), (4, 0.405), (12, math.sqrt(1 - 0.415**2 - 0.405**2))])

    # 5 (multi-segment strong repeated discussion across seg 0, seg 2, seg 4 -> max 3; seg 5 fails ratio)
    c5 = _make_pc(5, "Multi-section discussion of architecture", timestamp_available=False)
    # Scores on segs: s0=0.60, s2=0.55 (0.55/0.60=0.916>=0.85), s4=0.52 (0.866>=0.85), s5=0.26 (fails secondary)
    rem = math.sqrt(max(0.0, 1.0 - (0.60**2 + 0.55**2 + 0.52**2 + 0.26**2)))
    v5 = _norm_combo(dim, [(0, 0.60), (2, 0.55), (4, 0.52), (5, 0.26), (13, rem)])

    # 6 (negative similarity everywhere -> below_similarity_threshold)
    c6 = _make_pc(6, "Completely opposite sentiment topic", timestamp_available=False)
    v6 = _norm_combo(dim, [(0, -0.5), (1, -0.5), (14, math.sqrt(0.5))])

    # 7 (short meaningful acronym "RAG" -> matched)
    c7 = _make_pc(7, "RAG", timestamp_available=False)
    v7 = _norm_combo(dim, [(1, 0.70), (15, math.sqrt(1 - 0.70**2))])

    # 8 (unknown spam status preserved and matchable)
    c8 = _make_pc(8, "Whisper latency metrics", spam_status="unknown", timestamp_available=False)
    v8 = _norm_combo(dim, [(2, 0.75), (9, math.sqrt(1 - 0.75**2))])

    # 9 (excluded generic)
    c9 = _make_pc(
        9,
        "Great podcast!",
        is_generic=True,
        semantic_eligible=False,
        exclusion_reason="generic_noise",
        timestamp_available=False,
    )
    # 10 (confirmed spam)
    c10 = _make_pc(
        10,
        "Buy followers here",
        spam_status="spam",
        semantic_eligible=False,
        exclusion_reason="confirmed_spam",
        timestamp_available=False,
    )

    comments = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10]
    c_mat = np.vstack([v1, v2, v3, v4, v5, v6, v7, v8]).astype(np.float32)

    prep = _make_prepared_inputs(
        comments=comments,
        segment_specs=segs,
        comment_matrix=c_mat,
        segment_matrix=seg_mat,
        dim=dim,
        timestamp_available=False,
        coverage_start=None,
        coverage_end=None,
    )
    res = match_prepared_inputs(prep)
    _assert_accounting(res)
    by_cid = {it.comment_id: it for it in res.items}

    assert by_cid[1].is_matched and by_cid[1].outcome_status == "matched_semantic"
    assert by_cid[1].primary_match.segment_id == 1

    assert not by_cid[2].is_matched and by_cid[2].rejection_reason == "below_similarity_threshold"
    assert len(by_cid[2].diagnostic_candidates) >= 1

    assert not by_cid[3].is_matched and by_cid[3].rejection_reason == "insufficient_background_margin"
    assert not by_cid[4].is_matched and by_cid[4].rejection_reason == "ambiguous_semantic_match"
    assert by_cid[4].ambiguity_status == "unresolved_cross_topic_ambiguity"

    # Multi-segment accounting: 3 segments accepted, counted as 1 matched comment
    assert by_cid[5].is_matched
    assert [m.segment_id for m in by_cid[5].accepted_matches] == [1, 3, 5]
    assert [m.rank for m in by_cid[5].accepted_matches] == [1, 2, 3]
    assert res.matched_comments == 4  # comments 1, 5, 7, 8
    assert res.excluded_comments == 2  # comments 9, 10
    assert res.unmatched_comments == 4  # comments 2, 3, 4, 6
    assert res.failed_comments == 0

    assert not by_cid[6].is_matched and by_cid[6].rejection_reason == "below_similarity_threshold"
    assert by_cid[7].is_matched and by_cid[7].primary_match.segment_id == 2
    assert by_cid[8].is_matched and by_cid[8].spam_status == "unknown"
    assert by_cid[9].outcome_status == "excluded" and by_cid[9].rejection_reason == "generic_noise"
    assert by_cid[10].outcome_status == "excluded" and by_cid[10].rejection_reason == "confirmed_spam"


def test_small_transcripts_homogeneous_flat_and_adjacent_evidence_policies():
    dim = 8
    # Scenario 18: 1-segment transcript -> strong >= 0.46 accepted, borderline 0.41 rejected
    prep_1 = _make_prepared_inputs(
        comments=[
            _make_pc(1, "Strong match to single segment", timestamp_available=False),
            _make_pc(2, "Weak borderline comment", timestamp_available=False),
        ],
        segment_specs=[(10, 0, None, None)],
        comment_matrix=np.vstack(
            [
                _norm_combo(dim, [(0, 0.60), (1, 0.80)]),  # cos = 0.60
                _norm_combo(dim, [(0, 0.41), (1, math.sqrt(1 - 0.41**2))]),  # cos = 0.41 < 0.46
            ]
        ),
        segment_matrix=_unit_vec(dim, {0: 1.0}).reshape(1, dim),
        dim=dim,
        timestamp_available=False,
        coverage_start=None,
        coverage_end=None,
    )
    res_1 = match_prepared_inputs(prep_1)
    assert res_1.items[0].is_matched is True
    assert "single_usable_segment_transcript" in res_1.items[0].warnings
    assert res_1.items[1].is_matched is False
    assert res_1.items[1].rejection_reason == "insufficient_background_margin"

    # Scenarios 19 & 21: Homogeneous 2-segment and 4-segment transcripts vs flat diverse transcript
    # Nearly identical segments along dim 0 (cohesion >= 0.90)
    homo_seg = _norm_combo(dim, [(0, 0.99), (1, 0.14)])
    homo_seg2 = _norm_combo(dim, [(0, 0.99), (2, 0.14)])
    homo_mat = np.vstack([homo_seg, homo_seg2, homo_seg, homo_seg2]).astype(np.float32)
    prep_homo = _make_prepared_inputs(
        comments=[
            _make_pc(1, "Directly on homogeneous topic", timestamp_available=False),
            _make_pc(2, "Weak flat match on homogeneous topic", timestamp_available=False),
        ],
        segment_specs=[(i + 1, i, None, None) for i in range(4)],
        comment_matrix=np.vstack(
            [
                _norm_combo(dim, [(0, 0.70), (3, math.sqrt(1 - 0.70**2))]),  # ~0.69 >= 0.46
                _norm_combo(dim, [(0, 0.41), (3, math.sqrt(1 - 0.41**2))]),  # ~0.406 < 0.46 -> rejected!
            ]
        ),
        segment_matrix=homo_mat,
        dim=dim,
        timestamp_available=False,
        coverage_start=None,
        coverage_end=None,
    )
    res_homo = match_prepared_inputs(prep_homo)
    assert res_homo.items[0].is_matched is True
    assert "homogeneous_transcript_fallback" in res_homo.items[0].warnings
    assert res_homo.items[1].is_matched is False
    assert res_homo.items[1].rejection_reason == "insufficient_background_margin"

    # Scenario 20: Flat score distribution on orthogonal segments -> rejected
    flat_segs = np.vstack([_unit_vec(dim, {i: 1.0}) for i in range(4)]).astype(np.float32)
    flat_comment = _norm_combo(dim, [(0, 0.5), (1, 0.5), (2, 0.5), (3, 0.5)])  # all 0.50, median 0.50
    prep_flat = _make_prepared_inputs(
        comments=[_make_pc(1, "Equally vague across everything", timestamp_available=False)],
        segment_specs=[(i + 1, i, None, None) for i in range(4)],
        comment_matrix=flat_comment.reshape(1, dim),
        segment_matrix=flat_segs,
        dim=dim,
        timestamp_available=False,
        coverage_start=None,
        coverage_end=None,
    )
    res_flat = match_prepared_inputs(prep_flat)
    assert res_flat.items[0].is_matched is False
    assert res_flat.items[0].rejection_reason == "insufficient_background_margin"

    # Scenarios 36 & 37: Adjacent supporting vs separate discussions + evidence grouping
    six_segs = np.vstack([_unit_vec(dim, {i: 1.0}) for i in range(6)]).astype(np.float32)
    prep_adj = _make_prepared_inputs(
        comments=[_make_pc(1, "Covers adjacent chunks and separate point", timestamp_available=False)],
        segment_specs=[(i + 1, i, None, None) for i in range(6)],
        comment_matrix=_norm_combo(
            dim,
            [(0, 0.65), (1, 0.64), (3, 0.60), (6, 0.25)],  # 0 & 1 adjacent (~0.62/0.61), 3 separate (~0.57), others 0.0
        ).reshape(1, dim),
        segment_matrix=six_segs,
        dim=dim,
        timestamp_available=False,
        coverage_start=None,
        coverage_end=None,
    )
    res_adj = match_prepared_inputs(prep_adj)
    item = res_adj.items[0]
    assert item.is_matched is True
    assert item.ambiguity_status == "adjacent_supporting_evidence"
    assert [m.segment_id for m in item.accepted_matches] == [1, 2, 4]
    assert item.accepted_matches[0].evidence_group_id == item.accepted_matches[1].evidence_group_id
    assert item.accepted_matches[2].evidence_group_id != item.accepted_matches[0].evidence_group_id
    assert item.accepted_matches[1].discussion_relation == "adjacent_supporting"
    assert item.accepted_matches[2].discussion_relation == "separate_discussions"


def test_secondary_ratio_cutoff_and_no_secondary_after_primary_reject():
    dim = 8
    segs = [(1, 0, 0.0, 20.0), (2, 1, 20.0, 40.0), (3, 2, 40.0, 60.0)]
    seg_mat = np.vstack([_unit_vec(dim, {0: 1.0}), _unit_vec(dim, {1: 1.0}), _unit_vec(dim, {2: 1.0})])
    # Comment 1: primary 0.70, candidate 1 at 0.50 (ratio 0.50/0.70 = 0.714 < 0.85) -> rejected secondary!
    v1 = _norm_combo(dim, [(0, 0.70), (1, 0.50), (5, math.sqrt(1 - 0.70**2 - 0.50**2))])
    # Comment 2: primary 0.36 < 0.38 AND secondary 0.35 -> primary rejected => 0 accepted semantic!
    v2 = _norm_combo(dim, [(0, 0.36), (1, 0.355), (6, math.sqrt(1 - 0.36**2 - 0.355**2))])
    prep = _make_prepared_inputs(
        comments=[
            _make_pc(1, "Strong primary only", timestamp_available=False),
            _make_pc(2, "Rejected primary", timestamp_available=False),
        ],
        segment_specs=segs,
        comment_matrix=np.vstack([v1, v2]),
        segment_matrix=seg_mat,
        dim=dim,
        timestamp_available=False,
        coverage_start=None,
        coverage_end=None,
    )
    res = match_prepared_inputs(prep)
    assert [m.segment_id for m in res.items[0].accepted_matches] == [1]
    assert res.items[1].is_matched is False
    assert res.items[1].accepted_matches == []


# ---------------------------------------------------------------------------
# D. Optional Neighbor Context (Scenarios 40 - 45)
# ---------------------------------------------------------------------------


def test_optional_neighbor_context_disabled_edges_gaps_and_raw_distinction():
    dim = 6
    seg_vecs = np.vstack(
        [
            _unit_vec(dim, {0: 1.0}),  # idx 0
            _unit_vec(dim, {1: 1.0}),  # idx 1
            _unit_vec(dim, {2: 1.0}),  # idx 3 (non-contiguous! idx 2 missing)
        ]
    ).astype(np.float64)

    assert build_neighbor_context_vectors(seg_vecs, [0, 1, 3], weight=0.0) is None

    ctx = build_neighbor_context_vectors(seg_vecs, [0, 1, 3], weight=0.5)
    assert ctx is not None
    np.testing.assert_allclose(np.linalg.norm(ctx, axis=1), np.ones(3), atol=1e-7)
    # idx 0 blends idx 1 only; idx 3 has NO neighbor 2 or 4 -> stays identical to seg_vecs[2]!
    assert ctx[0, 1] > 0.0
    np.testing.assert_allclose(ctx[2], seg_vecs[2], atol=1e-7)

    # Full matching check: w=0 vs w=0.5 distinguishes similarity_score vs raw_similarity_score without mutating source
    prep = _make_prepared_inputs(
        comments=[_make_pc(1, "Mentions seg 0 heavily", timestamp_available=False)],
        segment_specs=[(1, 0, None, None), (2, 1, None, None), (4, 3, None, None)],
        comment_matrix=_unit_vec(dim, {0: 1.0}).reshape(1, dim),
        segment_matrix=seg_vecs.astype(np.float32),
        dim=dim,
        timestamp_available=False,
        coverage_start=None,
        coverage_end=None,
    )
    src_copy = np.array(prep.transcript_embeddings.embeddings, copy=True)

    res_base = match_prepared_inputs(prep, config=AlignmentMatchingConfig(alignment_neighbor_window_weight=0.0))
    res_ctx = match_prepared_inputs(prep, config=AlignmentMatchingConfig(alignment_neighbor_window_weight=0.5))

    np.testing.assert_array_equal(prep.transcript_embeddings.embeddings, src_copy)
    m_base = res_base.items[0].primary_match
    m_ctx = res_ctx.items[0].primary_match
    assert m_base.similarity_score == pytest.approx(1.0)
    assert m_base.raw_similarity_score == pytest.approx(1.0)
    assert m_ctx.raw_similarity_score == pytest.approx(1.0)
    assert m_ctx.similarity_score == pytest.approx(ctx[0, 0], abs=1e-6)
    assert m_ctx.similarity_score < m_ctx.raw_similarity_score


# ---------------------------------------------------------------------------
# E. Explicit Timestamp Matching (Scenarios 46 - 64)
# ---------------------------------------------------------------------------


def test_explicit_timestamp_intervals_boundaries_overlaps_gaps_and_safety():
    # Transcript segments with explicit boundary, zero-duration point, internal gap (30..55), overlap (70..90 & 80..100)
    segs = [
        (10, 0, 0.0, 20.0),
        (11, 1, 20.0, 30.0),  # adjacent at 20.0; followed by gap 30..55
        (12, 2, 55.0, 55.0),  # zero-duration segment at 55.0
        (13, 3, 60.0, 90.0),
        (14, 4, 75.0, 100.0),  # overlaps 13 on [75, 90) and extends to final endpoint 100.0
    ]

    # Timestamp-only matching with FAILED transcript embeddings & segment_timings preserved (Scenarios 56, 58, 64)
    c_exact = _make_pc(1, "00:10", semantic_eligible=False, video_duration_seconds=101.0, coverage_end=100.0)
    c_boundary = _make_pc(2, "00:20", semantic_eligible=False, video_duration_seconds=101.0, coverage_end=100.0)
    c_final = _make_pc(3, "01:40", semantic_eligible=False, video_duration_seconds=101.0, coverage_end=100.0)  # 100s
    c_zero = _make_pc(4, "00:55", semantic_eligible=False, video_duration_seconds=101.0, coverage_end=100.0)  # 55s
    c_overlap = _make_pc(5, "01:20", semantic_eligible=False, video_duration_seconds=101.0, coverage_end=100.0)  # 80s in 13 & 14
    c_gap_snap = _make_pc(6, "00:34", semantic_eligible=False, video_duration_seconds=101.0, coverage_end=100.0)  # 4s from seg 11, 21s from seg 12
    c_gap_far = _make_pc(7, "00:42", semantic_eligible=False, video_duration_seconds=101.0, coverage_end=100.0)  # 12s > 10s tol from both sides
    # Scenario 54: Stage 2 boundary_tolerated (duration=101.0, t=102.0 within 2s Stage 2 tol, > 101.0 duration -> must NOT snap!)
    c_beyond_dur = _make_pc(8, "01:42", semantic_eligible=False, video_duration_seconds=101.0, coverage_end=100.0)
    # Scenario 61: Clock / score ambiguous reference -> excluded
    c_clock = _make_pc(9, "12:10 pm score 1:05", semantic_eligible=False, video_duration_seconds=101.0, coverage_end=100.0)
    # Scenario 62: Confirmed spam with timestamp -> NEVER aligned
    c_spam_ts = _make_pc(
        10,
        "00:10 buy crypto now",
        spam_status="spam",
        semantic_eligible=False,
        exclusion_reason="confirmed_spam",
        timestamp_eligible=False,
        video_duration_seconds=101.0,
        coverage_end=100.0,
    )
    # Scenario 57: Comment encoding failed with valid timestamp
    c_enc_fail_ts = _make_pc(
        11,
        "00:15 why did the host laugh here?",
        semantic_eligible=True,
        video_duration_seconds=101.0,
        coverage_end=100.0,
    )
    # Multiple timestamps same segment & separate segments (Scenarios 59 & 60)
    c_multi_ts = _make_pc(
        12,
        "00:05 and 00:08 then 01:25",  # 5s & 8s -> seg 10; 85s -> seg 13/14
        semantic_eligible=False,
        video_duration_seconds=101.0,
        coverage_end=100.0,
    )

    prep_ts_only = _make_prepared_inputs(
        comments=[
            c_exact, c_boundary, c_final, c_zero, c_overlap,
            c_gap_snap, c_gap_far, c_beyond_dur, c_clock, c_spam_ts,
            c_enc_fail_ts, c_multi_ts,
        ],
        encoded_ids=[],
        failed_ids=[11],
        comment_status="failed",
        transcript_status="failed",
        segment_specs=segs,
        video_duration_seconds=101.0,
        coverage_start=0.0,
        coverage_end=100.0,
        semantic_ready=False,
        timestamp_ready=True,
    )

    res = match_prepared_inputs(prep_ts_only)
    _assert_accounting(res)
    # Embeddings failed -> must surface partial degraded status rather than masking failure!
    assert res.status == "partial_timestamp_only"
    assert res.is_degraded is True
    assert res.semantic_status == "failed"
    assert res.retry_recommended is True
    assert res.cache_eligible is False
    by_cid = {it.comment_id: it for it in res.items}

    # Exact & no fake semantic score
    assert by_cid[1].is_matched and by_cid[1].primary_match.segment_id == 10
    assert by_cid[1].primary_match.similarity_score is None
    assert by_cid[1].primary_match.timestamp_resolution_type == "exact_interval"
    assert by_cid[1].cache_eligible is True and by_cid[1].retry_recommended is False

    # Boundary [0, 20) vs [20, 30) -> seg 11 ONLY
    assert by_cid[2].primary_match.segment_id == 11
    assert len(by_cid[2].accepted_matches) == 1

    # Final endpoint 100.0 -> seg 14
    assert by_cid[3].primary_match.segment_id == 14
    assert by_cid[3].primary_match.timestamp_resolution_type == "exact_final_endpoint"

    # Zero-duration point 55.0 -> seg 12
    assert by_cid[4].primary_match.segment_id == 12
    assert by_cid[4].primary_match.timestamp_resolution_type == "exact_zero_duration"

    # Overlapping interval -> deterministic choice + overlap metadata preserved
    assert by_cid[5].is_matched
    assert by_cid[5].primary_match.timestamp_resolution_type == "overlapping_interval"
    assert by_cid[5].primary_match.overlapping_segment_ids == [13, 14]

    # Timestamp-only comment in gap with uniquely nearest segment MUST NOT snap on proximity alone
    assert not by_cid[6].is_matched
    assert by_cid[6].rejection_reason == "unresolved_timestamp_gap_without_semantic_support"
    assert by_cid[6].timestamp_outcomes[0].status == "unresolved"

    # Gap outside 10s tolerance -> unmatched
    assert not by_cid[7].is_matched and by_cid[7].rejection_reason == "timestamp_gap_outside_tolerance"

    # Beyond authoritative video duration -> never snapped!
    assert not by_cid[8].is_matched and by_cid[8].rejection_reason == "beyond_video_duration_no_snap"

    # Ambiguous clock/score ref & spam excluded
    assert by_cid[9].outcome_status == "excluded"
    assert by_cid[10].outcome_status == "excluded" and by_cid[10].rejection_reason == "confirmed_spam"

    # Failed comment encoding rescued via explicit timestamp, but marked retry_recommended for missing semantic!
    assert by_cid[11].is_matched and by_cid[11].outcome_status == "matched_timestamp_only"
    assert by_cid[11].primary_match.segment_id == 10
    assert by_cid[11].primary_match.similarity_score is None
    assert by_cid[11].semantic_evaluated is False
    assert by_cid[11].cache_eligible is False and by_cid[11].retry_recommended is True

    # Multiple refs pointing to same segment deduplicate row & preserve all timestamps & outcomes
    assert len(by_cid[12].accepted_matches) == 2
    assert by_cid[12].accepted_matches[0].segment_id == 10
    assert by_cid[12].accepted_matches[0].explicit_timestamps == [5.0, 8.0]
    assert len(by_cid[12].timestamp_outcomes) == 3


def test_overlapping_intervals_semantic_preference_untimestamped_and_gap_tie():
    dim = 8
    segs = [
        (1, 0, 0.0, 30.0),
        (2, 1, 10.0, 40.0),  # overlaps seg 1 at t=20
        (3, 2, 60.0, 80.0),  # equidistant tie gap at t=50 between seg 2 (end=40) & seg 3 (start=60)
    ]
    seg_mat = np.vstack([_unit_vec(dim, {0: 1.0}), _unit_vec(dim, {1: 1.0}), _unit_vec(dim, {2: 1.0})])

    # Semantic prefers seg 2 on overlap AND resolves gap tie for comment 2, while timestamp-only tie fails
    c_overlap_sem = _make_pc(1, "00:20 second speaker point", coverage_end=80.0)
    v1 = _norm_combo(dim, [(1, 0.80), (4, 0.60)])
    c_gap_tie_ts_only = _make_pc(2, "00:50", semantic_eligible=False, coverage_end=80.0)
    c_gap_tie_sem = _make_pc(3, "00:50 clearly about seg 3", coverage_end=80.0)
    v3 = _norm_combo(dim, [(2, 0.80), (5, 0.60)])

    prep = _make_prepared_inputs(
        comments=[c_overlap_sem, c_gap_tie_ts_only, c_gap_tie_sem],
        encoded_ids=[1, 3],
        comment_matrix=np.vstack([v1, v3]),
        segment_specs=segs,
        segment_matrix=seg_mat,
        dim=dim,
        coverage_end=80.0,
    )
    res = match_prepared_inputs(prep)
    assert res.items[0].primary_match.segment_id == 2
    assert res.items[0].primary_match.timestamp_resolution_type == "overlapping_interval"
    assert not res.items[1].is_matched
    assert res.items[1].rejection_reason == "ambiguous_timestamp_gap_tie"
    assert res.items[2].is_matched and res.items[2].primary_match.segment_id == 3

    # Scenario 63: Untimestamped TXT transcript cannot receive positional matches
    prep_txt = _make_prepared_inputs(
        comments=[_make_pc(1, "00:15", semantic_eligible=False, timestamp_available=False)],
        segment_specs=[(1, 0, None, None), (2, 1, None, None)],
        segment_matrix=np.vstack([_unit_vec(dim, {0: 1.0}), _unit_vec(dim, {1: 1.0})]),
        dim=dim,
        timestamp_available=False,
        coverage_start=None,
        coverage_end=None,
    )
    res_txt = match_prepared_inputs(prep_txt)
    assert res_txt.items[0].is_matched is False
    assert res_txt.items[0].outcome_status == "excluded"


# ---------------------------------------------------------------------------
# F. Evidence Reconciliation & Topic Attribution (Scenarios 65 - 80)
# ---------------------------------------------------------------------------


def test_evidence_reconciliation_conflict_truncation_and_topic_attribution():
    dim = 8
    segs = [
        (1, 0, 0.0, 20.0),
        (2, 1, 20.0, 40.0),
        (3, 2, 40.0, 60.0),
        (4, 3, 60.0, 80.0),
        (5, 4, 80.0, 100.0),
    ]
    seg_mat = np.vstack([_unit_vec(dim, {i: 1.0}) for i in range(5)]).astype(np.float32)

    # 1 (Outcome C): semantic + timestamp agree on seg 1 -> merged single match
    c_agree = _make_pc(1, "00:10 loved the vector indexing deep dive", coverage_end=100.0)
    v1 = _norm_combo(dim, [(0, 0.80), (6, 0.60)])

    # 2 (Outcome E): explicit timestamp at 00:10 (seg 1, sim=0.0 < 0.15) vs strong semantic seg 4 (sim=0.80, gap=0.80 >= 0.25)
    c_conflict = _make_pc(2, "00:10 amazing segment about unrelated audio codec", coverage_end=100.0)
    v2 = _norm_combo(dim, [(3, 0.80), (6, 0.60)])

    # 3 (Scenario 70 & 71): 4 valid timestamps -> truncated cleanly at max_matches=3 with warning
    c_trunc = _make_pc(
        3,
        "00:10 00:25 00:45 01:05",
        semantic_eligible=False,
        coverage_end=100.0,
    )

    # 4 (Outlier segment 3 -> no topics; non-contiguous topic T1 links seg 1 & seg 3, NOT seg 2!)
    c_outlier = _make_pc(4, "Touches seg 2 middle point", timestamp_available=False)
    v4 = _norm_combo(dim, [(1, 0.80), (7, 0.60)])

    prep = _make_prepared_inputs(
        comments=[c_agree, c_conflict, c_trunc, c_outlier],
        encoded_ids=[1, 2, 4],
        comment_matrix=np.vstack([v1, v2, v4]),
        segment_specs=segs,
        segment_matrix=seg_mat,
        dim=dim,
        coverage_end=100.0,
    )

    # Non-contiguous topic 50 links seg 1 & seg 3 ONLY (NOT seg 2 even though t=20..40 sits inside span 0..60!)
    # Also include cross-transcript foreign topic (transcript_id=999) + duplicate topic_id on seg 1 to test rejection & dedup
    topic_map = {
        1: [
            TopicAttributionRef(topic_id=60, topic_index=2, label="Vector DB", transcript_id=10),
            TopicAttributionRef(topic_id=50, topic_index=0, label="RAG", transcript_id=10),
            TopicAttributionRef(topic_id=50, topic_index=0, label="RAG", transcript_id=10),  # duplicate
            TopicAttributionRef(topic_id=999, topic_index=1, label="FOREIGN", transcript_id=999),  # cross-transcript!
        ],
        3: [TopicAttributionRef(topic_id=50, topic_index=0, label="RAG", transcript_id=10)],
    }

    res = match_prepared_inputs(prep, topic_links=topic_map)
    _assert_accounting(res)

    # Agree merged cleanly + ordered deduplicated topics [50, 60] without foreign 999
    it1 = res.items[0]
    assert it1.is_matched and it1.outcome_status == "matched_semantic_and_timestamp"
    assert len(it1.accepted_matches) == 1
    assert it1.primary_match.supporting_evidence == ["semantic", "explicit_timestamp"]
    assert it1.primary_match.explicit_timestamp_seconds == pytest.approx(10.0)
    assert it1.primary_match.topic_ids == [50, 60]
    assert 999 not in it1.primary_match.topic_ids
    assert any("cross-transcript" in w.lower() for w in res.warnings)

    # Conflict flagged conservatively -> unresolved_conflict with both candidates in diagnostics
    it2 = res.items[1]
    assert not it2.is_matched
    assert it2.outcome_status == "unresolved_conflict"
    assert it2.evidence_conflict is True
    assert it2.rejection_reason == "semantic_timestamp_conflict"
    assert {d.source_hint for d in it2.diagnostic_candidates} >= {"semantic", "explicit_timestamp"}

    # Truncation reported
    it3 = res.items[2]
    assert len(it3.accepted_matches) == 3
    assert any("truncated" in w for w in it3.warnings)

    # Non-contiguous middle seg 2 does NOT falsely inherit Topic 50 (Scenario 75 & 79)
    it4 = res.items[3]
    assert it4.is_matched and it4.primary_match.segment_id == 2
    assert it4.primary_match.topic_ids == []

    # Scenario 76, 77, 78: no_topics, skipped, mismatched map transcript_id
    res_notop = match_prepared_inputs(prep, topic_links={})
    assert res_notop.topic_attribution_status == "no_topics"
    res_skip = match_prepared_inputs(prep, topic_links=None)
    assert res_skip.topic_attribution_status == "skipped"
    res_foreign_map = match_prepared_inputs(
        prep,
        topic_links=TranscriptTopicAttributionMap(transcript_id=888, topics_by_segment_id={}),
    )
    assert res_foreign_map.topic_attribution_status == "cross_transcript_rejected"
    assert all(m.topic_ids == [] for it in res_foreign_map.items for m in it.accepted_matches)


# ---------------------------------------------------------------------------
# H. Accounting Edge Cases (Scenarios 72, 82 - 87)
# ---------------------------------------------------------------------------


def test_accounting_empty_all_excluded_and_semantic_failure_vs_unmatched():
    # Empty comment collection (Scenario 85)
    prep_empty = _make_prepared_inputs(
        comments=[],
        comment_status="no_eligible_comments",
        semantic_ready=False,
        timestamp_ready=False,
    )
    res_empty = match_prepared_inputs(prep_empty)
    _assert_accounting(res_empty)
    assert res_empty.status == "no_eligible_comments"
    assert res_empty.items == []

    # All comments excluded (Scenario 86)
    prep_excl = _make_prepared_inputs(
        comments=[
            _make_pc(1, "Great!", is_generic=True, semantic_eligible=False, exclusion_reason="generic_noise", timestamp_available=False),
            _make_pc(2, "spam", spam_status="spam", semantic_eligible=False, exclusion_reason="confirmed_spam", timestamp_available=False),
        ],
        comment_status="no_eligible_comments",
        semantic_ready=False,
        timestamp_ready=False,
    )
    res_excl = match_prepared_inputs(prep_excl)
    _assert_accounting(res_excl)
    assert res_excl.excluded_comments == 2
    assert res_excl.matched_comments == 0
    assert res_excl.status == "no_eligible_comments"

    # Partial failure distinguishing failed vs unmatched (Scenario 72 & 84)
    prep_fail = _make_prepared_inputs(
        comments=[
            _make_pc(1, "Semantic comment that failed encoding", timestamp_available=False),
        ],
        encoded_ids=[],
        failed_ids=[1],
        comment_status="failed",
        semantic_ready=False,
        timestamp_ready=False,
    )
    res_fail = match_prepared_inputs(prep_fail)
    _assert_accounting(res_fail)
    assert res_fail.failed_comments == 1
    assert res_fail.unmatched_comments == 0
    assert res_fail.items[0].outcome_status == "failed"
    assert res_fail.status == "failed"

    # Transcript unavailable (noise-only segments): counts as unmatched with no_usable_segments, status unavailable
    prep_unavail = _make_prepared_inputs(
        comments=[_make_pc(1, "Substantive comment", timestamp_available=False)],
        encoded_ids=[],
        transcript_status="unavailable",
        segment_specs=[],
        segment_timings=[],
        semantic_ready=False,
        timestamp_ready=False,
    )
    res_unavail = match_prepared_inputs(prep_unavail)
    _assert_accounting(res_unavail)
    assert res_unavail.status == "unavailable"
    assert res_unavail.items[0].outcome_status == "unmatched"
    assert res_unavail.items[0].rejection_reason == "no_usable_segments"


# ---------------------------------------------------------------------------
# Stage 3 Safety & Result-Contract Audit Tests
# ---------------------------------------------------------------------------


def test_audit_timestamp_gap_safety_and_semantic_corroboration():
    """Verify gap matching refuses proximity-only snapping and weak semantic floors."""
    dim = 8
    # Segments cover [5, 20), gap [20, 40), [40, 60), [60, 80) (coverage starts at 5.0, video dur=81.0)
    segs = [
        (1, 0, 5.0, 20.0),
        (2, 1, 40.0, 60.0),
        (3, 2, 60.0, 80.0),
        (4, 3, 70.0, 80.0),
    ]
    seg_mat = np.vstack([_unit_vec(dim, {i: 1.0}) for i in range(4)]).astype(np.float32)

    # 1: Timestamp-only in gap with uniquely nearest segment (00:24 is 4s from seg 1) -> UNRESOLVED
    c_ts_only_uniq = _make_pc(
        1, "00:24", semantic_eligible=False, video_duration_seconds=81.0, coverage_start=5.0, coverage_end=80.0
    )
    # 2: Timestamp-only in equidistant gap (00:30 is 10s from both seg 1 & seg 2) -> AMBIGUOUS tie
    c_ts_only_tie = _make_pc(
        2, "00:30", semantic_eligible=False, video_duration_seconds=81.0, coverage_start=5.0, coverage_end=80.0
    )
    # 3: Substantive gap reference WITH strong accepted semantic corroboration on seg 1 -> SNAPPED cleanly
    c_gap_corrob = _make_pc(
        3, "00:24 strong semantic point on seg 1", video_duration_seconds=81.0, coverage_start=5.0, coverage_end=80.0
    )
    v3 = _norm_combo(dim, [(0, 0.80), (5, 0.60)])
    # 4a: Substantive gap reference with WEAK semantic score (0.20 > 0.15 floor, < 0.38 threshold) -> UNRESOLVED
    c_gap_weak = _make_pc(
        4, "00:24 weak semantic mention", video_duration_seconds=81.0, coverage_start=5.0, coverage_end=80.0
    )
    v4 = _norm_combo(dim, [(0, 0.20), (6, math.sqrt(1 - 0.20**2))])
    # 4b: Substantive gap reference where semantic matched DIFFERENT segment 2 -> UNRESOLVED (not snapped to seg 1)
    c_gap_contra = _make_pc(
        5, "00:24 actually talks about seg 2", video_duration_seconds=81.0, coverage_start=5.0, coverage_end=80.0
    )
    v5 = _norm_combo(dim, [(1, 0.80), (7, 0.60)])
    # 5: Boundary-tolerated ref (00:03.5 is 1.5s before coverage_start=5.0), timestamp-only -> UNRESOLVED
    c_bound_tol = _make_pc(
        6, "00:04", semantic_eligible=False, video_duration_seconds=81.0, coverage_start=5.0, coverage_end=80.0
    )
    # 6: Beyond authoritative video_duration=81.0 (01:22 = 82.0 within 2s Stage 2 tol, even with semantic match on seg 3) -> NO SNAP
    c_beyond_dur = _make_pc(
        7, "01:22 right at end of seg 3", video_duration_seconds=81.0, coverage_start=5.0, coverage_end=80.0
    )
    v7 = _norm_combo(dim, [(2, 0.80), (5, 0.60)])

    prep = _make_prepared_inputs(
        comments=[c_ts_only_uniq, c_ts_only_tie, c_gap_corrob, c_gap_weak, c_gap_contra, c_bound_tol, c_beyond_dur],
        encoded_ids=[3, 4, 5, 7],
        comment_matrix=np.vstack([v3, v4, v5, v7]),
        segment_specs=segs,
        segment_matrix=seg_mat,
        dim=dim,
        video_duration_seconds=81.0,
        coverage_start=5.0,
        coverage_end=80.0,
    )
    res = match_prepared_inputs(prep)
    _assert_accounting(res)
    by_cid = {it.comment_id: it for it in res.items}

    assert not by_cid[1].is_matched
    assert by_cid[1].rejection_reason == "unresolved_timestamp_gap_without_semantic_support"
    assert not by_cid[2].is_matched
    assert by_cid[2].rejection_reason == "ambiguous_timestamp_gap_tie"

    # Strong semantic corroboration snaps cleanly with real unmodified interval [5, 20) & dist=4.0
    assert by_cid[3].is_matched and by_cid[3].outcome_status == "matched_semantic_and_timestamp"
    assert by_cid[3].primary_match.segment_id == 1
    assert by_cid[3].primary_match.timestamp_resolution_type == "snapped_gap"
    assert by_cid[3].primary_match.timestamp_distance_seconds == pytest.approx(4.0)
    assert by_cid[3].primary_match.explicit_timestamp_seconds == pytest.approx(24.0)
    assert by_cid[3].primary_match.start_seconds == pytest.approx(5.0)
    assert by_cid[3].primary_match.end_seconds == pytest.approx(20.0)

    # Weak semantic floor (0.20) cannot snap gap
    assert not by_cid[4].is_matched
    assert by_cid[4].timestamp_outcomes[0].reason == "unresolved_timestamp_gap_weak_semantic_support"

    # Semantic on unrelated seg 2 succeeds semantically, while 00:24 gap remains unresolved in provenance!
    assert by_cid[5].is_matched and by_cid[5].primary_match.segment_id == 2
    assert by_cid[5].timestamp_outcomes[0].status == "unresolved"
    assert by_cid[5].timestamp_outcomes[0].reason == "unresolved_timestamp_gap_weak_semantic_support"

    # Stage 2 coverage boundary tolerance without actual segment interval does not snap timestamp-only ref
    assert not by_cid[6].is_matched
    assert by_cid[6].rejection_reason == "unresolved_timestamp_gap_without_semantic_support"

    # Beyond video duration NEVER snaps timestamp (even with strong semantic match on seg 3)
    assert by_cid[7].timestamp_outcomes[0].reason == "beyond_video_duration_no_snap"
    assert not any(
        m.timestamp_resolution_type == "snapped_gap" for m in by_cid[7].accepted_matches
    )


def test_audit_per_reference_evidence_reconciliation_and_multi_refs():
    dim = 8
    segs = [
        (1, 0, 0.0, 20.0),
        (2, 1, 20.0, 30.0),  # followed by gap 30..50
        (3, 2, 50.0, 70.0),
        (4, 3, 70.0, 90.0),
        (5, 4, 90.0, 110.0),
    ]
    seg_mat = np.vstack([_unit_vec(dim, {i: 1.0}) for i in range(5)]).astype(np.float32)

    # 1: Partially conflicting refs -> 00:10 corroborated (seg 1, 0.78) + 01:20 conflicting (seg 4, 0.0)
    c_partial = _make_pc(1, "00:10 strong RAG explanation, ignore 01:20", coverage_end=110.0)
    v1 = _norm_combo(dim, [(0, 0.78), (6, math.sqrt(1 - 0.78**2))])

    # 2: Exact 00:10 + unsupported gap 00:35 (seg 2 ended at 30, seg 3 at 50)
    c_exact_plus_gap = _make_pc(2, "00:10 and 00:35 RAG explanation", coverage_end=110.0)
    v2 = _norm_combo(dim, [(0, 0.78), (6, math.sqrt(1 - 0.78**2))])

    # 3: Multi-topic whole-comment embedding favors Seg 1 (0.70), gives non-conflicting 0.22 (>=0.15 floor) on Seg 4
    c_multi_clause = _make_pc(3, "Loved 00:10 RAG and 01:20 audio tips", coverage_end=110.0)
    v3 = _norm_combo(dim, [(0, 0.70), (3, 0.22), (7, math.sqrt(1 - 0.70**2 - 0.22**2))])

    # 4: Primary semantic rejected (0.25 < 0.38) alongside valid exact timestamp 00:10 -> positional_only!
    c_sem_rej_exact_ts = _make_pc(4, "00:10 brief sub-threshold text", coverage_end=110.0)
    v4 = _norm_combo(dim, [(0, 0.25), (6, math.sqrt(1 - 0.25**2))])

    prep = _make_prepared_inputs(
        comments=[c_partial, c_exact_plus_gap, c_multi_clause, c_sem_rej_exact_ts],
        segment_specs=segs,
        comment_matrix=np.vstack([v1, v2, v3, v4]),
        segment_matrix=seg_mat,
        dim=dim,
        coverage_end=110.0,
    )
    res = match_prepared_inputs(prep)
    _assert_accounting(res)
    by_cid = {it.comment_id: it for it in res.items}

    # Partial conflict: keeps seg 1, rejects/isolates seg 4, flags conflict & keeps diagnostics!
    it1 = by_cid[1]
    assert it1.is_matched is True
    assert it1.evidence_conflict is True
    assert [m.segment_id for m in it1.accepted_matches] == [1]
    assert [o.status for o in it1.timestamp_outcomes] == ["corroborated", "conflicting"]
    assert any(d.segment_id == 4 and d.note == "partially_conflicting_explicit_timestamp_excluded" for d in it1.diagnostic_candidates)
    assert "partial_timestamp_conflict_isolated" in it1.warnings

    # Exact + unsupported gap: accepts seg 1, records 00:35 unresolved cleanly
    it2 = by_cid[2]
    assert it2.is_matched is True
    assert [m.segment_id for m in it2.accepted_matches] == [1]
    assert [o.status for o in it2.timestamp_outcomes] == ["corroborated", "unresolved"]
    assert it2.timestamp_outcomes[1].reason == "unresolved_timestamp_gap_weak_semantic_support"

    # Multi-clause whole-comment embedding >= 0.15 floor does not falsely veto 01:20
    it3 = by_cid[3]
    assert [m.segment_id for m in it3.accepted_matches] == [1, 4]
    assert it3.evidence_conflict is False

    # Rejected semantic + exact timestamp -> matched_timestamp_only with real observed score (or positional)
    it4 = by_cid[4]
    assert it4.is_matched is True
    assert it4.outcome_status == "matched_timestamp_only"
    assert it4.primary_match.segment_id == 1
    assert it4.primary_match.similarity_score == pytest.approx(0.25, abs=1e-5)
    assert it4.primary_match.threshold_used is None


def test_audit_topic_compatibility_fingerprint_and_evidence_grouping():
    dim = 8
    segs = [
        (1, 0, 0.0, 20.0),
        (2, 1, 20.0, 40.0),
        (3, 2, 40.0, 60.0),
        (4, 3, 60.0, 80.0),
        (5, 4, 80.0, 100.0),
        (6, 5, 100.0, 120.0),
    ]
    seg_mat = np.vstack([_unit_vec(dim, {i: 1.0}) for i in range(6)]).astype(np.float32)

    # Comment matches BOTH distant seg 1 (00:10) and seg 5 (01:30) sharing Topic 50!
    c_distant = _make_pc(1, "00:10 and 01:30 both revisit RAG", coverage_end=120.0)
    v_distant = _norm_combo(dim, [(0, 0.58), (4, 0.56), (7, math.sqrt(1 - 0.58**2 - 0.56**2))])

    prep = _make_prepared_inputs(
        comments=[c_distant],
        segment_specs=segs,
        comment_matrix=v_distant.reshape(1, dim),
        segment_matrix=seg_mat,
        dim=dim,
        coverage_end=120.0,
    )

    # 1. Stable compatibility fingerprint across equivalent dict orderings
    tmap_a = {
        5: [TopicAttributionRef(topic_id=50, topic_index=0, label="RAG", transcript_id=10)],
        1: [TopicAttributionRef(topic_id=50, topic_index=0, label="RAG", transcript_id=10)],
    }
    tmap_b = TranscriptTopicAttributionMap(
        transcript_id=10,
        topics_by_segment_id={
            1: [TopicAttributionRef(topic_id=50, topic_index=0, label="RAG", transcript_id=10)],
            5: [TopicAttributionRef(topic_id=50, topic_index=0, label="RAG", transcript_id=10)],
        },
        warnings=["transient runtime note must not change fingerprint"],
    )
    res_a = match_prepared_inputs(prep, topic_links=tmap_a)
    res_b = match_prepared_inputs(prep, topic_links=tmap_b)
    assert res_a.topic_links_fingerprint is not None
    assert res_a.topic_links_fingerprint == res_b.topic_links_fingerprint

    # Distant segments sharing Topic 50 MUST retain SEPARATE evidence_group_id values!
    accepted_distant = res_a.items[0].accepted_matches
    assert [m.segment_id for m in accepted_distant] == [1, 5]
    assert accepted_distant[0].topic_ids == [50] and accepted_distant[1].topic_ids == [50]
    assert accepted_distant[0].evidence_group_id != accepted_distant[1].evidence_group_id

    # 2. Regenerated / modified topics invalidate compatibility fingerprint
    tmap_changed = {
        1: [TopicAttributionRef(topic_id=51, topic_index=0, label="RAG v2", transcript_id=10)],
        5: [TopicAttributionRef(topic_id=51, topic_index=0, label="RAG v2", transcript_id=10)],
    }
    res_changed = match_prepared_inputs(prep, topic_links=tmap_changed)
    assert res_changed.topic_links_fingerprint != res_a.topic_links_fingerprint

    # 3. Empty loaded topics vs skipped vs lookup failure
    res_empty_topics = match_prepared_inputs(prep, topic_links={})
    res_skipped_topics = match_prepared_inputs(prep, topic_links=None)
    res_lookup_fail = match_prepared_inputs(
        prep,
        topic_links=TranscriptTopicAttributionMap(transcript_id=10, status="lookup_failed", warnings=["db error"]),
    )
    assert res_empty_topics.topic_attribution_status == "no_topics"
    assert res_empty_topics.topic_links_fingerprint is not None
    assert res_empty_topics.cache_eligible is True
    assert res_skipped_topics.topic_attribution_status == "skipped"
    assert res_skipped_topics.topic_links_fingerprint is None
    assert res_lookup_fail.topic_attribution_status == "lookup_failed"
    assert res_lookup_fail.topic_links_fingerprint is None
    assert res_lookup_fail.is_degraded is True
    assert res_lookup_fail.cache_eligible is False
    assert res_lookup_fail.retry_recommended is True


def test_audit_partial_availability_degraded_status_and_retry_contract():
    # Mix of semantic-eligible comment rescued via timestamp (after semantic failure),
    # pure timestamp-only reaction, and failed semantic-only comment
    c_pure_ts = _make_pc(1, "00:10", semantic_eligible=False, coverage_end=60.0)
    c_rescued_ts = _make_pc(2, "00:10 detailed explanation of RAG", semantic_eligible=True, coverage_end=60.0)
    c_failed_sem = _make_pc(3, "Detailed question with no timestamp", semantic_eligible=True, timestamp_eligible=False)

    prep_mixed_fail = _make_prepared_inputs(
        comments=[c_pure_ts, c_rescued_ts, c_failed_sem],
        encoded_ids=[],
        failed_ids=[2, 3],
        comment_status="failed",
        segment_specs=[(1, 0, 0.0, 20.0), (2, 1, 20.0, 40.0)],
        coverage_end=40.0,
        semantic_ready=False,
        timestamp_ready=True,
    )
    res_fail = match_prepared_inputs(prep_mixed_fail)
    _assert_accounting(res_fail)
    assert res_fail.status == "partial_timestamp_only"
    assert res_fail.is_degraded is True
    assert res_fail.semantic_status == "failed"
    assert res_fail.cache_eligible is False
    assert res_fail.retry_recommended is True

    by_cid = {it.comment_id: it for it in res_fail.items}
    # Pure ts-only comment didn't depend on failed semantic -> cache_eligible=True
    assert by_cid[1].is_matched and by_cid[1].cache_eligible is True and by_cid[1].retry_recommended is False
    # Semantically eligible comment rescued via timestamp -> retry_recommended=True!
    assert by_cid[2].is_matched and by_cid[2].semantic_evaluated is False
    assert by_cid[2].cache_eligible is False and by_cid[2].retry_recommended is True
    assert by_cid[3].outcome_status == "failed" and by_cid[3].retry_recommended is True

    # Contrast with clean by-design timestamp-only run (0 eligible semantic comments, 0 failures)
    prep_clean_ts = _make_prepared_inputs(
        comments=[c_pure_ts],
        encoded_ids=[],
        failed_ids=[],
        comment_status="no_eligible_comments",
        segment_specs=[(1, 0, 0.0, 20.0), (2, 1, 20.0, 40.0)],
        coverage_end=40.0,
        semantic_ready=False,
        timestamp_ready=True,
    )
    res_clean = match_prepared_inputs(prep_clean_ts)
    assert res_clean.status == "timestamp_only_completed"
    assert res_clean.is_degraded is False
    assert res_clean.cache_eligible is True
    assert res_clean.retry_recommended is False


def test_audit_neighbor_context_timing_discontinuity_and_invalid_timings():
    dim = 6
    seg_vecs = np.vstack(
        [
            _unit_vec(dim, {0: 1.0}),  # idx 0: [0, 20)
            _unit_vec(dim, {1: 1.0}),  # idx 1: [20, 40) (contiguous w/ idx 0)
            _unit_vec(dim, {2: 1.0}),  # idx 2: [120, 140) (80s timing gap > 30s!)
            _unit_vec(dim, {3: 1.0}),  # idx 3: invalid/missing timing (None, None)
        ]
    ).astype(np.float64)

    ctx = build_neighbor_context_vectors(
        seg_vecs,
        [0, 1, 2, 3],
        weight=0.5,
        segment_start_seconds=[0.0, 20.0, 120.0, None],
        segment_end_seconds=[20.0, 40.0, 140.0, None],
        timestamp_available=True,
    )
    assert ctx is not None
    np.testing.assert_allclose(np.linalg.norm(ctx, axis=1), np.ones(4), atol=1e-7)
    # idx 1 blends idx 0 (dim 0 > 0) cleanly, NEVER idx 2 across the 80s discontinuity (dim 2 == 0)
    assert ctx[1, 0] > 0.0
    assert ctx[1, 2] == pytest.approx(0.0)
    # idx 2 and invalid-timed idx 3 stay unblended with discontinuous/invalid neighbors
    np.testing.assert_allclose(ctx[2], seg_vecs[2], atol=1e-7)
    np.testing.assert_allclose(ctx[3], seg_vecs[3], atol=1e-7)


def test_audit_smoke_generic_praise_wording_consistency():
    # Verify exact wording from real MiniLM smoke test ("Great podcast guys, loved the episode!")
    # is preserved by conservative Stage 2 regex while rejected semantically in Stage 3
    fake_praise = SimpleNamespace(
        id=1,
        youtube_comment_id="smk_generic_check",
        is_reply=False,
        parent_youtube_comment_id=None,
        original_text="Great podcast guys, loved the episode!",
        processed_text="Great podcast guys, loved the episode!",
        analysis=SimpleNamespace(is_spam=False),
    )
    pc = prepare_comment_for_alignment(fake_praise, timestamp_available=False)
    assert pc.is_generic is False
    assert pc.semantic_eligible is True

    fake_exact_generic = SimpleNamespace(
        id=2,
        youtube_comment_id="smk_exact_generic",
        is_reply=False,
        parent_youtube_comment_id=None,
        original_text="Great podcast!",
        processed_text="Great podcast!",
        analysis=SimpleNamespace(is_spam=False),
    )
    pc_gen = prepare_comment_for_alignment(fake_exact_generic, timestamp_available=False)
    assert pc_gen.is_generic is True
    assert pc_gen.semantic_eligible is False

