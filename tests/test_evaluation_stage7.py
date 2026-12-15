"""Unit tests for Stage 7 Part 7A evaluation metrics, blind annotation tooling & validator."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.models.database_models import (
    Base,
    Comment,
    CommentAnalysis,
    Transcript,
    TranscriptSegment,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
)
from evaluation.annotation_tools import (
    compute_cohens_kappa,
    export_blind_sheet_files,
    generate_blind_annotation_sheet,
    validate_annotation_dataset,
)
from evaluation.feasibility_census import run_feasibility_census
from evaluation.metrics import EvaluationPrediction, bootstrap_ci, evaluate_predictions
from evaluation.sampling import (
    SamplingCandidate,
    build_sampling_plan,
    select_hard_negatives_lexical,
    stratified_sample_by_video,
)
from evaluation.schema import AnnotationCategory, AnnotationItem
from evaluation.transcript_conversion import (
    BracketCue,
    bracket_cues_to_srt,
    convert_bracket_text_to_srt,
    parse_bracket_timestamped_text,
)


def test_metrics_on_hand_made_toy_cases():
    annotations = [
        # c1: exact hit at rank 1, topic hit, timestamp hit
        AnnotationItem(
            comment_id=1,
            video_id="v1",
            transcript_id=10,
            transcript_version=1,
            category=AnnotationCategory.EXPLICIT_TIMESTAMP.value,
            gold_relevant_segment_ids=[101],
            gold_primary_segment_id=101,
            gold_topic_labels=["Pricing"],
            explicit_timestamp_seconds=12.0,
        ),
        # c2: adjacent near-hit (seg 101 idx 1 vs gold seg 100 idx 0), exact hit at rank 2
        AnnotationItem(
            comment_id=2,
            video_id="v1",
            transcript_id=10,
            transcript_version=1,
            category=AnnotationCategory.PARAPHRASED.value,
            gold_relevant_segment_ids=[100],
            gold_primary_segment_id=100,
        ),
        # c3: empty gold -> false match!
        AnnotationItem(
            comment_id=3,
            video_id="v1",
            transcript_id=10,
            transcript_version=1,
            category=AnnotationCategory.OFF_TOPIC.value,
            gold_relevant_segment_ids=[],
            gold_primary_segment_id=None,
        ),
        # c4: spam -> correctly excluded
        AnnotationItem(
            comment_id=4,
            video_id="v1",
            transcript_id=10,
            transcript_version=1,
            category=AnnotationCategory.SPAM.value,
            gold_relevant_segment_ids=[],
            gold_primary_segment_id=None,
            is_spam_or_noise=True,
        ),
        # c5: TXT transcript -> fabricated timestamp detected!
        AnnotationItem(
            comment_id=5,
            video_id="v2",
            transcript_id=20,
            transcript_version=1,
            category=AnnotationCategory.TXT_TRANSCRIPT.value,
            gold_relevant_segment_ids=[200],
            gold_primary_segment_id=200,
        ),
    ]

    preds = {
        (1, 10): EvaluationPrediction(
            comment_id=1,
            transcript_id=10,
            decision_status="matched_semantic",
            is_matched=True,
            predicted_segment_ids=[101],
            predicted_segment_indices=[1],
            predicted_segment_spans=[(10.0, 20.0)],
            predicted_topic_labels=["Pricing"],
        ),
        (2, 10): EvaluationPrediction(
            comment_id=2,
            transcript_id=10,
            decision_status="matched_semantic",
            is_matched=True,
            predicted_segment_ids=[101, 100],
            predicted_segment_indices=[1, 0],
            predicted_segment_spans=[(10.0, 20.0), (0.0, 10.0)],
        ),
        (3, 10): EvaluationPrediction(
            comment_id=3,
            transcript_id=10,
            decision_status="matched_semantic",
            is_matched=True,
            predicted_segment_ids=[102],
            predicted_segment_indices=[2],
        ),
        (4, 10): EvaluationPrediction(
            comment_id=4,
            transcript_id=10,
            decision_status="excluded",
            is_matched=False,
        ),
        (5, 20): EvaluationPrediction(
            comment_id=5,
            transcript_id=20,
            decision_status="matched_semantic",
            is_matched=True,
            predicted_segment_ids=[200],
            predicted_segment_indices=[0],
            predicted_segment_spans=[(5.0, 10.0)],  # fabricated non-null span on TXT!
        ),
    }

    seg_idx_map = {(10, 100): 0, (10, 101): 1, (10, 102): 2, (20, 200): 0}
    report = evaluate_predictions(
        annotations,
        preds,
        segment_index_by_id=seg_idx_map,
        txt_transcript_ids={20},
        n_boot=200,
        seed=42,
    )
    overall = report["overall"]
    cl = overall["comment_level"]
    assert cl["tp"] == 3 and cl["fp"] == 1 and cl["fn"] == 0 and cl["tn"] == 1
    assert cl["false_match_rate"] == pytest.approx(0.5)
    assert cl["coverage"] == pytest.approx(1.0)  # all 4 non-spam comments received >= 1 match

    sl = overall["segment_level"]
    assert sl["hit_at_1"]["mean"] == pytest.approx(2.0 / 3.0)
    assert sl["hit_at_3"]["mean"] == pytest.approx(1.0)
    assert sl["mrr"]["mean"] == pytest.approx((1.0 + 0.5 + 1.0) / 3.0)
    # Near-hit is tracked separately from primary exact hit
    assert sl["adjacent_near_hit_at_1"]["mean"] == pytest.approx(1.0 / 3.0)

    assert overall["topic_attribution"]["precision"] == pytest.approx(1.0)
    assert overall["topic_attribution"]["recall"] == pytest.approx(1.0)
    assert overall["timestamp_hit_rate"] == pytest.approx(1.0)
    assert overall["txt_timestamp_fabrication_rate"] == pytest.approx(1.0)
    assert overall["spam_exclusion_correctness"] == pytest.approx(1.0)

    ci = bootstrap_ci([0.0, 1.0, 1.0], n_boot=200, seed=42)
    assert 0.0 <= ci.ci_low <= ci.mean <= ci.ci_high <= 1.0

    # Part 7B revision Step R3: back-compat naming + strict metric + diagnostics.
    assert overall["detection"] == overall["comment_level"]
    strict = overall["strict"]
    # c1, c5 top-1 correct (strict TP); c2 detection-TP but wrong top-1 (strict FN);
    # c3 false match (strict FP, same as detection); c4 true negative (strict TN).
    assert (strict["tp"], strict["fp"], strict["fn"], strict["tn"]) == (2, 1, 1, 1)
    assert strict["precision"] == pytest.approx(2.0 / 3.0)
    assert strict["recall"] == pytest.approx(2.0 / 3.0)

    assert overall["fp_by_category"][AnnotationCategory.OFF_TOPIC.value] == 1
    assert sum(overall["fp_by_category"].values()) == overall["comment_level"]["fp"]

    spam_diag = overall["spam_module_diagnostic"]
    assert spam_diag["gold_spam_row_count"] == 1
    assert spam_diag["excluded_by_decision_status_count"] == 1
    assert spam_diag["flagged_is_spam_or_noise_count"] == 1

    assert overall["timestamp_hits"] == 1 and overall["timestamp_total"] == 1
    assert overall["spam_excluded"] == 1 and overall["spam_total"] == 1


def test_topic_attribution_is_null_with_reason_when_no_topics_exist():
    annotations = [
        AnnotationItem(
            comment_id=1,
            video_id="v1",
            transcript_id=10,
            transcript_version=1,
            category=AnnotationCategory.DIRECT_SEMANTIC.value,
            gold_relevant_segment_ids=[101],
            gold_primary_segment_id=101,
        ),
    ]
    preds = {
        (1, 10): EvaluationPrediction(
            comment_id=1,
            transcript_id=10,
            decision_status="matched_semantic",
            is_matched=True,
            predicted_segment_ids=[101],
            predicted_segment_indices=[0],
        ),
    }
    report = evaluate_predictions(annotations, preds, n_boot=50, seed=1)
    ta = report["overall"]["topic_attribution"]
    assert ta["precision"] is None
    assert ta["recall"] is None
    assert ta["reason"] == "no_topics_available"


def test_cohens_kappa_and_blind_sheet_and_validator(tmp_path: Path):
    assert compute_cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == pytest.approx(1.0)
    assert compute_cohens_kappa(["a", "a"], ["a", "a"]) == pytest.approx(1.0)

    db_path = tmp_path / "blind.db"
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    Base.metadata.create_all(engine)
    SF = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    now = datetime.now(timezone.utc)

    with SF() as db:
        v = Video(video_id="dQw4w9WgXcQ", url="https://youtu.be/dQw4w9WgXcQ", title="Blind", collected_at=now)
        db.add(v)
        db.flush()
        tx = Transcript(
            video_id=v.id,
            version_number=1,
            source_type=TranscriptSourceType.UPLOADED_TXT,
            status=TranscriptStatus.AVAILABLE,
            timestamp_available=False,
            raw_content="Seg 0 text",
            created_at=now,
        )
        db.add(tx)
        db.flush()
        seg = TranscriptSegment(transcript_id=tx.id, segment_index=0, start_seconds=None, end_seconds=None, text="Seg 0 text")
        db.add(seg)
        c = Comment(
            video_id=v.id,
            youtube_comment_id="yt_1",
            original_text="Nice point!",
            processed_text="Nice point!",
            collected_at=now,
        )
        db.add(c)
        db.commit()

        sheet = generate_blind_annotation_sheet(db, video_id="dQw4w9WgXcQ")
        assert sheet.timestamp_available is False
        assert len(sheet.segments) == 1
        assert sheet.segments[0].start_seconds is None
        assert len(sheet.comments) == 1

        seg_file, csv_file = export_blind_sheet_files(sheet, tmp_path / "out")
        seg_json = json.loads(seg_file.read_text(encoding="utf-8"))
        csv_text = csv_file.read_text(encoding="utf-8")
        assert "similarity" not in csv_text.lower()
        assert "predicted" not in csv_text.lower()
        assert seg_json["segments"][0]["start_seconds"] is None

        valid_map = {int(tx.id): {int(seg.id)}}
        good = [
            AnnotationItem(
                comment_id=int(c.id),
                video_id="dQw4w9WgXcQ",
                transcript_id=int(tx.id),
                transcript_version=1,
                category=AnnotationCategory.TXT_TRANSCRIPT.value,
                gold_relevant_segment_ids=[int(seg.id)],
                gold_primary_segment_id=int(seg.id),
            )
        ]
        rep_ok = validate_annotation_dataset(good, valid_segment_ids_by_transcript=valid_map)
        assert rep_ok.valid is True

        bad = [
            AnnotationItem(
                comment_id=int(c.id),
                video_id="dQw4w9WgXcQ",
                transcript_id=int(tx.id),
                transcript_version=1,
                category="unknown_cat",
                gold_relevant_segment_ids=[999999],
                gold_primary_segment_id=888888,
            )
        ]
        rep_bad = validate_annotation_dataset(bad, valid_segment_ids_by_transcript=valid_map, strict_targets=True)
        assert rep_bad.valid is False
        assert len(rep_bad.errors) >= 3
    engine.dispose()


# ---------------------------------------------------------------------------
# Part 7A.1 — bootstrap_ci edge cases
# ---------------------------------------------------------------------------


def test_bootstrap_ci_empty_returns_zeroed_result():
    ci = bootstrap_ci([], n_boot=100, seed=1)
    assert ci.n_samples == 0
    assert ci.mean == 0.0 and ci.ci_low == 0.0 and ci.ci_high == 0.0


def test_bootstrap_ci_single_value_is_degenerate():
    ci = bootstrap_ci([0.7], n_boot=100, seed=1)
    assert ci.n_samples == 1
    assert ci.mean == ci.ci_low == ci.ci_high == pytest.approx(0.7)


def test_bootstrap_ci_all_identical_values_is_degenerate():
    ci = bootstrap_ci([1.0, 1.0, 1.0, 1.0], n_boot=500, seed=1)
    assert ci.mean == ci.ci_low == ci.ci_high == pytest.approx(1.0)


def test_bootstrap_ci_fixed_seed_is_deterministic():
    values = [0.0, 0.0, 1.0, 1.0, 0.5]
    ci_a = bootstrap_ci(values, n_boot=300, seed=7)
    ci_b = bootstrap_ci(values, n_boot=300, seed=7)
    assert ci_a == ci_b


def test_bootstrap_ci_small_sample_ci_bounds_contain_mean():
    ci = bootstrap_ci([0.0, 1.0], n_boot=1000, seed=3)
    assert ci.ci_low <= ci.mean <= ci.ci_high
    assert 0.0 <= ci.ci_low and ci.ci_high <= 1.0


# ---------------------------------------------------------------------------
# Part 7A.1 — evaluate_predictions edge cases
# ---------------------------------------------------------------------------


def _ann(comment_id, transcript_id=10, category=AnnotationCategory.GENERIC.value, **kwargs):
    defaults = dict(
        comment_id=comment_id,
        video_id="v1",
        transcript_id=transcript_id,
        transcript_version=1,
        category=category,
        gold_relevant_segment_ids=[],
        gold_primary_segment_id=None,
    )
    defaults.update(kwargs)
    return AnnotationItem(**defaults)


def test_evaluate_predictions_empty_gold_and_predictions_everything_zero():
    report = evaluate_predictions([], {}, n_boot=50, seed=1)
    overall = report["overall"]
    cl = overall["comment_level"]
    assert cl["tp"] == cl["fp"] == cl["fn"] == cl["tn"] == 0
    assert cl["precision"] == 0.0 and cl["recall"] == 0.0 and cl["f1"] == 0.0
    assert cl["coverage"] == 0.0
    assert overall["timestamp_hit_rate"] is None
    assert overall["spam_exclusion_correctness"] is None


def test_evaluate_predictions_missing_prediction_for_annotation_is_skipped():
    anns = [_ann(1, gold_relevant_segment_ids=[101], gold_primary_segment_id=101)]
    report = evaluate_predictions(anns, {}, n_boot=50, seed=1)
    cl = report["overall"]["comment_level"]
    assert cl["tp"] == cl["fp"] == cl["fn"] == cl["tn"] == 0


def test_evaluate_predictions_all_correct_top1():
    anns = [
        _ann(1, gold_relevant_segment_ids=[100], gold_primary_segment_id=100),
        _ann(2, gold_relevant_segment_ids=[101], gold_primary_segment_id=101),
    ]
    preds = {
        (1, 10): EvaluationPrediction(
            comment_id=1, transcript_id=10, decision_status="matched_semantic",
            is_matched=True, predicted_segment_ids=[100], predicted_segment_indices=[0],
        ),
        (2, 10): EvaluationPrediction(
            comment_id=2, transcript_id=10, decision_status="matched_semantic",
            is_matched=True, predicted_segment_ids=[101], predicted_segment_indices=[1],
        ),
    }
    report = evaluate_predictions(anns, preds, n_boot=50, seed=1)
    cl = report["overall"]["comment_level"]
    assert cl["tp"] == 2 and cl["fp"] == 0 and cl["fn"] == 0
    assert cl["precision"] == pytest.approx(1.0) and cl["recall"] == pytest.approx(1.0)
    sl = report["overall"]["segment_level"]
    assert sl["hit_at_1"]["mean"] == pytest.approx(1.0)
    assert sl["mrr"]["mean"] == pytest.approx(1.0)


def test_evaluate_predictions_all_wrong_no_match_when_gold_expects_one():
    anns = [_ann(1, gold_relevant_segment_ids=[100], gold_primary_segment_id=100)]
    preds = {
        (1, 10): EvaluationPrediction(
            comment_id=1, transcript_id=10, decision_status="excluded", is_matched=False,
        ),
    }
    report = evaluate_predictions(anns, preds, n_boot=50, seed=1)
    cl = report["overall"]["comment_level"]
    assert cl["fn"] == 1 and cl["tp"] == 0
    assert cl["recall"] == 0.0
    sl = report["overall"]["segment_level"]
    assert sl["hit_at_1"]["mean"] == pytest.approx(0.0)


def test_evaluate_predictions_tie_at_rank_uses_first_listed_for_precision_at_1():
    # Two gold segments; predicted top-1 is one of them -> hit, but p@1 only credits exact slot 0.
    anns = [_ann(1, gold_relevant_segment_ids=[100, 101], gold_primary_segment_id=100,
                 category=AnnotationCategory.MULTIPLE_RELEVANT_SEGMENTS.value)]
    preds = {
        (1, 10): EvaluationPrediction(
            comment_id=1, transcript_id=10, decision_status="matched_semantic",
            is_matched=True, predicted_segment_ids=[101, 100], predicted_segment_indices=[1, 0],
        ),
    }
    report = evaluate_predictions(anns, preds, n_boot=50, seed=1)
    sl = report["overall"]["segment_level"]
    assert sl["precision_at_1"]["mean"] == pytest.approx(1.0)  # 101 is in gold set
    assert sl["recall_at_1"]["mean"] == pytest.approx(0.5)  # only 1 of 2 gold segs covered at rank 1
    assert sl["recall_at_3"]["mean"] == pytest.approx(1.0)


def test_evaluate_predictions_timestamp_hit_rate_none_when_no_timestamp_annotations():
    anns = [_ann(1, gold_relevant_segment_ids=[100], gold_primary_segment_id=100)]
    preds = {
        (1, 10): EvaluationPrediction(
            comment_id=1, transcript_id=10, decision_status="matched_semantic",
            is_matched=True, predicted_segment_ids=[100], predicted_segment_indices=[0],
        ),
    }
    report = evaluate_predictions(anns, preds, n_boot=50, seed=1)
    assert report["overall"]["timestamp_hit_rate"] is None


def test_evaluate_predictions_txt_fabrication_rate_zero_when_no_span_emitted():
    anns = [_ann(1, transcript_id=20, category=AnnotationCategory.TXT_TRANSCRIPT.value,
                 gold_relevant_segment_ids=[200], gold_primary_segment_id=200)]
    preds = {
        (1, 20): EvaluationPrediction(
            comment_id=1, transcript_id=20, decision_status="matched_semantic",
            is_matched=True, predicted_segment_ids=[200], predicted_segment_indices=[0],
            predicted_segment_spans=[(None, None)],
        ),
    }
    report = evaluate_predictions(anns, preds, txt_transcript_ids={20}, n_boot=50, seed=1)
    assert report["overall"]["txt_timestamp_fabrication_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Part 7A.1 — compute_cohens_kappa edge cases
# ---------------------------------------------------------------------------


def test_cohens_kappa_mismatched_length_raises():
    with pytest.raises(ValueError):
        compute_cohens_kappa(["a", "b"], ["a"])


def test_cohens_kappa_empty_raises():
    with pytest.raises(ValueError):
        compute_cohens_kappa([], [])


def test_cohens_kappa_complete_disagreement_is_negative_or_zero():
    kappa = compute_cohens_kappa(["a", "b", "a", "b"], ["b", "a", "b", "a"])
    assert kappa <= 0.0


# ---------------------------------------------------------------------------
# Part 7A.1 — validate_annotation_dataset edge cases
# ---------------------------------------------------------------------------


def test_validate_annotation_dataset_duplicate_pair_is_error():
    valid_map = {10: {100, 101}}
    items = [
        _ann(1, gold_relevant_segment_ids=[100], gold_primary_segment_id=100, category=AnnotationCategory.GENERIC.value),
        _ann(1, gold_relevant_segment_ids=[101], gold_primary_segment_id=101, category=AnnotationCategory.GENERIC.value),
    ]
    report = validate_annotation_dataset(items, valid_segment_ids_by_transcript=valid_map)
    assert any("duplicate" in e for e in report.errors)


def test_validate_annotation_dataset_multiple_segments_category_requires_two():
    valid_map = {10: {100}}
    items = [
        _ann(1, gold_relevant_segment_ids=[100], gold_primary_segment_id=100,
             category=AnnotationCategory.MULTIPLE_RELEVANT_SEGMENTS.value)
    ]
    report = validate_annotation_dataset(items, valid_segment_ids_by_transcript=valid_map)
    assert any("multiple_relevant_segments" in e for e in report.errors)


def test_validate_annotation_dataset_explicit_timestamp_requires_seconds():
    valid_map = {10: {100}}
    items = [
        _ann(1, gold_relevant_segment_ids=[100], gold_primary_segment_id=100,
             category=AnnotationCategory.EXPLICIT_TIMESTAMP.value)
    ]
    report = validate_annotation_dataset(items, valid_segment_ids_by_transcript=valid_map)
    assert any("explicit_timestamp" in e for e in report.errors)


def test_validate_annotation_dataset_empty_items_is_valid_with_target_warnings():
    report = validate_annotation_dataset([], valid_segment_ids_by_transcript={})
    assert report.valid is True
    assert report.total_items == 0
    assert len(report.warnings) == len(report.category_counts) or len(report.warnings) > 0


def test_validate_annotation_dataset_strict_targets_fails_when_under_quota():
    valid_map = {10: {100}}
    items = [_ann(1, category=AnnotationCategory.SPAM.value, is_spam_or_noise=True)]
    report = validate_annotation_dataset(
        items, valid_segment_ids_by_transcript=valid_map,
        category_targets={AnnotationCategory.SPAM.value: 5}, strict_targets=True,
    )
    assert report.valid is False


# ---------------------------------------------------------------------------
# Part 7A.1 — sampling protocol: determinism, stratification, lexical hard negatives
# ---------------------------------------------------------------------------


def test_stratified_sample_is_deterministic_for_fixed_seed():
    cands = [SamplingCandidate(comment_id=i, video_id=("v1" if i % 2 == 0 else "v2"), text=f"c{i}") for i in range(20)]
    a = stratified_sample_by_video(cands, target_count=6, seed=99)
    b = stratified_sample_by_video(cands, target_count=6, seed=99)
    assert a == b
    assert len(a) == 6


def test_stratified_sample_different_seed_can_differ():
    cands = [SamplingCandidate(comment_id=i, video_id=("v1" if i % 2 == 0 else "v2"), text=f"c{i}") for i in range(20)]
    a = stratified_sample_by_video(cands, target_count=10, seed=1)
    b = stratified_sample_by_video(cands, target_count=10, seed=2)
    assert a != b


def test_stratified_sample_spreads_across_videos_not_just_first():
    cands = (
        [SamplingCandidate(comment_id=i, video_id="v1", text=f"c{i}") for i in range(10)]
        + [SamplingCandidate(comment_id=100 + i, video_id="v2", text=f"c{i}") for i in range(10)]
    )
    selected = stratified_sample_by_video(cands, target_count=4, seed=5)
    assert any(cid < 100 for cid in selected)
    assert any(cid >= 100 for cid in selected)


def test_stratified_sample_target_exceeds_pool_returns_all():
    cands = [SamplingCandidate(comment_id=i, video_id="v1", text=f"c{i}") for i in range(3)]
    selected = stratified_sample_by_video(cands, target_count=50, seed=1)
    assert sorted(selected) == [0, 1, 2]


def test_stratified_sample_empty_pool_returns_empty():
    assert stratified_sample_by_video([], target_count=5, seed=1) == []


def test_select_hard_negatives_lexical_never_uses_similarity_and_is_deterministic():
    cands = [
        SamplingCandidate(comment_id=1, video_id="v1", text="pricing strategy for small business owners"),
        SamplingCandidate(comment_id=2, video_id="v1", text="I love this podcast so much"),
        SamplingCandidate(comment_id=3, video_id="v2", text="pricing models confuse small teams"),
    ]
    segments = ["our pricing strategy targets small business"]
    a = select_hard_negatives_lexical(cands, segments, target_count=5, seed=1, min_shared_tokens=2)
    b = select_hard_negatives_lexical(cands, segments, target_count=5, seed=1, min_shared_tokens=2)
    assert a == b
    assert set(a) <= {1, 3}  # comment 2 shares no keywords with the segment
    assert 2 not in a


def test_select_hard_negatives_lexical_empty_segments_yields_no_candidates():
    cands = [SamplingCandidate(comment_id=1, video_id="v1", text="pricing strategy for small business")]
    result = select_hard_negatives_lexical(cands, [], target_count=5, seed=1)
    assert result == []


def test_build_sampling_plan_covers_every_requested_category():
    cands = {
        "generic": [SamplingCandidate(comment_id=1, video_id="v1", text="nice video")],
        "spam": [SamplingCandidate(comment_id=2, video_id="v1", text="buy followers now")],
    }
    targets = {"generic": 1, "spam": 1, "off_topic": 0}
    plan = build_sampling_plan(cands, targets, seed=42)
    assert plan.selections["generic"] == [1]
    assert plan.selections["spam"] == [2]
    assert plan.selections["off_topic"] == []
    assert plan.seed == 42


# ---------------------------------------------------------------------------
# Part 7A.1 — feasibility census (synthetic disposable DB, never the live DB)
# ---------------------------------------------------------------------------


def test_feasibility_census_classifies_spam_generic_eligible_and_timestamp(tmp_path: Path):
    db_path = tmp_path / "census.db"
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    Base.metadata.create_all(engine)
    SF = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    now = datetime.now(timezone.utc)

    with SF() as db:
        v = Video(video_id="censusVid01", url="https://youtu.be/censusVid01", title="Census", collected_at=now)
        db.add(v)
        db.flush()

        rows = [
            ("buy cheap followers now http://spam.example", True),  # confirmed spam
            ("great video!", False),  # generic
            ("at 1:23 she makes a really good point about pricing", False),  # explicit timestamp + eligible
            ("I think the framing around retention in this episode was oversimplified", False),  # eligible
        ]
        for i, (text, is_spam) in enumerate(rows):
            c = Comment(
                video_id=v.id,
                youtube_comment_id=f"yt_{i}",
                original_text=text,
                processed_text=text,
                collected_at=now,
            )
            db.add(c)
            db.flush()
            db.add(CommentAnalysis(comment_id=c.id, is_spam=is_spam))
        db.commit()
    engine.dispose()

    report = run_feasibility_census(db_path)
    assert report.total.total_comments == 4
    assert report.total.confirmed_spam == 1
    assert report.total.generic_excluded == 1
    assert report.total.explicit_timestamp_candidates == 1
    assert report.total.semantic_eligible == 2  # timestamp comment + oversimplified comment
    assert len(report.per_video) == 1
    assert report.per_video[0].video_id == "censusVid01"
    assert report.quota_feasibility["spam"] == "infeasible_insufficient_candidates"


def test_feasibility_census_empty_db_has_zero_counts(tmp_path: Path):
    db_path = tmp_path / "empty_census.db"
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    Base.metadata.create_all(engine)
    engine.dispose()

    report = run_feasibility_census(db_path)
    assert report.total.total_comments == 0
    assert report.per_video == []
    assert report.quota_feasibility["explicit_timestamp"] == "infeasible_insufficient_candidates"


# ---------------------------------------------------------------------------
# Part 7A.1 — bracket-timestamp to SRT conversion (real timestamps, no fabrication)
# ---------------------------------------------------------------------------


def test_parse_bracket_timestamped_text_preserves_real_times_and_splits_on_markers():
    raw = "[00:00:00] Hello there.\n[00:00:04] Second phrase.\n[01:02:03] Hour-scale phrase."
    cues = parse_bracket_timestamped_text(raw)
    assert [c.start_seconds for c in cues] == [0.0, 4.0, 3723.0]
    assert cues[0].text == "Hello there."
    assert cues[1].text == "Second phrase."


def test_parse_bracket_timestamped_text_no_markers_returns_empty():
    assert parse_bracket_timestamped_text("plain text with no brackets at all") == []


def test_bracket_cues_to_srt_end_time_is_next_cues_start():
    cues = [
        BracketCue(start_seconds=0.0, text="first"),
        BracketCue(start_seconds=5.0, text="second"),
    ]
    srt = bracket_cues_to_srt(cues)
    assert "00:00:00,000 --> 00:00:05,000" in srt
    assert "first" in srt and "second" in srt


def test_bracket_cues_to_srt_last_cue_uses_documented_default_duration():
    cues = [BracketCue(start_seconds=10.0, text="only cue")]
    srt = bracket_cues_to_srt(cues, final_cue_duration_seconds=4.0)
    assert "00:00:10,000 --> 00:00:14,000" in srt


def test_bracket_cues_to_srt_empty_input_raises():
    with pytest.raises(ValueError):
        bracket_cues_to_srt([])


def test_convert_bracket_text_to_srt_round_trips_through_real_app_srt_parser():
    from app.services.transcript_service import parse_srt

    raw = "[00:00:00] alpha beta\n[00:00:03] gamma delta\n[00:00:09] epsilon"
    srt_text = convert_bracket_text_to_srt(raw)
    cues = parse_srt(srt_text)
    assert [c.start_seconds for c in cues] == [0.0, 3.0, 9.0]
    assert [c.end_seconds for c in cues] == [3.0, 9.0, 13.0]
    assert [c.text for c in cues] == ["alpha beta", "gamma delta", "epsilon"]
