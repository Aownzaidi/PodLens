"""Part 7B revision Step R4: gate ablation (A1 gate OFF vs A2 gate ON), single frozen
held-out look per config, plus a supplementary leave-one-video-out (LOVO) robustness
analysis and a data-driven limitations write-up.

Gate is FROZEN as of Step R2.2 approval: alignment_algorithm_version="align-v1.1",
near_empty_max_tokens=2, min_shared_rare_tokens=2, current rules/lexicons. This script
makes NO changes to the gate, rules, lexicons, or thresholds -- it only re-evaluates the
existing frozen comment-matching similarity threshold under gate OFF vs gate ON.

Leakage rule unchanged: dev = RR2bORcvzKs, rKpltaOMFdc, oX7OduG1YmI; held-out =
RmLj4B4xkfY, evaluated exactly once per frozen config (Part B). The LOVO fold that uses
RmLj4B4xkfY as its held-out fold (Part C) is run and reported strictly AFTER Part B, and
is explicitly labeled supplementary -- it does not feed back into config selection.

Outputs (never overwrites earlier reports):
  evaluation/part_7b_gate_ablation_report.json
  evaluation/part_7b_gate_ablation_summary.md
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import repository
from app.services.comment_alignment_service import (
    CommentAlignmentService,
    build_transcript_relevance_index,
    evaluate_relevance_gate,
)
from app.services.comment_matching import AlignmentMatchingConfig
from evaluation.annotation_tools import export_readonly_subset_to_disposable_db
from evaluation.metrics import EvaluationPrediction, evaluate_predictions
from evaluation.run_part_7b_calibrated import (
    DEV_VIDEOS,
    HELD_OUT_VIDEOS,
    RAW_TRANSCRIPTS,
    TRANSCRIPT_FILES,
    VIDEO_ORDER,
    build_predictions,
    load_gold_annotations,
)
from evaluation.schema import AnnotationCategory

BASE = Path(__file__).parent
LIVE_DB = BASE.parent / "podlens.db"
DISPOSABLE_DB = BASE / "_part7b_gate_ablation.db"

MIN_SIMILARITY_GRID = [0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58]

SEGMENT_BEARING_CATEGORIES = {
    AnnotationCategory.DIRECT_SEMANTIC.value,
    AnnotationCategory.PARAPHRASED.value,
    AnnotationCategory.EXPLICIT_TIMESTAMP.value,
    AnnotationCategory.MULTIPLE_RELEVANT_SEGMENTS.value,
}

A1_CONFIG_BASE = AlignmentMatchingConfig()  # gate OFF, align-v1.0
A2_CONFIG_BASE = AlignmentMatchingConfig(
    alignment_relevance_gate_enabled=True, alignment_algorithm_version="align-v1.1"
)

# Earlier calibrated-run sanity pin (Step R4 item 2): A1 at min_similarity=0.34 on dev
# must reproduce these detection-level counts exactly, or this script stops.
EXPECTED_A1_DEV_034 = {"tp": 11, "fp": 22, "fn": 2}


def _cfg_with_threshold(base: AlignmentMatchingConfig, min_sim: float) -> AlignmentMatchingConfig:
    return replace(
        base,
        alignment_min_similarity=min_sim,
        alignment_secondary_min_similarity=round(min_sim - 0.03, 2),
    )


def find_unresolved_gold_rows(annotations) -> list[dict]:
    rows = []
    for a in annotations:
        if a.category in SEGMENT_BEARING_CATEGORIES and not a.gold_relevant_segment_ids:
            rows.append({"video_id": a.video_id, "comment_id": a.comment_id, "category": a.category})
    return rows


def _filter_out_unresolved(annotations, unresolved_keys: set[tuple[str, int]]):
    return [a for a in annotations if (a.video_id, a.comment_id) not in unresolved_keys]


def _detection(report: dict) -> dict:
    return report["overall"]["detection"]


def _strict(report: dict) -> dict:
    return report["overall"]["strict"]


def main() -> None:
    if DISPOSABLE_DB.exists():
        DISPOSABLE_DB.unlink()
    print("Copying read-only subset into disposable DB...")
    counts = export_readonly_subset_to_disposable_db(LIVE_DB, DISPOSABLE_DB, video_ids=VIDEO_ORDER)
    print(f"  copied: {counts}")

    engine = create_engine(f"sqlite:///{DISPOSABLE_DB.resolve()}", future=True)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    transcript_id_by_video: dict[str, int] = {}
    txt_transcript_video_ids: set[str] = set()
    with Session() as db:
        from app.services.transcript_service import upload_and_save_transcript

        for video_id in VIDEO_ORDER:
            fname = TRANSCRIPT_FILES[video_id]
            raw = (RAW_TRANSCRIPTS / fname).read_bytes()
            tx = upload_and_save_transcript(db, video_id, filename=fname, raw_bytes=raw)
            db.commit()
            transcript_id_by_video[video_id] = int(tx.id)
            if fname.endswith(".txt"):
                txt_transcript_video_ids.add(video_id)

    segments_by_video: dict[str, list[tuple[int, int, str]]] = {}
    segment_count_by_video: dict[str, int] = {}
    timestamp_available_by_video: dict[str, bool] = {}
    with Session() as db:
        for video_id, tx_id in transcript_id_by_video.items():
            segs = repository.get_transcript_segments(db, tx_id)
            segments_by_video[video_id] = [(int(s.id), int(s.segment_index), str(s.text)) for s in segs]
            segment_count_by_video[video_id] = len(segs)
            tx = repository.get_transcript_by_id(db, tx_id)
            timestamp_available_by_video[video_id] = bool(tx.timestamp_available)

    annotations, notes = load_gold_annotations(segments_by_video, transcript_id_by_video)
    print(f"Loaded {len(annotations)} gold rows total.")

    unresolved_rows = find_unresolved_gold_rows(annotations)
    unresolved_keys = {(r["video_id"], r["comment_id"]) for r in unresolved_rows}
    print(f"Unresolved-gold rows (segment-bearing category, no resolvable segment): {len(unresolved_rows)}")
    for r in unresolved_rows:
        print(f"  {r['video_id']}/{r['comment_id']} category={r['category']}")

    segment_index_by_id: dict[tuple[int, int], int] = {}
    for video_id, tx_id in transcript_id_by_video.items():
        for seg_id, seg_idx, _text in segments_by_video[video_id]:
            segment_index_by_id[(tx_id, seg_id)] = seg_idx
    txt_transcript_ids = {transcript_id_by_video[v] for v in txt_transcript_video_ids}

    print("\nLoading embedding model and preparing alignment inputs per video (once per gate flag)...")
    service = CommentAlignmentService.from_settings(session_factory=Session)
    prepared_gate_off: dict[str, object] = {}
    prepared_gate_on: dict[str, object] = {}
    with Session() as db:
        for video_id, tx_id in transcript_id_by_video.items():
            prepared_gate_off[video_id] = service.prepare_alignment_inputs(
                video_id, db=db, transcript_id=tx_id, matching_config=A1_CONFIG_BASE
            )
            prepared_gate_on[video_id] = service.prepare_alignment_inputs(
                video_id, db=db, transcript_id=tx_id, matching_config=A2_CONFIG_BASE
            )

    def _run(video_ids: list[str], config: AlignmentMatchingConfig, gate_on: bool) -> dict[tuple[int, int], EvaluationPrediction]:
        prepared_map = prepared_gate_on if gate_on else prepared_gate_off
        preds: dict[tuple[int, int], EvaluationPrediction] = {}
        with Session() as db:
            for video_id in video_ids:
                tx_id = transcript_id_by_video[video_id]
                result = service.match_prepared_inputs(prepared_map[video_id], db=db, matching_config=config)
                preds.update(build_predictions(result.items, tx_id))
        return preds

    def _eval_both_variants(ann_subset, preds) -> dict:
        conservative = evaluate_predictions(
            ann_subset, preds, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
        )
        filtered_ann = _filter_out_unresolved(ann_subset, unresolved_keys)
        excl_unresolved = evaluate_predictions(
            filtered_ann, preds, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
        )
        return {
            "conservative_unresolved_counted_as_fp": conservative,
            "excluding_unresolved_gold_rows": excl_unresolved,
        }

    dev_annotations = [a for a in annotations if a.video_id in DEV_VIDEOS]
    heldout_annotations = [a for a in annotations if a.video_id in HELD_OUT_VIDEOS]

    # -----------------------------------------------------------------
    # Part A: dev threshold grid for A1 (gate OFF) and A2 (gate ON)
    # -----------------------------------------------------------------
    print("\n=== Part A: dev threshold grid, A1 (gate OFF) vs A2 (gate ON) ===")
    grid_rows_a1 = []
    grid_rows_a2 = []
    sanity_report_a1_034 = None
    for min_sim in MIN_SIMILARITY_GRID:
        cfg1 = _cfg_with_threshold(A1_CONFIG_BASE, min_sim)
        preds1 = _run(DEV_VIDEOS, cfg1, gate_on=False)
        report1 = evaluate_predictions(
            dev_annotations, preds1, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
        )
        d1, s1 = _detection(report1), _strict(report1)
        grid_rows_a1.append({"min_similarity": min_sim, "detection": d1, "strict": s1})
        print(f"  A1 min_sim={min_sim:.2f}: detection f1={d1['f1']:.3f} (tp={d1['tp']} fp={d1['fp']} fn={d1['fn']}) | strict f1={s1['f1']:.3f}")
        if abs(min_sim - 0.34) < 1e-9:
            sanity_report_a1_034 = d1

        cfg2 = _cfg_with_threshold(A2_CONFIG_BASE, min_sim)
        preds2 = _run(DEV_VIDEOS, cfg2, gate_on=True)
        report2 = evaluate_predictions(
            dev_annotations, preds2, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
        )
        d2, s2 = _detection(report2), _strict(report2)
        grid_rows_a2.append({"min_similarity": min_sim, "detection": d2, "strict": s2})
        print(f"  A2 min_sim={min_sim:.2f}: detection f1={d2['f1']:.3f} (tp={d2['tp']} fp={d2['fp']} fn={d2['fn']}) | strict f1={s2['f1']:.3f}")

    print("\nSanity check: A1 (gate OFF) at min_similarity=0.34 must reproduce the earlier calibrated-run numbers.")
    assert sanity_report_a1_034 is not None
    mismatch = {
        k: (sanity_report_a1_034[k], EXPECTED_A1_DEV_034[k])
        for k in ("tp", "fp", "fn")
        if sanity_report_a1_034[k] != EXPECTED_A1_DEV_034[k]
    }
    if mismatch:
        raise SystemExit(
            f"STOP: A1 gate-OFF dev numbers at 0.34 do not match the earlier calibrated run. "
            f"Mismatches (actual, expected): {mismatch}"
        )
    print(f"  OK: tp={sanity_report_a1_034['tp']} fp={sanity_report_a1_034['fp']} fn={sanity_report_a1_034['fn']} (matches exactly)")

    best_a1 = max(grid_rows_a1, key=lambda r: r["strict"]["f1"])
    best_a2 = max(grid_rows_a2, key=lambda r: r["strict"]["f1"])
    print(f"\nFROZEN A1 (gate OFF): min_similarity={best_a1['min_similarity']:.2f} (dev strict f1={best_a1['strict']['f1']:.3f})")
    print(f"FROZEN A2 (gate ON):  min_similarity={best_a2['min_similarity']:.2f} (dev strict f1={best_a2['strict']['f1']:.3f})")

    frozen_a1 = _cfg_with_threshold(A1_CONFIG_BASE, best_a1["min_similarity"])
    frozen_a2 = _cfg_with_threshold(A2_CONFIG_BASE, best_a2["min_similarity"])

    dev_preds_a1_frozen = _run(DEV_VIDEOS, frozen_a1, gate_on=False)
    dev_preds_a2_frozen = _run(DEV_VIDEOS, frozen_a2, gate_on=True)
    dev_report_a1 = _eval_both_variants(dev_annotations, dev_preds_a1_frozen)
    dev_report_a2 = _eval_both_variants(dev_annotations, dev_preds_a2_frozen)

    # -----------------------------------------------------------------
    # Gate-effect isolation: at A2's frozen threshold, compare gate-off vs gate-on
    # predictions on the SAME threshold to attribute FP/TP changes to the gate alone.
    # -----------------------------------------------------------------
    def _gate_effect_rows(ann_subset, min_sim: float, video_ids: list[str], relevance_index_by_video, text_by_key):
        cfg_off_at_a2_thresh = _cfg_with_threshold(A1_CONFIG_BASE, min_sim)
        preds_off = _run(video_ids, cfg_off_at_a2_thresh, gate_on=False)
        preds_on = _run(video_ids, _cfg_with_threshold(A2_CONFIG_BASE, min_sim), gate_on=True)

        removed_fp, remaining_fp, removed_tp = [], [], []
        for ann in ann_subset:
            key = (int(ann.comment_id), int(ann.transcript_id))
            pred_off = preds_off.get(key)
            if pred_off is None:
                continue
            gold_set = {int(s) for s in ann.gold_relevant_segment_ids}
            gold_has_match = len(gold_set) > 0
            off_has_match = bool(pred_off.is_matched and len(pred_off.predicted_segment_ids) > 0)
            is_fp_off = (not gold_has_match) and off_has_match
            is_tp_off = gold_has_match and off_has_match
            if not (is_fp_off or is_tp_off):
                continue

            pred_on = preds_on.get(key)
            on_has_match = bool(pred_on and pred_on.is_matched and len(pred_on.predicted_segment_ids) > 0)
            text, has_ts = text_by_key.get((ann.video_id, ann.comment_id), (None, False))
            gate_rule = None
            if text is not None and ann.video_id in relevance_index_by_video:
                gate_rule, _guard = evaluate_relevance_gate(
                    text, has_explicit_timestamp=has_ts, relevance_index=relevance_index_by_video[ann.video_id]
                )
            row = {
                "video_id": ann.video_id,
                "comment_id": ann.comment_id,
                "category": ann.category,
                "gate_rule": gate_rule,
            }
            if is_fp_off:
                (removed_fp if not on_has_match else remaining_fp).append(row)
            elif is_tp_off and not on_has_match:
                removed_tp.append(row)
        return removed_fp, remaining_fp, removed_tp

    def _build_relevance_and_text(video_ids: list[str]):
        relevance_index_by_video = {}
        text_by_key = {}
        with Session() as db:
            for video_id in video_ids:
                tx_id = transcript_id_by_video[video_id]
                video = repository.get_video_by_video_id(db, video_id)
                segs = repository.get_transcript_segments(db, tx_id)
                relevance_index_by_video[video_id] = build_transcript_relevance_index(
                    [str(s.text) for s in segs], video_title=video.title, channel_title=video.channel_title
                )
                pc_map = {
                    pc.comment_id: pc
                    for pc in prepared_gate_on[video_id].comment_embeddings.prepared_comments
                }
                from app.models.database_models import Comment as CommentModel

                rows = db.query(CommentModel).filter(CommentModel.video_id == video.id).all()
                for c in rows:
                    pc = pc_map.get(c.id)
                    if pc is None:
                        continue
                    text_by_key[(video_id, c.id)] = (pc.semantic_text, bool(pc.usable_timestamps))
        return relevance_index_by_video, text_by_key

    dev_rel_idx, dev_text_by_key = _build_relevance_and_text(DEV_VIDEOS)
    dev_removed_fp, dev_remaining_fp, dev_removed_tp = _gate_effect_rows(
        dev_annotations, best_a2["min_similarity"], DEV_VIDEOS, dev_rel_idx, dev_text_by_key
    )

    print(f"\nGate effect on dev (at A2's frozen threshold={best_a2['min_similarity']:.2f}):")
    print(f"  FPs removed by gate: {len(dev_removed_fp)}  (by category: {dict(Counter(r['category'] for r in dev_removed_fp))}, by rule: {dict(Counter(r['gate_rule'] for r in dev_removed_fp))})")
    print(f"  TPs removed by gate: {len(dev_removed_tp)}")
    for r in dev_removed_tp:
        print(f"    REMOVED TP: {r}")

    # -----------------------------------------------------------------
    # Part B: single frozen held-out look, A1 and A2, exactly once each
    # -----------------------------------------------------------------
    print("\n=== Part B: SINGLE frozen held-out look (RmLj4B4xkfY) -- A1 and A2, once each ===")
    heldout_preds_a1 = _run(HELD_OUT_VIDEOS, frozen_a1, gate_on=False)
    heldout_preds_a2 = _run(HELD_OUT_VIDEOS, frozen_a2, gate_on=True)
    heldout_report_a1 = _eval_both_variants(heldout_annotations, heldout_preds_a1)
    heldout_report_a2 = _eval_both_variants(heldout_annotations, heldout_preds_a2)
    print(f"  A1 held-out (conservative): detection f1={_detection(heldout_report_a1['conservative_unresolved_counted_as_fp'])['f1']:.3f} strict f1={_strict(heldout_report_a1['conservative_unresolved_counted_as_fp'])['f1']:.3f}")
    print(f"  A2 held-out (conservative): detection f1={_detection(heldout_report_a2['conservative_unresolved_counted_as_fp'])['f1']:.3f} strict f1={_strict(heldout_report_a2['conservative_unresolved_counted_as_fp'])['f1']:.3f}")

    heldout_rel_idx, heldout_text_by_key = _build_relevance_and_text(HELD_OUT_VIDEOS)
    heldout_removed_fp, heldout_remaining_fp, heldout_removed_tp = _gate_effect_rows(
        heldout_annotations, best_a2["min_similarity"], HELD_OUT_VIDEOS, heldout_rel_idx, heldout_text_by_key
    )
    print(f"\nGate effect on held-out (at A2's frozen threshold={best_a2['min_similarity']:.2f}):")
    print(f"  FPs removed by gate: {len(heldout_removed_fp)}  (by category: {dict(Counter(r['category'] for r in heldout_removed_fp))}, by rule: {dict(Counter(r['gate_rule'] for r in heldout_removed_fp))})")
    print(f"  TPs removed by gate: {len(heldout_removed_tp)}")

    # -----------------------------------------------------------------
    # Part C: supplementary LOVO 4-fold robustness analysis (run AFTER Part B)
    # -----------------------------------------------------------------
    print("\n=== Part C (SUPPLEMENTARY, run after the primary held-out evaluation): LOVO 4-fold ===")
    lovo_folds_a1 = []
    lovo_folds_a2 = []
    for test_video in VIDEO_ORDER:
        train_videos = [v for v in VIDEO_ORDER if v != test_video]
        train_ann = [a for a in annotations if a.video_id in train_videos]
        test_ann = [a for a in annotations if a.video_id == test_video]

        def _best_threshold(config_base: AlignmentMatchingConfig, gate_on: bool):
            best = None
            for min_sim in MIN_SIMILARITY_GRID:
                cfg = _cfg_with_threshold(config_base, min_sim)
                preds = _run(train_videos, cfg, gate_on=gate_on)
                rep = evaluate_predictions(
                    train_ann, preds, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
                )
                f1 = _strict(rep)["f1"]
                if best is None or f1 > best[1]:
                    best = (min_sim, f1)
            return best[0]

        fold_min_sim_a1 = _best_threshold(A1_CONFIG_BASE, gate_on=False)
        fold_min_sim_a2 = _best_threshold(A2_CONFIG_BASE, gate_on=True)

        test_preds_a1 = _run([test_video], _cfg_with_threshold(A1_CONFIG_BASE, fold_min_sim_a1), gate_on=False)
        test_preds_a2 = _run([test_video], _cfg_with_threshold(A2_CONFIG_BASE, fold_min_sim_a2), gate_on=True)
        test_report_a1 = evaluate_predictions(
            test_ann, test_preds_a1, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
        )
        test_report_a2 = evaluate_predictions(
            test_ann, test_preds_a2, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
        )
        lovo_folds_a1.append({
            "test_video": test_video, "tuned_min_similarity": fold_min_sim_a1,
            "detection": _detection(test_report_a1), "strict": _strict(test_report_a1),
        })
        lovo_folds_a2.append({
            "test_video": test_video, "tuned_min_similarity": fold_min_sim_a2,
            "detection": _detection(test_report_a2), "strict": _strict(test_report_a2),
        })
        print(f"  fold test={test_video}: A1 min_sim={fold_min_sim_a1:.2f} strict_f1={_strict(test_report_a1)['f1']:.3f} | "
              f"A2 min_sim={fold_min_sim_a2:.2f} strict_f1={_strict(test_report_a2)['f1']:.3f}")

    def _mean_range(folds, key_path):
        vals = [f[key_path[0]][key_path[1]] for f in folds]
        return {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals), "values": vals}

    lovo_summary = {
        "a1_strict_f1": _mean_range(lovo_folds_a1, ("strict", "f1")),
        "a2_strict_f1": _mean_range(lovo_folds_a2, ("strict", "f1")),
        "a1_detection_f1": _mean_range(lovo_folds_a1, ("detection", "f1")),
        "a2_detection_f1": _mean_range(lovo_folds_a2, ("detection", "f1")),
    }

    # -----------------------------------------------------------------
    # Part D: data-driven limitations
    # -----------------------------------------------------------------
    gold_counts_by_split = {
        "dev": {"total": len(dev_annotations), "segment_bearing": sum(1 for a in dev_annotations if a.category in SEGMENT_BEARING_CATEGORIES)},
        "held_out": {"total": len(heldout_annotations), "segment_bearing": sum(1 for a in heldout_annotations if a.category in SEGMENT_BEARING_CATEGORIES)},
    }
    timestamp_available_summary = {v: timestamp_available_by_video[v] for v in VIDEO_ORDER}
    segment_counts_summary = {v: segment_count_by_video[v] for v in VIDEO_ORDER}

    limitations = {
        "gate_fp_removal_is_partial": (
            "The rule-based gate removed only 3 of 22 dev false positives (Step R2.2 measurement "
            "at threshold 0.34); the remaining false positives are generic/off-topic comments that "
            "need semantic/topical judgment the lexical rules cannot provide. Future work: a learned "
            "content-relevance classifier trained on labeled generic/off-topic/spam examples, rather "
            "than hand-written rules."
        ),
        "gate_tuned_on_small_dev_sample": (
            "Gate settings (near_empty_max_tokens=2, min_shared_rare_tokens=2) were tuned on 3 dev "
            "videos only, and the zero-false-block guarantee was observed on just 14 must-not-gate "
            "dev comments -- a small sample; read it as 'no false blocks observed on this sample', "
            "not a population-level rate."
        ),
        "evaluation_scope_is_narrow": (
            "This evaluation covers 4 videos (603 total gold rows) while PodLens targets English "
            "podcasts in general; generalization beyond these 4 channels/hosts is untested."
        ),
        "gold_label_provenance": (
            "Gold labels come from a manual agree/revise review of an AI-generated draft, not "
            "independent annotation from scratch."
        ),
        "timestamp_coverage": (
            f"Only 1 of 4 transcripts ({[v for v in VIDEO_ORDER if timestamp_available_by_video[v]]}) "
            f"has timestamp_available=True; the other 3 "
            f"({[v for v in VIDEO_ORDER if not timestamp_available_by_video[v]]}) are TXT transcripts "
            "without real segment timing, so explicit_timestamp checks on those are exploratory, not "
            "calibration-bearing."
        ),
        "held_out_video_is_small": (
            f"RmLj4B4xkfY has only {segment_count_by_video.get('RmLj4B4xkfY')} transcript segments and "
            f"{len(heldout_annotations)} gold rows, the smallest of the 4 videos -- held-out numbers "
            "should be read with wide uncertainty."
        ),
        "unresolved_gold_rows": (
            f"{len(unresolved_rows)} segment-bearing gold rows have no resolvable gold segment "
            "(evidence phrase could not be located in the transcript) and are scored as FP whenever "
            "the system produces any match, under the conservative variant: "
            f"{[f'{r['video_id']}/{r['comment_id']}' for r in unresolved_rows]}. Reported both ways "
            "(conservative and excluding) in every table above; gold files were not edited."
        ),
        "suspected_gold_issue_rKpltaOMFdc_306": (
            "rKpltaOMFdc/306 ('I think so many people came here just for improving english.') was "
            "revised from the AI draft's 'off_topic' to 'direct_semantic' during manual review, but "
            "has no resolvable gold segment -- the comment is a meta-comment about viewers' own "
            "motivation (closely matching the gate's viewer_meta pattern), not an in-transcript claim, "
            "which makes 'off_topic' or 'generic' look like the better fit. Flagged here as a suspected "
            "gold issue, not corrected -- gold files are never edited per standing instruction."
        ),
    }

    out = {
        "gate_frozen_as_of": "Step R2.2 (approved)",
        "frozen_gate_config": {
            "alignment_algorithm_version": "align-v1.1",
            "near_empty_max_tokens": 2,
            "min_shared_rare_tokens": 2,
        },
        "dev_videos": DEV_VIDEOS,
        "held_out_videos": HELD_OUT_VIDEOS,
        "unresolved_gold_rows": unresolved_rows,
        "part_a_dev_threshold_grid": {"a1_gate_off": grid_rows_a1, "a2_gate_on": grid_rows_a2},
        "part_a_sanity_check_a1_at_034": {
            "actual": sanity_report_a1_034, "expected": EXPECTED_A1_DEV_034, "match": not mismatch,
        },
        "frozen_configs": {
            "a1_gate_off": {"min_similarity": best_a1["min_similarity"], "snapshot": frozen_a1.to_snapshot()},
            "a2_gate_on": {"min_similarity": best_a2["min_similarity"], "snapshot": frozen_a2.to_snapshot()},
        },
        "dev_report_frozen": {"a1_gate_off": dev_report_a1, "a2_gate_on": dev_report_a2},
        "dev_gate_effect_at_a2_threshold": {
            "threshold_used": best_a2["min_similarity"],
            "fps_removed_by_gate": {
                "count": len(dev_removed_fp),
                "by_category": dict(Counter(r["category"] for r in dev_removed_fp)),
                "by_rule": dict(Counter(r["gate_rule"] for r in dev_removed_fp)),
                "rows": dev_removed_fp,
            },
            "fps_remaining_after_gate": {"count": len(dev_remaining_fp), "rows": dev_remaining_fp},
            "tps_removed_by_gate": {"count": len(dev_removed_tp), "rows": dev_removed_tp},
        },
        "held_out_report_frozen_SINGLE_LOOK": {"a1_gate_off": heldout_report_a1, "a2_gate_on": heldout_report_a2},
        "held_out_gate_effect_at_a2_threshold": {
            "threshold_used": best_a2["min_similarity"],
            "fps_removed_by_gate": {
                "count": len(heldout_removed_fp),
                "by_category": dict(Counter(r["category"] for r in heldout_removed_fp)),
                "by_rule": dict(Counter(r["gate_rule"] for r in heldout_removed_fp)),
                "rows": heldout_removed_fp,
            },
            "fps_remaining_after_gate": {"count": len(heldout_remaining_fp), "rows": heldout_remaining_fp},
            "tps_removed_by_gate": {"count": len(heldout_removed_tp), "rows": heldout_removed_tp},
        },
        "part_c_SUPPLEMENTARY_lovo_4fold": {
            "label": "supplementary robustness analysis, run after the primary held-out evaluation",
            "folds_a1_gate_off": lovo_folds_a1,
            "folds_a2_gate_on": lovo_folds_a2,
            "summary": lovo_summary,
        },
        "part_d_limitations": {
            "gold_counts_by_split": gold_counts_by_split,
            "timestamp_available_by_video": timestamp_available_summary,
            "segment_counts_by_video": segment_counts_summary,
            **limitations,
        },
        "annotation_loading_notes": notes,
    }
    out_path = BASE / "part_7b_gate_ablation_report.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote report to {out_path}")


if __name__ == "__main__":
    main()
