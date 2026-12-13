"""Pure Stage 7 evaluation metrics, bootstrap CIs, and near-hit reporting."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class EvaluationPrediction:
    """System or baseline prediction for one annotated comment."""

    comment_id: int
    transcript_id: int
    decision_status: str
    is_matched: bool
    predicted_segment_ids: list[int] = field(default_factory=list)
    predicted_segment_indices: list[int] = field(default_factory=list)
    predicted_segment_spans: list[tuple[float | None, float | None]] = field(default_factory=list)
    predicted_topic_labels: list[str] = field(default_factory=list)
    predicted_topic_ids: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    ci_low: float
    ci_high: float
    n_samples: int


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> BootstrapCI:
    """Compute percentile bootstrap 95% CI; note small-sample uncertainty when n_samples is small."""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return BootstrapCI(mean=0.0, ci_low=0.0, ci_high=0.0, n_samples=0)
    mean_val = float(np.mean(arr))
    if arr.size == 1 or np.all(arr == arr[0]):
        return BootstrapCI(mean=mean_val, ci_low=mean_val, ci_high=mean_val, n_samples=int(arr.size))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return BootstrapCI(
        mean=mean_val,
        ci_low=float(lo),
        ci_high=float(hi),
        n_samples=int(arr.size),
    )


def evaluate_predictions(
    annotations: Sequence,
    predictions_by_key: dict[tuple[int, int], EvaluationPrediction],
    *,
    segment_index_by_id: dict[tuple[int, int], int] | None = None,
    txt_transcript_ids: set[int] | None = None,
    timestamp_tolerance_seconds: float = 10.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Compute all Stage 7 Section 3.2 metrics overall and per category."""
    seg_idx_map = segment_index_by_id or {}
    txt_ids = txt_transcript_ids or set()

    def _compute_slice(slice_items: Sequence) -> dict[str, object]:
        tp = fp = fn = tn = 0
        s_tp = s_fp = s_fn = s_tn = 0
        eligible_count = 0
        covered_eligible = 0

        p1_list: list[float] = []
        p3_list: list[float] = []
        r1_list: list[float] = []
        r3_list: list[float] = []
        h1_list: list[float] = []
        h3_list: list[float] = []
        mrr_list: list[float] = []
        near_h1_list: list[float] = []
        near_h3_list: list[float] = []

        topic_tp = topic_fp = topic_fn = 0
        ts_total = 0
        ts_hits = 0
        txt_checked = 0
        txt_fabricated = 0
        spam_total = 0
        spam_excluded = 0

        for ann in slice_items:
            key = (int(ann.comment_id), int(ann.transcript_id))
            pred = predictions_by_key.get(key)
            if pred is None:
                continue

            gold_set = {int(s) for s in ann.gold_relevant_segment_ids}
            gold_has_match = len(gold_set) > 0
            pred_has_match = bool(pred.is_matched and len(pred.predicted_segment_ids) > 0)

            if gold_has_match and pred_has_match:
                tp += 1
            elif not gold_has_match and pred_has_match:
                fp += 1
            elif gold_has_match and not pred_has_match:
                fn += 1
            else:
                tn += 1

            # Strict: TP requires the top-1 predicted segment to actually be gold.
            # A detection TP whose top-1 is wrong counts as strict FN, not strict TP.
            strict_top1_correct = (
                gold_has_match
                and pred_has_match
                and bool(pred.predicted_segment_ids)
                and int(pred.predicted_segment_ids[0]) in gold_set
            )
            if gold_has_match and strict_top1_correct:
                s_tp += 1
            elif not gold_has_match and pred_has_match:
                s_fp += 1
            elif gold_has_match and not strict_top1_correct:
                s_fn += 1
            else:
                s_tn += 1

            if not ann.is_spam_or_noise:
                eligible_count += 1
                if pred_has_match:
                    covered_eligible += 1
            else:
                spam_total += 1
                if not pred_has_match and pred.decision_status == "excluded":
                    spam_excluded += 1

            if gold_has_match:
                preds = [int(s) for s in pred.predicted_segment_ids]
                top1 = preds[:1]
                top3 = preds[:3]
                p1_list.append(1.0 if (top1 and top1[0] in gold_set) else 0.0)
                p3_list.append(sum(1 for s in top3 if s in gold_set) / float(len(top3)) if top3 else 0.0)
                r1_list.append(sum(1 for s in top1 if s in gold_set) / float(len(gold_set)))
                r3_list.append(sum(1 for s in top3 if s in gold_set) / float(len(gold_set)))
                h1_list.append(1.0 if any(s in gold_set for s in top1) else 0.0)
                h3_list.append(1.0 if any(s in gold_set for s in top3) else 0.0)

                rr = 0.0
                for rank_idx, sid in enumerate(preds, start=1):
                    if sid in gold_set:
                        rr = 1.0 / float(rank_idx)
                        break
                mrr_list.append(rr)

                # Adjacent-segment near-hit reported separately (|idx - gold_idx| == 1, non-exact)
                gold_indices = {
                    seg_idx_map[(int(ann.transcript_id), gid)]
                    for gid in gold_set
                    if (int(ann.transcript_id), gid) in seg_idx_map
                }
                if gold_indices:
                    pred_indices = [
                        seg_idx_map[(int(ann.transcript_id), sid)]
                        if (int(ann.transcript_id), sid) in seg_idx_map
                        else (pred.predicted_segment_indices[i] if i < len(pred.predicted_segment_indices) else None)
                        for i, sid in enumerate(preds)
                    ]
                    near1 = (
                        bool(pred_indices)
                        and pred_indices[0] is not None
                        and preds[0] not in gold_set
                        and any(abs(pred_indices[0] - gi) == 1 for gi in gold_indices)
                    )
                    near3 = any(
                        pidx is not None
                        and preds[i] not in gold_set
                        and any(abs(pidx - gi) == 1 for gi in gold_indices)
                        for i, pidx in enumerate(pred_indices[:3])
                    )
                    near_h1_list.append(1.0 if near1 else 0.0)
                    near_h3_list.append(1.0 if near3 else 0.0)

            gold_topics = {str(t) for t in ann.gold_topic_labels if t}
            pred_topics = {str(t) for t in pred.predicted_topic_labels if t}
            if gold_topics or pred_topics:
                topic_tp += len(gold_topics & pred_topics)
                topic_fp += len(pred_topics - gold_topics)
                topic_fn += len(gold_topics - pred_topics)

            if ann.explicit_timestamp_seconds is not None:
                ts_total += 1
                ts_val = float(ann.explicit_timestamp_seconds)
                hit = False
                for st, en in pred.predicted_segment_spans:
                    if st is not None and en is not None:
                        if (st - timestamp_tolerance_seconds) <= ts_val <= (en + timestamp_tolerance_seconds):
                            hit = True
                            break
                if hit:
                    ts_hits += 1

            if int(ann.transcript_id) in txt_ids:
                for st, en in pred.predicted_segment_spans:
                    txt_checked += 1
                    if st is not None or en is not None:
                        txt_fabricated += 1

        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fmr = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
        cov = covered_eligible / float(eligible_count) if eligible_count > 0 else 0.0

        s_prec = s_tp / float(s_tp + s_fp) if (s_tp + s_fp) > 0 else 0.0
        s_rec = s_tp / float(s_tp + s_fn) if (s_tp + s_fn) > 0 else 0.0
        s_f1 = (2 * s_prec * s_rec / (s_prec + s_rec)) if (s_prec + s_rec) > 0 else 0.0

        has_any_topics = (topic_tp + topic_fp + topic_fn) > 0
        if has_any_topics:
            t_prec = topic_tp / float(topic_tp + topic_fp) if (topic_tp + topic_fp) > 0 else 0.0
            t_rec = topic_tp / float(topic_tp + topic_fn) if (topic_tp + topic_fn) > 0 else 0.0
            topic_attribution: dict[str, object] = {
                "precision": t_prec,
                "recall": t_rec,
                "tp": topic_tp,
                "fp": topic_fp,
                "fn": topic_fn,
                "reason": None,
            }
        else:
            # No gold or predicted topics exist in this slice (e.g. podcast_topics empty)
            # -- an uncomputed metric must read as null, never as a misleading 0.0.
            topic_attribution = {
                "precision": None,
                "recall": None,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "reason": "no_topics_available",
            }

        # comment_level is kept byte-for-byte identical to pre-R3 for back-compat;
        # "detection" is the same values under a name that makes explicit that a
        # detection TP means "matched something", NOT "matched the correct segment".
        detection_block = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "false_match_rate": fmr,
            "coverage": cov,
        }

        return {
            "count": len(slice_items),
            "comment_level": dict(detection_block),
            "detection": dict(detection_block),
            "strict": {
                "tp": s_tp,
                "fp": s_fp,
                "fn": s_fn,
                "tn": s_tn,
                "precision": s_prec,
                "recall": s_rec,
                "f1": s_f1,
                "note": "TP only if the top-1 predicted segment is in the gold set; a detection "
                        "TP with the wrong top-1 segment counts as strict FN, not strict TP.",
            },
            "segment_level": {
                "precision_at_1": bootstrap_ci(p1_list, n_boot=n_boot, seed=seed).__dict__,
                "precision_at_3": bootstrap_ci(p3_list, n_boot=n_boot, seed=seed).__dict__,
                "recall_at_1": bootstrap_ci(r1_list, n_boot=n_boot, seed=seed).__dict__,
                "recall_at_3": bootstrap_ci(r3_list, n_boot=n_boot, seed=seed).__dict__,
                "hit_at_1": bootstrap_ci(h1_list, n_boot=n_boot, seed=seed).__dict__,
                "hit_at_3": bootstrap_ci(h3_list, n_boot=n_boot, seed=seed).__dict__,
                "mrr": bootstrap_ci(mrr_list, n_boot=n_boot, seed=seed).__dict__,
                "adjacent_near_hit_at_1": bootstrap_ci(near_h1_list, n_boot=n_boot, seed=seed).__dict__,
                "adjacent_near_hit_at_3": bootstrap_ci(near_h3_list, n_boot=n_boot, seed=seed).__dict__,
            },
            "topic_attribution": topic_attribution,
            "timestamp_hit_rate": (ts_hits / float(ts_total)) if ts_total > 0 else None,
            "timestamp_hits": ts_hits,
            "timestamp_total": ts_total,
            "txt_timestamp_fabrication_rate": (txt_fabricated / float(txt_checked)) if txt_checked > 0 else 0.0,
            "txt_timestamp_fabricated": txt_fabricated,
            "txt_timestamp_checked": txt_checked,
            "spam_exclusion_correctness": (spam_excluded / float(spam_total)) if spam_total > 0 else None,
            "spam_excluded": spam_excluded,
            "spam_total": spam_total,
        }

    by_cat: dict[str, list] = defaultdict(list)
    for ann in annotations:
        by_cat[str(ann.category)].append(ann)

    overall = _compute_slice(annotations)
    per_category = {cat: _compute_slice(items) for cat, items in sorted(by_cat.items())}

    # Per-category FP breakdown (detection-level fp counts), attached to overall so a
    # reader scanning "overall" alone can see where false positives are coming from.
    overall["fp_by_category"] = {cat: slice_["detection"]["fp"] for cat, slice_ in per_category.items()}

    # Diagnostic-only: how the (unmodified) spam module behaved on gold `spam` rows.
    # Does not affect any metric above; purely descriptive of the pre-existing spam module.
    spam_rows = by_cat.get("spam", [])
    spam_flagged = 0
    spam_excluded_rows = 0
    for ann in spam_rows:
        key = (int(ann.comment_id), int(ann.transcript_id))
        pred = predictions_by_key.get(key)
        if pred is None:
            continue
        if pred.decision_status == "excluded":
            spam_excluded_rows += 1
        if getattr(ann, "is_spam_or_noise", False):
            spam_flagged += 1
    overall["spam_module_diagnostic"] = {
        "gold_spam_row_count": len(spam_rows),
        "flagged_is_spam_or_noise_count": spam_flagged,
        "excluded_by_decision_status_count": spam_excluded_rows,
        "note": "Diagnostic only; the spam module itself is unchanged by Part 7B revision.",
    }

    return {
        "report_header": {
            "naming": (
                "'comment_level' is preserved unchanged for back-compat. 'detection' holds the "
                "identical values under a clearer name (TP = matched something, not necessarily "
                "the correct segment). 'strict' is new: TP requires the top-1 predicted segment "
                "to be in the gold set. Segment-level Hit@1/Hit@3/MRR/P@1/R@3 are the primary "
                "localization metrics; comment/detection/strict are comment-level detection only."
            ),
        },
        "overall": overall,
        "per_category": per_category,
        "small_sample_note": (
            "Bootstrap 95% CIs reflect sampling variability only and may be wide on small category slices."
        ),
    }
