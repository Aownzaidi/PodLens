"""Part 7B calibrated run: dev/held-out podcast split with threshold grid search on
dev only, then a single frozen held-out evaluation, per schema.LEAKAGE_PREVENTION_RULE.

Split (video-level, not comment-level):
  dev        = RR2bORcvzKs, rKpltaOMFdc, oX7OduG1YmI   (103 gold rows)
  held-out   = RmLj4B4xkfY                              (29 gold rows)
Held out because it has the fewest annotated rows of the 4, keeping the dev/calibration
set as large as possible; this was not otherwise specified so is documented here.

Gold labels: the user's manual agree/revise review (combined_annotation_batch_manual_annotated.xlsx),
with gold segments reused from the transcript-grounded phrase evidence (PodLens_transcript_review.csv).

LIMITATION: still not independently human-annotated from scratch (manual pass was a
review of an AI draft); explicit_timestamp items on TXT transcripts remain unverifiable
against real segment spans and are treated as exploratory, not calibration-bearing.
"""
from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

from sqlalchemy.orm import sessionmaker

from app.services.comment_alignment_service import CommentAlignmentService
from app.services.comment_matching import AlignmentMatchingConfig
from evaluation.annotation_tools import export_readonly_subset_to_disposable_db
from evaluation.metrics import EvaluationPrediction, evaluate_predictions
from evaluation.schema import AnnotationCategory, AnnotationItem, LEAKAGE_PREVENTION_RULE

BASE = Path(__file__).parent
LIVE_DB = BASE.parent / "podlens.db"
DISPOSABLE_DB = BASE / "_part7b_calibrated.db"
RAW_TRANSCRIPTS = BASE / "raw_transcripts"
MANUAL_CSV = BASE / "annotation_sheets" / "combined_annotation_batch_manual_annotated.csv"
EVIDENCE_CSV = BASE / "annotation_sheets" / "PodLens_transcript_review.csv"

VIDEO_ORDER = ["RR2bORcvzKs", "rKpltaOMFdc", "oX7OduG1YmI", "RmLj4B4xkfY"]
DEV_VIDEOS = ["RR2bORcvzKs", "rKpltaOMFdc", "oX7OduG1YmI"]
HELD_OUT_VIDEOS = ["RmLj4B4xkfY"]
TRANSCRIPT_FILES = {
    "RR2bORcvzKs": "RR2bORcvzKs.txt",
    "rKpltaOMFdc": "rKpltaOMFdc.txt",
    "oX7OduG1YmI": "oX7OduG1YmI.srt",
    "RmLj4B4xkfY": "RmLj4B4xkfY.txt",
}

_CATEGORY_TYPO_FIXES = {"paraphased": AnnotationCategory.PARAPHRASED.value}
_VALID_CATEGORIES = {c.value for c in AnnotationCategory}
_EMPTY_GOLD_CATEGORIES = {
    AnnotationCategory.GENERIC.value,
    AnnotationCategory.SPAM.value,
    AnnotationCategory.OFF_TOPIC.value,
    AnnotationCategory.HARD_NEGATIVES.value,
    AnnotationCategory.TXT_TRANSCRIPT.value,
    AnnotationCategory.AMBIGUOUS_SARCASTIC_MULTILINGUAL.value,
}

# Grid search candidates for the primary similarity threshold; secondary threshold is
# kept a fixed 0.03 below primary (matching the default config's 0.38/0.35 gap).
MIN_SIMILARITY_GRID = [0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58]


def _parse_bool(s: str) -> bool:
    return str(s).strip().lower() in {"true", "1", "yes"}


def _parse_float(s: str) -> float | None:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _normalize_category(raw: str) -> str:
    val = (raw or "").strip()
    fixed = _CATEGORY_TYPO_FIXES.get(val, val)
    if fixed not in _VALID_CATEGORIES:
        raise ValueError(f"Unrecognized category value: {raw!r}")
    return fixed


def load_gold_annotations(
    segments_by_video: dict[str, list[tuple[int, int, str]]],
    transcript_id_by_video: dict[str, int],
) -> tuple[list[AnnotationItem], list[str]]:
    with EVIDENCE_CSV.open(newline="", encoding="utf-8") as f:
        evidence_rows = list(csv.DictReader(f))
    evidence_by_key = {
        (r["video_id"], int(r["comment_id"])): (r.get("transcript_phrase_evidence") or "").strip()
        for r in evidence_rows
    }

    def _resolve_segments(video_id: str, evidence: str, log: list[str], key: str) -> list[int]:
        resolved: list[int] = []
        if not evidence:
            return resolved
        for phrase in evidence.split(" | "):
            needle = phrase.strip().lower()
            if not needle:
                continue
            hit = None
            for seg_id, _idx, text in segments_by_video.get(video_id, []):
                if needle in text.lower():
                    hit = seg_id
                    break
            if hit is not None and hit not in resolved:
                resolved.append(hit)
            elif hit is None:
                log.append(f"{key}: phrase not found: {phrase!r}")
        return resolved

    with MANUAL_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        manual_rows = list(reader)

    notes: list[str] = []
    annotations: list[AnnotationItem] = []
    for r in manual_rows:
        video_id = r[1]
        comment_id = int(r[2])
        ai_draft_category = r[5]
        decision = r[6].strip().lower()
        override_category = r[7].strip()
        raw_category = override_category if decision == "revised" else ai_draft_category
        key = f"{video_id}/{comment_id}"
        final_category = _normalize_category(raw_category)

        evidence = evidence_by_key.get((video_id, comment_id), "")
        gold_segs = _resolve_segments(video_id, evidence, notes, key)
        if not gold_segs and final_category not in _EMPTY_GOLD_CATEGORIES:
            notes.append(f"{key}: category={final_category!r} has no resolvable gold segment")

        tx_id = transcript_id_by_video[video_id]
        annotations.append(
            AnnotationItem(
                comment_id=comment_id,
                video_id=video_id,
                transcript_id=tx_id,
                transcript_version=1,
                category=final_category,
                gold_relevant_segment_ids=gold_segs,
                gold_primary_segment_id=(gold_segs[0] if gold_segs else None),
                explicit_timestamp_seconds=_parse_float(r[12]),
                is_spam_or_noise=_parse_bool(r[13]),
                is_ambiguous=_parse_bool(r[14]),
                annotator_notes=f"manual review: {decision}",
            )
        )
    return annotations, notes


def build_predictions(
    result_items, tx_id: int
) -> dict[tuple[int, int], EvaluationPrediction]:
    out: dict[tuple[int, int], EvaluationPrediction] = {}
    for item in result_items:
        ordered = sorted(item.accepted_matches, key=lambda m: m.rank)
        topic_labels: list[str] = []
        topic_ids: list[int] = []
        for m in ordered:
            for t in m.topics:
                label = getattr(t, "topic_label", None) or getattr(t, "label", None)
                if label and label not in topic_labels:
                    topic_labels.append(str(label))
            for tid in m.topic_ids:
                if tid not in topic_ids:
                    topic_ids.append(int(tid))
        out[(int(item.comment_id), int(tx_id))] = EvaluationPrediction(
            comment_id=int(item.comment_id),
            transcript_id=int(tx_id),
            decision_status=item.outcome_status,
            is_matched=bool(item.is_matched),
            predicted_segment_ids=[m.segment_id for m in ordered],
            predicted_segment_indices=[m.segment_index for m in ordered],
            predicted_segment_spans=[(m.start_seconds, m.end_seconds) for m in ordered],
            predicted_topic_labels=topic_labels,
            predicted_topic_ids=topic_ids,
        )
    return out


def main() -> None:
    print(f"Leakage rule in force: {LEAKAGE_PREVENTION_RULE}")
    print(f"dev videos = {DEV_VIDEOS}")
    print(f"held-out video = {HELD_OUT_VIDEOS}  (frozen config evaluated on this exactly once)")

    if DISPOSABLE_DB.exists():
        DISPOSABLE_DB.unlink()

    print("\nCopying read-only subset into disposable DB...")
    counts = export_readonly_subset_to_disposable_db(LIVE_DB, DISPOSABLE_DB, video_ids=VIDEO_ORDER)
    print(f"  copied: {counts}")

    from sqlalchemy import create_engine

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
    with Session() as db:
        from app.database import repository

        for video_id, tx_id in transcript_id_by_video.items():
            segs = repository.get_transcript_segments(db, tx_id)
            segments_by_video[video_id] = [(int(s.id), int(s.segment_index), str(s.text)) for s in segs]

    annotations, notes = load_gold_annotations(segments_by_video, transcript_id_by_video)
    print(f"\nLoaded {len(annotations)} gold rows total.")
    for line in notes:
        print(f"  NOTE: {line}")

    dev_annotations = [a for a in annotations if a.video_id in DEV_VIDEOS]
    heldout_annotations = [a for a in annotations if a.video_id in HELD_OUT_VIDEOS]
    print(f"  dev gold rows: {len(dev_annotations)}  |  held-out gold rows: {len(heldout_annotations)}")

    segment_index_by_id: dict[tuple[int, int], int] = {}
    for video_id, tx_id in transcript_id_by_video.items():
        for seg_id, seg_idx, _text in segments_by_video[video_id]:
            segment_index_by_id[(tx_id, seg_id)] = seg_idx
    txt_transcript_ids = {transcript_id_by_video[v] for v in txt_transcript_video_ids}

    print("\nLoading embedding model and preparing alignment inputs per video (once)...")
    service = CommentAlignmentService.from_settings(session_factory=Session)
    prepared_by_video = {}
    with Session() as db:
        for video_id, tx_id in transcript_id_by_video.items():
            prepared_by_video[video_id] = service.prepare_alignment_inputs(video_id, db=db, transcript_id=tx_id)

    def _run_videos(video_ids: list[str], config: AlignmentMatchingConfig) -> dict[tuple[int, int], EvaluationPrediction]:
        preds: dict[tuple[int, int], EvaluationPrediction] = {}
        with Session() as db:
            for video_id in video_ids:
                tx_id = transcript_id_by_video[video_id]
                result = service.match_prepared_inputs(prepared_by_video[video_id], db=db, matching_config=config)
                preds.update(build_predictions(result.items, tx_id))
        return preds

    default_config = AlignmentMatchingConfig()
    print("\n=== Threshold grid search on DEV ONLY ===")
    grid_results = []
    for min_sim in MIN_SIMILARITY_GRID:
        cfg = replace(
            default_config,
            alignment_min_similarity=min_sim,
            alignment_secondary_min_similarity=round(min_sim - 0.03, 2),
        )
        dev_preds = _run_videos(DEV_VIDEOS, cfg)
        dev_report = evaluate_predictions(
            dev_annotations, dev_preds, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
        )
        cl = dev_report["overall"]["comment_level"]
        grid_results.append((min_sim, cl["precision"], cl["recall"], cl["f1"]))
        print(f"  min_similarity={min_sim:.2f}: precision={cl['precision']:.3f} recall={cl['recall']:.3f} f1={cl['f1']:.3f}")

    best = max(grid_results, key=lambda row: row[3])
    best_min_sim = best[0]
    print(f"\nSelected min_similarity={best_min_sim:.2f} (highest dev F1={best[3]:.3f}) -- FROZEN for held-out.")

    frozen_config = replace(
        default_config,
        alignment_min_similarity=best_min_sim,
        alignment_secondary_min_similarity=round(best_min_sim - 0.03, 2),
    )

    print("\n=== Single frozen evaluation on HELD-OUT (first and only look) ===")
    heldout_preds = _run_videos(HELD_OUT_VIDEOS, frozen_config)
    heldout_report = evaluate_predictions(
        heldout_annotations, heldout_preds, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
    )
    hcl = heldout_report["overall"]["comment_level"]
    print(f"  held-out: precision={hcl['precision']:.3f} recall={hcl['recall']:.3f} f1={hcl['f1']:.3f}")

    # Also report default-config dev/held-out for before/after comparison.
    default_dev_preds = _run_videos(DEV_VIDEOS, default_config)
    default_dev_report = evaluate_predictions(
        dev_annotations, default_dev_preds, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
    )
    default_heldout_preds = _run_videos(HELD_OUT_VIDEOS, default_config)
    default_heldout_report = evaluate_predictions(
        heldout_annotations, default_heldout_preds, segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids
    )

    out = {
        "leakage_rule": LEAKAGE_PREVENTION_RULE,
        "dev_videos": DEV_VIDEOS,
        "held_out_videos": HELD_OUT_VIDEOS,
        "grid_search_on_dev_only": [
            {"alignment_min_similarity": m, "precision": p, "recall": rc, "f1": f1} for (m, p, rc, f1) in grid_results
        ],
        "frozen_config": frozen_config.to_snapshot(),
        "default_config": default_config.to_snapshot(),
        "dev_report_default_config": default_dev_report,
        "dev_report_frozen_config": evaluate_predictions(
            dev_annotations, _run_videos(DEV_VIDEOS, frozen_config),
            segment_index_by_id=segment_index_by_id, txt_transcript_ids=txt_transcript_ids,
        ),
        "held_out_report_default_config": default_heldout_report,
        "held_out_report_frozen_config_SINGLE_LOOK": heldout_report,
    }
    out_path = BASE / "part_7b_calibrated_report.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote report to {out_path}")


if __name__ == "__main__":
    main()
