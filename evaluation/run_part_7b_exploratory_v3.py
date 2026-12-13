"""Part 7B exploratory run v3: uses the user's manual review pass
(combined_annotation_batch_manual_annotated.xlsx) for the category decision
(agree / revised), merged with the v2 transcript-grounded evidence file for
gold segment resolution (the manual file carries no phrase-evidence column).

LIMITATION (must stay visible in any report derived from this script):
- No dev/held-out calibration split was performed -- single pass, default config.
- Rows the user revised into a segment-bearing category with no prior anchor
  evidence have an empty gold segment set (flagged below, not silently assumed).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from sqlalchemy.orm import sessionmaker

from app.services.comment_alignment_service import CommentAlignmentService
from evaluation.annotation_tools import export_readonly_subset_to_disposable_db
from evaluation.metrics import EvaluationPrediction, evaluate_predictions
from evaluation.schema import AnnotationCategory, AnnotationItem

BASE = Path(__file__).parent
LIVE_DB = BASE.parent / "podlens.db"
DISPOSABLE_DB = BASE / "_part7b_exploratory_v3.db"
RAW_TRANSCRIPTS = BASE / "raw_transcripts"
MANUAL_CSV = BASE / "annotation_sheets" / "combined_annotation_batch_manual_annotated.csv"
EVIDENCE_CSV = BASE / "annotation_sheets" / "PodLens_transcript_review.csv"

VIDEO_ORDER = ["RR2bORcvzKs", "rKpltaOMFdc", "oX7OduG1YmI", "RmLj4B4xkfY"]
TRANSCRIPT_FILES = {
    "RR2bORcvzKs": "RR2bORcvzKs.txt",
    "rKpltaOMFdc": "rKpltaOMFdc.txt",
    "oX7OduG1YmI": "oX7OduG1YmI.srt",
    "RmLj4B4xkfY": "RmLj4B4xkfY.txt",
}

_CATEGORY_TYPO_FIXES = {
    "paraphased": AnnotationCategory.PARAPHRASED.value,
}
_VALID_CATEGORIES = {c.value for c in AnnotationCategory}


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


def main() -> None:
    if DISPOSABLE_DB.exists():
        DISPOSABLE_DB.unlink()

    print("Copying read-only subset into disposable DB...")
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
            print(f"  uploaded transcript for {video_id}: transcript_id={tx.id}")

    segments_by_video: dict[str, list[tuple[int, int, str]]] = {}
    with Session() as db:
        from app.database import repository

        for video_id, tx_id in transcript_id_by_video.items():
            segs = repository.get_transcript_segments(db, tx_id)
            segments_by_video[video_id] = [(int(s.id), int(s.segment_index), str(s.text)) for s in segs]

    # --- Evidence lookup from the v2 transcript-grounded review (phrase evidence by comment) ---
    with EVIDENCE_CSV.open(newline="", encoding="utf-8") as f:
        evidence_rows = list(csv.DictReader(f))
    evidence_by_key: dict[tuple[str, int], str] = {
        (r["video_id"], int(r["comment_id"])): (r.get("transcript_phrase_evidence") or "").strip()
        for r in evidence_rows
    }

    def _resolve_segments(video_id: str, evidence: str, unresolved_log: list[str], key: str) -> list[int]:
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
                unresolved_log.append(f"{key}: phrase not found: {phrase!r}")
        return resolved

    # --- Load the user's manual review (category decisions) ---
    with MANUAL_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header has duplicate "review_category" names; use positional indices
        manual_rows = list(reader)

    unresolved: list[str] = []
    no_evidence_segment_bearing: list[str] = []
    typo_fixed: list[str] = []
    revised_count = 0
    annotations: list[AnnotationItem] = []

    for r in manual_rows:
        video_id = r[1]
        comment_id = int(r[2])
        ai_draft_category = r[5]
        decision = r[6].strip().lower()
        override_category = r[7].strip()
        explicit_ts = r[12]
        is_spam = r[13]
        is_ambiguous = r[14]

        raw_category = override_category if decision == "revised" else ai_draft_category
        if decision == "revised":
            revised_count += 1
        key = f"{video_id}/{comment_id}"
        try:
            final_category = _normalize_category(raw_category)
        except ValueError:
            raise
        if raw_category.strip() != final_category:
            typo_fixed.append(f"{key}: {raw_category!r} -> {final_category!r}")

        evidence = evidence_by_key.get((video_id, comment_id), "")
        gold_segs = _resolve_segments(video_id, evidence, unresolved, key)

        if not gold_segs and final_category not in {
            AnnotationCategory.GENERIC.value,
            AnnotationCategory.SPAM.value,
            AnnotationCategory.OFF_TOPIC.value,
            AnnotationCategory.HARD_NEGATIVES.value,
            AnnotationCategory.TXT_TRANSCRIPT.value,
            AnnotationCategory.AMBIGUOUS_SARCASTIC_MULTILINGUAL.value,
        }:
            no_evidence_segment_bearing.append(f"{key}: category={final_category!r} has no resolvable gold segment")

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
                gold_topic_labels=[],
                gold_topic_ids=[],
                explicit_timestamp_seconds=_parse_float(explicit_ts),
                is_spam_or_noise=_parse_bool(is_spam),
                is_ambiguous=_parse_bool(is_ambiguous),
                annotator_notes=f"manual review: {decision}",
            )
        )

    print(f"  loaded {len(annotations)} gold annotation rows ({revised_count} revised by manual review)")
    if typo_fixed:
        print(f"  NOTE: {len(typo_fixed)} category value(s) auto-corrected for a typo in the source file:")
        for line in typo_fixed:
            print(f"    - {line}")
    if unresolved:
        print(f"  WARNING: {len(unresolved)} phrase(s) could not be resolved to a segment:")
        for line in unresolved:
            print(f"    - {line}")
    if no_evidence_segment_bearing:
        print(f"  WARNING: {len(no_evidence_segment_bearing)} row(s) are in a segment-bearing category but have NO gold segment evidence (will count as non-matches):")
        for line in no_evidence_segment_bearing:
            print(f"    - {line}")

    print("Loading embedding model and running real alignment pipeline...")
    service = CommentAlignmentService.from_settings(session_factory=Session)

    predictions_by_key: dict[tuple[int, int], EvaluationPrediction] = {}
    segment_index_by_id: dict[tuple[int, int], int] = {}
    for video_id, tx_id in transcript_id_by_video.items():
        for seg_id, seg_idx, _text in segments_by_video[video_id]:
            segment_index_by_id[(tx_id, seg_id)] = seg_idx

        with Session() as db:
            prepared = service.prepare_alignment_inputs(video_id, db=db, transcript_id=tx_id)
            result = service.match_prepared_inputs(prepared, db=db)

        print(
            f"  {video_id}: total={result.total_comments} matched={result.matched_comments} "
            f"excluded={result.excluded_comments} status={result.status}"
        )

        for item in result.items:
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

            predictions_by_key[(int(item.comment_id), int(tx_id))] = EvaluationPrediction(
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

    txt_transcript_ids = {transcript_id_by_video[v] for v in txt_transcript_video_ids}

    print("Computing metrics...")
    report = evaluate_predictions(
        annotations,
        predictions_by_key,
        segment_index_by_id=segment_index_by_id,
        txt_transcript_ids=txt_transcript_ids,
    )

    out_path = BASE / "part_7b_exploratory_report_v3.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote report to {out_path}")
    print(
        "\nLIMITATION: category decisions are now the user's own manual agree/revise review; "
        "gold segment IDs still come from reused text-anchor evidence (not independently "
        "re-verified against segments); no dev/held-out calibration split was applied."
    )


if __name__ == "__main__":
    main()
