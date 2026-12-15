"""Part 7B exploratory run v2: same as run_part_7b_exploratory.py but using the
transcript-grounded review pass (PodLens_transcript_review.csv), which verifies each
AI label's anchor phrases against the real transcript text/timecodes and records an
agree/uncertain/revised decision per row.

LIMITATION (must stay visible in any report derived from this script):
gold labels are still AI-authored (an AI reviewed another AI's draft against transcript
text), not independently human-annotated, and no dev/held-out calibration split was
performed -- this is a single-pass diagnostic over all 4 videos at default config.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from sqlalchemy.orm import sessionmaker

from app.services.comment_alignment_service import CommentAlignmentService
from evaluation.annotation_tools import export_readonly_subset_to_disposable_db
from evaluation.metrics import EvaluationPrediction, evaluate_predictions
from evaluation.schema import AnnotationItem

BASE = Path(__file__).parent
LIVE_DB = BASE.parent / "podlens.db"
DISPOSABLE_DB = BASE / "_part7b_exploratory_v2.db"
RAW_TRANSCRIPTS = BASE / "raw_transcripts"
ANNOTATION_CSV = BASE / "annotation_sheets" / "PodLens_transcript_review.csv"

VIDEO_ORDER = ["RR2bORcvzKs", "rKpltaOMFdc", "oX7OduG1YmI", "RmLj4B4xkfY"]
TRANSCRIPT_FILES = {
    "RR2bORcvzKs": "RR2bORcvzKs.txt",
    "rKpltaOMFdc": "rKpltaOMFdc.txt",
    "oX7OduG1YmI": "oX7OduG1YmI.srt",
    "RmLj4B4xkfY": "RmLj4B4xkfY.txt",
}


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


def main() -> None:
    if DISPOSABLE_DB.exists():
        DISPOSABLE_DB.unlink()

    print("Copying read-only subset into disposable DB...")
    counts = export_readonly_subset_to_disposable_db(LIVE_DB, DISPOSABLE_DB, video_ids=VIDEO_ORDER)
    print(f"  copied: {counts}")

    from sqlalchemy import create_engine

    engine = create_engine(f"sqlite:///{DISPOSABLE_DB.resolve()}", future=True)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    # --- Upload the 4 real transcripts ---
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

    # --- Build segment_id -> text lookup per video (for phrase-evidence resolution) ---
    segments_by_video: dict[str, list[tuple[int, int, str]]] = {}
    with Session() as db:
        from app.database import repository

        for video_id, tx_id in transcript_id_by_video.items():
            segs = repository.get_transcript_segments(db, tx_id)
            segments_by_video[video_id] = [(int(s.id), int(s.segment_index), str(s.text)) for s in segs]

    # --- Load gold annotation CSV (AI-reviewed, transcript-grounded) ---
    with ANNOTATION_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    unresolved_phrases: list[str] = []
    annotations: list[AnnotationItem] = []
    category_overrides = 0
    for r in rows:
        vid = r["video_id"]
        cid = int(r["comment_id"])
        tx_id = transcript_id_by_video[vid]

        final_category = (r.get("ai_review_category") or r["category"]).strip() or r["category"]
        if final_category != r["category"]:
            category_overrides += 1

        gold_segs: list[int] = []
        evidence = (r.get("transcript_phrase_evidence") or "").strip()
        if evidence:
            for phrase in evidence.split(" | "):
                needle = phrase.strip().lower()
                if not needle:
                    continue
                hit = None
                for seg_id, _idx, text in segments_by_video.get(vid, []):
                    if needle in text.lower():
                        hit = seg_id
                        break
                if hit is not None and hit not in gold_segs:
                    gold_segs.append(hit)
                elif hit is None:
                    unresolved_phrases.append(f"{vid}/{cid}: phrase not found: {phrase!r}")

        annotations.append(
            AnnotationItem(
                comment_id=cid,
                video_id=vid,
                transcript_id=tx_id,
                transcript_version=1,
                category=final_category,
                gold_relevant_segment_ids=gold_segs,
                gold_primary_segment_id=(gold_segs[0] if gold_segs else None),
                gold_topic_labels=[],
                gold_topic_ids=[],
                explicit_timestamp_seconds=_parse_float(r["explicit_timestamp_seconds"]),
                is_spam_or_noise=_parse_bool(r["is_spam_or_noise"]),
                is_ambiguous=_parse_bool(r["is_ambiguous"]),
                annotator_notes=r.get("ai_review_notes") or r["annotator_notes"],
            )
        )

    if unresolved_phrases:
        print(f"  WARNING: {len(unresolved_phrases)} phrase(s) could not be resolved to a segment:")
        for line in unresolved_phrases:
            print(f"    - {line}")
    print(f"  loaded {len(annotations)} gold annotation rows ({category_overrides} category override(s) from ai_review_category)")

    # --- Run the real alignment system on each video ---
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

    out_path = BASE / "part_7b_exploratory_report_v2.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote report to {out_path}")
    print(
        "\nLIMITATION: gold labels are AI-authored (an AI review pass checked another AI's "
        "draft against real transcript text), not independently human-annotated; no dev/held-out "
        "calibration split was applied. Treat this as a preliminary diagnostic, not the final Part 7B result."
    )


if __name__ == "__main__":
    main()
