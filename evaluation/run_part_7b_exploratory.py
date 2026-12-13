"""Part 7B exploratory run: evaluate the real alignment system against the AI-drafted
gold labels the user explicitly approved as final (see conversation log).

LIMITATION (must stay visible in any report derived from this script):
gold labels were LLM-drafted, not independently human-annotated, and no dev/held-out
threshold calibration split was performed here -- this is a single-pass diagnostic
over all 4 videos at the system's current default configuration, not the rigorous
calibrated Part 7B protocol described in the Stage 7 plan.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from sqlalchemy.orm import sessionmaker

from app.services.comment_alignment_service import CommentAlignmentService
from app.services.transcript_service import parse_transcript_bytes
from evaluation.annotation_tools import export_readonly_subset_to_disposable_db
from evaluation.metrics import EvaluationPrediction, evaluate_predictions
from evaluation.schema import AnnotationItem

BASE = Path(__file__).parent
LIVE_DB = BASE.parent / "podlens.db"
DISPOSABLE_DB = BASE / "_part7b_exploratory.db"
RAW_TRANSCRIPTS = BASE / "raw_transcripts"
ANNOTATION_CSV = BASE / "annotation_sheets" / "combined_annotation_batch_LLM_annotated_v2.csv"
ANCHORS_JSON = BASE / "annotation_sheets" / "anchors.json"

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
            print(f"  uploaded transcript for {video_id}: transcript_id={tx.id}, segments stored")

    # --- Build segment_id -> text lookup per video (for anchor resolution) ---
    segments_by_video: dict[str, list[tuple[int, int, str]]] = {}
    with Session() as db:
        from app.database import repository

        for video_id, tx_id in transcript_id_by_video.items():
            segs = repository.get_transcript_segments(db, tx_id)
            segments_by_video[video_id] = [(int(s.id), int(s.segment_index), str(s.text)) for s in segs]

    # --- Resolve anchors.json -> gold_relevant_segment_ids per (video_id, comment_id) ---
    anchors_data = json.loads(ANCHORS_JSON.read_text(encoding="utf-8"))
    gold_segments_by_key: dict[tuple[str, int], list[int]] = {}
    unresolved_anchors: list[str] = []
    for entry in anchors_data:
        vid = entry["video_id"]
        cid = int(entry["comment_id"])
        resolved: list[int] = []
        for a in entry["anchors"]:
            needle = a["anchor"].strip().lower()
            hit = None
            for seg_id, _idx, text in segments_by_video.get(vid, []):
                if needle in text.lower():
                    hit = seg_id
                    break
            if hit is not None and hit not in resolved:
                resolved.append(hit)
            elif hit is None:
                unresolved_anchors.append(f"{vid}/{cid}: anchor not found: {a['anchor']!r}")
        if resolved:
            gold_segments_by_key[(vid, cid)] = resolved

    if unresolved_anchors:
        print(f"  WARNING: {len(unresolved_anchors)} anchor(s) could not be resolved to a segment:")
        for line in unresolved_anchors:
            print(f"    - {line}")

    # --- Load gold annotation CSV into AnnotationItem list ---
    with ANNOTATION_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    annotations: list[AnnotationItem] = []
    for r in rows:
        vid = r["video_id"]
        cid = int(r["comment_id"])
        tx_id = transcript_id_by_video[vid]
        gold_segs = gold_segments_by_key.get((vid, cid), [])
        annotations.append(
            AnnotationItem(
                comment_id=cid,
                video_id=vid,
                transcript_id=tx_id,
                transcript_version=1,
                category=r["category"],
                gold_relevant_segment_ids=gold_segs,
                gold_primary_segment_id=(gold_segs[0] if gold_segs else None),
                gold_topic_labels=[],
                gold_topic_ids=[],
                explicit_timestamp_seconds=_parse_float(r["explicit_timestamp_seconds"]),
                is_spam_or_noise=_parse_bool(r["is_spam_or_noise"]),
                is_ambiguous=_parse_bool(r["is_ambiguous"]),
                annotator_notes=r["annotator_notes"],
            )
        )
    print(f"  loaded {len(annotations)} gold annotation rows")

    # --- Run the real alignment system on each video ---
    print("Loading embedding model and running real alignment pipeline (this may take a while)...")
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

    out_path = BASE / "part_7b_exploratory_report.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote report to {out_path}")
    print(
        "\nLIMITATION: gold labels are LLM-drafted (not independently human-annotated); "
        "no dev/held-out calibration split was applied. Treat this as a preliminary "
        "diagnostic, not the final Part 7B result."
    )


if __name__ == "__main__":
    main()
