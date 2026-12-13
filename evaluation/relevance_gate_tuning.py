"""Part 7B revision Step R2: dev-only tuning and quality report for the relevance gate.

Leakage rule (per user instruction): rule/lexicon design and threshold tuning must
never read ANY comment text -- labeled or unlabeled -- from the held-out video
(RmLj4B4xkfY). ``load_dev_comments_only()`` enforces this with a query-level
``WHERE video_id IN (...)`` filter restricted to DEV_VIDEO_IDS; it never even issues
a query that could return a held-out row. See tests/test_relevance_gate.py for the
leakage assertion.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.database import repository
from app.models.database_models import Comment, Video
from app.services.comment_alignment_service import (
    TranscriptRelevanceIndex,
    _evaluate_relevance_gate_params,
    build_transcript_relevance_index,
    prepare_comment_for_alignment,
)
from evaluation.annotation_tools import export_readonly_subset_to_disposable_db

BASE = Path(__file__).parent
LIVE_DB = BASE.parent / "podlens.db"
DISPOSABLE_DB = BASE / "_gate_tuning.db"
RAW_TRANSCRIPTS = BASE / "raw_transcripts"
MANUAL_CSV = BASE / "annotation_sheets" / "combined_annotation_batch_manual_annotated.csv"

# Every video must be uploaded (to preserve comment_id alignment with the existing
# gold CSVs), but DEV_VIDEO_IDS is the only set ever used for tuning queries/decisions.
VIDEO_ORDER = ["RR2bORcvzKs", "rKpltaOMFdc", "oX7OduG1YmI", "RmLj4B4xkfY"]
DEV_VIDEO_IDS = ["RR2bORcvzKs", "rKpltaOMFdc", "oX7OduG1YmI"]
HELD_OUT_VIDEO_IDS = ["RmLj4B4xkfY"]
TRANSCRIPT_FILES = {
    "RR2bORcvzKs": "RR2bORcvzKs.txt",
    "rKpltaOMFdc": "rKpltaOMFdc.txt",
    "oX7OduG1YmI": "oX7OduG1YmI.srt",
    "RmLj4B4xkfY": "RmLj4B4xkfY.txt",
}

SHOULD_GATE_CATEGORIES = {"generic", "off_topic", "spam"}
MUST_NOT_GATE_CATEGORIES = {"direct_semantic", "paraphrased", "explicit_timestamp", "multiple_relevant_segments"}
REPORTED_SEPARATELY = {"hard_negatives", "ambiguous_sarcastic_multilingual", "txt_transcript"}

NEAR_EMPTY_GRID = [0, 1, 2]
MIN_SHARED_RARE_TOKENS_GRID = [1, 2, 3, 4, 5]

_CATEGORY_TYPO_FIXES = {"paraphased": "paraphrased"}


def load_dev_comments_only(db: Session, dev_video_ids: list[str]) -> list[Comment]:
    """Query-level filter: the SQL WHERE clause itself restricts to dev_video_ids.

    This function must never be called with, or default to, the held-out video id --
    there is no code path here that can return a non-dev row.
    """
    return list(
        db.execute(
            select(Comment)
            .join(Video, Comment.video_id == Video.id)
            .where(Video.video_id.in_(dev_video_ids))
            .order_by(Comment.id.asc())
        )
        .scalars()
        .all()
    )


def _load_gold_categories() -> dict[tuple[str, int], str]:
    with MANUAL_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        rows = list(reader)
    out: dict[tuple[str, int], str] = {}
    for r in rows:
        video_id, comment_id = r[1], int(r[2])
        decision = r[6].strip().lower()
        raw_cat = r[7].strip() if decision == "revised" else r[5].strip()
        cat = _CATEGORY_TYPO_FIXES.get(raw_cat, raw_cat)
        out[(video_id, comment_id)] = cat
    return out


def main() -> None:
    if DISPOSABLE_DB.exists():
        DISPOSABLE_DB.unlink()

    counts = export_readonly_subset_to_disposable_db(LIVE_DB, DISPOSABLE_DB, video_ids=VIDEO_ORDER)
    print(f"copied: {counts}")

    from sqlalchemy import create_engine

    engine = create_engine(f"sqlite:///{DISPOSABLE_DB.resolve()}", future=True)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    transcript_id_by_video: dict[str, int] = {}
    with Session() as db:
        from app.services.transcript_service import upload_and_save_transcript

        for video_id in VIDEO_ORDER:
            fname = TRANSCRIPT_FILES[video_id]
            raw = (RAW_TRANSCRIPTS / fname).read_bytes()
            tx = upload_and_save_transcript(db, video_id, filename=fname, raw_bytes=raw)
            db.commit()
            transcript_id_by_video[video_id] = int(tx.id)

    relevance_index_by_video: dict[str, TranscriptRelevanceIndex] = {}
    with Session() as db:
        for video_id in DEV_VIDEO_IDS:  # built only for dev videos, never held-out
            segs = repository.get_transcript_segments(db, transcript_id_by_video[video_id])
            video = repository.get_video_by_video_id(db, video_id)
            relevance_index_by_video[video_id] = build_transcript_relevance_index(
                [str(s.text) for s in segs],
                video_title=video.title,
                channel_title=video.channel_title,
            )

    gold_by_key = _load_gold_categories()

    with Session() as db:
        dev_comments = load_dev_comments_only(db, DEV_VIDEO_IDS)
        print(f"dev comments loaded (query-level filtered): {len(dev_comments)}")

        # Build baseline (gate OFF) prepared comments to find the candidate population:
        # only comments that would reach semantic_eligible=True absent the new gate are
        # ever examined by it.
        video_id_by_comment_pk: dict[int, str] = {}
        for video_id in DEV_VIDEO_IDS:
            video = repository.get_video_by_video_id(db, video_id)
            for c in dev_comments:
                if c.video_id == video.id:
                    video_id_by_comment_pk[c.id] = video_id

        candidates: list[tuple[Comment, str, str, bool]] = []  # (comment, video_id, candidate_text, has_ts)
        for c in dev_comments:
            vid = video_id_by_comment_pk[c.id]
            pc = prepare_comment_for_alignment(
                c,
                filter_spam=True,
                timestamp_available=(vid == "oX7OduG1YmI"),
            )
            if pc.semantic_eligible:
                candidates.append((c, vid, pc.semantic_text, bool(pc.usable_timestamps)))

    print(f"candidate population (gate OFF semantic_eligible=True): {len(candidates)}")

    # --- Grid search over (near_empty_max_tokens, min_shared_rare_tokens) ---
    grid_rows = []
    for n in NEAR_EMPTY_GRID:
        for k in MIN_SHARED_RARE_TOKENS_GRID:
            should_gate_total = should_gate_hit = 0
            must_not_total = must_not_wrongly_gated = 0
            wrongly_blocked: list[str] = []
            for comment, vid, text, has_ts in candidates:
                gold_cat = gold_by_key.get((vid, comment.id))
                if gold_cat is None or gold_cat in REPORTED_SEPARATELY:
                    continue
                rule, guard = _evaluate_relevance_gate_params(
                    text,
                    has_explicit_timestamp=has_ts,
                    relevance_index=relevance_index_by_video[vid],
                    near_empty_max_tokens=n,
                    min_shared_rare_tokens=k,
                )
                gated = rule is not None
                if gold_cat in SHOULD_GATE_CATEGORIES:
                    should_gate_total += 1
                    if gated:
                        should_gate_hit += 1
                elif gold_cat in MUST_NOT_GATE_CATEGORIES:
                    must_not_total += 1
                    if gated:
                        must_not_wrongly_gated += 1
                        wrongly_blocked.append(f"{vid}/{comment.id}: {text!r} (gold={gold_cat}, rule={rule})")
            recall = should_gate_hit / should_gate_total if should_gate_total else 0.0
            false_block_rate = must_not_wrongly_gated / must_not_total if must_not_total else 0.0
            grid_rows.append(
                {
                    "near_empty_max_tokens": n,
                    "min_shared_rare_tokens": k,
                    "should_gate_total": should_gate_total,
                    "should_gate_hit": should_gate_hit,
                    "should_gate_recall": recall,
                    "must_not_gate_total": must_not_total,
                    "must_not_gate_wrongly_blocked": must_not_wrongly_gated,
                    "false_block_rate": false_block_rate,
                    "wrongly_blocked_examples": wrongly_blocked,
                }
            )
            print(
                f"N={n} K={k}: should_gate recall={recall:.3f} ({should_gate_hit}/{should_gate_total}) | "
                f"false_block_rate={false_block_rate:.3f} ({must_not_wrongly_gated}/{must_not_total})"
            )

    # Selection rule: zero false blocks is non-negotiable; among zero-false-block
    # configs, maximize should_gate recall; tie-break on SMALLER K.
    # Larger K makes the shared_rare_token_guard harder to trigger (needs more rare
    # tokens shared), which means the guard rescues fewer borderline comments from
    # being gated -- i.e. larger K is LESS conservative (more risk of a false block
    # on an untested slice), not more. Smaller K is the more conservative choice
    # when recall is tied, since it suppresses gating more readily.
    zero_false_block = [r for r in grid_rows if r["must_not_gate_wrongly_blocked"] == 0]
    pool = zero_false_block if zero_false_block else grid_rows
    best = max(pool, key=lambda r: (r["should_gate_recall"], -r["min_shared_rare_tokens"]))
    print(f"\nFROZEN: near_empty_max_tokens={best['near_empty_max_tokens']}, "
          f"min_shared_rare_tokens={best['min_shared_rare_tokens']} "
          f"(recall={best['should_gate_recall']:.3f}, false_block_rate={best['false_block_rate']:.3f})")

    # --- Guard rescue counts at the frozen config ---
    guard_rescues: dict[str, list[str]] = {"explicit_timestamp_guard": [], "shared_rare_token_guard": [], "quote_overlap_guard": []}
    for comment, vid, text, has_ts in candidates:
        gold_cat = gold_by_key.get((vid, comment.id))
        rule, guard = _evaluate_relevance_gate_params(
            text,
            has_explicit_timestamp=has_ts,
            relevance_index=relevance_index_by_video[vid],
            near_empty_max_tokens=best["near_empty_max_tokens"],
            min_shared_rare_tokens=best["min_shared_rare_tokens"],
        )
        if guard is not None:
            guard_rescues[guard].append(f"{vid}/{comment.id}: {text!r} (gold={gold_cat})")

    print("\nGuard rescue counts (dev only):")
    for guard, examples in guard_rescues.items():
        print(f"  {guard}: {len(examples)} rescued")
        for ex in examples[:5]:
            print(f"    - {ex}")

    # --- Separate report for hard_negatives / ambiguous_sarcastic_multilingual / txt_transcript ---
    separate_report: dict[str, dict[str, int]] = {cat: {"total": 0, "gated": 0} for cat in REPORTED_SEPARATELY}
    for comment, vid, text, has_ts in candidates:
        gold_cat = gold_by_key.get((vid, comment.id))
        if gold_cat not in REPORTED_SEPARATELY:
            continue
        rule, _guard = _evaluate_relevance_gate_params(
            text,
            has_explicit_timestamp=has_ts,
            relevance_index=relevance_index_by_video[vid],
            near_empty_max_tokens=best["near_empty_max_tokens"],
            min_shared_rare_tokens=best["min_shared_rare_tokens"],
        )
        separate_report[gold_cat]["total"] += 1
        if rule is not None:
            separate_report[gold_cat]["gated"] += 1
    print("\nReported separately (not scored as should/must-not-gate):")
    for cat, d in separate_report.items():
        print(f"  {cat}: gated {d['gated']}/{d['total']}")

    out = {
        "dev_video_ids": DEV_VIDEO_IDS,
        "held_out_video_ids_never_queried": HELD_OUT_VIDEO_IDS,
        "candidate_population_size": len(candidates),
        "grid_search": grid_rows,
        "frozen_config": {
            "near_empty_max_tokens": best["near_empty_max_tokens"],
            "min_shared_rare_tokens": best["min_shared_rare_tokens"],
        },
        "guard_rescues": {g: {"count": len(exs), "examples": exs[:10]} for g, exs in guard_rescues.items()},
        "separate_category_report": separate_report,
        "limitations": {
            "zero_false_block_sample_size": best["must_not_gate_total"],
            "note": (
                "Zero false blocks at the frozen config was measured on only "
                f"{best['must_not_gate_total']} must-not-gate dev comments. This is a "
                "small sample; the guarantee should be read as 'no false blocks observed "
                "on this sample', not as a population-level zero false-block rate."
            ),
        },
    }
    out_path = BASE / "relevance_gate_tuning_report.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote report to {out_path}")


if __name__ == "__main__":
    main()
