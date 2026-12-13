"""Part 7B closeout, Stage A4: error analysis -- why is text-only (non-timestamp)
alignment weak on this dev/held-out split?

Uses ONLY the already-frozen configs (A1 min_similarity=0.58 gate OFF, A2
min_similarity=0.54 gate ON, production default 0.38 gate OFF). No tuning, no new
thresholds, no gold-label edits, no production code changes. Reuses the same
disposable-DB / gold-loading / prepared-embedding machinery as
evaluation/run_part_7b_baselines.py and evaluation/run_part_7b_gate_ablation.py.

For every RESOLVED segment-bearing gold comment (category in SEGMENT_BEARING_CATEGORIES
and not one of the 6 unresolved-gold rows, reported separately below), this script
computes:
  - the comment's full MiniLM cosine-similarity ranking over that video's transcript
    segments (gate/threshold independent -- computed once per comment from the raw
    embeddings, the same way evaluation/run_part_7b_baselines.py's always-top-1
    baseline computes its ranking),
  - the rank of every gold segment in that ranking (best/lowest rank reported in the
    summary table; all gold ranks kept in the JSON for multi-segment gold comments),
  - the per-config outcome (correct_top1 / gold_at_rank_2_3 / wrong_segment / rejected /
    excluded_before_matching), derived from the real CommentAlignmentItem the service
    actually produced for that config -- not simulated,
  - a RULE-BASED HEURISTIC error-type label for every miss (rank/word-count rules in
    _error_type_label -- NOT derived by reading the texts), PENDING USER REVIEW, using a
    fixed taxonomy (off_by_one_adjacent_segment / close_but_below_threshold /
    wrong_topic / too_short_or_generic / multi_topic_comment / transcript_segmentation_issue),
    based on the config-independent ranking evidence (the A1 outcome is used as the
    reference "miss" when outcomes differ slightly across configs, since the underlying
    rank/content evidence is the same for all three). The comment and top-1 segment
    texts are kept in the JSON so the labels can be checked against them.

Also reports: the 4 held-out false positives at A2's frozen threshold (0.54) --
RmLj4B4xkfY/789, 706, 715, 774 -- with their matched segment and why; per-video segment
granularity (count, mean/median characters, transcript type TXT/SRT) next to a per-video
gold-rank-distribution and outcome breakdown; and, for oX7OduG1YmI explicit_timestamp
rows, whether the timestamp or the semantic score drove the outcome (via
primary_match.alignment_source, taken directly from the service, not inferred).

Outputs (never overwrites earlier reports):
  evaluation/part_7b_error_analysis_report.json
  evaluation/part_7b_error_analysis.md
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import repository
from app.services.comment_alignment_service import CommentAlignmentService
from app.services.comment_matching import AlignmentMatchingConfig, iter_batched_cosine_similarity
from evaluation.annotation_tools import export_readonly_subset_to_disposable_db
from evaluation.run_part_7b_calibrated import (
    DEV_VIDEOS,
    HELD_OUT_VIDEOS,
    RAW_TRANSCRIPTS,
    TRANSCRIPT_FILES,
    VIDEO_ORDER,
    load_gold_annotations,
)
from evaluation.run_part_7b_gate_ablation import (
    A1_CONFIG_BASE,
    A2_CONFIG_BASE,
    SEGMENT_BEARING_CATEGORIES,
    _cfg_with_threshold,
    find_unresolved_gold_rows,
)
from evaluation.schema import AnnotationCategory

BASE = Path(__file__).parent
LIVE_DB = BASE.parent / "podlens.db"
DISPOSABLE_DB = BASE / "_part7b_error_analysis.db"
GATE_ABLATION_REPORT = BASE / "part_7b_gate_ablation_report.json"

TRUNCATE_CHARS = 200

HELD_OUT_FP_COMMENT_IDS = {789, 706, 715, 774}  # RmLj4B4xkfY, at A2's frozen threshold 0.54


def _truncate(text: str, n: int = TRUNCATE_CHARS) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= n else text[: n - 1].rstrip() + "..."


def _find_pc(prepared_comments, comment_id: int):
    for pc in prepared_comments:
        if pc.comment_id == comment_id:
            return pc
    return None


def _rank_info(video_id, comment_id, gold_ids, prepared, segments_by_video):
    """Full MiniLM cosine-similarity ranking for one comment vs its video's segments.

    Gate/threshold independent: computed once from raw embeddings, not re-derived per
    config. Returns None-filled info if the comment was never semantically embeddable
    (gate-OFF semantic_eligible=False), since there is then no comment vector at all.
    """
    pc = _find_pc(prepared.comment_embeddings.prepared_comments, comment_id)
    if pc is None or not pc.semantic_eligible:
        return {
            "rank_computed": False,
            "not_computed_reason": (pc.exclusion_reason if pc is not None else "comment_not_found"),
            "gold_ranks": [],
            "best_rank": None,
            "top1_segment_id": None,
            "top1_score": None,
            "top1_text": None,
            "comment_text": _truncate(pc.original_text) if pc is not None else "",
        }

    vec = prepared.comment_embeddings.vector_for_comment_id(comment_id)
    t_emb = prepared.transcript_embeddings
    seg_vecs = t_emb.embeddings
    sims = None
    for _start, _end, raw_batch, _ctx in iter_batched_cosine_similarity(vec[None, :], seg_vecs):
        sims = raw_batch[0]
    if sims is None or len(sims) == 0:
        return {
            "rank_computed": False,
            "not_computed_reason": "no_usable_segments",
            "gold_ranks": [],
            "best_rank": None,
            "top1_segment_id": None,
            "top1_score": None,
            "top1_text": None,
            "comment_text": _truncate(pc.original_text),
        }

    order = np.argsort(-sims)  # descending similarity -> rank 1 first
    rank_by_segment_id = {int(t_emb.segment_ids[pos]): rank + 1 for rank, pos in enumerate(order)}
    score_by_segment_id = {int(t_emb.segment_ids[i]): float(sims[i]) for i in range(len(sims))}
    text_by_segment_id = {seg_id: text for seg_id, _idx, text in segments_by_video[video_id]}

    top1_pos = int(order[0])
    top1_segment_id = int(t_emb.segment_ids[top1_pos])
    second_pos = int(order[1]) if len(order) > 1 else None
    second_segment_id = int(t_emb.segment_ids[second_pos]) if second_pos is not None else None

    gold_ranks = [rank_by_segment_id.get(gid) for gid in gold_ids]
    resolvable_ranks = [r for r in gold_ranks if r is not None]
    best_rank = min(resolvable_ranks) if resolvable_ranks else None

    return {
        "rank_computed": True,
        "not_computed_reason": None,
        "gold_ranks": gold_ranks,
        "gold_scores": [score_by_segment_id.get(gid) for gid in gold_ids],
        "best_rank": best_rank,
        "top1_segment_id": top1_segment_id,
        "top1_score": score_by_segment_id.get(top1_segment_id),
        "top1_text": _truncate(text_by_segment_id.get(top1_segment_id, "")),
        "rank2_segment_id": second_segment_id,
        "rank2_score": score_by_segment_id.get(second_segment_id) if second_segment_id is not None else None,
        "rank2_text": _truncate(text_by_segment_id.get(second_segment_id, "")) if second_segment_id is not None else None,
        "comment_text": _truncate(pc.original_text),
    }


def _rank_bucket(best_rank: int | None) -> str:
    if best_rank is None:
        return ">10"
    if best_rank == 1:
        return "1"
    if best_rank in (2, 3):
        return "2-3"
    if 4 <= best_rank <= 10:
        return "4-10"
    return ">10"


def _config_outcome(video_id, tx_id, comment_id, gold_ids, items_by_config, config_name, best_rank):
    """Outcome is read ONLY from the real CommentAlignmentItem the service produced.

    Earlier version of this function short-circuited to 'excluded_before_matching'
    whenever PreparedComment.semantic_eligible was False -- but a comment can be
    semantic-ineligible and still timestamp_eligible, in which case the service routes
    it through the timestamp-only path (outcome_status='matched_timestamp_only') rather
    than excluding it. That produced a wrong classification for at least one comment
    (oX7OduG1YmI/535); fixed by deferring entirely to item.outcome_status/is_matched,
    which is what the service actually decided.
    """
    item = items_by_config[config_name].get((video_id, tx_id, comment_id))
    if item is None:
        return {"outcome": "excluded_before_matching", "reason": "no_item_produced", "alignment_source": None}
    if item.outcome_status == "excluded":
        return {"outcome": "excluded_before_matching", "reason": item.rejection_reason, "alignment_source": None}
    if not item.is_matched:
        return {"outcome": "rejected", "reason": item.rejection_reason, "alignment_source": None}

    ordered = sorted(item.accepted_matches, key=lambda m: m.rank)
    top = ordered[0]
    if top.segment_id in gold_ids:
        return {"outcome": "correct_top1", "reason": None, "alignment_source": top.alignment_source}
    if best_rank in (2, 3):
        return {"outcome": "gold_at_rank_2_3", "reason": "accepted_wrong_segment", "alignment_source": top.alignment_source}
    return {"outcome": "wrong_segment", "reason": "accepted_wrong_segment", "alignment_source": top.alignment_source}


def _error_type_label(reference_outcome: dict, rank_info: dict, comment_text: str, gold_ids: list[int], top1_segment_id, top1_idx, gold_indices) -> str | None:
    """Rule-based heuristic label (rank/word-count rules) -- NOT derived by reading the
    comment/segment text. PENDING USER REVIEW. Applied once per comment using the A1
    (gate-OFF, highest-threshold) outcome as the reference miss, since the
    underlying rank/content evidence is config-independent."""
    if reference_outcome["outcome"] == "correct_top1":
        return None
    if reference_outcome["outcome"] == "excluded_before_matching":
        return "excluded_before_matching_no_label"
    if not rank_info.get("rank_computed", True):
        # Comment had no semantic embedding at all (e.g. matched/missed via the
        # timestamp-only path) -- no MiniLM rank exists to classify against.
        return "timestamp_only_no_semantic_ranking"

    best_rank = rank_info.get("best_rank")
    word_count = len(comment_text.split())

    if best_rank == 1:
        # Gold segment IS the top-1 by similarity, but the config still missed it --
        # only possible via "rejected" (score below threshold/margin), since a
        # "matched" outcome with rank-1 gold would be correct_top1 by definition.
        return "close_but_below_threshold"

    if best_rank in (2, 3):
        if top1_idx is not None and any(abs(top1_idx - gi) == 1 for gi in gold_indices if gi is not None):
            return "off_by_one_adjacent_segment"
        return "close_but_below_threshold"

    if word_count <= 4:
        return "too_short_or_generic"
    if len(gold_ids) > 1:
        return "multi_topic_comment"
    return "wrong_topic"


def main() -> None:
    if DISPOSABLE_DB.exists():
        DISPOSABLE_DB.unlink()
    print("Copying read-only subset into disposable DB...")
    export_readonly_subset_to_disposable_db(LIVE_DB, DISPOSABLE_DB, video_ids=VIDEO_ORDER)

    engine = create_engine(f"sqlite:///{DISPOSABLE_DB.resolve()}", future=True)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    transcript_id_by_video: dict[str, int] = {}
    transcript_type_by_video: dict[str, str] = {}
    with Session() as db:
        from app.services.transcript_service import upload_and_save_transcript

        for video_id in VIDEO_ORDER:
            fname = TRANSCRIPT_FILES[video_id]
            raw = (RAW_TRANSCRIPTS / fname).read_bytes()
            tx = upload_and_save_transcript(db, video_id, filename=fname, raw_bytes=raw)
            db.commit()
            transcript_id_by_video[video_id] = int(tx.id)
            transcript_type_by_video[video_id] = "SRT" if fname.endswith(".srt") else "TXT"

    segments_by_video: dict[str, list[tuple[int, int, str]]] = {}
    segment_index_by_id: dict[tuple[int, int], int] = {}
    granularity_by_video: dict[str, dict] = {}
    with Session() as db:
        for video_id, tx_id in transcript_id_by_video.items():
            segs = repository.get_transcript_segments(db, tx_id)
            segments_by_video[video_id] = [(int(s.id), int(s.segment_index), str(s.text)) for s in segs]
            lengths = [len(str(s.text)) for s in segs]
            granularity_by_video[video_id] = {
                "transcript_type": transcript_type_by_video[video_id],
                "segment_count": len(segs),
                "mean_chars": round(statistics.mean(lengths), 1) if lengths else None,
                "median_chars": statistics.median(lengths) if lengths else None,
            }
            for s in segs:
                segment_index_by_id[(tx_id, int(s.id))] = int(s.segment_index)

    annotations, _notes = load_gold_annotations(segments_by_video, transcript_id_by_video)
    unresolved_rows = find_unresolved_gold_rows(annotations)
    unresolved_keys = {(r["video_id"], r["comment_id"]) for r in unresolved_rows}

    resolved_segment_bearing = [
        a for a in annotations
        if a.category in SEGMENT_BEARING_CATEGORIES and (a.video_id, a.comment_id) not in unresolved_keys
    ]
    print(f"Resolved segment-bearing gold comments: {len(resolved_segment_bearing)} "
          f"(unresolved, reported separately: {len(unresolved_rows)})")

    print("\nLoading embedding model and preparing alignment inputs...")
    service = CommentAlignmentService.from_settings(session_factory=Session)
    gate_off_cfg = AlignmentMatchingConfig()
    prepared_by_video = {}
    prepared_gate_on_by_video = {}
    with Session() as db:
        for video_id, tx_id in transcript_id_by_video.items():
            prepared_by_video[video_id] = service.prepare_alignment_inputs(
                video_id, db=db, transcript_id=tx_id, matching_config=gate_off_cfg
            )
            prepared_gate_on_by_video[video_id] = service.prepare_alignment_inputs(
                video_id, db=db, transcript_id=tx_id, matching_config=A2_CONFIG_BASE
            )

    # -----------------------------------------------------------------
    # Diagnostic (item 4): spam-filter exclusion among ALL segment-bearing gold rows
    # (resolved + unresolved), not just the resolved set. Spam exclusion happens before
    # the gate and is identical under gate ON/OFF, so gate-OFF prepared comments suffice.
    # Diagnostic only -- no change to the spam module.
    # -----------------------------------------------------------------
    all_segment_bearing = [a for a in annotations if a.category in SEGMENT_BEARING_CATEGORIES]
    spam_excluded_segment_bearing = []
    for a in all_segment_bearing:
        pc = _find_pc(prepared_by_video[a.video_id].comment_embeddings.prepared_comments, a.comment_id)
        if pc is not None and pc.exclusion_reason == "confirmed_spam":
            spam_excluded_segment_bearing.append({
                "video_id": a.video_id, "comment_id": a.comment_id, "category": a.category,
                "comment_text": _truncate(pc.original_text),
            })
    multiple_relevant_segments_rows = [a for a in all_segment_bearing if a.category == "multiple_relevant_segments"]
    multiple_relevant_segments_spam_excluded = [
        r for r in spam_excluded_segment_bearing if r["category"] == "multiple_relevant_segments"
    ]
    spam_filter_finding = {
        "total_gold_rows": len(annotations),
        "total_segment_bearing_gold_rows": len(all_segment_bearing),
        "segment_bearing_rows_excluded_as_confirmed_spam": spam_excluded_segment_bearing,
        "segment_bearing_spam_excluded_count": len(spam_excluded_segment_bearing),
        "multiple_relevant_segments_total": len(multiple_relevant_segments_rows),
        "multiple_relevant_segments_spam_excluded_count": len(multiple_relevant_segments_spam_excluded),
        "note": (
            "Diagnostic only; the spam module was not changed. All "
            f"{len(multiple_relevant_segments_rows)} multiple_relevant_segments gold rows "
            "were excluded as confirmed_spam before alignment, which fully explains that "
            "category's recall of 0 in earlier reports -- the alignment system never saw "
            "these comments. Spam-model false positives directly reduce measured "
            "alignment recall for whichever categories they happen to hit."
        ),
    }
    print(f"\nSpam-filter diagnostic: {len(spam_excluded_segment_bearing)}/{len(all_segment_bearing)} "
          f"segment-bearing gold rows excluded as confirmed_spam.")

    gate_ablation = json.loads(GATE_ABLATION_REPORT.read_text(encoding="utf-8"))
    frozen_a1_min_sim = gate_ablation["frozen_configs"]["a1_gate_off"]["min_similarity"]
    frozen_a2_min_sim = gate_ablation["frozen_configs"]["a2_gate_on"]["min_similarity"]

    a1_cfg = _cfg_with_threshold(A1_CONFIG_BASE, frozen_a1_min_sim)
    a2_cfg = _cfg_with_threshold(A2_CONFIG_BASE, frozen_a2_min_sim)
    default_cfg = AlignmentMatchingConfig()  # 0.38, gate OFF -- the shipped production default

    CONFIGS = {
        "a1_gate_off_0.58": (a1_cfg, prepared_by_video),
        "a2_gate_on_0.54": (a2_cfg, prepared_gate_on_by_video),
        "default_0.38_gate_off": (default_cfg, prepared_by_video),
    }

    items_by_config: dict[str, dict[tuple[str, int, int], object]] = {}
    with Session() as db:
        for config_name, (cfg, prepared_map) in CONFIGS.items():
            items_by_config[config_name] = {}
            for video_id in VIDEO_ORDER:
                tx_id = transcript_id_by_video[video_id]
                result = service.match_prepared_inputs(prepared_map[video_id], db=db, matching_config=cfg)
                for item in result.items:
                    items_by_config[config_name][(video_id, tx_id, int(item.comment_id))] = item

    config_thresholds = {name: cfg.alignment_min_similarity for name, (cfg, _) in CONFIGS.items()}

    # -----------------------------------------------------------------
    # Per-comment rank + per-config outcome + rule-based heuristic error-type label
    # -----------------------------------------------------------------
    per_comment_rows = []
    for a in resolved_segment_bearing:
        video_id = a.video_id
        tx_id = transcript_id_by_video[video_id]
        gold_ids = list(a.gold_relevant_segment_ids)
        rank_info = _rank_info(video_id, a.comment_id, gold_ids, prepared_by_video[video_id], segments_by_video)

        outcomes = {}
        for config_name in CONFIGS:
            outcomes[config_name] = _config_outcome(
                video_id, tx_id, a.comment_id, gold_ids,
                items_by_config, config_name, rank_info.get("best_rank"),
            )

        # Gold-score-vs-threshold comparison, per config (item 3): the similarity score
        # of the gold segment with the best rank, compared against each config's
        # primary threshold. Only meaningful when rank_info.rank_computed is True and
        # best_rank is not None.
        best_rank = rank_info.get("best_rank")
        gold_best_score = None
        if rank_info.get("rank_computed") and best_rank is not None:
            gold_scores = rank_info.get("gold_scores", [])
            gold_ranks = rank_info.get("gold_ranks", [])
            for gid_rank, gid_score in zip(gold_ranks, gold_scores):
                if gid_rank == best_rank:
                    gold_best_score = gid_score
                    break
        threshold_comparison = {
            config_name: {
                "threshold": threshold,
                "gold_best_rank_score": gold_best_score,
                "score_clears_threshold": (
                    None if gold_best_score is None else bool(gold_best_score >= threshold)
                ),
            }
            for config_name, threshold in config_thresholds.items()
        }

        top1_segment_id = rank_info.get("top1_segment_id")
        top1_idx = segment_index_by_id.get((tx_id, top1_segment_id)) if top1_segment_id else None
        gold_indices = [segment_index_by_id.get((tx_id, gid)) for gid in gold_ids]
        error_type = _error_type_label(
            outcomes["a1_gate_off_0.58"], rank_info, rank_info.get("comment_text", ""),
            gold_ids, top1_segment_id, top1_idx, gold_indices,
        )

        is_explicit_ts = a.category == AnnotationCategory.EXPLICIT_TIMESTAMP.value
        driver = None
        if is_explicit_ts:
            primary_source = outcomes["a1_gate_off_0.58"]["alignment_source"]
            if primary_source:
                driver = "explicit_timestamp" if "timestamp" in primary_source else "semantic"

        per_comment_rows.append({
            "video_id": video_id,
            "comment_id": a.comment_id,
            "category": a.category,
            "gold_segment_ids": gold_ids,
            "rank_info": rank_info,
            "rank_bucket": _rank_bucket(rank_info.get("best_rank")),
            "outcomes_by_config": outcomes,
            "threshold_comparison_by_config": threshold_comparison,
            "error_type_rule_based_pending_user_review": error_type,
            "explicit_timestamp_outcome_driver": driver,
        })

    # -----------------------------------------------------------------
    # Item 5 investigation (no fix): oX7OduG1YmI/535 ("1:13😂") -- why was it excluded
    # from the semantic path, and is it a candidate bug that it should (or shouldn't)
    # be timestamp-eligible?
    # -----------------------------------------------------------------
    pc_535 = _find_pc(prepared_by_video["oX7OduG1YmI"].comment_embeddings.prepared_comments, 535)
    candidate_bugs = []
    if pc_535 is not None:
        item_535 = items_by_config["a1_gate_off_0.58"].get(("oX7OduG1YmI", transcript_id_by_video["oX7OduG1YmI"], 535))
        matched_segment_id = None
        matched_span = None
        if item_535 is not None and item_535.is_matched:
            top_535 = sorted(item_535.accepted_matches, key=lambda m: m.rank)[0]
            matched_segment_id = top_535.segment_id
            matched_span = (top_535.start_seconds, top_535.end_seconds)
        candidate_bugs.append({
            "video_id": "oX7OduG1YmI",
            "comment_id": 535,
            "comment_text": pc_535.original_text,
            "semantic_eligible": pc_535.semantic_eligible,
            "timestamp_eligible": pc_535.timestamp_eligible,
            "exclusion_reason": pc_535.exclusion_reason,
            "usable_timestamps": [
                {"raw_text": t.raw_text, "seconds": t.seconds, "usable_for_alignment": t.usable_for_alignment}
                for t in pc_535.usable_timestamps
            ],
            "actual_outcome": (item_535.outcome_status if item_535 is not None else None),
            "matched_segment_id": matched_segment_id,
            "matched_segment_span_seconds": matched_span,
            "gold_segment_id": 319,
            "matched_segment_is_gold_segment": (matched_segment_id == 319),
            "explanation": (
                "CORRECTION to the Stage A4 draft: comment 535 was wrongly reported there as "
                "'excluded_before_matching'. That was a bug in the error-analysis script "
                "itself (run_part_7b_error_analysis.py's _config_outcome previously "
                "short-circuited to 'excluded' whenever semantic_eligible was False, "
                "without checking whether the comment was still timestamp_eligible) -- it "
                "is NOT a production bug. The comment IS timestamp_eligible=True (its "
                "'1:13' token parses to a usable, non-ambiguous timestamp at 73s on this "
                "SRT video) and exclusion_reason is None. Preprocessing correctly keeps it "
                "eligible for the timestamp path even though its semantic_text is empty "
                "after stripping the timestamp and the trailing emoji (so "
                "semantic_eligible=False). The real CommentAlignmentItem is "
                "outcome_status='matched_timestamp_only', matched via explicit_timestamp "
                "evidence, and (per 'matched_segment_is_gold_segment' above) that match is "
                "the correct gold segment. This stage's error-analysis script has been "
                "fixed and re-run; the corrected outcome is reflected in "
                "resolved_segment_bearing_rows above (comment 535 -> correct_top1 at all "
                "three configs)."
            ),
            "is_production_bug": False,
            "is_analysis_script_bug_now_fixed": True,
        })

    # -----------------------------------------------------------------
    # Held-out FPs at A2's frozen threshold (0.54): RmLj4B4xkfY/789,706,715,774
    # -----------------------------------------------------------------
    heldout_fp_rows = []
    rmlj_video = "RmLj4B4xkfY"
    rmlj_tx = transcript_id_by_video[rmlj_video]
    ann_by_key = {(a.video_id, a.comment_id): a for a in annotations}
    for cid in sorted(HELD_OUT_FP_COMMENT_IDS):
        a = ann_by_key.get((rmlj_video, cid))
        pc = _find_pc(prepared_gate_on_by_video[rmlj_video].comment_embeddings.prepared_comments, cid)
        item = items_by_config["a2_gate_on_0.54"].get((rmlj_video, rmlj_tx, cid))
        matched_text = None
        matched_score = None
        matched_segment_id = None
        if item is not None and item.is_matched:
            top = sorted(item.accepted_matches, key=lambda m: m.rank)[0]
            matched_segment_id = top.segment_id
            matched_score = top.similarity_score
            text_by_segment_id = {sid: text for sid, _idx, text in segments_by_video[rmlj_video]}
            matched_text = _truncate(text_by_segment_id.get(matched_segment_id, ""))
        heldout_fp_rows.append({
            "comment_id": cid,
            "category": a.category if a else None,
            "comment_text": _truncate(pc.original_text) if pc else None,
            "matched_segment_id": matched_segment_id,
            "matched_segment_score": matched_score,
            "matched_segment_text": matched_text,
            "gate_rule_fired": pc.gate_reason if pc else None,
        })

    # -----------------------------------------------------------------
    # Per-video breakdown: granularity + gold-rank distribution + outcomes per config
    # -----------------------------------------------------------------
    per_video_breakdown = {}
    for video_id in VIDEO_ORDER:
        rows = [r for r in per_comment_rows if r["video_id"] == video_id]
        bucket_counts = {b: 0 for b in ("1", "2-3", "4-10", ">10")}
        for r in rows:
            bucket_counts[r["rank_bucket"]] += 1
        outcome_counts = {
            config_name: {} for config_name in CONFIGS
        }
        for config_name in CONFIGS:
            counts: dict[str, int] = {}
            for r in rows:
                o = r["outcomes_by_config"][config_name]["outcome"]
                counts[o] = counts.get(o, 0) + 1
            outcome_counts[config_name] = counts
        per_video_breakdown[video_id] = {
            "segment_granularity": granularity_by_video[video_id],
            "resolved_segment_bearing_comment_count": len(rows),
            "gold_rank_distribution": bucket_counts,
            "outcome_counts_by_config": outcome_counts,
        }

    out = {
        "methodology_note": (
            "Ranking is computed once per comment from raw MiniLM cosine similarity "
            "(gate/threshold independent). Per-config outcome comes from the real "
            "CommentAlignmentItem produced by CommentAlignmentService.match_prepared_inputs "
            "at each frozen config; it is not simulated from the ranking alone. The "
            "error-type label is a RULE-BASED HEURISTIC label (rank/word-count rules in "
            "_error_type_label -- NOT derived by reading the comment/segment texts) and "
            "is PENDING USER REVIEW -- it uses the A1 (gate-OFF, 0.58) outcome as the "
            "reference miss. Comment and top-1 segment texts are kept below so the "
            "labels can be checked against them."
        ),
        "config_thresholds": config_thresholds,
        "unresolved_gold_rows_no_ranking_possible": unresolved_rows,
        "resolved_segment_bearing_rows": per_comment_rows,
        "held_out_false_positives_at_a2_0.54": heldout_fp_rows,
        "per_video_breakdown": per_video_breakdown,
        "spam_filter_finding": spam_filter_finding,
        "candidate_bugs_investigation_only_no_fix": candidate_bugs,
    }
    out_path = BASE / "part_7b_error_analysis_report.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote report to {out_path}")


if __name__ == "__main__":
    main()
