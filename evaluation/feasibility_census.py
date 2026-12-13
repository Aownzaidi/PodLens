"""Phase 4 Stage 7 Part 7A.1 — read-only comment feasibility census.

Classifies existing comments using the already-approved Stage 2 preprocessing
(`prepare_comment_for_alignment`) and the approved explicit-timestamp parser
(`parse_comment_timestamps`), without touching the source database or any
Phase 4 matcher output. Used only to judge whether the Stage 7 annotation
category quotas (`evaluation.schema.TARGET_CATEGORY_COUNTS`) are reachable
from the real comment population.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.models.database_models import Comment, Video
from app.services.comment_alignment_service import (
    parse_comment_timestamps,
    prepare_comment_for_alignment,
)

# Any character outside Latin/common/punctuation/digits blocks counts as
# "non-Latin script" for the mixed-script heuristic below.
_NON_LATIN_SCRIPT_RE = re.compile(
    r"[Ѐ-ӿ؀-ۿऀ-ॿ぀-ヿ一-鿿가-힯]"
)
_QUESTION_OR_QUOTE_RE = re.compile(r"[?“”\"']")


@dataclass(frozen=True)
class VideoCensus:
    video_id: str
    total_comments: int
    confirmed_spam: int
    unknown_spam: int
    not_spam: int
    generic_excluded: int
    other_excluded: int
    semantic_eligible: int
    explicit_timestamp_candidates: int
    very_short_eligible: int  # eligible comments with <= 3 words of semantic text
    mixed_or_non_latin_script: int
    question_or_quote: int
    word_count_histogram: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class FeasibilityCensusReport:
    per_video: list[VideoCensus]
    total: VideoCensus
    quota_feasibility: dict[str, str]


def _word_count_bucket(word_count: int) -> str:
    if word_count <= 3:
        return "1-3"
    if word_count <= 8:
        return "4-8"
    if word_count <= 20:
        return "9-20"
    return "21+"


def _open_readonly_session(db_path: str | Path) -> tuple[Session, object]:
    """Open the given SQLite file strictly read-only via the sqlite3 URI mode."""
    import sqlite3

    resolved = Path(db_path).resolve()

    def _creator() -> sqlite3.Connection:
        return sqlite3.connect(f"file:{resolved}?mode=ro", uri=True)

    engine = create_engine("sqlite://", creator=_creator, future=True)
    SessionFactory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return SessionFactory(), engine


def run_feasibility_census(db_path: str | Path) -> FeasibilityCensusReport:
    """Read-only census of every comment in *db_path* against Stage 7 quota categories.

    Opens the database via a read-only SQLite URI connection (OS-level read-only;
    no writes are possible through this connection). Never mutates comment rows.
    """
    db, engine = _open_readonly_session(db_path)
    try:
        videos = list(db.query(Video).order_by(Video.id.asc()).all())
        per_video: list[VideoCensus] = []
        totals = {
            "total_comments": 0,
            "confirmed_spam": 0,
            "unknown_spam": 0,
            "not_spam": 0,
            "generic_excluded": 0,
            "other_excluded": 0,
            "semantic_eligible": 0,
            "explicit_timestamp_candidates": 0,
            "very_short_eligible": 0,
            "mixed_or_non_latin_script": 0,
            "question_or_quote": 0,
        }
        total_hist: dict[str, int] = {}

        for video in videos:
            comments: Sequence[Comment] = list(
                db.query(Comment).filter(Comment.video_id == video.id).order_by(Comment.id.asc()).all()
            )
            vcounts = {k: 0 for k in totals}
            vhist: dict[str, int] = {}

            for c in comments:
                vcounts["total_comments"] += 1
                prepared = prepare_comment_for_alignment(c, filter_spam=True, timestamp_available=True)

                if prepared.spam_status == "spam":
                    vcounts["confirmed_spam"] += 1
                elif prepared.spam_status == "unknown":
                    vcounts["unknown_spam"] += 1
                else:
                    vcounts["not_spam"] += 1

                # usable_for_alignment always requires a real transcript's coverage
                # bounds, which do not exist pre-transcript. Count syntactically valid,
                # non-ambiguous timestamp mentions instead -- that is the true signal
                # of "does this comment contain a referenceable timestamp at all",
                # independent of whether a transcript will later validate it.
                parsed_refs = parse_comment_timestamps(c.original_text or "", timestamp_available=True)
                if any(r.syntax_valid and not r.context_ambiguous for r in parsed_refs):
                    vcounts["explicit_timestamp_candidates"] += 1

                if prepared.semantic_eligible:
                    vcounts["semantic_eligible"] += 1
                    wc = len(prepared.semantic_text.split())
                    bucket = _word_count_bucket(wc)
                    vhist[bucket] = vhist.get(bucket, 0) + 1
                    total_hist[bucket] = total_hist.get(bucket, 0) + 1
                    if wc <= 3:
                        vcounts["very_short_eligible"] += 1
                elif prepared.is_generic:
                    vcounts["generic_excluded"] += 1
                elif prepared.exclusion_reason != "confirmed_spam":
                    vcounts["other_excluded"] += 1

                if _NON_LATIN_SCRIPT_RE.search(c.original_text or ""):
                    vcounts["mixed_or_non_latin_script"] += 1
                if _QUESTION_OR_QUOTE_RE.search(c.original_text or ""):
                    vcounts["question_or_quote"] += 1

            for k in totals:
                totals[k] += vcounts[k]

            per_video.append(
                VideoCensus(
                    video_id=video.video_id,
                    total_comments=vcounts["total_comments"],
                    confirmed_spam=vcounts["confirmed_spam"],
                    unknown_spam=vcounts["unknown_spam"],
                    not_spam=vcounts["not_spam"],
                    generic_excluded=vcounts["generic_excluded"],
                    other_excluded=vcounts["other_excluded"],
                    semantic_eligible=vcounts["semantic_eligible"],
                    explicit_timestamp_candidates=vcounts["explicit_timestamp_candidates"],
                    very_short_eligible=vcounts["very_short_eligible"],
                    mixed_or_non_latin_script=vcounts["mixed_or_non_latin_script"],
                    question_or_quote=vcounts["question_or_quote"],
                    word_count_histogram=vhist,
                )
            )

        total = VideoCensus(
            video_id="__TOTAL__",
            total_comments=totals["total_comments"],
            confirmed_spam=totals["confirmed_spam"],
            unknown_spam=totals["unknown_spam"],
            not_spam=totals["not_spam"],
            generic_excluded=totals["generic_excluded"],
            other_excluded=totals["other_excluded"],
            semantic_eligible=totals["semantic_eligible"],
            explicit_timestamp_candidates=totals["explicit_timestamp_candidates"],
            very_short_eligible=totals["very_short_eligible"],
            mixed_or_non_latin_script=totals["mixed_or_non_latin_script"],
            question_or_quote=totals["question_or_quote"],
            word_count_histogram=total_hist,
        )

        feasibility = _judge_feasibility(total)
        return FeasibilityCensusReport(per_video=per_video, total=total, quota_feasibility=feasibility)
    finally:
        db.close()
        engine.dispose()


def _judge_feasibility(total: VideoCensus) -> dict[str, str]:
    """Map census totals to a feasible / infeasible / needs-transcripts verdict per quota category.

    Categories that require transcript segments (direct_semantic, paraphrased,
    explicit_timestamp-to-segment, multiple_relevant_segments, hard_negatives,
    txt_transcript) cannot be confirmed feasible from comment data alone: the
    live DB has zero transcripts. Their verdict reflects only the comment-side
    raw material (is there enough candidate volume to sample from), not whether
    a matching transcript segment will exist.
    """
    verdicts: dict[str, str] = {}

    verdicts["explicit_timestamp"] = (
        "feasible_pending_transcripts"
        if total.explicit_timestamp_candidates >= 20
        else "infeasible_insufficient_candidates"
    )
    verdicts["spam"] = "feasible" if total.confirmed_spam >= 10 else "infeasible_insufficient_candidates"
    verdicts["generic"] = "feasible" if total.generic_excluded >= 15 else "infeasible_insufficient_candidates"
    verdicts["off_topic"] = (
        "feasible_pending_transcripts" if total.semantic_eligible >= 15 else "infeasible_insufficient_candidates"
    )
    verdicts["direct_semantic"] = "needs_transcripts_to_confirm"
    verdicts["paraphrased"] = "needs_transcripts_to_confirm"
    verdicts["multiple_relevant_segments"] = "needs_transcripts_to_confirm"
    verdicts["hard_negatives"] = "needs_transcripts_to_confirm"
    verdicts["txt_transcript"] = "needs_transcripts_to_confirm"
    verdicts["ambiguous_sarcastic_multilingual"] = (
        "feasible" if total.mixed_or_non_latin_script + total.question_or_quote >= 10
        else "infeasible_insufficient_candidates"
    )
    return verdicts
