"""Phase 4 Stage 7 Part 7A.1 — reproducible, bias-free annotation sampling protocol.

Fixed-seed, stratified-by-video sampling of candidate comments for blind
annotation. Hard negatives are selected by lexical token overlap with
transcript segment text only — never by any Phase 4 matcher (MiniLM
similarity, decision status, etc.) — to avoid biasing the gold set toward
whatever the system being evaluated already does.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Sequence

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


@dataclass(frozen=True)
class SamplingCandidate:
    comment_id: int
    video_id: str
    text: str


@dataclass(frozen=True)
class SamplingPlan:
    """Deterministic selection of candidate comment IDs per category, per video."""

    seed: int
    selections: dict[str, list[int]] = field(default_factory=dict)


def stratified_sample_by_video(
    candidates: Sequence[SamplingCandidate],
    *,
    target_count: int,
    seed: int,
) -> list[int]:
    """Deterministically sample up to *target_count* comment_ids, spread evenly across videos.

    Stratifies by video_id (round-robin draw order) so no single podcast
    dominates a category. Same seed + same candidate list always yields the
    same selection (`random.Random(seed)` is process- and run-independent).
    """
    by_video: dict[str, list[SamplingCandidate]] = {}
    for c in candidates:
        by_video.setdefault(c.video_id, []).append(c)

    rng = random.Random(seed)
    for video_id in by_video:
        by_video[video_id] = sorted(by_video[video_id], key=lambda c: c.comment_id)
        rng.shuffle(by_video[video_id])

    video_order = sorted(by_video.keys())
    selected: list[int] = []
    cursors = {v: 0 for v in video_order}
    while len(selected) < target_count:
        progressed = False
        for video_id in video_order:
            if len(selected) >= target_count:
                break
            pool = by_video[video_id]
            cursor = cursors[video_id]
            if cursor < len(pool):
                selected.append(pool[cursor].comment_id)
                cursors[video_id] = cursor + 1
                progressed = True
        if not progressed:
            break
    return selected


def select_hard_negatives_lexical(
    candidates: Sequence[SamplingCandidate],
    segment_texts: Sequence[str],
    *,
    target_count: int,
    seed: int,
    min_shared_tokens: int = 2,
    stopwords: frozenset[str] = frozenset(
        {"the", "a", "an", "is", "it", "this", "that", "and", "or", "to", "of", "in", "on", "i", "you"}
    ),
) -> list[int]:
    """Select comments that share keywords with a segment without using any similarity model.

    A candidate qualifies as a hard-negative pool member if it shares at least
    `min_shared_tokens` non-stopword tokens with at least one segment's text.
    Qualifying candidates are then stratified-sampled with a fixed seed. This
    never calls the embedding service or any Phase 4 matcher, so the resulting
    gold set is not biased toward what the system under evaluation predicts.
    """
    segment_token_sets = [_tokenize(s) - stopwords for s in segment_texts]
    pool: list[SamplingCandidate] = []
    for c in candidates:
        c_tokens = _tokenize(c.text) - stopwords
        for seg_tokens in segment_token_sets:
            if len(c_tokens & seg_tokens) >= min_shared_tokens:
                pool.append(c)
                break
    return stratified_sample_by_video(pool, target_count=target_count, seed=seed)


def build_sampling_plan(
    category_candidates: dict[str, Sequence[SamplingCandidate]],
    category_targets: dict[str, int],
    *,
    seed: int,
) -> SamplingPlan:
    """Build a full deterministic sampling plan: one stratified draw per category."""
    selections: dict[str, list[int]] = {}
    for category, target in category_targets.items():
        pool = category_candidates.get(category, [])
        selections[category] = stratified_sample_by_video(pool, target_count=target, seed=seed)
    return SamplingPlan(seed=seed, selections=selections)
