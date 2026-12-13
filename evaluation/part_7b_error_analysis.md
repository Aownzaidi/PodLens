# Part 7B closeout, Stage A4 — error analysis

Full machine-readable results: `part_7b_error_analysis_report.json`. New filenames
only; does not overwrite any earlier report. No tuning, no new thresholds, no gold-label
edits, no production code changes — this stage only re-reads outcomes from the three
already-frozen configs (A1 `min_similarity=0.58` gate OFF, A2 `min_similarity=0.54` gate
ON, production default `0.38` gate OFF).

**Revision note (this version fixes 3 issues found on review of the first draft):**
1. Error-type labels are a **rule-based heuristic** (rank/word-count rules in
   `_error_type_label`), **not** derived by reading the texts. Wording corrected
   everywhere below and in the JSON.
2. The count of comments with gold at rank 1–2 but not accepted at A1/A2 is **6**
   (107, 103, 546, 737, 750, 167), not 8 as the first draft said.
3. A real bug in **this analysis script** (not production code) was found and fixed:
   `_config_outcome` previously short-circuited to "excluded_before_matching" for any
   comment with `semantic_eligible=False`, without checking whether it was still
   `timestamp_eligible`. This mis-classified `oX7OduG1YmI`/535 — see §5, which now
   reports the corrected, re-run result.

**Main question this stage answers: why is text-only (non-timestamp) alignment weak?**

**Methodology note:** the MiniLM similarity *ranking* for each comment is
config/threshold-independent — computed once per comment from the raw embeddings. The
*outcome* per config (correct_top1 / gold_at_rank_2_3 / wrong_segment / rejected /
excluded_before_matching) is read directly from the real `CommentAlignmentItem` the
service produced for that config, not simulated. **The error-type label on every miss
is a rule-based heuristic (rank and word-count rules), PENDING USER REVIEW** — it is
not a judgment formed by reading the text. Comment text and top-1 segment text (both
truncated to ~200 characters) are kept in the JSON for every row so the labels can be
checked against them.

## 1–3. Every resolved segment-bearing gold comment (18 total)

The 6 unresolved-gold rows (segment-bearing category, no resolvable gold segment) are
listed separately in §3b and excluded from all ranking/outcome statistics below.

| Video | Comment | Gold seg(s) | Gold rank(s) | Best rank | A1 (0.58) | A2 (0.54) | Default (0.38) | Error type (rule-based, pending review) |
|---|---|---|---|---|---|---|---|---|
| RR2bORcvzKs | 107 | [202] | [1] | 1 | rejected | rejected | rejected | close_but_below_threshold |
| RR2bORcvzKs | 103 | [186] | [1] | 1 | rejected | rejected | rejected | close_but_below_threshold |
| RR2bORcvzKs | 166 | [42] | [59] | 59 | rejected | rejected | rejected | wrong_topic |
| RR2bORcvzKs | 125 | [3,2,34] | — | — | excluded (confirmed_spam) | excluded | excluded | — |
| RR2bORcvzKs | 167 | [52] | [2] | 2 | rejected | rejected | **gold_at_rank_2_3** | off_by_one_adjacent_segment |
| RR2bORcvzKs | 48 | [166,2] | — | — | excluded (confirmed_spam) | excluded | excluded | — |
| rKpltaOMFdc | 245 | [255,265] | [10,14] | 10 | wrong_segment | wrong_segment | wrong_segment | multi_topic_comment |
| rKpltaOMFdc | 220 | [275] | [19] | 19 | rejected | rejected | wrong_segment | wrong_topic |
| rKpltaOMFdc | 277 | [275] | [4] | 4 | rejected | rejected | wrong_segment | wrong_topic |
| oX7OduG1YmI | 535 | [319] | n/a (no embedding; timestamp path) | n/a | **correct_top1** (timestamp) | **correct_top1** (timestamp) | **correct_top1** (timestamp) | — |
| oX7OduG1YmI | 485 | [410] | [1] | 1 | **correct_top1** (timestamp) | **correct_top1** (timestamp) | **correct_top1** (semantic) | — |
| oX7OduG1YmI | 542 | [331] | [72] | 72 | **correct_top1** (timestamp) | **correct_top1** (timestamp) | **correct_top1** (timestamp) | — |
| oX7OduG1YmI | 546 | [363] | [1] | 1 | rejected | rejected | **correct_top1** (semantic) | close_but_below_threshold |
| RmLj4B4xkfY | 741 | [420] | [1] | 1 | **correct_top1** (semantic) | **correct_top1** (semantic) | **correct_top1** (semantic) | — |
| RmLj4B4xkfY | 737 | [421,422] | [1,7] | 1 | rejected | rejected | rejected | close_but_below_threshold |
| RmLj4B4xkfY | 736 | [419] | [1] | 1 | **correct_top1** (semantic) | **correct_top1** (semantic) | **correct_top1** (semantic) | — |
| RmLj4B4xkfY | 750 | [416] | [2] | 2 | rejected | rejected | rejected | close_but_below_threshold |
| RmLj4B4xkfY | 664 | [415] | [6] | 6 | rejected | rejected | wrong_segment | wrong_topic |

Full comment text, top-1/rank-2 segment text, all gold ranks and scores, and per-config
rejection reasons are in the JSON under `resolved_segment_bearing_rows`.

### Corrected count: 6 of 18 have gold at rank 1–2 but are not accepted at A1/A2

**107, 103, 546, 737, 750, 167** — all 6 have their gold segment at the system's own
rank 1 or 2 by raw MiniLM similarity, yet A1 and A2 both reject them. (The first draft
of this stage said "8 of 18"; that was a miscount. The underlying 5
`close_but_below_threshold` + 1 `off_by_one_adjacent_segment` labels were already
correct — only the summary sentence's number was wrong.)

### Item 3: rejection reasons and gold score vs. threshold, per config

| Comment | Gold best-rank score | A1 (0.58) reason | A2 (0.54) reason | Default (0.38) reason |
|---|---|---|---|---|
| 107 | 0.431 | below_similarity_threshold | below_similarity_threshold | **ambiguous_semantic_match** |
| 103 | 0.423 | below_similarity_threshold | below_similarity_threshold | **ambiguous_semantic_match** |
| 546 | 0.433 | below_similarity_threshold | below_similarity_threshold | — (accepted) |
| 737 | 0.269 | below_similarity_threshold | below_similarity_threshold | below_similarity_threshold |
| 750 | 0.212 | below_similarity_threshold | below_similarity_threshold | below_similarity_threshold |
| 167 | 0.450 | below_similarity_threshold | below_similarity_threshold | — (gold_at_rank_2_3, wrong segment accepted) |

**Explicit answer for 107 and 103 — threshold or another rule?** Both: at A1/A2's high
thresholds (0.58/0.54) the gold score (0.431/0.423) simply doesn't clear the primary
`alignment_min_similarity` threshold — that part is the raw threshold. **But at the
production default (0.38), the gold score *does* clear 0.38**, and the rejection comes
from a **different rule**: the ambiguity/background-margin check against the runner-up
segment. In both cases the rank-2 candidate's score sits within
`alignment_ambiguity_margin` of the rank-1 (gold) score (107: 0.431 vs. 0.410 runner-up;
103: 0.423 vs. 0.413 runner-up), the runner-up is classified as a separate/unrelated
discussion (not adjacent or same-topic), and the top score is still close enough to the
threshold band that the service treats this as unresolved cross-topic ambiguity and
rejects with `ambiguous_semantic_match` rather than accepting the top-1. So for these
two: at 0.58/0.54 it's the threshold; at 0.38 it's the ambiguity-margin rule, not the
threshold.

### 3b. Unresolved-gold rows (6) — no ranking possible

Excluded from every rank/outcome statistic above.

| Video | Comment | Category |
|---|---|---|
| rKpltaOMFdc | 306 | direct_semantic |
| RR2bORcvzKs | 51 | explicit_timestamp |
| RR2bORcvzKs | 57 | explicit_timestamp |
| RR2bORcvzKs | 26 | explicit_timestamp |
| rKpltaOMFdc | 229 | explicit_timestamp |
| rKpltaOMFdc | 362 | paraphrased |

## 4. Per-video breakdown: segment granularity + gold-rank distribution + outcomes

| Video | Type | Segments | Mean/median chars | Rank 1 | Rank 2-3 | Rank 4-10 | Rank >10/n-a |
|---|---|---|---|---|---|---|---|
| RR2bORcvzKs | TXT | 206 | 433.7 / 459.0 | 2 | 1 | 0 | 3 |
| rKpltaOMFdc | TXT | 109 | 494.9 / 498.0 | 0 | 0 | 2 | 1 |
| oX7OduG1YmI | SRT | 99 | 459.3 / 476.0 | 2 | 0 | 0 | 2 (incl. 535, no embedding) |
| RmLj4B4xkfY | TXT | 8 | 450.6 / 497.5 | 3 | 1 | 1 | 0 |

Outcome counts per config, per video (n per video = 6 / 3 / 4 / 5):

| Video (n) | A1 (0.58) | A2 (0.54) | Default (0.38) |
|---|---|---|---|
| RR2bORcvzKs (6) | rejected=4, excluded=2 | rejected=4, excluded=2 | rejected=3, excluded=2, gold_at_rank_2_3=1 |
| rKpltaOMFdc (3) | wrong_segment=1, rejected=2 | wrong_segment=1, rejected=2 | wrong_segment=3 |
| oX7OduG1YmI (4) | correct_top1=3, rejected=1 | correct_top1=3, rejected=1 | correct_top1=4 |
| RmLj4B4xkfY (5) | correct_top1=2, rejected=3 | correct_top1=2, rejected=3 | correct_top1=2, rejected=2, wrong_segment=1 |

(The `oX7OduG1YmI` row changed from the first draft — comment 535 was wrongly counted
as "excluded" there; see §5. It is `correct_top1` at all three configs.)

**Segment granularity hypothesis (not a tuning target):** `RmLj4B4xkfY` has by far the
fewest segments (8, vs. 99–206 for the other three) and the best rank-1 rate (3 of 5,
60%). This is consistent with the random-baseline finding already reported in Stage A1
(random strict F1 is far higher on `RmLj4B4xkfY` than on dev) — fewer, coarser segments
mechanically raise the chance that the single most-relevant span is both the
embedding's top match and distinct enough from its few neighbors to be accepted. All
four videos use similarly long segments (mean 433–495 characters) regardless of TXT vs
SRT; segment *length* looks less explanatory than segment *count* here — a hypothesis
for future work, not a conclusion, given only 4 videos.

## 5. oX7OduG1YmI explicit-timestamp rows: timestamp vs. semantic driver, and a
   corrected finding on comment 535

Of the 4 `oX7OduG1YmI` resolved segment-bearing rows, 3 are `explicit_timestamp`
category:
- **Comment 485**: A1/A2's accepted match is driven by `explicit_timestamp` evidence;
  the production default's accepted match happens to be the same (correct) segment but
  via `semantic` evidence.
- **Comment 542**: all three configs' accepted match is driven by `explicit_timestamp`
  evidence. The gold segment's raw MiniLM rank is 72 of ~99 with a near-zero similarity
  score (0.037) — semantic matching alone would have essentially no chance here.
- **Comment 546** (`direct_semantic`, included for contrast): gold rank is 1, but A1/A2
  reject it as below-threshold; only the production default's lower threshold accepts
  it, via `semantic` evidence (no explicit timestamp present).

**Comment 535 ("1:13😂") — corrected finding.** The first draft of this stage reported
535 as `excluded_before_matching`. That was **a bug in this analysis script**
(`_config_outcome` short-circuited on `semantic_eligible=False` without checking
`timestamp_eligible`), not a production bug. Investigating from the preprocessing code
(`app/services/comment_alignment_service.py`):
- The comment's `'1:13'` token parses to a valid, non-ambiguous timestamp at 73s
  (`timestamp_eligible=True`, `exclusion_reason=None`).
- After stripping the timestamp and the trailing emoji, nothing alphanumeric remains, so
  `semantic_eligible=False` — correctly, there is no text left to embed semantically.
- Because `timestamp_eligible=True`, the hard-exclusion guard
  (`not semantic_eligible and not timestamp_eligible`) does **not** fire, and the
  comment is correctly routed to the timestamp-only path
  (`outcome_status='matched_timestamp_only'`) at all three configs.
- The matched segment (`segment_id=319`, span 65–99s) **is** the gold segment. The
  match is correct.

**Conclusion for item 5: this is not a bug.** Preprocessing already treats
timestamp-only comments as timestamp-eligible and the service already routes them
through the timestamp path rather than excluding them — exactly the behavior the
question asked whether should exist. The only bug was in this analysis script's
classification logic, which has been fixed and re-run; the corrected table in §1 and
breakdown in §4 reflect the real outcome (`correct_top1` at all three configs). No
candidate production bug is being carried forward from this investigation.

## 6. Spam-filter finding (new)

**`RR2bORcvzKs`/125 and `RR2bORcvzKs`/48** (both `multiple_relevant_segments`, i.e.
content-rich, gold-bearing comments) were excluded as `confirmed_spam` by the spam
model **before alignment ever ran** on them. Both have real, substantive gold segments
(125: segments [3,2,34]; 48: segments [166,2]) that the system never had a chance to
match.

**This fully explains `multiple_relevant_segments`'s recall of 0** in earlier reports:
there are exactly 2 gold rows in that category across the whole dataset, and both were
spam-excluded — the alignment system never saw either comment, so a recall of 0 for
that category reflects the spam filter, not the alignment/threshold logic.

**Scope across all 132 gold rows:** of the 24 total segment-bearing gold rows (18
resolved + 6 unresolved), **3 (12.5%)** were excluded as `confirmed_spam`:
125, 48 (`multiple_relevant_segments`), and `RR2bORcvzKs`/26 (`explicit_timestamp`,
one of the 6 unresolved rows).

This is a diagnostic finding only — **the spam module was not changed**. It is reported
because spam-model false positives directly and silently reduce measured alignment
recall for whichever gold categories they happen to hit, which is relevant context for
reading any category-level recall number in this evaluation.

## 7. Held-out false positives at A2's frozen threshold (0.54)

`RmLj4B4xkfY`/706, 715, 774, 789 — all four are non-segment-bearing gold categories
(`hard_negatives` or `off_topic`) that the gate did not flag (`gate_rule_fired: null`
for all four — consistent with R4's finding that the gate caught only 3 of 22 dev FPs).

| Comment | Category | Comment text | Matched segment (score) |
|---|---|---|---|
| 706 | hard_negatives | "Liam and Louis didn't really get along." | segment about Liam's bandmate conflict, score 0.541 |
| 715 | off_topic | "Zayn fans are insufferable" | segment where the speaker discusses disliking Zayn, score 0.584 |
| 774 | off_topic | "shut up. No one cares what you think. Zayn is great..." | same Zayn segment, score 0.547 |
| 789 | hard_negatives | "I don't like zayn hate him" | same Zayn segment, score 0.661 |

Why each was matched: these comments share named entities and topic vocabulary (Liam,
Zayn, band conflict) with the transcript's actual discussion of inter-band
relationships — topically adjacent (same named entities, opinionated commentary on the
same subject) without being substantively about what's said in the segment. A
semantic-similarity threshold alone cannot distinguish "comment that mentions Zayn"
from "comment that discusses the content of the Zayn segment" — which is also why the
relevance gate (built for near-empty/praise/meta-request patterns) does not catch any
of these: they are well-formed, on-topic-sounding opinions, not noise.

## 8. What would most likely help — future work (not implemented)

- **Finer TXT segmentation** for the three TXT transcripts — `RmLj4B4xkfY`'s coarse
  8-segment granularity correlates with the best observed rank-1 rate in this sample;
  untested whether finer segmentation on the other three videos would help or just
  create more near-duplicate candidates.
- **Hybrid lexical + semantic scoring** — the held-out FPs in §7 are cases where
  lexical overlap and semantic similarity agree on a wrong segment; a hybrid score
  alone would not fix that failure mode, but might help the `close_but_below_threshold`
  cases (§1: 107, 103, 546, 737, 750), where the correct segment already ranks 1–2 and
  a lexical boost could push it over threshold.
- **Learned relevance classifier** — the way to distinguish "topically adjacent but not
  actually relevant" comments (§7) from genuine matches, which a fixed similarity
  threshold and small rule-based gate cannot reliably do on this sample.

Future-work directions only; not implemented in this stage.

## Limitations specific to this stage

- Error-type labels are a fixed rank/word-count rule-based heuristic, **not** derived
  from reading the texts, and are pending user review.
- Sample size is small (18 resolved + 6 unresolved segment-bearing comments across 4
  videos); per-video breakdowns in §4 are descriptive, not statistically conclusive.
- As in Stage A1, Cohen's kappa / inter-annotator agreement was not measured for this
  stage either — the underlying gold labels come from a single annotator reviewing an
  AI draft.
