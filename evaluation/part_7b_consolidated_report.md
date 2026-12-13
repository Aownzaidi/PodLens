# Part 7B — consolidated report

Consolidates the calibrated run, the gate ablation (R1–R4), the baselines (Stage A1),
and the error analysis (Stage A4) into a single document. New filename; does not
overwrite any earlier report. No new runs, no new numbers — every figure below is
pulled from `part_7b_calibrated_report.json`, `part_7b_gate_ablation_report.json`,
`part_7b_baselines_report.json`, or `part_7b_error_analysis_report.json`.

## Key results

The system's **shipped configuration is the production default** (`alignment_min_similarity=0.38`,
relevance gate OFF). Its single, frozen held-out look is the primary result below.
A1 (0.58, gate OFF) and A2 (0.54, gate ON) are reported alongside as calibrated
alternatives, not as the shipped behavior.

| Config | Held-out strict F1 | Held-out detection F1 | Hit@1 | MRR | Status |
|---|---|---|---|---|---|
| **Production default (0.38, gate OFF)** | 0.353 | 0.444 | 0.500 | 0.500 | **Shipped** |
| A1 (0.58, gate OFF) | 0.545 | 0.545 | 0.500 | 0.500 | Calibrated alternative, grid-edge threshold |
| A2 (0.54, gate ON) | 0.462 | 0.462 | 0.500 | 0.500 | Calibrated alternative, grid-edge threshold |
| Always-top-1 (MiniLM, no rejection) | 0.296 | 0.414 | 0.667 | 0.667 | Baseline |
| TF-IDF (frozen) | 0.160 | 0.414 | 0.333 | 0.333 | Baseline |
| Random (mean, 20 seeds) | 0.085 | 0.414 | — | — | Baseline |

- The shipped default (0.38) beats every baseline on strict F1 on held-out, but by a
  smaller margin than A1/A2 — and A1/A2's thresholds sit at the edge of the searched
  grid (0.30–0.58), so they are not confirmed optima, just the best of what was tried.
- On dev, pure-semantic (non-timestamp) alignment cannot be reliably assessed: only 5
  non-timestamp segment-bearing dev comments exist. At the A1/A2 thresholds none were
  strict TPs; at the shipped default (0.38) the dev text-only strict F1 is 0.080
  (always-top-1 0.056, TF-IDF 0.000, random 0.000). Most of the measured dev advantage
  comes from timestamp-assisted matches on the one SRT video.
- The relevance gate removed 0 true positives anywhere. At threshold 0.34, it removed
  3 of 22 dev FPs; at A2's frozen threshold 0.54, there were only 2 dev FPs and it
  removed 1 of them; on held-out at 0.54 it removed 0 of the 4 remaining FPs. It is
  safe but has limited reach; **recommended default is OFF**, which is also what's
  shipped.
- Two gold rows that should have counted toward recall (`multiple_relevant_segments`)
  were excluded as spam **before alignment ever ran** — this fully explains that
  category's recall of 0 and is a spam-module interaction, not an alignment failure.
- Held-out is a single video (`RmLj4B4xkfY`) with only 8 transcript segments — far
  coarser than the other three (99–206) — which mechanically inflates every method's
  (including random's) chance of landing the right segment there.
- Inter-annotator agreement was not measured for any part of Part 7B; gold labels come
  from a single annotator reviewing an AI draft.

## Metric definitions (plain language)

- **Detection**: did the system match the comment to *anything*? A detection true
  positive means "matched some segment," not necessarily the right one.
- **Strict**: did the system's top-1 predicted segment land inside the gold set? A
  detection TP with the wrong top-1 segment counts as a strict FN, not a strict TP.
  Strict is the stricter, more meaningful measure of whether the system actually found
  the right part of the transcript.
- **Hit@1 / Hit@3**: did the correct segment appear in the system's top-1 / top-3
  ranked candidates? Same idea as strict, but allows the top-3 (not just top-1) for
  Hit@3.
- **MRR (Mean Reciprocal Rank)**: averages `1/rank` of the first correct segment across
  comments — rewards getting the right segment near the top of the ranking even when
  it isn't rank 1.
- **Conservative vs. excluding-unresolved**: "conservative" counts the 6 unresolved-gold
  rows (segment-bearing category, but the gold evidence phrase didn't match any
  transcript segment) as false positives if the system matched anything.
  "Excluding-unresolved" drops those 6 rows from the denominator entirely. Both are
  reported throughout; conservative is the more cautious number.
- **Text-only variant**: excludes `explicit_timestamp` gold rows, so the comparison
  between the system and the (always text-only) baselines isn't skewed by the one SRT
  video's timestamp evidence.

## Scope & split

- Dev = `RR2bORcvzKs`, `rKpltaOMFdc`, `oX7OduG1YmI`; held-out = `RmLj4B4xkfY`. Threshold
  grid search on dev only; held-out evaluated exactly once per frozen config, per
  `schema.LEAKAGE_PREVENTION_RULE`.
- **Deviation from the approved Part 7A split design, stated plainly**: the original
  design specified dev = `RR2bORcvzKs`/`rKpltaOMFdc`, held-out = `oX7OduG1YmI`/`RmLj4B4xkfY`.
  The runs actually performed this session used dev =
  `RR2bORcvzKs`/`rKpltaOMFdc`/`oX7OduG1YmI`, held-out = `RmLj4B4xkfY` only. As a result,
  **`oX7OduG1YmI` is now tuning-contaminated and can never be used as held-out again**
  in any future Part 7B-derived work.

## Primary result: production default (0.38, gate OFF) — shipped configuration

Single frozen held-out look, `RmLj4B4xkfY` (n=6 resolvable gold comments at the
segment level; raw counts from the conservative variant):

| Metric | Value |
|---|---|
| Detection TP / FP / FN | 4 / 8 / 2 |
| Detection P / R / F1 | 0.333 / 0.667 / 0.444 |
| Strict TP / FP / FN | 3 / 8 / 3 |
| Strict P / R / F1 | 0.273 / 0.500 / 0.353 |
| Hit@1 | 0.500 |
| Hit@3 | 0.500 |
| MRR | 0.500 |

Dev (for reference; tuning set, not evaluative on its own): detection tp=8/fp=18/fn=5
(P=0.308/R=0.615/F1=0.410); strict tp=4/fp=18/fn=9 (P=0.182/R=0.308/F1=0.229);
Hit@1=0.308, Hit@3=0.385, MRR=0.346 (n=13).

### Calibrated alternatives (not shipped) — A1 and A2

A1 and A2's `min_similarity` (0.58 and 0.54) sit at the high edge of the 0.30–0.58
grid searched on dev. **Neither is a confirmed optimum** — the grid search found the
best of what was tried, not evidence that 0.58/0.54 is a true peak; R4 already flagged
this as a caveat on these thresholds.

| Config | Held-out detection TP/FP/FN | Held-out detection P/R/F1 | Held-out strict TP/FP/FN | Held-out strict P/R/F1 | Hit@1 / Hit@3 / MRR |
|---|---|---|---|---|---|
| A1 (0.58, gate OFF) | 3/2/3 | 0.600/0.500/0.545 | 3/2/3 | 0.600/0.500/0.545 | 0.500 / 0.500 / 0.500 |
| A2 (0.54, gate ON) | 3/4/3 | 0.429/0.500/0.462 | 3/4/3 | 0.429/0.500/0.462 | 0.500 / 0.500 / 0.500 |

### All three system configs vs. baselines, held-out, side by side

| Config | Detection F1 | Strict F1 | Hit@1 | Hit@3 | MRR |
|---|---|---|---|---|---|
| Production default (0.38, gate OFF) — **shipped** | 0.444 | 0.353 | 0.500 | 0.500 | 0.500 |
| A1 (0.58, gate OFF) — calibrated alternative | 0.545 | 0.545 | 0.500 | 0.500 | 0.500 |
| A2 (0.54, gate ON) — calibrated alternative | 0.462 | 0.462 | 0.500 | 0.500 | 0.500 |
| Always-top-1 (MiniLM, no rejection) | 0.414 | 0.296 | 0.667 | 0.667 | 0.667 |
| TF-IDF (frozen threshold) | 0.414 | 0.160 | 0.333 | 0.333 | 0.333 |
| Random (mean over 20 seeds) | 0.414 (mean) | 0.085 ± 0.067 | n/a* | n/a* | n/a* |

\* Random's Hit@1/MRR were only computed for a single seed (seed 0, which happened to
land 0 hits by chance — not representative); its strict recall mean (0.175 ± 0.144
over 20 seeds) is the closest aggregated equivalent, since each random prediction is a
single segment per comment.

Note: Always-top-1 and TF-IDF beat all three system configs on Hit@1/Hit@3/MRR because
they *always* produce a top-1 prediction (no rejection), which mechanically raises
Hit@1 at the cost of precision — this is exactly why the system's rejection logic
exists and why detection/strict P/R/F1 (not Hit@1 alone) are the metrics that matter
for a system that must also avoid false matches.

## Gate ablation (Steps R1–R4) summary

- Gate frozen as of R2.2: `align-v1.1`, `near_empty_max_tokens=2`,
  `min_shared_rare_tokens=2`. A1 (gate OFF, 0.58) vs. A2 (gate ON, 0.54), each
  threshold selected on dev by strict F1 (both tied at 0.353 on dev between
  thresholds 0.54 and 0.58; `max()` kept the first-seen value, 0.54, for A2 — had the
  tie broken the other way, A2 would be identical to A1).
- At equal thresholds (0.54), there were only 2 dev FPs and the gate removed 1 of
  them (0 TPs removed); on held-out at the same threshold it removed 0 of the 4
  remaining FPs (0 TPs removed). **The A1/A2 held-out F1 difference (0.545 vs. 0.462)
  is caused by the different frozen thresholds, not by the gate.**
- **Recommendation (restated): keep `alignment_relevance_gate_enabled` default False.**
  The gate is safe (never removed a true positive across the full dev/held-out
  evaluation) but limited in reach: at threshold 0.34 it caught 3 of 22 dev FPs; at
  A2's frozen threshold 0.54 it caught 1 of the (only) 2 remaining dev FPs; the 4
  held-out FPs at A2's threshold were all missed by the gate (`gate_rule_fired: null`).
- Full detail, the tie, and the operating-point table: `part_7b_gate_ablation_summary.md`.

## Baselines (Stage A1) detail

- All three baselines (random, always-top-1 MiniLM, TF-IDF) use the same candidate
  population as the system's gate-OFF `semantic_eligible` comments (609 across all 4
  videos) — same pool, different decision rule.
- TF-IDF used its own threshold grid (0.00–0.50 step 0.05, fixed before seeing
  results) because TF-IDF cosine scores live on a different scale than MiniLM's; its
  dev strict F1 is 0.000 at *every* grid point, so its "frozen" threshold (0.00)
  coincides with "TF-IDF always-top-1."
- Full detail and the text-only comparison table: `part_7b_baselines_summary.md`.

## Error analysis (Stage A4) detail

- Of 18 resolved segment-bearing gold comments, **6 (107, 103, 546, 737, 750, 167)**
  have their gold segment at the system's own rank 1 or 2 by raw similarity, yet A1/A2
  reject them.
- **Ambiguity-rule finding (precision/recall trade-off, not a bug)**: for comments 107
  and 103, the gold segment's similarity score (0.431 / 0.423) *does* clear the
  production default's 0.38 threshold — but both are rejected anyway by the
  ambiguity/background-margin rule, because the runner-up candidate's score sits
  within `alignment_ambiguity_margin` of the top score and is classified as a separate,
  unrelated discussion. This is the rejection design intentionally trading recall for
  precision on near-threshold, ambiguous cases — not a defect. At A1/A2's higher
  thresholds (0.58/0.54), the same two comments are rejected by the plain threshold
  instead, so the ambiguity rule's effect is specific to the lower default threshold.
- Full detail, the per-video breakdown, and the corrected comment-535 investigation
  (a bug in the *analysis script*, not production — see `part_7b_error_analysis.md`
  §5): `part_7b_error_analysis.md`.

## Interactions with other modules

- **Spam filter → alignment recall**: of the 24 total segment-bearing gold rows
  (18 resolved + 6 unresolved) across the dataset, **3 (12.5%)** were excluded as
  `confirmed_spam` before alignment ever ran: both `multiple_relevant_segments` gold
  rows (the only 2 in the dataset), and one `explicit_timestamp` unresolved row. This
  fully explains `multiple_relevant_segments`'s measured recall of 0 — the alignment
  system never saw either comment. Diagnostic only; the spam module was not changed by
  this evaluation.

## Consolidated limitations

- The gate removed only 3 of 22 dev FPs at threshold 0.34 (1 of 2 remaining at A2's
  frozen threshold 0.54); the remaining FPs need semantic/topical
  judgment a fixed rule-based gate cannot provide (future work: a learned relevance
  classifier).
- The gate was tuned on 3 dev videos with zero false blocks observed on only 14
  must-not-gate comments — a small sample.
- **Evaluation covers 4 videos while PodLens targets English podcasts in general** —
  nothing here should be read as calibrated for podcasts generally.
- **3 of the 4 transcripts have no timestamps** (TXT only); explicit-timestamp evidence
  is effective on exactly one video (`oX7OduG1YmI`, the only SRT transcript).
- **Held-out is one video with only 8 segments** (`RmLj4B4xkfY`) — far coarser than the
  other three (99–206 segments), which mechanically raises every method's (including
  random's) chance of landing the right segment there; held-out numbers should not be
  read as representative of podcasts with finer transcript segmentation.
- A1/A2's thresholds (0.58/0.54) sit at the edge of the searched grid and are not
  confirmed optima.
- **Error-type labels in the Stage A4 error analysis are rule-based heuristics**
  (rank/word-count rules), not derived from reading the texts, and are pending user
  review.
- Inter-annotator agreement (Cohen's kappa) was not measured for any part of Part 7B.
  The gold labels come from a single annotator reviewing an AI draft. This is a
  limitation and future work, not resolved here.
- `oX7OduG1YmI` is tuning-contaminated (see "Scope & split") and cannot be used as
  held-out in any future Part 7B-derived work.

## Status

**Part 7B is complete, pending your approval.** Production defaults are unchanged
(`alignment_min_similarity=0.38`, `alignment_algorithm_version="align-v1.0"`,
relevance gate OFF). The relevance gate (`alignment_relevance_gate_enabled`) is
available as an opt-in, default False, per the recommendation above. No commits or
pushes have been made. Per the handover doc, the next item is **Part 7C**.
