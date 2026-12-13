# Part 7B revision — Step R4: gate ablation (A1 gate OFF vs A2 gate ON)

Gate frozen as of Step R2.2 approval: `align-v1.1`, `near_empty_max_tokens=2`,
`min_shared_rare_tokens=2`, current rules/lexicons. No changes to the gate, rules,
lexicons, or thresholds were made in this step. Full machine-readable results are in
`part_7b_gate_ablation_report.json`. This file never overwrites
`part_7b_calibrated_report.json` or any earlier report.

## Unresolved-gold rows (reported, not edited)

6 segment-bearing gold rows (`direct_semantic`/`paraphrased`/`explicit_timestamp`/
`multiple_relevant_segments`) have no resolvable gold segment and are counted as FP
under the conservative scoring whenever the system produces any match:

- `rKpltaOMFdc/306` (direct_semantic)
- `RR2bORcvzKs/51` (explicit_timestamp)
- `RR2bORcvzKs/57` (explicit_timestamp)
- `RR2bORcvzKs/26` (explicit_timestamp)
- `rKpltaOMFdc/229` (explicit_timestamp)
- `rKpltaOMFdc/362` (paraphrased)

Every table below is reported twice: **(a) conservative** (these rows count as FP, as
now) and **(b) excluding unresolved** (these rows removed from scoring). Gold files
were not modified.

## Part A — dev threshold grid (sanity check + selection)

Sanity check (Step R4 item 2): **A1 (gate OFF) at min_similarity=0.34 reproduces the
earlier calibrated-run dev numbers exactly: TP=11, FP=22, FN=2.** Confirmed — no
divergence to explain.

Selection rule: for A1 and A2 independently, pick the `min_similarity` (grid 0.30–0.58,
secondary = primary − 0.03) that maximizes **dev STRICT F1** (conservative variant).

| min_sim | A1 detection F1 (tp/fp/fn) | A1 strict F1 | A2 detection F1 (tp/fp/fn) | A2 strict F1 |
|---|---|---|---|---|
| 0.30 | 0.400 (11/31/2) | 0.240 | 0.440 (11/26/2) | 0.267 |
| 0.34 | 0.478 (11/22/2) | 0.293 | 0.512 (11/19/2) | 0.316 |
| 0.38 | 0.410 (8/18/5) | 0.229 | 0.444 (8/15/5) | 0.250 |
| 0.42 | 0.375 (6/13/7) | 0.267 | 0.414 (6/10/7) | 0.296 |
| 0.46 | 0.417 (5/6/8) | 0.273 | 0.455 (5/4/8) | 0.300 |
| 0.50 | 0.381 (4/4/9) | 0.300 | 0.421 (4/2/9) | 0.333 |
| 0.54 | 0.421 (4/2/9) | 0.333 | 0.444 (4/1/9) | **0.353** |
| 0.58 | 0.444 (4/1/9) | **0.353** | 0.444 (4/1/9) | 0.353 |

**FROZEN A1 (gate OFF): min_similarity = 0.58.** **FROZEN A2 (gate ON): min_similarity
= 0.54.**

**Tie at selection time:** A2's dev strict F1 is tied at 0.353 for both min_similarity
0.54 and 0.58 (see table). The selection code (`max()` over the grid) kept the
*first* value encountered, 0.54. Had the tie been broken toward 0.58 instead, A2 would
have frozen to the same threshold as A1 (0.58) and the two configs would have been
**identical** on every dev and held-out number below — the entire A1/A2 difference
reported in this document traces back to this single tie-break, not to any
property of the gate itself.

**Important caveat:** strict F1 rises monotonically toward the high end of the searched
grid for both configs — the selected operating point sits at (A1) or one step from (A2)
the *edge* of the 0.30–0.58 grid, not an interior optimum. This is a small-sample
artifact (only 11 dev TPs total), not evidence that even-higher thresholds would keep
improving indefinitely; see Part D.

### Dev report at frozen thresholds

| Config | Variant | TP | FP | FN | Detection P/R/F1 | Strict P/R/F1 |
|---|---|---|---|---|---|---|
| A1 (0.58, gate OFF) | conservative | 4 | 1 | 9 | 0.800 / 0.308 / 0.444 | 0.750 / 0.231 / 0.353 |
| A1 (0.58, gate OFF) | excl. unresolved | 4 | 1 | 9 | 0.800 / 0.308 / 0.444 | 0.750 / 0.231 / 0.353 |
| A2 (0.54, gate ON) | conservative | 4 | 1 | 9 | 0.800 / 0.308 / 0.444 | 0.750 / 0.231 / 0.353 |
| A2 (0.54, gate ON) | excl. unresolved | 4 | 1 | 9 | 0.800 / 0.308 / 0.444 | 0.750 / 0.231 / 0.353 |

At these (very high) frozen thresholds, A1 and A2 land on identical dev numbers — none
of the 6 unresolved-gold rows were FP at this operating point either, so both variants
agree.

### FP/TP removed by gate on dev (at A2's frozen threshold = 0.54, isolating the gate's own effect)

- **FPs removed by gate: 1** — by category: `{generic: 1}`; by rule: `{near_empty: 1}`
  (`rKpltaOMFdc/342`).
- **FPs remaining after gate: 1** (`RR2bORcvzKs/38`, `generic`, no rule matched).
- **TPs removed by gate: 0.** Confirmed — no dev true positive was lost to the gate.

(Note: this is a smaller FP-removal count than the "3 of 22" figure from Step R2.2,
because that figure was measured at threshold 0.34, where more FPs exist for the gate
to have a chance at catching; at the much higher frozen threshold 0.54, only 2 FPs
exist in total.)

## Part B — single frozen held-out look (RmLj4B4xkfY), evaluated once each

| Config | Variant | TP | FP | FN | Detection/Strict F1 |
|---|---|---|---|---|---|
| A1 (0.58, gate OFF) | conservative | 3 | 2 | 3 | 0.545 / 0.545 |
| A1 (0.58, gate OFF) | excl. unresolved | 3 | 2 | 3 | 0.545 / 0.545 |
| A2 (0.54, gate ON) | conservative | 3 | 4 | 3 | 0.462 / 0.462 |
| A2 (0.54, gate ON) | excl. unresolved | 3 | 4 | 3 | 0.462 / 0.462 |

No held-out unresolved-gold rows exist (all 6 are dev-video rows), so both variants are
identical here by construction.

**The held-out A1/A2 difference is NOT caused by the gate.** A1 and A2 differ in both
gate *and* threshold (0.58 vs 0.54) here, so this comparison alone cannot isolate the
gate's effect. The same-threshold isolation below (both configs at 0.54) shows the gate
removed 0 FPs and added 0 FPs on held-out — at equal thresholds the gate had no effect
on held-out. The 2 extra FPs in A2's held-out numbers come entirely from the lower
threshold (0.54 vs 0.58) admitting more matches overall, not from the gate. This is the
single frozen look; it is not re-tuned.

### FP/TP removed by gate on held-out (at A2's frozen threshold = 0.54)

- **FPs removed by gate: 0** — by category: `{}`; by rule: `{}`.
- **FPs remaining after gate: 4** (`RmLj4B4xkfY/789` hard_negatives, `RmLj4B4xkfY/706`
  hard_negatives, `RmLj4B4xkfY/715` off_topic, `RmLj4B4xkfY/774` off_topic — none
  matched a gate rule).
- **TPs removed by gate: 0.** Confirmed.

## Gate effect at equal thresholds (isolating the gate from the threshold choice)

Built only from runs that already exist (no new held-out configuration run):

| Split | min_sim | A1 (gate OFF) TP/FP | A2 (gate ON) TP/FP | FPs removed by gate | TPs removed by gate |
|---|---|---|---|---|---|
| dev | 0.34 (Part A grid) | 11 / 22 | 11 / 19 | 3 | 0 |
| dev | 0.54 (isolation step) | 4 / 2 | 4 / 1 | 1 | 0 |
| held-out | 0.54 (isolation step) | 3 / 4 | 3 / 4 | 0 | 0 |

At every equal-threshold comparison available, the gate never removes a true positive,
and its FP removal shrinks as the threshold rises (naturally — fewer FPs exist overall
at high thresholds for it to have a chance at catching). On held-out at the one equal
threshold tested (0.54), the gate had **zero effect in either direction**.

## Operating-point table (full Part A dev grid, both configs, both metrics)

| min_sim | A1 detection P/R/F1 | A1 strict P/R/F1 | A2 detection P/R/F1 | A2 strict P/R/F1 |
|---|---|---|---|---|
| 0.30 | 0.262 / 0.846 / 0.400 | 0.162 / 0.462 / 0.240 | 0.297 / 0.846 / 0.440 | 0.188 / 0.462 / 0.267 |
| 0.34 | 0.333 / 0.846 / 0.478 | 0.214 / 0.462 / 0.293 | 0.367 / 0.846 / 0.512 | 0.240 / 0.462 / 0.316 |
| 0.38 | 0.308 / 0.615 / 0.410 | 0.182 / 0.308 / 0.229 | 0.348 / 0.615 / 0.444 | 0.211 / 0.308 / 0.250 |
| 0.42 | 0.316 / 0.462 / 0.375 | 0.235 / 0.308 / 0.267 | 0.375 / 0.462 / 0.414 | 0.286 / 0.308 / 0.296 |
| 0.46 | 0.455 / 0.385 / 0.417 | 0.333 / 0.231 / 0.273 | 0.556 / 0.385 / 0.455 | 0.429 / 0.231 / 0.300 |
| 0.50 | 0.500 / 0.308 / 0.381 | 0.429 / 0.231 / 0.300 | 0.667 / 0.308 / 0.421 | 0.600 / 0.231 / 0.333 |
| 0.54 | 0.667 / 0.308 / 0.421 | 0.600 / 0.231 / 0.333 | 0.800 / 0.308 / 0.444 | 0.750 / 0.231 / **0.353** |
| 0.58 | 0.800 / 0.308 / 0.444 | 0.750 / 0.231 / **0.353** | 0.800 / 0.308 / 0.444 | 0.750 / 0.231 / 0.353 |

(Bold = the strict-F1 value each config's `max()` selection compared at tie time; A2
ties at 0.54 and 0.58, see "Tie at selection time" above.) Because strict-F1 selection
pins to the grid edge and the supplementary LOVO analysis below shows strict F1 ranging
from 0.00 to 0.86 fold-to-fold, **no single threshold in this grid is reported as a
confirmed optimum** — these are the searched operating points, not a validated best
setting beyond this sample.

## Part C — SUPPLEMENTARY robustness analysis (run after the primary held-out evaluation)

Leave-one-video-out, 4 folds (tune threshold on the other 3 videos by dev-style strict-F1
grid search, test once on the held-out fold):

| Test fold | A1 tuned min_sim | A1 strict F1 | A2 tuned min_sim | A2 strict F1 |
|---|---|---|---|---|
| RR2bORcvzKs | 0.58 | 0.000 | 0.58 | 0.000 |
| rKpltaOMFdc | 0.58 | 0.000 | 0.58 | 0.000 |
| oX7OduG1YmI | 0.58 | 0.857 | 0.58 | 0.857 |
| RmLj4B4xkfY | 0.58 | 0.545 | 0.54 | 0.462 |

**Mean ± range:** A1 strict F1 = 0.351 (0.000–0.857); A2 strict F1 = 0.330
(0.000–0.857). A1 detection F1 = 0.476 (0.000–0.857); A2 detection F1 = 0.455
(0.000–0.857).

This is a **supplementary robustness analysis**, run strictly after Part B; it did not
inform the frozen A1/A2 configs above. It shows high fold-to-fold variance (strict F1
ranges from 0 to 0.86 depending which video is held out) and that every fold's
threshold search also pins to the grid edge (0.58, or 0.54 for A2 on one fold) — the
same small-sample boundary effect seen in Part A, now visible across every video, not
just the 3-video dev split.

## Part D — Limitations (data-driven)

- **Gate FP-removal is partial.** The rule-based gate removed only 3 of 22 dev false
  positives at threshold 0.34 (Step R2.2 measurement); the remaining false positives
  are generic/off-topic comments that need semantic/topical judgment the lexical rules
  cannot provide. Future work: a learned content-relevance classifier trained on
  labeled generic/off-topic/spam examples, rather than hand-written rules.
- **Gate tuned on a small dev sample.** Gate settings (`near_empty_max_tokens=2`,
  `min_shared_rare_tokens=2`) were tuned on 3 dev videos only, and the zero-false-block
  guarantee was observed on just 14 must-not-gate dev comments — read as "no false
  blocks observed on this sample," not a population-level rate.
- **Evaluation scope is narrow.** 4 videos, 132 gold rows total (103 dev / 29 held-out)
  while PodLens targets English podcasts in general; generalization beyond these 4
  channels/hosts is untested.
- **Gold label provenance.** Gold labels come from a manual agree/revise review of an
  AI-generated draft, not independent annotation from scratch.
- **Timestamp coverage.** Only 1 of 4 transcripts (`oX7OduG1YmI`) has
  `timestamp_available=True`; the other 3 (`RR2bORcvzKs`, `rKpltaOMFdc`, `RmLj4B4xkfY`)
  are TXT transcripts without real segment timing, so `explicit_timestamp` checks on
  those remain exploratory, not calibration-bearing.
- **Held-out video is small.** `RmLj4B4xkfY` has the fewest transcript segments and gold
  rows of the 4 videos — held-out numbers should be read with wide uncertainty.
- **Unresolved gold rows.** 6 segment-bearing rows have no resolvable gold segment (see
  above); reported both ways throughout, gold files unedited.
- **Suspected gold issue — `rKpltaOMFdc/306`.** "I think so many people came here just
  for improving english." was revised from the AI draft's `off_topic` to
  `direct_semantic` during manual review, but has no resolvable gold segment. The
  comment is a meta-comment about viewers' own motivation (closely matching the gate's
  `viewer_meta` pattern), not an in-transcript claim — `off_topic` or `generic` looks
  like the better fit. Flagged here, not corrected; gold files are never edited per
  standing instruction.
- **Threshold-selection boundary effect (new finding from this step).** Strict-F1
  threshold selection on this dev set (and on every LOVO training fold) pins to the
  high edge of the searched grid (0.58, occasionally 0.54), because precision keeps
  improving as threshold rises on a sample with only ~4–11 true positives. This means
  the "optimal" thresholds reported above are grid-boundary artifacts of a small
  sample, not confirmed interior optima — a wider grid or a larger annotated sample
  would be needed to tell whether thresholds above 0.58 would do even better or would
  eventually start losing recall with no further precision gain.

## Recommendation

**Keep `alignment_relevance_gate_enabled` default False.** The gate is safe — it
removed 0 true positives in every split and at every threshold tested (dev 0.34, dev
0.54, held-out 0.54) — but it has limited reach: dev FP 22→19 at threshold 0.34, and
zero measurable effect on held-out at the one equal-threshold comparison available
(0.54). It is not yet pulling enough weight to justify turning it on by default; the
option remains available (opt-in) for future work once rule coverage improves or a
learned classifier replaces the hand-written rules (see Part D).
