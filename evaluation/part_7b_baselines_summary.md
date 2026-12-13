# Part 7B closeout, Stage A1 — baselines (random / always-top-1 / TF-IDF)

Full machine-readable results: `part_7b_baselines_report.json`. New filenames only;
does not overwrite `part_7b_calibrated_report.json` or `part_7b_gate_ablation_report.json`.

No existing baseline definitions were found anywhere in the repo (Part 7A design
notes, `ANNOTATION_GUIDELINES.md`, or evaluation code) — the definitions used here are
the first and only ones, as specified by the user.

**Eligibility:** all three baselines use the exact same candidate population as system
A1 gate-OFF `semantic_eligible` comments (609 comments across all 4 videos) — same
pool, different decision rule, for a fair comparison.

**Sanity checks (not new looks, re-reporting on already-frozen configs/results):**
- System at the production default (0.38, gate OFF) reproduces the earlier calibrated
  report exactly: dev tp=8/fp=18/fn=5, held-out tp=4/fp=8/fn=2. ✓
- A1 (0.58, gate OFF) and A2 (0.54, gate ON) dev detection counts, re-derived here only
  to compute an extra text-only reporting variant, match the frozen R4 report exactly. ✓

**Timestamp caveat:** the system uses explicit-timestamp evidence, effective only on
`oX7OduG1YmI` (the only SRT transcript with real timestamps). All three baselines below
are text-only and never use timestamp evidence. Every comparison below is reported both
**conservatively** (all gold rows, including `explicit_timestamp`) and **text-only**
(explicit_timestamp rows excluded), so the text-only comparison is fair to the
baselines.

## Comparison table (strict F1, the primary metric; conservative variant unless noted)

| Config | Dev strict F1 | Dev text-only strict F1 | Held-out strict F1 | Held-out text-only strict F1 |
|---|---|---|---|---|
| **System A1** (gate OFF, 0.58) | 0.353 | **0.000** | 0.545 | 0.500 |
| **System A2** (gate ON, 0.54) | 0.353 | **0.000** | 0.462 | 0.400 |
| **System default** (0.38, gate OFF) | 0.229 | 0.080 | 0.353 | 0.286 |
| Random (mean ± std, 20 seeds) | 0.003 ± 0.008 | 0.000 ± 0.000 | 0.085 ± 0.067 | 0.062 ± 0.067 |
| Always-top-1 (MiniLM, no rejection) | 0.099 | 0.056 | 0.296 | 0.174 |
| TF-IDF (frozen threshold = 0.00) | 0.000 | 0.000 | 0.160 | 0.174 |

## Plain-language takeaways (from the measured numbers only)

- **System A1 beats random by 0.350 strict F1 on dev** (0.353 vs. 0.003 mean) and **by
  0.460 strict F1 on held-out** (0.545 vs. 0.085 mean).
- **System A1 beats always-top-1 (no rejection) by 0.254 strict F1 on dev** (0.353 vs.
  0.099) and **by 0.249 strict F1 on held-out** (0.545 vs. 0.296) — confirming the
  system's threshold/rejection logic is adding real value over "just always guess the
  nearest segment," not just filtering noise for its own sake.
- **System A1 beats TF-IDF by 0.353 strict F1 on dev** (0.353 vs. 0.000) and **by 0.385
  strict F1 on held-out** (0.545 vs. 0.160).
- **On dev, system A1/A2's entire strict-F1 advantage over text-only baselines
  disappears when explicit-timestamp rows are excluded (0.000 text-only strict F1 for
  both)** — at this very high frozen threshold (0.58/0.54), every single dev strict
  true positive the system gets comes from `explicit_timestamp` rows (3 of 3). However,
  pure-semantic alignment on the dev set cannot be reliably assessed: only 5
  non-timestamp segment-bearing dev comments exist, and at the frozen thresholds none
  were strict TPs (at the 0.38 default, dev text-only strict F1 = 0.080). This is the
  most important finding of this stage and should be read alongside R4's "threshold
  pins to the grid edge" caveat — they're very likely the same underlying
  small-sample effect.
- **On held-out, the system retains a real text-only advantage**: A1 is 0.500 strict F1
  text-only vs. random's 0.062 mean, TF-IDF's 0.174, and always-top-1's 0.174 — a
  meaningfully larger gap than on dev, though held-out is a single video with only 29
  gold rows, and `RmLj4B4xkfY` has only 8 segments, which makes picking the right
  segment easier than on the other videos (random strict F1 there is already 0.085
  mean, higher than dev's 0.003 mean).
- **The system at its shipped production default (0.38)** sits between the frozen A1/A2
  configs and the simpler baselines: better than random, always-top-1, and TF-IDF on
  both splits and both variants, but below the (much higher, grid-edge-selected)
  A1/A2 thresholds — consistent with R4's finding that those thresholds are themselves
  of uncertain generalizability.

## TF-IDF baseline detail

Fit per video on that video's own transcript segment text **only** (never on comment
text — verified by a dedicated unit test asserting the fitted vocabulary excludes a
comment-only token). Grid-searched on dev only using a **TF-IDF-specific grid, 0.00 to
0.50 in steps of 0.05, fixed before seeing any results** — not the system's 0.30–0.58
grid, because TF-IDF cosine scores live on a different, generally lower scale than
MiniLM cosine scores; reusing the system's grid would have made this baseline match
almost nothing and look artificially weak (confirmed: dev strict F1 is 0.000 at *every*
threshold in the TF-IDF grid, so widening it further would not have changed the
outcome).

**Notable finding:** TF-IDF's dev strict F1 is 0.000 at every threshold tested — not
just the frozen one. When TF-IDF finds any match at all, its single top-1 pick is never
the gold segment, on this dev sample, at any threshold. Detection-level F1 is
nonzero (0.230–0.270 across the grid), so it does find pages with real lexical overlap
— it just never ranks the *correct* segment first. Because every threshold tied at
0.000 strict F1, the tie-break rule (smaller value wins) picked **threshold = 0.00**,
which is identical to "TF-IDF always-top-1" — reported explicitly below for direct
comparison with the MiniLM always-top-1 baseline.

**TF-IDF always-top-1 (threshold 0.00), explicit comparison with MiniLM always-top-1:**

| | MiniLM always-top-1 | TF-IDF always-top-1 (= frozen) |
|---|---|---|
| Dev strict F1 (conservative) | 0.099 | 0.000 |
| Held-out strict F1 (conservative) | 0.296 | 0.160 |

MiniLM's semantic embedding beats lexical TF-IDF at "always pick a top-1," on both
splits — an expected result, included for completeness.

**Held-out look note:** this is the TF-IDF baseline's own first look at held-out; it
does not constitute a second look for the alignment system, whose A1/A2 configurations
were already frozen in Step R4.

## Unresolved-gold rows

Same 6 rows as R4 (`rKpltaOMFdc/306`, `RR2bORcvzKs/51`, `RR2bORcvzKs/57`,
`RR2bORcvzKs/26`, `rKpltaOMFdc/229`, `rKpltaOMFdc/362`) — reported in every baseline's
JSON output under both the conservative and excluding-unresolved variants, same as R4.
Gold files were not touched.

## Limitations specific to this baseline stage

- Random baseline variance is itself informative: held-out mean strict F1 (0.085,
  std 0.067) is comparable in scale to some of the measured baseline/system gaps above
  — read single-seed numbers (including "seed 0" in the JSON) with this variance in
  mind, not as a precise point estimate.
- All three baselines are deliberately simple (no rejection logic, no secondary-match
  reasoning, no timestamp handling) — they establish a floor, not a ceiling; a stronger
  lexical or hybrid baseline was out of scope for this stage.
- Inter-annotator agreement (Cohen's kappa) was not measured for the underlying gold
  labels used throughout this comparison — per the approved Step 0 scope change, the
  132-row gold annotation is final and was not re-annotated. The gold labels come from
  a single annotator reviewing an AI-generated draft, not independent double annotation.
  This is listed as a limitation and future work in the consolidated Part 7B write-up
  (Stage A5), not re-litigated here.
