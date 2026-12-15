# Phase 5 Stage 4 — Sentiment Timeline Consistency & Performance Check

_Generated: 2026-12-14T11:48:07.503405+00:00_

## 0. This is NOT an accuracy evaluation

> **PodLens has no sentiment gold labels.** The per-comment sentiment aggregated into these timelines comes from the Phase 1–2 classifier and has never been human-verified against a reference. Nothing in this report measures whether a timeline's sentiment is *correct*, and no number here may be cited as a sentiment accuracy result. What is measured is internal consistency (every comment accounted for exactly once, percentages well-formed, buckets capped, responses deterministic) and endpoint performance on real transcripts and real comments.

## 1. Design, and what it does and does not establish

- Four transcripts from `evaluation/raw_transcripts/`, loaded into a disposable database through the production `upload_and_save_transcript` path.
- Comments and their existing Phase 1–2 analyses are copied out of `podlens.db` **read-only** (`file:...?mode=ro`). The live database is hashed, with its `-wal` and `-shm` sidecars, before and after — see §7.
- Phase 4 runs at the **shipped production defaults**: `alignment_min_similarity=0.38`, relevance gate **OFF**, `align-v1.0`. No production default, embedding model, schema or `podlens.db` row is changed.
- `video_duration_seconds` is left **NULL**, exactly as in the Part 7B runs. That column feeds the alignment compatibility fingerprint and explicit-timestamp validation, so populating it would make these runs incomparable with Part 7B. The consequence: the three TXT transcripts have no real time axis and their timelines are reported on a **0–100% episode-progress axis**, never in seconds.
- **Held-out rule.** `RmLj4B4xkfY` is the Part 7B held-out podcast. It is re-aligned here *only* for this consistency and performance check. **No gold labels are read, no comparison against gold is made, and nothing is tuned.** No threshold, configuration or decision in PodLens depends on anything measured in this report, so re-running an alignment over it is not a second look at held-out.
- No network calls, no package installs, no commit or push.

## 2. Machine environment

- CPU: Intel(R) Core(TM) i7-10850H CPU @ 2.70GHz (12 logical cores)
- RAM: 15.6 GB
- OS: Windows-11-10.0.26300-SP0
- Python 3.14.7, torch 2.14.1+cpu (6 threads), numpy 2.5.4
- Embedding model load: 7.843 s (excluded from all timings below)

## 3. Per-video timeline summary

| Video | Transcript | Mode | Segments | Buckets | Decisions | Aggregated | Not aggregated | Dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `RR2bORcvzKs` | RR2bORcvzKs.txt | estimated_relative | 206 | 20 | 197 | 52 | 145 | 0 |
| `rKpltaOMFdc` | rKpltaOMFdc.txt | estimated_relative | 109 | 20 | 205 | 38 | 167 | 0 |
| `oX7OduG1YmI` | oX7OduG1YmI.srt | timestamp | 99 | 47 | 199 | 32 | 167 | 0 |
| `RmLj4B4xkfY` | RmLj4B4xkfY.txt | estimated_relative | 8 | 8 | 200 | 74 | 126 | 0 |

`Not aggregated` is excluded + unmatched + any other non-accepted outcome; `Dropped` is the four diagnostic counters combined (no rank-1 match, inconsistent decision, unknown segment, unplaceable). Every column sums to `Decisions` — checked per video in §4.

### 3.1 Sentiment mix of the aggregated comments

| Video | Positive | Negative | Neutral | Unlabeled | Reply count | Like sum |
| --- | --- | --- | --- | --- | --- | --- |
| `RR2bORcvzKs` | 44 | 2 | 6 | 0 | 1 | 8 |
| `rKpltaOMFdc` | 26 | 0 | 12 | 0 | 4 | 70 |
| `oX7OduG1YmI` | 9 | 3 | 20 | 0 | 0 | 2 |
| `RmLj4B4xkfY` | 19 | 35 | 20 | 0 | 25 | 660 |

These are classifier outputs with no gold reference — counts only, not an accuracy claim.

`Unlabeled` is 0 everywhere, which needs explaining rather than asserting. Of the 801 copied analyses, 103 carry no sentiment label. Per video, every one of them lands on a **non-accepted** decision (spam is excluded before matching), so none reaches a bucket:

- `RR2bORcvzKs`: 47 unlabeled → `{'excluded': 47}` (all non-accepted)

- `rKpltaOMFdc`: 19 unlabeled → `{'excluded': 19}` (all non-accepted)

- `oX7OduG1YmI`: 6 unlabeled → `{'excluded': 6}` (all non-accepted)

- `RmLj4B4xkfY`: 31 unlabeled → `{'excluded': 31}` (all non-accepted)

### 3.2 Stage 5 change: the estimated-mode bucket clamp

The first run of this check (before Stage 5) exposed a presentation defect rather than a correctness one. `RmLj4B4xkfY` has 8 transcript segments, but the default `bucket_count` is 20, and in estimated mode a bucket only ever receives a segment whose **midpoint** falls inside it. With 8 midpoints spread over 20 buckets, 12 buckets could never receive a segment at all — yet they were serialised with `n_comments: 0`, which a chart reads as *"no comments here"* when the truth is *"no transcript segment here"*. Two different facts rendered identically.

Stage 5 clamps `bucket_count` in estimated mode to the number of placeable segments, records the original as `requested_bucket_count`, and warns. `timestamp` mode is deliberately **not** clamped: there an empty bucket means "no comments in this stretch of the episode", which is real information. The effect in this run:

| Video | Mode | Requested buckets | Applied buckets | Buckets with no segment |
| --- | --- | --- | --- | --- |
| `RR2bORcvzKs` | estimated_relative | 20 | 20 | 0 |
| `rKpltaOMFdc` | estimated_relative | 20 | 20 | 0 |
| `oX7OduG1YmI` | timestamp | n/a (width-based) | 60s width | 0 |
| `RmLj4B4xkfY` | estimated_relative | 20 | 8 | 1 |

Timestamp mode legitimately retains buckets with no segment, so `oX7OduG1YmI` is expected to be non-zero in the last column.

#### The clamp reduces the problem but does not eliminate it

On `RmLj4B4xkfY` the clamp takes structurally empty buckets from **12 of 20 down to 1 of 8** — a real improvement, but **not zero**, and the report says so rather than claiming a clean result. Clamping to the segment count is necessary but not sufficient, because segment midpoints are **unevenly spaced** on the cumulative-text-length progress axis while buckets are equal width. Two midpoints can share one bucket and leave a neighbour with none. The measured positions on this transcript:

| Segment | Progress span | Midpoint | Bucket (width 12.5%) |
| --- | --- | --- | --- |
| 0 | 0.00–13.62% | 6.81% | 0 |
| 1 | 13.62–27.35% | 20.49% | 1 |
| 2 | 27.35–41.22% | 34.29% | 2 |
| 3 | 41.22–55.03% | 48.13% | 3 |
| 4 | 55.03–68.88% | 61.96% | 4 |
| 5 | 68.88–82.66% | 75.77% | 6 |
| 6 | 82.66–96.53% | 89.60% | 7 |
| 7 | 96.53–100.00% | 98.27% | 7 |

Segments 6 and 7 both land in bucket 7 (midpoints 89.60% and 98.27%), so bucket 5 (62.5–75%) receives nothing. Eliminating the residual entirely would require abandoning equal-width buckets for equal-segment-count (quantile) buckets, which changes what a bucket *means*: it would no longer be a fixed slice of episode progress, and bucket widths would vary within one chart. That is a design change beyond this stage's approved scope and is **not** made here. The residual is listed as limitation 7.

## 4. Consistency checks

**48/48 checks passed — PASS.**

### `RR2bORcvzKs`

| Check | Result |
| --- | --- |
| `every_decision_accounted_for_exactly_once` | PASS |
| `bucket_comment_sum_equals_aggregated_comments` | PASS |
| `timeline_mode_as_expected` | PASS |
| `unmasked_bucket_percentages_sum_to_100` | PASS |
| `include_segments_changes_no_aggregate` | PASS |
| `include_segments_actually_returns_segments` | PASS |
| `bucket_count_never_exceeds_max_buckets` | PASS |
| `verify_currentness_true_is_current_verified` | PASS |
| `verify_currentness_false_is_current_unverified` | PASS |
| `estimated_bucket_count_never_exceeds_placeable_segments` | PASS |
| `repeated_request_is_byte_identical` | PASS |
| `totals_reconcile_with_run_counters` | PASS |

### `rKpltaOMFdc`

| Check | Result |
| --- | --- |
| `every_decision_accounted_for_exactly_once` | PASS |
| `bucket_comment_sum_equals_aggregated_comments` | PASS |
| `timeline_mode_as_expected` | PASS |
| `unmasked_bucket_percentages_sum_to_100` | PASS |
| `include_segments_changes_no_aggregate` | PASS |
| `include_segments_actually_returns_segments` | PASS |
| `bucket_count_never_exceeds_max_buckets` | PASS |
| `verify_currentness_true_is_current_verified` | PASS |
| `verify_currentness_false_is_current_unverified` | PASS |
| `estimated_bucket_count_never_exceeds_placeable_segments` | PASS |
| `repeated_request_is_byte_identical` | PASS |
| `totals_reconcile_with_run_counters` | PASS |

### `oX7OduG1YmI`

| Check | Result |
| --- | --- |
| `every_decision_accounted_for_exactly_once` | PASS |
| `bucket_comment_sum_equals_aggregated_comments` | PASS |
| `timeline_mode_as_expected` | PASS |
| `unmasked_bucket_percentages_sum_to_100` | PASS |
| `include_segments_changes_no_aggregate` | PASS |
| `include_segments_actually_returns_segments` | PASS |
| `bucket_count_never_exceeds_max_buckets` | PASS |
| `verify_currentness_true_is_current_verified` | PASS |
| `verify_currentness_false_is_current_unverified` | PASS |
| `timestamp_mode_exempt_from_the_estimated_bucket_clamp` | PASS |
| `repeated_request_is_byte_identical` | PASS |
| `totals_reconcile_with_run_counters` | PASS |

### `RmLj4B4xkfY`

| Check | Result |
| --- | --- |
| `every_decision_accounted_for_exactly_once` | PASS |
| `bucket_comment_sum_equals_aggregated_comments` | PASS |
| `timeline_mode_as_expected` | PASS |
| `unmasked_bucket_percentages_sum_to_100` | PASS |
| `include_segments_changes_no_aggregate` | PASS |
| `include_segments_actually_returns_segments` | PASS |
| `bucket_count_never_exceeds_max_buckets` | PASS |
| `verify_currentness_true_is_current_verified` | PASS |
| `verify_currentness_false_is_current_unverified` | PASS |
| `estimated_bucket_count_never_exceeds_placeable_segments` | PASS |
| `repeated_request_is_byte_identical` | PASS |
| `totals_reconcile_with_run_counters` | PASS |

### 4.1 What the bucket-cap check actually exercised

`bucket_count_never_exceeds_max_buckets` passes on all four videos, but it is only a *real* test of the widening logic where `bucket_seconds` is applied at all. In estimated mode `bucket_seconds` is the ignored parameter, so the `bucket_seconds=5` request there changes nothing and the check passes trivially. Stated explicitly so the four PASS rows are not read as four independent confirmations:

- `RR2bORcvzKs` (estimated_relative): `bucket_seconds` ignored by mode; applied `{'bucket_count': 20}` — the cap was never approached, so this row is not evidence about widening.

- `rKpltaOMFdc` (estimated_relative): `bucket_seconds` ignored by mode; applied `{'bucket_count': 20}` — the cap was never approached, so this row is not evidence about widening.

- `oX7OduG1YmI` (timestamp): **widening fired** — requested 5.0s, applied 14.08s, 200 buckets (cap 200).

- `RmLj4B4xkfY` (estimated_relative): `bucket_seconds` ignored by mode; applied `{'bucket_count': 8, 'requested_bucket_count': 20}` — the cap was never approached, so this row is not evidence about widening.


So the timestamp-mode bucket cap is exercised by **1 of 4** videos here, for the same reason as limitation 3: only one evaluation transcript has real timestamps. The unit tests in `tests/test_sentiment_timeline_service.py` cover the widening arithmetic directly, including the floating-point edge where `end/cap` rounds to `cap + 1` buckets.

## 5. Endpoint performance

| Video | Comments | Segments | Cold (s) | Warm (s) | verify=true (s) | include_segments (s) |
| --- | --- | --- | --- | --- | --- | --- |
| `RR2bORcvzKs` | 197 | 206 | 0.0841 | 0.036 | 0.0633 | 0.0393 |
| `rKpltaOMFdc` | 205 | 109 | 0.0362 | 0.0363 | 0.0573 | 0.038 |
| `oX7OduG1YmI` | 199 | 99 | 0.0348 | 0.0357 | 0.0526 | 0.0367 |
| `RmLj4B4xkfY` | 200 | 8 | 0.0342 | 0.0399 | 0.0636 | 0.0369 |

`verify_currentness=true` is the only O(comments) work on the read path: it re-prepares every comment and recomputes the source and compatibility fingerprints. The gap between the `warm` and `verify=true` columns is the cost of that guarantee. Neither path loads embedding-model weights.

### 5.1 Phase 4 alignment cost (setup, not the endpoint)

| Video | Alignment (s) | Peak RSS (MB) | Run status |
| --- | --- | --- | --- |
| `RR2bORcvzKs` | 5.748 | 822.0 | semantic_only_completed |
| `rKpltaOMFdc` | 3.553 | 730.5 | semantic_only_completed |
| `oX7OduG1YmI` | 3.42 | 793.8 | completed |
| `RmLj4B4xkfY` | 4.201 | 857.0 | semantic_only_completed |

The three TXT transcripts finish as `semantic_only_completed`, not `completed`: with no segment timestamps the explicit-timestamp matching leg has nothing to work with, so the run is semantically complete but not timestamp-ready. That is a clean run status (`_SUPPORTED_CLEAN_RUN_STATUSES` includes it), which is why all four timelines are served. It is distinct from `timestamp_only_completed`, the degraded case where *semantic* matching was unavailable — none of these runs hit it, so no "semantic matching was unavailable" warning appears in any response.

## 6. Reproducibility against the Part 7B matching path

**Deviation from the approved plan, stated plainly.** The plan asked for the disposable run's counters (total/eligible/matched/unmatched/excluded/failed) to be compared with "the Part 7B results at 0.38 gate OFF". The frozen Part 7B reports do not contain those counters: they store gold-evaluation metrics (TP/FP/FN over annotated rows) only, because the 7B scripts never went through the Stage 5 orchestrator or the persistence layer. There is therefore nothing stored to compare six aggregates against. Instead this re-runs **Part 7B's own code path** — `CommentAlignmentService.prepare_alignment_inputs` + `match_prepared_inputs` with `AlignmentMatchingConfig()` (the shipped defaults) — and compares it with the orchestrator's persisted decisions **per comment**, which is strictly stronger than comparing aggregates. No gold labels are read. Nothing was changed to make the two agree.

| Video | Comments (persisted / 7B path) | Differing comments | Identical |
| --- | --- | --- | --- |
| `RR2bORcvzKs` | 197 / 197 | 0 | yes |
| `rKpltaOMFdc` | 205 / 205 | 0 | yes |
| `oX7OduG1YmI` | 199 / 199 | 0 | yes |
| `RmLj4B4xkfY` | 200 / 200 | 0 | yes |

- `RR2bORcvzKs` outcome mix — persisted: `{'excluded': 58, 'unmatched': 87, 'matched_semantic': 52}`; 7B path: `{'excluded': 58, 'unmatched': 87, 'matched_semantic': 52}`

- `rKpltaOMFdc` outcome mix — persisted: `{'matched_semantic': 38, 'excluded': 49, 'unmatched': 118}`; 7B path: `{'matched_semantic': 38, 'excluded': 49, 'unmatched': 118}`

- `oX7OduG1YmI` outcome mix — persisted: `{'unmatched': 116, 'matched_semantic': 29, 'excluded': 51, 'matched_semantic_and_timestamp': 1, 'matched_timestamp_only': 2}`; 7B path: `{'unmatched': 116, 'matched_semantic': 29, 'excluded': 51, 'matched_semantic_and_timestamp': 1, 'matched_timestamp_only': 2}`

- `RmLj4B4xkfY` outcome mix — persisted: `{'unmatched': 93, 'matched_semantic': 74, 'excluded': 33}`; 7B path: `{'unmatched': 93, 'matched_semantic': 74, 'excluded': 33}`

## 7. Live database integrity

| Artifact | Before | After | Unchanged |
| --- | --- | --- | --- |
| `podlens.db` | `0f6ae616b68e404e` | `0f6ae616b68e404e` | yes |
| `podlens.db-wal` | `absent` | `absent` | yes |
| `podlens.db-shm` | `absent` | `absent` | yes |

- `podlens.db` size: 802816 → 802816 bytes
- Full before SHA-256: `0f6ae616b68e404e6ae29fca86b6686c0a133d1eebfd9de754c1bddb1b8a65f7`
- Full after SHA-256: `0f6ae616b68e404e6ae29fca86b6686c0a133d1eebfd9de754c1bddb1b8a65f7`
- Opened read-only as `file:...?mode=ro`; the copy step issues no writes.
- Disposable database: `C:\Users\ST\AppData\Local\Temp\podlens_phase5_to8tulzo\phase5_timeline.db` (7791800 bytes at end of run), deleted.

- Read-only subset copied: {'videos': 4, 'comments': 801, 'comment_analyses': 801, 'with_sentiment': 698}

## 8. Chart-ready data

Written under `evaluation/phase5_timeline_data/`. Charts are produced outside the repository: matplotlib is not installed and nothing was installed for this run. **Axis columns are never mixed** — timestamp mode writes `start_seconds`/`end_seconds`, estimated mode writes `progress_start_pct`/`progress_end_pct` (0–100% of episode progress, not time). No comment text appears in any file: comment IDs and aggregates only.

| Video | Mode | Axis columns | Files |
| --- | --- | --- | --- |
| `RR2bORcvzKs` | estimated_relative | progress_start_pct / progress_end_pct | `RR2bORcvzKs_buckets.csv`, `RR2bORcvzKs_segments.csv`, `RR2bORcvzKs_timeline.json` |
| `rKpltaOMFdc` | estimated_relative | progress_start_pct / progress_end_pct | `rKpltaOMFdc_buckets.csv`, `rKpltaOMFdc_segments.csv`, `rKpltaOMFdc_timeline.json` |
| `oX7OduG1YmI` | timestamp | start_seconds / end_seconds | `oX7OduG1YmI_buckets.csv`, `oX7OduG1YmI_segments.csv`, `oX7OduG1YmI_timeline.json` |
| `RmLj4B4xkfY` | estimated_relative | progress_start_pct / progress_end_pct | `RmLj4B4xkfY_buckets.csv`, `RmLj4B4xkfY_segments.csv`, `RmLj4B4xkfY_timeline.json` |

## 9. Limitations

1. **No sentiment gold.** Repeated from §0 because it is the single most important caveat: nothing here establishes sentiment accuracy.
2. **Four podcasts, one language.** 801 comments over four English episodes is a narrow sample; the timings in §5 are a single machine's single run.
3. **Only one transcript has real timestamps.** `oX7OduG1YmI` (SRT) is the only timestamp-mode timeline. The other three are estimated-relative, so the timestamp-mode bucketing path is exercised by exactly one real transcript.
4. **Estimated mode is an ordering, not a clock.** A 0–100% progress position assumes a roughly constant speech rate across the episode. It is labelled `estimated_relative` in every response and must never be presented as time.
5. **Alignment quality is inherited.** A timeline can only be as good as the Phase 4 matches under it; Part 7B's precision/recall numbers are the relevant quality evidence, and they are modest.
6. **Timings exclude model load** and were taken with the embedding model already resident; a cold process pays the load cost once.
7. **Structurally empty buckets are reduced, not eliminated.** The Stage 5 clamp takes `RmLj4B4xkfY` from 12 structurally empty buckets of 20 down to 1 of 8, but equal-width buckets over unevenly spaced segment midpoints cannot reach zero — see §3.2. A chart of an 8-segment transcript can therefore still show one bucket that reads as "no comments" when it means "no segment". Quantile bucketing would fix it at the cost of equal-width progress slices; that trade-off is not taken here.
8. **A coarse transcript still gives a coarse timeline.** With 8 segments each bucket covers roughly an eighth of the episode. Low segment resolution is inherent to the transcript and no bucketing choice can recover detail that is not there: a comment matched to a 13%-wide segment is localised to 13% of the episode, no better.
9. **Spam removal, not sentiment coverage, is why `unlabeled` is 0.** See §3.1: every NULL-sentiment comment is excluded before aggregation. A corpus where non-spam comments lacked sentiment would populate the `unlabeled` column, and that path is covered only by unit tests here.

## 10. Status

- Consistency checks: **48/48 passed** (PASS).
- Reproducibility vs the Part 7B matching path: 4/4 videos identical per comment.
- `podlens.db` unchanged: yes.
- No production defaults, embedding model, schema or `podlens.db` rows changed. No packages installed. No network calls. No commit or push.
