# Part 7C — Benchmarking & Final Phase 4 Audit

**Generated:** 2026-12-13 (UTC) · **Script:** `evaluation/run_part_7c_benchmark.py` · **Raw data:** `evaluation/part_7c_benchmark_report.json`

---

## 0. Scope and disclaimer (read first)

**This is a performance benchmark only. It contains no quality or accuracy results.**

The synthetic on-topic comments are built by quoting 16 consecutive words out of a target
transcript segment, so the match quality of this workload is artificially high and has no
relationship to real comment–segment alignment accuracy. **No match rate, acceptance rate or
precision/recall figure from this benchmark may be cited as a quality result.** All accuracy
claims for Phase 4 come from Part 7B (`part_7b_consolidated_report.md`), which uses real
podcasts and human gold annotations.

What this document *does* establish: wall-clock cost per pipeline stage, memory footprint,
database growth, throughput, cache effectiveness, concurrency-guard behaviour, and the
integrity of the live database after the whole exercise.

**Rules observed:** no production code changed; no changes to production defaults, the
embedding model, or the DB schema; `podlens.db` never opened for writing (read-only integrity
check only); all benchmark writes went to disposable SQLite files outside the repo's data path;
nothing committed or pushed.

---

## 1. Benchmark design

| Item | Value |
|---|---|
| Transcript | 1 synthetic transcript, **300 segments**, 300–600 characters per segment |
| Comment sizes | **100 / 1,000 / 5,000** |
| Comment mix | 50 % on-topic (quote a target segment), 30 % generic, 20 % explicit-timestamp |
| Seed | `7` (fixed; text generation fully deterministic) |
| Execution paths | (a) real Stage 5 `AlignmentOrchestrationService`, (b) real Stage 6 API via FastAPI `TestClient` |
| Network | None. No YouTube calls, no model downloads during timed sections |
| Database | Disposable SQLite per run (`Base.metadata.create_all`, WAL mode) in `%TEMP%` |
| Gate | OFF (shipped production default) for the whole primary matrix; one optional gate-ON row at n=1,000 |
| Repetitions | 3 reps (median reported) at n=100 and n=1,000; 1 rep at n=5,000; 1 rep for each API leg |

**Excluded from all per-size timings:**
- **Embedding-model load:** measured separately, **28.2 s on the first process of the session**
  (cold OS file cache) and **10.0–10.4 s** on subsequent processes. `get_shared_embedding_service`
  returns a process-wide singleton, so this is paid once per process, not once per run.
- **Synthetic data seeding** (inserting the transcript, segments and comment rows): 0.14 s / 0.65 s / 3.04 s.

---

## 2. Machine environment

| | |
|---|---|
| CPU | Intel Core i7-10850H @ 2.70 GHz, 12 logical cores |
| RAM | 15.6 GB (16,762,388,480 bytes) |
| OS | Windows 11, build 10.0.26300 |
| Python | 3.14.7 |
| torch | 2.14.1+**cpu**, `torch.get_num_threads()` = 6 |
| numpy | 2.5.4 |

All embedding runs are **CPU-only**. No CUDA build is installed, so these figures are a
CPU-bound floor; a GPU build would change the embedding numbers substantially and nothing else.

---

## 3. Headline results — Stage 5 orchestrator, gate OFF

Medians. n=100 and n=1,000 are the median of 3 reps; n=5,000 is a single run.

| n comments | Cold run | Warm re-run (exact repeat) | Incremental (+10 % new) | Peak RSS | DB total (incl. WAL) |
|---:|---:|---:|---:|---:|---:|
| 100 | **5.538 s** | 0.045 s | 0.333 s | 742.2 MB | 1.90 MB |
| 1,000 | **10.579 s** | 0.503 s | 2.603 s | 772.6 MB | 4.10 MB |
| 5,000 | **34.435 s** | 1.848 s | 13.906 s | 853.9 MB | 27.1 MB |

### 3.1 Throughput

Three throughput figures are reported because the single end-to-end number is misleading at
small n (see §3.2).

| n | End-to-end (comments/s) | Comment-embedding only | Excluding the fixed transcript cost |
|---:|---:|---:|---:|
| 100 | 18.1 | 304.0 | 166.9 |
| 1,000 | 94.5 | 266.5 | 171.6 |
| 5,000 | 145.2 | 268.2 | 170.1 |

The **~170 comments/s** figure (end-to-end minus the fixed per-transcript embedding cost) is the
stable one and is the number that should be used for capacity estimates. The
"comment-embedding only" column (~270–300/s) isolates the MiniLM encode step alone.

### 3.2 Why the end-to-end rate rises with n: the fixed transcript cost

Embedding the 300 transcript segments is a **fixed per-transcript cost paid once per fresh
database**, not a per-comment cost:

| n | Transcript-segment embedding (fixed) | Comment embedding |
|---:|---:|---:|
| 100 | 4.939 s | 0.329 s |
| 1,000 | 4.751 s | 3.752 s |
| 5,000 | 5.046 s | 18.641 s |

The transcript term is flat at **≈5 s** across a 50× change in comment count, exactly as expected.
At n=100 it is 89 % of the whole cold run, which is why the end-to-end rate looks poor there.
Comment embedding scales linearly (≈3.7 ms/comment).

**Consequence for extrapolation:** the earlier linear projection from the n=100 probe estimated
~332 s for 5,000 comments. The measured value is **34.4 s** — the projection was ~10× pessimistic
because it propagated the fixed 5 s transcript cost as if it were per-comment. Linear
extrapolation from a small-n cold run is not valid for this pipeline.

Note also that only ~78 % of comments are semantically encoded (72 / 771 / 3,899 of
100 / 1,000 / 5,000): the 20 % explicit-timestamp share is routed down the timestamp path and
is not sent to the encoder. Real corpora will have a different mix.

### 3.3 Cold-run stage split

Stage timings from `stage_callback`, rep 0, seconds:

| Stage | n=100 | n=1,000 | n=5,000 |
|---|---:|---:|---:|
| `resolving_snapshot` | 0.0006 | 0.0006 | 0.0008 |
| `recovering_stale_runs` | 0.0028 | 0.0030 | 0.0034 |
| `checking_cache` | 0.0479 | 0.1669 | 0.6733 |
| `preparing_embeddings` | 5.1567 | 8.2655 | 23.6897 |
| `matching_comments` | 0.0932 | 0.4103 | 1.7246 |
| `persisting_result` | 0.1587 | 1.4340 | 8.3248 |
| `completed_to_return` | 0.0004 | 0.0033 | 0.0188 |
| **total** | **5.460** | **10.284** | **34.435** |

Embedding dominates at every size (69–94 %). The second cost is **persistence**, which grows
superlinearly in share (2.9 % → 13.9 % → 24.2 %) — at 5,000 comments, writing the decision and
segment-match rows takes 8.3 s. Matching itself (the cosine ranking over 300 segments) is cheap:
≤5 % everywhere.

### 3.4 Caching

- **Warm re-run (identical request, no `force_reprocess`):** 0.045 / 0.503 / 1.848 s — a
  **19× / 21× / 19×** speed-up over cold. `cache_reused=True`, all comments reported as reused.
- **Incremental (+10 % new comments, no `force_reprocess`):** the orchestrator reported
  **exactly** `reused=100 / 1,000 / 5,000` and `new=10 / 100 / 500` at the three sizes — i.e. it
  re-embedded and re-matched only the added comments and reused every previously-decided one.
  Timings 0.333 / 2.603 / 13.906 s.

The incremental timings are higher than a pure "10 % of cold" would suggest because the fresh
comments still require a full re-persist of the run and its segment-match rows.

---

## 4. Correctness checks

Seven checks ran on **every rep at every size**, and **all passed in all cases**:

| Check | Meaning |
|---|---|
| `cold_status_completed` | Lifecycle status is `completed`, no exception |
| `cold_decision_rows_equal_comments` | `comment_alignment_decisions` row count == comment count |
| `warm_cache_reused_flag` | Warm re-run sets `cache_reused=True` |
| `reference_subset_identical_cold_vs_warm` | Fingerprint of the first 10 decisions (outcome, matched segment ids, ranks, scores) is byte-identical cold vs warm |
| `incremental_decision_rows_equal_total` | Row count after the incremental run == original + added |
| `incremental_reused_equals_original` | Reused count == original comment count |
| `incremental_new_equals_added` | Newly-processed count == number added |

The reference-subset fingerprint matters: it shows the cache returns the *same decisions*, not
merely a faster run.

---

## 5. Stage 6 API leg (FastAPI TestClient)

One rep per size. `POST /api/videos/{id}/comment-alignment/process` → poll `/status` to terminal.

| n | POST→terminal | POST | `/status` | Decision rows | comments/s | Peak RSS | DB total |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 5.657 s | 202 | 200 | 100 ✓ | 17.7 | 744.0 MB | 1.89 MB |
| 1,000 | 11.233 s | 202 | 200 | 1,000 ✓ | 89.0 | 744.0 MB | 4.10 MB |
| 5,000 | 36.868 s | 202 | 200 | 5,000 ✓ | 135.6 | 876.4 MB | 27.1 MB |

All three reached `lifecycle_status = completed`. API overhead over the direct service path is
**0.1–2.4 s** (submission, job bookkeeping and status-poll granularity), i.e. the HTTP layer is
not a meaningful cost.

*Isolation:* `get_db` was overridden to the disposable session factory and `app.main.init_db` was
stubbed out. `_session_factory_for_db` (`app/api/comment_alignment.py:174`) derives the
background job's own session factory from the request session's bind, falling back to
`SessionLocal` only when the bind *is* the default engine — so the background worker also wrote
to the disposable DB. This was confirmed empirically: `podlens.db` has the same SHA-256 before
and after (§8).

---

## 6. Concurrency and cancellation

Confirmation pass against the **existing, already-tested** guards
(`_InProcessAlignmentGuard` + `CommentAlignmentJobManager`). **No guard behaviour was modified.**

**Two concurrent identical `POST /process` for the same video** (n=1,000):

| | |
|---|---|
| HTTP codes | `[202, 202]` |
| Distinct `job_id`s | **1** (`bbc09b8cebf84337899823657b7607ab`) |
| `coalesced` flags | `[false, true]` |
| Final status | `completed` |

Behaves exactly as documented: the second request is coalesced onto the first job rather than
starting a duplicate run.

**Cancel during an active run** (cancel issued ~2 s in):

| | |
|---|---|
| `POST /cancel` HTTP | 200 |
| Final status | `cancelled` |
| Reached terminal state | yes |

Cooperative cancellation is honoured and the run terminates cleanly.

---

## 7. Memory and profiler overhead

**Peak RSS is the headline memory metric** (process working set, sampled every 50 ms via
`GetProcessMemoryInfo`/PSAPI through `ctypes`; `psutil` is **not** installed and was not
installed). Peak RSS: **742 / 773 / 854 MB** at n=100 / 1,000 / 5,000 — the bulk is the loaded
MiniLM model and the torch runtime, with ~110 MB of growth from 100 to 5,000 comments.

`tracemalloc` was also sampled once at n=1,000 and reported a **Python-heap peak of 33.9 MB
(excludes native/PyTorch memory)** against a 772.6 MB RSS — i.e. it under-reports actual memory
by more than 20× for this workload, confirming the concern raised when the plan was approved.

More importantly, `tracemalloc` **distorts the timings**: at n=1,000 the cold run measured
**20.0 s with tracemalloc vs 10.579 s without (×1.89)**, and the incremental run 10.884 s vs
2.603 s (≈×4). It is therefore **opt-in only** (`--with-tracemalloc`, default off) and no headline
figure in this report was measured with it enabled.

---

## 8. Final Phase 4 audit — live database integrity

Read-only check (`file:...?mode=ro`), run twice: before the benchmark and after everything above.
**Identical both times.**

| | |
|---|---|
| Path | `C:\Users\ST\Documents\GitHub\PodLens\podlens.db` |
| Size | 741,376 bytes |
| SHA-256 | `e740e16552ecf896f8ae7ba4686f4c605f1d01cc08848a612bcfa2e358add376` |
| Matches handover value | **yes** |
| `PRAGMA integrity_check` | `ok` |
| `PRAGMA foreign_key_check` | 0 violations |
| Opened read-only | yes |

**The live database was not touched by this benchmark.**

---

## 9. Defect found: the relevance gate cannot complete a Stage 5 run — **RESOLVED (R5)**

> **Status update.** This defect was found by Part 7C and fixed in the separate approved stage
> **R5 — gate persistence fix**. The original finding is kept below exactly as recorded; the
> measured after-fix result is in §9.1. Part 7C itself made no production code changes.

The optional gate-ON row at n=1,000 **failed**:

```
StaleAlignmentSnapshotError: Comment '1' text or spam state changed before persistence.
```

**Root cause.** Stage 2 computes each comment's content hash *with*
`relevance_gate_enabled=True` (`compute_comment_content_hash`,
`app/services/comment_alignment_service.py:862`), because the flag changes Stage 2 eligibility
and is therefore part of the hash. The persistence revalidation at
`app/database/alignment_repository.py:1836-1844` recomputes that hash **without passing
`relevance_gate_enabled`**, so it always uses the parameter default (`False`). With the gate on,
the two hashes can never match, and persistence raises `StaleAlignmentSnapshotError` on the very
first comment.

**Not a harness artifact.** Reproduced identically whether the gate was enabled via an injected
matching config or via a legitimate gate-ON `Settings` object
(`alignment_relevance_gate_enabled=True`, `alignment_algorithm_version="align-v1.1"`).

**Why Part 7B did not catch it.** The Part 7B evaluation scripts call the prepare/match functions
directly and never exercise Stage 5 persistence, so the gate's effect on the content hash was
never revalidated against the persistence path.

**Impact.** The documented opt-in path for the relevance gate is currently **unusable end to
end**. Production default is unaffected: `alignment_relevance_gate_enabled` defaults to `False`
(`app/config.py:106`) and every shipped configuration in Part 7B's primary result has the gate
OFF.

**NOT FIXED HERE — Part 7C makes no production code changes. Reported for a separate, approved
fix.** A fix would be a one-argument change at the revalidation call site plus a regression test
that round-trips a gate-ON run through Stage 5 persistence.

### 9.1 After the R5 fix — optional gate-ON row, n=1,000 (1 rep)

Re-run with the same harness and the same seed after R5. Raw data:
`partials.size_1000_gate_on_after_r5_fix` in the JSON (the FAILED
`partials.size_1000_gate_on` entry is retained and marked resolved).

| | Gate ON (after R5) | Gate OFF (reference) |
|---|---:|---:|
| Status | **completed** | completed |
| Cold run | 11.241 s | 10.579 s |
| Warm re-run | 0.637 s | 0.503 s |
| Incremental (+10 %) | 2.788 s | 2.603 s |
| Transcript-segment embedding (fixed) | 5.236 s | 4.751 s |
| Comment embedding | 3.728 s | 3.752 s |
| Comments encoded | **749** | 771 |
| Decision rows | 1,000 (== comments) | 1,000 |
| comments/s excl. fixed cost | 166.5 | 171.6 |
| Peak RSS | 729.0 MB | 772.6 MB |
| DB total (incl. WAL) | 4,078,616 B | 4,103,336 B |
| Correctness checks | **7/7 passed** | 7/7 passed |

All seven checks pass, including `reference_subset_identical_cold_vs_warm`, and the warm run
reported `cache_reused=True` with `reused=1000`, the incremental run `reused=1000 / new=100`.

**Cost of the gate: effectively none.** The 0.66 s cold-run difference is within single-rep
noise on this machine (the model-load figure for this process was 13.0 s vs 10.0 s, indicating a
busier machine for this run), and comment-embedding time is essentially identical. The one real
difference is that the gate excluded **22 additional comments** before encoding (749 encoded vs
771), so with a higher share of non-content comments the gate would make the embedding step
slightly *cheaper*, not more expensive.

**Scope of the fix, confirmed:** the gate-OFF numbers in §3–§5 were **not** re-run and remain
valid — the R5 change is provably inert when the gate is off (the gate key is only added to the
hash payload when the flag is true, and the snapshot round-trip yields `False` either way), and
the full test suite including the gate-OFF regression pins passes.

---

## 10. Known limits (measured, for the README)

1. **Single process only.** `--workers > 1` is unsupported: in-process transcript locking
   (`_InProcessAlignmentGuard`) and job coordination (`CommentAlignmentJobManager`) live in
   process memory. The coalescing confirmed in §6 only holds within one process.
2. **CPU-only embedding.** torch 2.14.1+cpu, 6 threads. Embedding is 69–94 % of cold-run time,
   so this is the single dominant cost.
3. **Fixed per-transcript cost.** ≈5 s to embed 300 segments on each fresh database, independent
   of comment count.
4. **Resident footprint ≈0.75–0.85 GB** with the model loaded — the model, not the comment
   volume, sets the floor.
5. **Model load ≈10 s** per process (≈28 s on a cold OS file cache), paid once per process.
6. **Persistence grows superlinearly in share** — 24 % of the cold run at 5,000 comments.
7. **Relevance gate (opt-in, default off)** adds no measurable cost once enabled — see §9.1. It
   was unusable end to end when first benchmarked; fixed in R5.

---

## 11. Limitations of this benchmark

- Synthetic text only; on-topic comments quote their target segment verbatim, so **no quality
  conclusion may be drawn** (§0).
- One transcript size (300 segments). Matching cost scales with *segments × comments*; a much
  longer transcript would raise the `matching_comments` share.
- n=5,000 ran once; n=100 and n=1,000 are medians of 3. No confidence intervals.
- One machine, one CPU, one torch build. Absolute seconds are not portable; the stage *shares*
  and the cache *ratios* are the transferable findings.
- The API leg ran under `TestClient`, not a real Uvicorn server — no sockets, no real
  concurrency from the ASGI server itself.
- Comment mix (50/30/20) is a design choice, not a measured property of real podcast comments;
  the share routed to the encoder (~78 %) follows directly from it.

---

## 12. Status

- Part 7C benchmarking complete; all correctness, concurrency and integrity checks **pass**.
- Production defaults, embedding model, DB schema and `podlens.db` **unchanged**.
- One defect recorded (§9). It was deliberately not fixed inside Part 7C; it has since been
  fixed in the separate approved stage **R5**, and the after-fix measurement is in §9.1.
- Full test suite after R5: **419 passed** (413 before R5, plus 6 new gate-persistence tests).
- Outstanding: README update (Phase 4 sections only).
- Nothing committed or pushed.
