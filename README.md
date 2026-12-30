# PodLens — Intelligent YouTube Podcast Analyzer for Audience Insights

PodLens turns the comments on a YouTube podcast video into audience
insights. Give it a video URL and it collects the available comments,
cleans them, filters out spam, classifies sentiment, highlights the most
engaged/important comments, and (if an LLM is configured) summarizes
audience reaction and suggests future topics — all shown on a dashboard and
in a full report.

This is a Final Year Project. Two of the ML components — spam detection and
sentiment analysis — are placeholders for models **you train separately**
(a fine-tuned BERT-tiny and a fine-tuned RoBERTa). This application does not
train, fine-tune, or guess at either model; it loads whatever trained
artifacts you place in `model_artifacts/` and reports clearly if they are
missing or incompatible.

## 1. What PodLens does

1. Accepts and validates a YouTube video URL.
2. Collects video metadata and comments via the official YouTube Data API v3.
3. Cleans and deduplicates comments while keeping the original text.
4. Decides spam in three steps: free rules settle the obvious cases (a comment by the channel owner is never spam; a lone meaningless character is; mostly non-Latin text is labelled "other language"), then your fine-tuned BERT-tiny model raises a *suspicion*, then the LLM gives the final say on suspected comments and on comments with a clear spam sign. In doubt a comment is normal.
5. Classifies the sentiment of normal comments as positive / negative / neutral (your fine-tuned RoBERTa model). Spam and other-language comments get no sentiment and are left out of the summary, top comments, alignment and timeline; other-language comments are never counted as spam.
6. Identifies the most important comments using a transparent, explainable scoring rule (engagement + content length), not another trained model.
7. Generates an audience reaction summary and future topic suggestions with an LLM (OpenAI by default), grounded only in the real comments collected.
8. Displays everything on a dashboard with charts, a filterable comments table, and a full report.
9. Persists videos, comments, per-comment classifications, and analysis results in SQLite.

Nothing outside this list is implemented (no auth, no billing, no publishing, no browser extension, etc.) per the project scope.

## 2. Architecture

```
Frontend (HTML/CSS/vanilla JS + Chart.js)
        │  REST calls only — no direct DB access
        ▼
FastAPI backend (app/api)
        │
        ▼
AnalysisPipeline (app/services/analysis_service.py)
  1. youtube_service      – collect metadata + comments (YouTube Data API v3)
  2. preprocessing_service – clean + dedupe, keep original text
  3. spam_service          – BERT-tiny spam/not-spam (via model_loader)
  4. sentiment_service      – RoBERTa positive/negative/neutral (via model_loader)
  5. importance_service     – rule-based important-comment ranking
  6. audience_insight_service + llm_service – audience summary & topic ideas
        │
        ▼
SQLAlchemy models / repository → SQLite (podlens.db)
        │
        ▼
report_service – builds dashboard + report data from the same stored results
```

Each stage is a separate module so swapping in your trained models later
does not require touching the frontend, database schema, or API layer.

### Folder overview

- `app/main.py` — FastAPI app, startup, central error handling, serves `frontend/`.
- `app/config.py` — environment-based settings (pydantic-settings).
- `app/api/` — request/response schemas (`schemas.py`) and routes (`routes.py`).
- `app/core/` — domain exceptions and logging setup.
- `app/services/` — one module per pipeline stage (see diagram above).
- `app/models/` — SQLAlchemy ORM models, the abstract model interfaces, and the Hugging Face model loader.
- `app/database/` — engine/session setup and the repository (data-access) layer.
- `app/utils/` — pure helper functions (YouTube URL parsing, text cleaning).
- `frontend/` — static HTML/CSS/JS dashboard, served directly by FastAPI.
- `model_artifacts/` — where you place your two trained models (see section 13).
- `tests/` — pytest suite covering URL validation, preprocessing, spam/sentiment services (mocked), the pipeline, the database layer, and the API.

## 3. Prerequisites

- Python 3.11+ (project targets Python 3.1x; anything 3.10+ works with the pinned dependency versions)
- A YouTube Data API v3 key (free, from Google Cloud Console)
- (Optional, for audience insights) An OpenAI API key

## 4. Setup (Windows PowerShell)

```powershell
cd PodLens
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Generic (macOS/Linux):

```bash
cd PodLens
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Configure environment variables

Edit `.env`:

- `YOUTUBE_API_KEY` — required to collect videos/comments.
- `MAX_COMMENTS_PER_VIDEO` — cap on comments fetched per video (default 200). The app never claims to have collected more than this if more exist — it reports a warning instead.
- `LLM_API_KEY`, `LLM_MODEL` — required for audience summary/topic generation. Leave `LLM_API_KEY` empty to run without this feature; the dashboard will clearly show "insights unavailable".
- `SENTIMENT_MODEL_DIR`, `SPAM_MODEL_DIR` — paths to your trained model folders (defaults point at `model_artifacts/...`).
- `SPAM_LABEL_MAP`, `SENTIMENT_LABEL_MAP` — only needed if your model's `config.json` doesn't already have a clear `id2label` mapping (see section 13).
- `SPAM_AI_REVIEW_ENABLED` — default `true`. The BERT-tiny classifier mostly reacts to comment length (it flags almost nothing under 20 characters and most things over 200), so its verdict alone marked real comments as spam. With this on, only suspected comments and comments carrying a clear spam sign are sent to the LLM — in batches of 25, at most 500 characters each, reusing `LLM_API_KEY` and `LLM_MODEL` — and the LLM has the final say. Set to `false` to skip that call: a comment is then spam only when the classifier suspects it **and** it carries a clear spam sign. Either way, if the call fails the analysis finishes with a warning and keeps every comment it is not sure about.
- `AUTO_TRANSCRIPT_ON_ANALYZE` — default `true`. When a URL is submitted on **My videos**, the transcript is prepared in the background on its own thread, beside the comment analysis, so ALIGNMENT has one ready without the reader fetching it by hand. A transcript that is already saved costs nothing: the database is checked first, with no lock and no external call. Analyze, Discover's **Get summary** and the manual **Fetch YouTube captions** button share one lock per video, so two of them arriving together cost one call rather than two. A refusal is remembered in `youtube_search_cache` — a confirmed "no captions" for 7 days, a network failure, a block or exhausted credits for 10 minutes — and nothing external is called while it is remembered. A transcript failure is only logged: it never changes the analysis or its response time. Set to `false` to prepare transcripts only when asked; the other two entry points keep working either way. An empty `TRANSCRIPT_API_KEY` remains the off switch for the paid provider.

### Getting a YouTube Data API key

1. Go to the Google Cloud Console → create/select a project.
2. Enable "YouTube Data API v3" under APIs & Services.
3. Create an API key under Credentials.
4. Paste it into `.env` as `YOUTUBE_API_KEY`.

### Getting an OpenAI API key (optional)

1. Create an account at platform.openai.com.
2. Create an API key.
3. Paste it into `.env` as `LLM_API_KEY`. `LLM_MODEL` defaults to `gpt-4o-mini`.

## 5. Running the application

PodLens is intended for **controlled local development or demonstration**. It does not include built-in user authentication, multi-tenant authorization, or distributed job queueing.

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in a browser. The database file
(`podlens.db`) is created automatically on first run.

> **Deployment & Safety Notes**
> - **Prefer `--host 127.0.0.1`:** Binding to loopback keeps the app reachable only from this machine. Binding to `0.0.0.0` exposes all unauthenticated endpoints (including transcript/comment operations and server API usage) to other devices on the reachable network. The `APP_HOST` setting defaults to `127.0.0.1` for this reason; set `APP_HOST` explicitly if a deployment genuinely needs a non-loopback bind, and add authentication first. Note that the Uvicorn command line above sets the bind directly — `APP_HOST` is the configured default for any launcher that reads it.
> - **Public deployment:** Any exposure beyond localhost requires external authentication, authorization, TLS/network security, rate limiting, and abuse protection.
> - **Single-process only:** Run a single Uvicorn process (`--workers > 1` is unsupported because in-process transcript locking and background job coordination live in memory). Request coalescing and cancellation are in-process guarantees and do not hold across workers.
> - **Resource footprint (measured):** With the embedding model loaded the process holds **≈0.75–0.85 GB** resident; model load costs **≈10 s** once per process (≈28 s on a cold file cache). Embedding runs **CPU-only** (`torch 2.14.1+cpu`) and is 69–94 % of comment-alignment wall-clock time. See `evaluation/part_7c_benchmark_report.md`.
> - **Avoid `--reload` during active processing:** Automatic code reloads terminate in-process workers cleanly only where possible, interrupting active background jobs; persisted checkpoints resume when processing is re-triggered.

## 6. Running tests

```powershell
.\.venv\Scripts\Activate.ps1
pytest
```

Tests do not download real models or call real external APIs — the spam,
sentiment, and LLM services are exercised through mock/stub implementations
of their interfaces. The YouTube/LLM integration code paths that require
real network credentials are exercised only up to the point where they
correctly report "not configured" (e.g. `test_analyze_without_youtube_key_returns_503`).

## 7. Placing your trained models

### Sentiment RoBERTa → `model_artifacts/sentiment_roberta/`

Place the Hugging Face-format export of your fine-tuned model
(`config.json`, tokenizer files, `model.safetensors` or `pytorch_model.bin`)
directly in this folder. Full details, including the exact label-mapping
requirements, are in `model_artifacts/sentiment_roberta/README.md`.

### Spam BERT-tiny → `model_artifacts/spam_bert_tiny/`

Same idea — place your exported Hugging Face model directory here. Full
details in `model_artifacts/spam_bert_tiny/README.md`.

### Label mappings you must verify

PodLens reads each model's `id2label` from its `config.json` and does not
assume label order. Before relying on real results:

1. Start the app and check the startup/first-analysis logs for a line like
   `Loaded spam_bert_tiny ... with labels {0: 'not_spam', 1: 'spam'}`.
2. If the logged labels look like `LABEL_0`/`LABEL_1` (placeholders) or are
   wrong, set `SPAM_LABEL_MAP` / `SENTIMENT_LABEL_MAP` in `.env` to the
   correct mapping, e.g. `SPAM_LABEL_MAP={"0": "not_spam", "1": "spam"}`.
3. Sentiment labels must resolve to exactly `positive`, `negative`, `neutral`.
   Spam labels must resolve to exactly `spam`, `not_spam`. Anything else
   raises a clear error during analysis rather than being silently
   misinterpreted.

### Verifying a model loaded successfully

Run an analysis (or just watch the startup log). On first use of each
model, you'll see either:

- `Loaded <model_name> from '<path>' on device '<cpu|cuda>' with labels {...}` — success.
- A `ModelNotAvailableError` message stating exactly what's missing (folder
  doesn't exist, missing `config.json`, missing weight file, or unresolved
  label mapping) — surfaced as an analysis warning, not a silent fallback.

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `503` on `/api/analyze` | `YOUTUBE_API_KEY` missing | Set it in `.env` and restart |
| Analysis status becomes `failed` immediately | Invalid/unsupported URL, video not found, or comments disabled | Check the `error_message` field returned by `/api/analysis/{id}/status` |
| Warning "Spam detection unavailable" / "Sentiment analysis unavailable" | Model artifacts missing/invalid in `model_artifacts/...` | Confirm `config.json` + weight file exist; check logs for the exact `ModelNotAvailableError` text |
| Warning "Audience insights unavailable" | `LLM_API_KEY` not set | Set it in `.env`, or accept that insights are disabled |
| `quotaExceeded` error during collection | YouTube API daily quota used up | Wait for quota reset or use a different API key/project |
| Sentiment/spam labels look swapped | Model's `config.json` id2label is wrong or placeholder | Set `SPAM_LABEL_MAP` / `SENTIMENT_LABEL_MAP` explicitly |

## 9. What still depends on you

- Training/fine-tuning and supplying the RoBERTa sentiment model artifacts.
- Training/fine-tuning and supplying the BERT-tiny spam model artifacts.
- A real `YOUTUBE_API_KEY` for live data collection.
- (Optional) A real `LLM_API_KEY` for audience summaries/topic suggestions.

Everything else — collection, preprocessing, storage, the model-loading
contract, importance ranking, the pipeline, the dashboard, the report, and
the test suite — is implemented and runnable today.

## 10. Transcript Intelligence API Reference (Module A — Phase 3 Stage 7)

Base prefix: `/api/videos/{video_id}/transcript-intelligence` (`video_id` must be a 11-character YouTube video ID).

> **Deployment & Behavioral Constraints**
> - **Controlled local use only:** PodLens currently has **no authentication or multi-tenant ownership layer**. Run locally with `--host 127.0.0.1` (do not bind `--host 0.0.0.0` on untrusted networks; public deployment requires adding authentication, authorization, network security, and abuse protection). Cross-video `transcript_id` mismatches are still rejected (`422`).
> - **Single-process only:** In-process locking (`_IN_PROCESS_GUARD`) and active/terminal job tracking run inside one Python process. Run Uvicorn with a single worker (`uvicorn app.main:app --host 127.0.0.1 --port 8000`); `--workers > 1` is unsupported, and `--reload` can interrupt active background jobs.
> - **Restart & recovery behavior:** Accepted in-memory jobs (and recent in-memory terminal status snapshots for jobs that failed before creating a DB run) are not stored in a database queue and are lost across process restarts. Persisted runs interrupted in `pending` / `embedding` / `clustering` / `summarizing` are reported with `active: false, is_stale: true` by `GET /status` and recover automatically (including durable Map checkpoints) when processing is re-triggered.
> - **Historical topic schema limitation:** `podcast_topics` stores only the latest extracted topics per `transcript_id` (no per-run topic history table). When `force_reprocess` regenerates topics, previous topic clusters cannot be reconstructed separately; historical `TranscriptSummary` versions remain preserved in `transcript_summaries`.
> - **`citation_verified` scope:** Indicates structural segment-index validation only (valid integer indices belonging to the validated chunk/batch/transcript scope). It does not prove semantic entailment, factual correctness, or independent verification.

### Endpoints

| Method | Path | Purpose | Status Codes |
|---|---|---|---|
| `POST` | `/api/videos/{video_id}/transcript-intelligence/process` | Validate video/transcript, return cached result immediately if unchanged & strictly compatible (`200`), or enqueue async processing (`202`). | `200`, `202`, `404`, `409`, `422`, `503` |
| `GET` | `/api/videos/{video_id}/transcript-intelligence/status` | Read-only status (`accepted`, `not_started`, persisted DB status, compatible chunk progress, `active`, `is_stale`, `reused_cached`). Supports optional `?transcript_id=<int>` and `?job_id=<str>`. | `200`, `404`, `409`, `422` |
| `GET` | `/api/videos/{video_id}/transcript-intelligence` | Read-only combined embeddings metadata, topics & spans, summary & key points, historical summary metadata, and run record. Optional `?transcript_id=<int>`. | `200`, `404`, `409`, `422` |
| `GET` | `/api/videos/{video_id}/transcript-intelligence/topics` | Read-only extracted topics and reconstructed non-contiguous `discussion_spans`. Optional `?transcript_id=<int>`. | `200`, `404`, `409`, `422` |
| `GET` | `/api/videos/{video_id}/transcript-intelligence/summary` | Read-only latest compatible/historical summary (or specific `?summary_version=<int>`) and version list. Optional `?transcript_id=<int>`. | `200`, `404`, `409`, `422` |
| `GET` | `/api/videos/{video_id}/transcript-intelligence/runs` | Bounded reverse-chronological processing run history (`?transcript_id=<int>&limit=20&offset=0`). | `200`, `404`, `422` |

### Transcript Selection Behavior

- Omitting `transcript_id` resolves the video's Option C preference (`automatic` = latest available version; `manual` = pinned version, raising `409` without silent fallback if pinned version is unavailable).
- Passing `transcript_id` binds execution or retrieval strictly to that version (returning `404` if missing, `422` if owned by another video, `409` if unavailable).
- Once `POST /process` accepts work for a resolved `transcript_id`, processing remains bound to that exact transcript version even if a newer version is uploaded concurrently.

### Recommended Frontend Polling Flow

1. Call `POST /api/videos/{video_id}/transcript-intelligence/process` (optionally passing `{}` or `{"transcript_id": 1, "force_reprocess": false, "include_topics": true, "continue_on_topic_failure": true}`).
2. If HTTP `200` (`reused_cached: true`), fetch `GET /api/videos/{video_id}/transcript-intelligence?transcript_id=<transcript_id>` immediately.
3. If HTTP `202`, capture **both** `transcript_id` and `job_id` from the response and poll `GET /api/videos/{video_id}/transcript-intelligence/status?transcript_id=<transcript_id>&job_id=<job_id>` until `active == false` and `status` is `completed`, `partial`, `failed`, or `cancelled`.
4. Fetch `GET /api/videos/{video_id}/transcript-intelligence?transcript_id=<transcript_id>` (or `/topics`, `/summary`).

### Example Payloads

**Request (`POST /api/videos/dQw4w9WgXcQ/transcript-intelligence/process`):**
```json
{
  "transcript_id": null,
  "force_reprocess": false,
  "include_topics": true,
  "continue_on_topic_failure": true
}
```
*(Extra keys such as `model`, `api_key`, `tpm_budget`, or `llm_api_base` are rejected with HTTP `422`.)*

**Accepted Response (`202 Accepted`):**
```json
{
  "job_id": "7508e15589ab4122889f13bfd518b75f",
  "video_id": "dQw4w9WgXcQ",
  "transcript_id": 1,
  "transcript_version": 1,
  "selection_mode": "automatic",
  "processing_run_id": null,
  "status": "accepted",
  "persisted_status": null,
  "active": true,
  "reused_cached": false,
  "duplicate_request": false,
  "accepted_at": "2026-12-01T22:25:13.578934Z",
  "message": "Transcript intelligence processing accepted; poll /status for progress."
}
```

**Status Response (`200 OK` while summarizing):**
```json
{
  "video_id": "dQw4w9WgXcQ",
  "transcript_id": 1,
  "transcript_version": 1,
  "selection_mode": "automatic",
  "processing_run_id": 1,
  "job_id": "7508e15589ab4122889f13bfd518b75f",
  "status": "summarizing",
  "persisted_status": "summarizing",
  "current_stage": "summarizing",
  "failure_stage": null,
  "topics_status": "completed",
  "summary_status": "pending",
  "topic_count": 3,
  "chunks_total": 2,
  "chunks_completed": 1,
  "active": true,
  "is_stale": false,
  "stale_reason": null,
  "warnings": [],
  "error_message": null,
  "accepted_at": "2026-12-01T22:25:13.578934Z",
  "started_at": "2026-12-01T22:25:13.590333",
  "completed_at": null
}
```

---

### Module A Phase 4: Comment Alignment API

Base prefix: `/api/videos/{video_id}/comment-alignment` (`video_id` must be an 11-character YouTube video ID).

| Method | Endpoint | Purpose | Status Codes |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/videos/{video_id}/comment-alignment/process` | Validate video/transcript selection (Option C), coalesce compatible duplicate jobs or enqueue bounded background alignment, returning an independent `job_id`. | `202`, `404`, `409`, `422`, `503` |
| `GET` | `/api/videos/{video_id}/comment-alignment/status` | Read-only status polling (`queued`, `running`, `cancellation_requested`, `completed`, `cached_reused`, `partial`, `unavailable`, `failed`, `cancelled`, `interrupted_pending`). Supports `?transcript_id=<int>` and `?job_id=<str>`. | `200`, `404`, `409`, `422` |
| `GET` | `/api/videos/{video_id}/comment-alignment` | Read-only alignment overview with `currentness_status` (`current_verified`, `processing`, `stale`, `compatibility_unverified`, `unavailable`), counters, and metadata. | `200`, `404`, `409`, `422` |
| `GET` | `/api/videos/{video_id}/comment-alignment/matches` | Read-only paginated comment decisions and accepted segment matches (`?limit=50&offset=0`, max `100`, filters: `decision_status`, `alignment_source`, `spam_status`, `sort_by`, `sort_order`). | `200`, `404`, `409`, `422` |
| `GET` | `/api/videos/{video_id}/comment-alignment/matches/{comment_id}` | Read-only single-comment alignment decision by internal integer `comment_id`. | `200`, `404`, `409`, `422` |
| `GET` | `/api/videos/{video_id}/comment-alignment/runs` | Read-only paginated historical alignment runs and lifecycle attempts (`?limit=20&offset=0`). | `200`, `404`, `409`, `422` |
| `GET` | `/api/videos/{video_id}/comment-alignment/runs/{run_id}` | Read-only explicit historical run retrieval (preserves historical topic snapshots; returns attempt metadata for `pending`/`failed`). | `200`, `404`, `422` |
| `POST` | `/api/videos/{video_id}/comment-alignment/cancel` | Request cooperative cancellation for an active `job_id` (query `?job_id=<str>` or JSON `{"job_id": "<str>"}`). | `200`, `404`, `422` |

#### Job Identity vs. Result Identity & Local Deployment Notes

- **`job_id` vs `pending_run_id` vs `result_run_id`:** `job_id` is an opaque in-process API execution identity. Stage 5 creates a temporary `pending_run_id` row in SQLite during execution and deletes it atomically upon committing the permanent `result_run_id`.
- **Single-Process Restriction:** Run PodLens with a single Uvicorn worker: `uvicorn app.main:app --host 127.0.0.1 --port 8000` (Swagger UI at `http://127.0.0.1:8000/docs`). Multiple Uvicorn workers are unsupported for in-process job coordination. Verified at n=1,000: two concurrent identical `POST /process` requests coalesce to one `job_id`, and `POST /cancel` mid-run reaches `cancelled` — both only within a single process.
- **Measured Alignment Throughput:** Benchmarked on a 300-segment transcript (Intel i7-10850H, 12 logical cores, CPU-only embedding). Cold run: **5.5 s / 10.6 s / 34.4 s** for **100 / 1,000 / 5,000** comments; an exact repeat served from cache in **0.05 s / 0.50 s / 1.85 s** (≈19–21× faster); adding 10 % new comments reprocesses only the new ones (**0.33 s / 2.60 s / 13.9 s**). Sustained rate is **≈170 comments/s** once the fixed ≈5 s per-transcript segment-embedding cost is excluded; the end-to-end rate at small comment counts is lower because that fixed cost dominates. Disposable-DB growth: **1.9 MB / 4.1 MB / 27.1 MB**. Full figures and method: `evaluation/part_7c_benchmark_report.md`.
- **Relevance gate (opt-in, default off):** see `evaluation/part_7b_gate_ablation_summary.md`.
- **Restart & Recovery:** In-memory `job_id` values do not survive process restarts; persisted `result_run_id` snapshots remain retrievable, and any interrupted `pending` row is reported read-only as `interrupted_pending` until the next `POST /process` request recovers it.
- **Pagination Limitation:** Topic filtering on `/matches` is deferred because historical topic attribution is stored as JSON on child match rows.

**Example Request (`POST /api/videos/dQw4w9WgXcQ/comment-alignment/process`):**
```json
{
  "transcript_id": null,
  "force_reprocess": false
}
```
**Example Status Response (`200 OK`):**
```json
{
  "job_id": "9f8c2b1a4d5e6f708192a3b4c5d6e7f8",
  "video_id": "dQw4w9WgXcQ",
  "transcript_id": 1,
  "transcript_version": 1,
  "selection_mode": "automatic",
  "lifecycle_status": "completed",
  "persisted_status": "completed",
  "execution_stage": "completed",
  "pending_run_id": null,
  "result_run_id": 2,
  "reused_cached": false,
  "reused_comment_count": 0,
  "newly_processed_comment_count": 3,
  "cancel_requested": false,
  "retry_recommended": false,
  "stale_pending_detected": false,
  "error_message": null
}
```

---

### Module A Phase 5: Audience Sentiment Timeline API

> **No sentiment accuracy claim is made anywhere in this section.** PodLens has no
> sentiment gold labels: the per-comment sentiment aggregated into these timelines comes
> from the Phase 1–2 classifier and has never been human-verified against a reference.
> Everything verified about Phase 5 is *internal consistency* (every comment accounted
> for exactly once, well-formed percentages, capped buckets, deterministic responses) and
> *performance*. A timeline is also only as good as the Phase 4 matches beneath it — see
> `evaluation/part_7b_consolidated_report.md` for the alignment quality evidence, which is
> modest.

**What it does.** `GET /api/videos/{video_id}/sentiment-timeline` shows *where in an
episode* the audience reacted and how. It is computed **on read** from the persisted
Phase 4 alignment results plus the existing Phase 1–2 sentiment labels: no new tables, no
writes, and no embedding-model load on any code path. Each comment is counted **once**,
at its rank-1 (top) matched segment; only accepted matches are aggregated, and every
non-aggregated comment is reported separately so nothing disappears silently.

#### Two modes — and one of them is not time

| `timeline_mode` | When | Bucket axis | Bucket parameter |
| --- | --- | --- | --- |
| `timestamp` | The transcript has real segment timestamps (e.g. SRT captions) | **Seconds**, starting at 0 | `bucket_seconds` |
| `estimated_relative` | The transcript has no timestamps (e.g. an uploaded `.txt`) | **0–100% episode progress**, never time | `bucket_count` |

`estimated_relative` positions come from each segment's cumulative share of the
transcript's text, on the principle that speech rate is roughly constant. They are an
**ordering, not a clock**, are labelled as such in every response, and must never be
presented or charted as seconds. A comment is placed in the bucket containing its top-1
segment's **midpoint**; a midpoint exactly on a boundary belongs to the later bucket
(assignment is `floor`), so a segment never shifts between renders.

#### Query parameters

| Parameter | Type | Bounds | Default | Notes |
| --- | --- | --- | --- | --- |
| `transcript_id` | int | ≥ 1 | auto-resolved | Must belong to the video, else `422` |
| `bucket_seconds` | float | 5–1800 | `SENTIMENT_TIMELINE_DEFAULT_BUCKET_SECONDS` (60) | Applied in `timestamp` mode |
| `bucket_count` | int | 1–200 | `SENTIMENT_TIMELINE_DEFAULT_BUCKET_COUNT` (20) | Applied in `estimated_relative` mode |
| `min_sample` | int | 1–100 | `SENTIMENT_TIMELINE_MIN_SAMPLE` (3) | Low-sample masking threshold |
| `position_basis` | str | `cumulative_text_length` \| `segment_index` | `cumulative_text_length` | How estimated positions are derived |
| `verify_currentness` | bool | — | `SENTIMENT_TIMELINE_VERIFY_CURRENTNESS_DEFAULT` (false) | See below |
| `include_segments` | bool | — | `false` | Per-segment detail is opt-in |

Lower bounds are not arbitrary: below 5 s a bucket is narrower than a typical transcript
segment, so every bucket would hold at most one segment; above 30 minutes a timeline is a
single bar. `bucket_count`'s ceiling matches the shipped `SENTIMENT_TIMELINE_MAX_BUCKETS`
default, so a value inside the bound can still be reduced further when that setting is
lowered.

**Passing the parameter that does not match the mode is not an error.** Both are accepted,
the matching one is applied, and the other is echoed under `parameters.ignored` with a
warning — a client does not have to know the mode in advance. That tolerance is about
*relevance*, not *validity*: an out-of-range value of the ignored parameter is still
rejected with `422`.

**Two automatic corrections**, both recorded in `parameters.applied` so a response never
implies a value that was not used:

- *Timestamp mode* — the bucket count is `ceil(timeline_end_seconds / bucket_seconds)`.
  When that exceeds `SENTIMENT_TIMELINE_MAX_BUCKETS` (200), the width is widened to the
  smallest one that fits and `requested_bucket_seconds` records the original.
  `bucket_seconds=5` on a 2-hour episode becomes 14.08 s, not 1,440 buckets.
- *Estimated mode* — `bucket_count` is clamped to the number of placeable segments, with
  `requested_bucket_count` recording the original. Asking for 20 buckets over an
  8-segment transcript would otherwise leave buckets that **no segment midpoint can ever
  reach**, which a chart reads as "no comments here" when it means "no transcript segment
  here". Timestamp mode is deliberately *not* clamped: there an empty bucket means "no
  comments in this stretch of the episode", which is real information.

#### Currentness statuses

The timeline is served from the latest clean Phase 4 run. `currentness_status` says how
much that can be trusted, with `currentness_reasons` giving the evidence:

| Status | Meaning |
| --- | --- |
| `current_verified` | Verification ran **and passed**: source comments, spam states, segments, topics and model revision all still match the run. |
| `current_unverified` | `verify_currentness=false`, so staleness **could not be detected**. Returned with the reason `source_currentness_not_verified`. |
| `stale` | The run no longer matches the current source data, or a newer failed/degraded attempt supersedes it. |
| `processing` | An alignment job or a transient `PENDING` attempt is active for this transcript. |
| `unavailable` | No alignment run exists at all. |
| `compatibility_unverified` | The immutable embedding-model revision could not be resolved without loading weights. |

Two rules worth stating plainly:

- **`current_verified` is only ever returned when verification actually ran and passed.**
  Without the check the endpoint cannot see stale source data, so it says
  `current_unverified` instead of implying currency it has not established.
- **A `processing` or `stale` timeline is still served.** `timeline_available` is `true`
  whenever a clean run exists — a stale timeline is the best available answer and the
  status says so. It is `false` only when there is no clean run, and then `buckets` and
  `segments` are both empty rather than zero-filled, because zero-filled buckets would
  read as "no comments" rather than "not analysed".

`verify_currentness=true` is the only `O(comments)` work on the read path and costs
roughly 17–22 ms per video at this corpus size. **Neither setting loads model weights**;
the revision is resolved with `allow_model_load=False`.

#### Low-sample masking

Sentiment percentages are statistically meaningless on two or three comments, so any
bucket or segment with fewer than `min_sample` comments is marked `low_sample: true` and
its `percent_*`, `net_sentiment` and `mean_sentiment_confidence` are `null`. **Raw counts
are never masked** — the response always says how many comments are there.

Masking is presentational only. Each segment carries an internal *unmasked* confidence
pool that is merged into its bucket, so three masked two-comment segments in one bucket
produce a bucket mean over all six comments rather than `null`. The raw pool is never
serialised.

#### Response shape

`buckets` (the render unit) and, with `include_segments=true`, `segments` (the unit
buckets are derived from). Both carry `counts` (`positive` / `negative` / `neutral` /
`unlabeled` / `n_scored` / `n_total`), `metrics` (`low_sample`, percentages,
`net_sentiment` ∈ [-1, 1], `mean_sentiment_confidence`), `source_breakdown`
(semantic vs explicit-timestamp), `reply_count` and `like_sum`. Replies count exactly like
top-level comments; likes are reported as an unweighted `like_sum` and never used to
weight sentiment.

`totals` is a full accounting of every decision row in the run:
`aggregated_comments`, `not_aggregated` (by outcome), `excluded_breakdown` (spam / gated /
generic noise / other) and four diagnostics — `dropped_no_rank1_match`,
`dropped_inconsistent_decision`, `dropped_unknown_segment_comments`,
`dropped_unplaceable_comments`. These sum to `total_decisions`, which is asserted per
video in the Stage 4 check.

**Example request:**
```
GET /api/videos/dQw4w9WgXcQ/sentiment-timeline?bucket_seconds=60&include_segments=true
```

#### Configuration

```env
SENTIMENT_TIMELINE_MIN_SAMPLE=3
SENTIMENT_TIMELINE_DEFAULT_BUCKET_SECONDS=60.0
SENTIMENT_TIMELINE_DEFAULT_BUCKET_COUNT=20
SENTIMENT_TIMELINE_MAX_BUCKETS=200
SENTIMENT_TIMELINE_VERIFY_CURRENTNESS_DEFAULT=false
```

All five are bounds-validated at startup, and **none of them enters the alignment
compatibility fingerprint**: changing a Phase 5 setting re-renders already-persisted Phase
4 results and never invalidates a cached alignment run. A regression test pins that.

#### Verified behaviour (Stage 4 check)

`evaluation/run_phase5_timeline_check.py` runs the endpoint over the four evaluation
transcripts on a disposable database, with Phase 4 aligned at the shipped defaults (0.38,
gate OFF). Full results in `evaluation/phase5_timeline_check_report.md`; chart-ready
CSV/JSON per video in `evaluation/phase5_timeline_data/`.

- **48/48 consistency checks passed** across the four videos (12 each).
- **4/4 videos reproduce the Part 7B matching path exactly, per comment** — all 801
  comments agree on outcome status, `is_matched` and rank-1 segment.
- Endpoint latency **33–82 ms** warm per video (197–205 comments, 8–206 segments);
  `verify_currentness=true` adds ~17–22 ms.
- One transcript is `timestamp` mode (`oX7OduG1YmI`, SRT); the other three are
  `estimated_relative`, so the timestamp bucketing path is exercised by one real
  transcript and by unit tests.
- `podlens.db` is opened read-only and verified byte-identical before and after.

Known residual, stated rather than hidden: on the 8-segment transcript the estimated-mode
clamp reduces structurally empty buckets from 12 of 20 to **1 of 8**, not to zero. Equal-
width buckets over unevenly spaced segment midpoints cannot reach zero; eliminating it
would require quantile bucketing, which would give up fixed-width progress slices. That
trade-off has not been taken. See §3.2 and limitation 7 of the Stage 4 report.

## 11. Frontend (Module A)

The Module A API is driven from the **ALIGNMENT** tab (`[04]`) of the web UI, which
sits beside the five pre-existing tabs (`[01]` TARGET, `[02]` DASHBOARD,
`[03]` COMMENTS, `[05]` REPORT, `[06]` HISTORY). Select a podcast first — from
the dashboard after an analysis, or from HISTORY — and the tab loads for it;
with no podcast selected it shows an empty state rather than a blank panel.

### What the ALIGNMENT tab shows

Four stacked panels, top to bottom:

1. **Currentness strip** — one line answering "can I trust what is below?", from
   `GET /comment-alignment/overview`, which always runs full verification. Each of
   the six statuses gets its own glyph, word and colour, so the state never relies
   on colour alone: `current_verified` ✓ *Verified current*, `stale` ! *Out of date*
   (offers an incremental re-align), `processing` ⟳ *Running*, `unavailable` ∅
   *Not aligned* (offers a first run), `compatibility_unverified` ? *Cannot verify*
   (explanation only — verification would require loading the embedding model), and
   `current_unverified` ? *Not verified*. Each status is accompanied by prose for
   the backend's reason code.
2. **Accounting panel** — the run's comment counters (total, eligible, matched,
   unmatched, excluded, failed) with a note if they fail to partition. Hidden
   entirely when there is no run.
3. **Sentiment timeline** — a stacked bar chart from
   `GET /sentiment-timeline`, in fixed stack order with a legend
   (positive / neutral / negative, plus unlabeled when present). Low-sample buckets
   are faded, dash-outlined and marked, with percentages withheld and raw counts in
   the tooltip. Bucket width and minimum sample size are adjustable; only the
   control that applies to the current timeline mode is offered. A **Show as table**
   toggle renders the same buckets as an accessible table. Clicking a bucket selects
   it and filters the panel below.
4. **Transcript with matched comments** — the transcript as a spine, each segment
   with its timing, its text and the comments aligned to it (grouped by their
   rank-1 segment, the same rule Phase 5 uses). Segments with no matches stay
   visible but compact. A summary line states how many comments are placed and how
   many are not shown, split into unmatched and excluded. Each comment chip carries
   a sentiment badge, its similarity score, a marker when the commenter supplied an
   explicit timestamp, and a **Why this segment?** link opening the full evidence
   from `GET /comment-alignment/matches/{comment_id}`.

Sentiment is not part of the alignment decision schema; it is joined client-side
from `GET /api/analysis/{analysis_id}/comments`, whose `id` is the same comment
primary key the decisions carry. No backend change was made for the UI.

### Running the UI against a disposable fixture

`podlens.db` contains no transcripts, and alignment writes rows. **Do not click
through the UI against `podlens.db`.** Build a throwaway database instead — it is
written outside the repository, and the script opens `podlens.db` read-only and
verifies it is byte-identical before and after:

```powershell
.\.venv\Scripts\python.exe scripts\make_ui_test_db.py
# -> C:\Users\<you>\AppData\Local\Temp\podlens_ui_test\podlens_ui_test.db
# It prints the exact two lines below, with the real path filled in.

$env:DATABASE_URL = "sqlite:///C:/Users/<you>/AppData/Local/Temp/podlens_ui_test/podlens_ui_test.db"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8091
```

The fixture copies the four evaluation podcasts (videos, comments, analyses and
analysis results) from `podlens.db`, loads their transcripts from
`evaluation/raw_transcripts`, and runs Phase 4 at the shipped defaults, so every
view has real data. Remove it when finished, and clear the override:

```powershell
Remove-Item -Recurse -Force "$env:TEMP\podlens_ui_test"
Remove-Item Env:\DATABASE_URL
```

`scripts/ui_fixture_state.py` puts the fixture into the states that are otherwise
hard to reach by hand — `--list`, `--stale VIDEO_ID` (edits a comment so the
currentness check sees changed source data) and `--unavailable VIDEO_ID` (deletes
the run). It refuses `podlens.db` by resolved path, any file named `podlens.db`,
and any path inside the repository.

### Design

- **No build step and no framework.** Plain static HTML, hand-written CSS and
  vanilla JavaScript in IIFE modules, served by the FastAPI `StaticFiles` mount.
  There is no `package.json`, no bundler and no `node_modules`; nothing has to be
  installed or compiled to run the UI. Cache-busting is a hand-maintained `?v=N`
  query on every asset, kept uniform by a test.
- **The chart is hand-rolled SVG** (`createElementNS`), not a charting library.
  The Chart.js CDN script that earlier versions loaded was never used and has been
  removed.
- **Security: untrusted text is rendered with `textContent` only.** Comment text,
  transcript text and author names come from YouTube. The four Module A modules
  (`api.js`, `currentness.js`, `timeline.js`, `matches.js`, `alignment.js`) contain
  no `innerHTML`, `outerHTML`, `insertAdjacentHTML` or `document.write`, and a test
  fails if one appears. The older Phase 1–2 views that do use `innerHTML` route
  every interpolated value through `PodLensDashboard.escapeHtml`.
- **Polling is single-interval.** One timer at a time, started by job id from the
  `POST /process` response, stopped on any terminal status and on leaving the view.
- Both icons (`favicon.svg`, `favicon.ico`) are local; `favicon.ico` is generated
  by `scripts/make_favicon_ico.py` and checked against it by a test.

### Known limitations

- **`html2pdf.js` is loaded from a CDN**, so the REPORT tab's PDF export needs
  internet access; everything else in the UI works offline. It is the only
  remaining external asset. Vendoring it was out of scope and has not been done.
- **Estimated mode shows episode progress, not time.** Three of the four
  evaluation transcripts have no timestamps, so their charts are bucketed by
  relative position and labelled as percentages. No seconds are displayed anywhere
  in that mode, because there is no clock to read them off.
- **The two percentages are not the same measure.** The transcript spine's
  "N% through the transcript" is by *segment order*; the chart positions a comment
  by *cumulative text length*. On these transcripts (mean segment length
  433–495 characters) they land close, but they can disagree, which is why the
  spine's label says "by segment order".
- **`compatibility_unverified` and `current_unverified` are covered by tests
  only.** Neither state arose on the fixture: the overview endpoint always
  verifies, and `current_unverified` is produced only by the timeline endpoint with
  `verify_currentness=false`, which the UI never sends. Both are implemented and
  unit-tested, but have not been seen end-to-end in a browser.
- **A full Phase 3 transcript view is not built.** The transcript appears only as
  the alignment spine; uploading and managing transcript versions is still
  API-only.
- The UI assumes the single-process deployment described in §5.
