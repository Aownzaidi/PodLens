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
4. Classifies each comment as spam / not spam (your fine-tuned BERT-tiny model).
5. Classifies the sentiment of non-spam comments as positive / negative / neutral (your fine-tuned RoBERTa model).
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
> - **Prefer `--host 127.0.0.1`:** Binding to loopback keeps the app reachable only from this machine. Binding to `0.0.0.0` exposes all unauthenticated endpoints (including transcript/comment operations and server API usage) to other devices on the reachable network.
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
