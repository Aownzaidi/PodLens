"""Read-only contract tests between the static frontend and the Module A API.

Frontend Stage F1. The frontend is plain static HTML/JS with no build step and no
type checking, so nothing stops a backend rename from silently breaking the UI at
runtime. These tests pin the three things ``frontend/js`` actually depends on:

1. the URL paths and query-parameter names the API client builds, against the
   app's real OpenAPI schema;
2. the response field names the views read, against the Pydantic response models;
3. that the API client itself never touches ``innerHTML`` (comment text,
   transcript text and author names are untrusted and must be rendered only via
   ``textContent`` or ``PodLensDashboard.escapeHtml``).

Everything here is static: no database rows, no network, no model load. A schema
change therefore breaks a test instead of the UI.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.api import schemas
from app.main import app

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
API_JS = FRONTEND / "js" / "api.js"
APP_JS = FRONTEND / "js" / "app.js"


@pytest.fixture(scope="module")
def openapi_schema() -> dict:
    return app.openapi()


@pytest.fixture(scope="module")
def api_js_source() -> str:
    return API_JS.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Paths and query parameters
# ---------------------------------------------------------------------------

# Every Module A path the UI calls, with the HTTP method and the query parameters
# frontend/js/api.js is able to send. Paths are written exactly as FastAPI
# registers them, including the /api prefix the router is mounted under.
MODULE_A_ENDPOINTS: dict[tuple[str, str], set[str]] = {
    ("/api/videos/{video_id}/comment-alignment/process", "post"): set(),
    ("/api/videos/{video_id}/comment-alignment/status", "get"): {"job_id", "transcript_id"},
    ("/api/videos/{video_id}/comment-alignment", "get"): {"transcript_id"},
    ("/api/videos/{video_id}/comment-alignment/matches", "get"): {
        "transcript_id",
        "run_id",
        "limit",
        "offset",
        "decision_status",
        "alignment_source",
        "spam_status",
        "sort_by",
        "sort_order",
    },
    ("/api/videos/{video_id}/comment-alignment/matches/{comment_id}", "get"): {
        "transcript_id",
        "run_id",
    },
    ("/api/videos/{video_id}/comment-alignment/runs", "get"): {
        "transcript_id",
        "limit",
        "offset",
    },
    ("/api/videos/{video_id}/comment-alignment/runs/{run_id}", "get"): {"transcript_id"},
    ("/api/videos/{video_id}/comment-alignment/cancel", "post"): set(),
    ("/api/videos/{video_id}/sentiment-timeline", "get"): {
        "transcript_id",
        "bucket_seconds",
        "bucket_count",
        "min_sample",
        "position_basis",
        "verify_currentness",
        "include_segments",
    },
    ("/api/videos/{video_id}/transcript", "get"): set(),
    ("/api/videos/{video_id}/transcript/status", "get"): set(),
    ("/api/videos/{video_id}/transcripts", "get"): set(),
}


@pytest.mark.parametrize(("path", "method"), sorted(MODULE_A_ENDPOINTS))
def test_frontend_path_is_registered(openapi_schema, path, method):
    assert path in openapi_schema["paths"], f"{path} is not a registered route"
    assert method in openapi_schema["paths"][path], f"{path} has no {method.upper()} operation"


@pytest.mark.parametrize(("path", "method"), sorted(MODULE_A_ENDPOINTS))
def test_frontend_query_parameters_still_exist(openapi_schema, path, method):
    """Every query parameter the API client can send must be accepted by the route.

    The reverse is not asserted: the backend may offer parameters the UI does not
    use yet, and adding one must not fail this suite.
    """
    operation = openapi_schema["paths"][path][method]
    declared = {
        param["name"]
        for param in operation.get("parameters", [])
        if param.get("in") == "query"
    }
    expected = MODULE_A_ENDPOINTS[(path, method)]
    assert expected <= declared, (
        f"{method.upper()} {path} no longer accepts {sorted(expected - declared)}"
    )


def test_api_js_only_targets_known_paths(api_js_source):
    """Each `${BASE}/...` template literal in api.js maps to a registered route.

    Guards against a typo or a stale path surviving in the client, which the
    browser would only reveal as a 404 at runtime.
    """
    templates = re.findall(r"\$\{BASE\}(/[^`?\s]*)", api_js_source)
    assert templates, "no API paths found in api.js; the regex or the file changed"

    # Collapse every interpolation on the client side and every path parameter on
    # the server side to the same placeholder, so the comparison is about path
    # structure rather than parameter naming.
    def collapse(path: str) -> str:
        return re.sub(r"\$\{[^}]*\}", "{}", re.sub(r"\{[^}]*\}", "{}", path))

    normalized = {collapse("/api" + template) for template in templates}
    # /api/history/{video_id} and friends come from Phase 1-2 and are already
    # covered by their own tests; this only asserts nothing is unroutable.
    known = {collapse(path) for path in app.openapi()["paths"]}
    unknown = {path for path in normalized if path not in known}
    assert not unknown, f"api.js targets paths that are not registered: {sorted(unknown)}"


# ---------------------------------------------------------------------------
# 2. Response field names
# ---------------------------------------------------------------------------

# Only the fields the UI reads, not the full model. A field added to a model must
# not fail these tests; a field renamed or removed must.
RESPONSE_FIELD_CONTRACTS: dict[str, set[str]] = {
    # The analysis_id -> video_id bridge in app.js reads video.video_id off the
    # dashboard payload. Without this field the whole alignment view is unreachable.
    "VideoInfo": {"video_id", "title"},
    "DashboardResponse": {"analysis_id", "status", "video"},
    "HistoryItem": {"video_id", "analysis_id", "title", "status"},
    # Trigger and progress.
    "CommentAlignmentProcessResponse": {
        "job_id",
        "video_id",
        "transcript_id",
        "lifecycle_status",
        "execution_stage",
        "coalesced",
        "message",
    },
    "CommentAlignmentStatusResponse": {
        "job_id",
        "video_id",
        "transcript_id",
        "lifecycle_status",
        "execution_stage",
        "result_run_id",
        "cancel_requested",
        "retry_recommended",
        "error_message",
    },
    "CommentAlignmentCancelResponse": {"job_id", "lifecycle_status", "cancel_requested", "message"},
    # Currentness strip and accounting panel.
    "CommentAlignmentOverviewResponse": {
        "video_id",
        "transcript_id",
        "transcript_version",
        "run_id",
        "currentness_status",
        "currentness_reasons",
        "result_status",
        "readiness_status",
        "semantic_status",
        "is_degraded",
        "retry_recommended",
        "total_comments",
        "eligible_comments",
        "matched_comments",
        "unmatched_comments",
        "excluded_comments",
        "failed_comments",
        "warnings",
    },
    # Matched comments list.
    "CommentAlignmentMatchesResponse": {
        "video_id",
        "transcript_id",
        "run_id",
        "currentness_status",
        "total",
        "limit",
        "offset",
        "items",
    },
    "CommentAlignmentDecisionOut": {
        "comment_id",
        "current_comment_text",
        "decision_status",
        "spam_status",
        "primary_alignment_source",
        "top_similarity_score",
        "rejection_reason",
        "accepted_matches",
    },
    "CommentAlignmentSegmentMatchOut": {
        "match_rank",
        "segment_id",
        "segment_index",
        "segment_start_seconds",
        "segment_end_seconds",
        "similarity_score",
        "alignment_source",
    },
    "CommentAlignmentRunsResponse": {"video_id", "total", "runs"},
    "CommentAlignmentRunSummaryOut": {
        "run_id",
        "transcript_id",
        "status",
        "is_degraded",
        "total_comments",
        "matched_comments",
        "created_at",
    },
    # Timeline chart.
    "SentimentTimelineResponse": {
        "video_id",
        "transcript_id",
        "timeline_mode",
        "timeline_available",
        "currentness_status",
        "currentness_reasons",
        "verification_ran",
        "min_sample",
        "timeline_end_seconds",
        "parameters",
        "buckets",
        "totals",
        "run",
        "warnings",
        "reasons",
    },
    "SentimentTimelineBucketOut": {
        "bucket_index",
        "bucket_start",
        "bucket_end",
        "n_comments",
        "counts",
        "metrics",
        "approx_start_seconds",
        "approx_end_seconds",
    },
    "SentimentTimelineCountsOut": {"positive", "negative", "neutral", "unlabeled", "n_scored"},
    "SentimentTimelineMetricsOut": {
        "low_sample",
        "percent_positive",
        "percent_negative",
        "percent_neutral",
        "net_sentiment",
    },
    "SentimentTimelineParametersOut": {"mode", "applied", "ignored", "warnings"},
    "SentimentTimelineTotalsOut": {"total_decisions", "aggregated_comments", "not_aggregated"},
    # Transcript join for the matched-comments view.
    "TranscriptDetailOut": {"video_id", "transcript", "segments"},
    "TranscriptSummaryOut": {"id", "version_number", "timestamp_available", "segment_count"},
    "TranscriptSegmentOut": {"id", "segment_index", "start_seconds", "end_seconds", "text"},
}


@pytest.mark.parametrize("model_name", sorted(RESPONSE_FIELD_CONTRACTS))
def test_response_model_keeps_the_fields_the_ui_reads(model_name):
    model = getattr(schemas, model_name)
    missing = RESPONSE_FIELD_CONTRACTS[model_name] - set(model.model_fields)
    assert not missing, f"{model_name} no longer exposes {sorted(missing)}"


def test_transcript_endpoint_cannot_select_a_transcript_by_id(openapi_schema):
    """Pins the constraint the UI works around.

    GET /transcript always returns the *selected* transcript, so the client cannot
    ask for the one a given alignment run used. api.js therefore exposes
    segmentsMatchRun() and the view must warn on a mismatch rather than joining
    segment ids across two transcripts. If this ever gains a transcript_id
    parameter, that workaround can be replaced -- so this test is meant to fail.
    """
    operation = openapi_schema["paths"]["/api/videos/{video_id}/transcript"]["get"]
    query_params = {
        param["name"] for param in operation.get("parameters", []) if param.get("in") == "query"
    }
    assert "transcript_id" not in query_params, (
        "GET /transcript now accepts transcript_id; the frontend mismatch warning in "
        "api.js (segmentsMatchRun) can be replaced with a direct fetch."
    )


def test_timeline_bucket_bounds_are_mode_dependent():
    """bucket_start/bucket_end mean seconds in timestamp mode and 0-1 otherwise.

    The chart must never label estimated_relative bounds as time, so the two mode
    strings the UI switches on are pinned here.
    """
    from app.services import sentiment_timeline_service as svc

    assert svc.TimelineMode.TIMESTAMP.value == "timestamp"
    assert svc.TimelineMode.ESTIMATED_RELATIVE.value == "estimated_relative"


# ---------------------------------------------------------------------------
# 3. Security
# ---------------------------------------------------------------------------


def test_api_client_never_writes_html(api_js_source):
    """The API client only moves data; rendering (and escaping) happens elsewhere."""
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert sink not in api_js_source, f"api.js must not use {sink}"


def test_active_video_bridge_is_exposed():
    """app.js must keep handing the active video_id to the Module A views."""
    source = APP_JS.read_text(encoding="utf-8")
    for name in ("setActiveVideo", "getActiveVideoId", "getActiveVideoTitle"):
        assert name in source, f"app.js no longer defines {name}"
    assert "dashboardData.video.video_id" in source, (
        "app.js no longer derives the active video_id from the dashboard payload"
    )
