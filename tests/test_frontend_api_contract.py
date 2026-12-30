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
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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


# Each interpolation the API client uses, mapped to the FastAPI path parameter it
# fills. There is deliberately no catch-all: an interpolation that is not listed
# here fails the test rather than being silently collapsed to a wildcard, so a new
# or renamed one has to be acknowledged.
INTERPOLATIONS = {
    "${vid(videoId)}": "{video_id}",
    "${encodeURIComponent(videoId)}": "{video_id}",
    "${encodeURIComponent(commentId)}": "{comment_id}",
    "${encodeURIComponent(runId)}": "{run_id}",
    "${analysisId}": "{analysis_id}",
}


def api_paths_in(source: str) -> set[str]:
    """Every `${BASE}/...` template in `source`, as a FastAPI path template."""
    templates = re.findall(r"\$\{BASE\}(/[^`?\s]*)", source)
    assert templates, "no API paths found; the regex or the file changed"

    normalized = set()
    for template in templates:
        for literal, parameter in INTERPOLATIONS.items():
            template = template.replace(literal, parameter)
        leftover = re.findall(r"\$\{[^}]*\}", template)
        assert not leftover, (
            f"unmapped interpolation(s) {leftover} in '{template}'; add them to "
            "INTERPOLATIONS with the path parameter they fill."
        )
        normalized.add("/api" + template)
    return normalized


def test_api_js_only_targets_known_paths(api_js_source):
    """Each `${BASE}/...` template literal in api.js maps to a registered route.

    Guards against a typo or a stale path surviving in the client, which the
    browser would only reveal as a 404 at runtime.
    """
    # /api/history/{video_id} and friends come from Phase 1-2 and are already
    # covered by their own tests; this only asserts nothing is unroutable.
    known = set(app.openapi()["paths"])
    unknown = {path for path in api_paths_in(api_js_source) if path not in known}
    assert not unknown, f"api.js targets paths that are not registered: {sorted(unknown)}"


@pytest.mark.parametrize(
    "mistyped",
    [
        "`${BASE}/videos/${vid(videoId)}/comment-alignmnt/matches`",  # dropped letter
        "`${BASE}/videos/${vid(videoId)}/sentiment_timeline`",  # underscore not hyphen
        "`${BASE}/video/${vid(videoId)}/comment-alignment`",  # singular collection
        "`${BASE}/videos/${vid(videoId)}/comment-alignment/match`",  # wrong leaf
    ],
)
def test_the_path_check_still_catches_a_mistyped_module_a_path(mistyped):
    """Proof that the comparison above is not a wildcard match.

    The original version of test_api_js_only_targets_known_paths collapsed both
    sides' parameters to the same placeholder, which failed on the Phase 1-2
    `/api/analysis/{analysis_id}/...` routes. Mapping ${analysisId} to its real
    parameter name fixed that without loosening anything -- each of these
    one-character Module A typos must still be reported as unregistered.
    """
    known = set(app.openapi()["paths"])
    assert api_paths_in(mistyped) - known, f"{mistyped} was wrongly accepted as a known path"


# ---------------------------------------------------------------------------
# 2. Response field names
# ---------------------------------------------------------------------------

# Only the fields the UI reads, not the full model. A field added to a model must
# not fail these tests; a field renamed or removed must.
RESPONSE_FIELD_CONTRACTS: dict[str, set[str]] = {
    # The analysis_id -> video_id bridge in app.js reads video.video_id off the
    # dashboard payload. Without this field the whole alignment view is unreachable.
    "VideoInfo": {"video_id", "title"},
    # ``not_spam_count`` feeds the Comments page's "Not spam" pill.
    "DashboardResponse": {"analysis_id", "status", "video", "not_spam_count"},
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


HTML_SINKS = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write")


def strip_js_comments(source: str) -> str:
    """Drop // and /* */ comments so a sink *named* in a comment is not a hit.

    Crude but sufficient here: neither file contains a string or regex literal
    holding "//" or "/*".
    """
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"^\s*//.*$", "", source, flags=re.MULTILINE)


def test_api_client_never_writes_html(api_js_source):
    """The API client only moves data; rendering (and escaping) happens elsewhere."""
    code = strip_js_comments(api_js_source)
    for sink in HTML_SINKS:
        assert sink not in code, f"api.js must not use {sink}"


def test_alignment_module_never_writes_html(alignment_js_source):
    """The alignment view renders untrusted text with textContent only.

    Video titles, transcript filenames, server messages, warnings and error
    strings all pass through this module.
    """
    code = strip_js_comments(alignment_js_source)
    for sink in HTML_SINKS:
        assert sink not in code, f"alignment.js must not use {sink}"


# ---------------------------------------------------------------------------
# 4. Alignment view wiring (Stage F2)
# ---------------------------------------------------------------------------

# Ids alignment.js reads with getElementById. A rename in index.html must break a
# test rather than silently turn a control into a no-op.
ALIGNMENT_VIEW_IDS = [
    "view-alignment",
    "alignment-empty-state",
    "alignment-content-wrap",
    "alignment-video-title",
    "alignment-video-id",
    "alignment-transcript-line",
    "alignment-message",
    "alignment-error",
    "alignment-run-btn",
    "alignment-force-btn",
    "alignment-cancel-btn",
    "alignment-refresh-btn",
    "alignment-progress",
    "alignment-progress-text",
    "alignment-progress-stage",
    "alignment-currentness",
    "alignment-timeline",
    "alignment-matches",
    "alignment-manage-transcript-btn",
    "alignment-transcript-panel",
    "alignment-close-ingest-btn",
    "alignment-ingest-status",
    "alignment-transcript-file",
    "alignment-upload-transcript-btn",
    "alignment-audio-file",
    "alignment-upload-audio-btn",
    "alignment-whisper-hint",
    "alignment-fetch-captions-btn",
]


@pytest.fixture(scope="module")
def index_html_source() -> str:
    return (FRONTEND / "index.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def alignment_js_source() -> str:
    return (FRONTEND / "js" / "alignment.js").read_text(encoding="utf-8")


@pytest.mark.parametrize("element_id", ALIGNMENT_VIEW_IDS)
def test_alignment_view_declares_the_ids_the_module_uses(index_html_source, element_id):
    assert f'id="{element_id}"' in index_html_source, (
        f"index.html no longer declares #{element_id}, which alignment.js looks up"
    )


def test_alignment_tab_is_registered(index_html_source):
    assert 'data-view="view-alignment"' in index_html_source
    assert 'id="tab-nav-alignment"' in index_html_source
    # The version is deliberately not pinned here: it is bumped every stage, and
    # test_every_asset_version_in_index_html_is_identical owns that invariant.
    assert re.search(r'<script defer src="js/alignment\.js\?v=\d+"></script>', index_html_source)


COMMENT_ALIGNMENT_PY = (
    Path(__file__).resolve().parents[1] / "app" / "api" / "comment_alignment.py"
)


def backend_lifecycle_statuses() -> set[str]:
    """Every value `lifecycle_status` can carry, derived from the backend itself.

    Deliberately source-derived rather than enum-derived. The job manager writes
    its states as bare strings -- ``lifecycle_status: str = "queued"``,
    ``entry.lifecycle_status = "running"``,
    ``entry.lifecycle_status = "cancellation_requested"`` -- so enumerating
    AlignmentLifecycleStatus alone misses the three statuses an in-flight run
    actually reports. A new literal added to the endpoint therefore fails this
    test until alignment.js handles it.
    """
    from app.models.database_models import CommentAlignmentRunStatus
    from app.services.alignment_orchestration_service import AlignmentLifecycleStatus

    source = COMMENT_ALIGNMENT_PY.read_text(encoding="utf-8")
    # Quoted literals assigned to a lifecycle_status field or keyword argument.
    literals = set(
        re.findall(r'lifecycle_status(?:\s*:\s*str)?\s*=\s*"([a-z_]+)"', source)
    )
    assert {"queued", "running", "cancellation_requested"} <= literals, (
        "the job manager no longer writes its states as bare strings; "
        f"found {sorted(literals)} -- review how alignment.js maps them"
    )
    return (
        literals
        # app/api/comment_alignment.py:1256 passes latest_run.status.value through.
        | {status.value for status in CommentAlignmentRunStatus}
        # The job manager records orch_result.lifecycle_status.value on completion.
        | {status.value for status in AlignmentLifecycleStatus}
    )


def test_every_lifecycle_status_has_a_readable_message(alignment_js_source):
    """No alignment status may reach the user as a bare enum value."""
    missing = backend_lifecycle_statuses() - _js_object_keys(
        alignment_js_source, "LIFECYCLE_MESSAGES"
    )
    assert not missing, f"alignment.js has no message for status(es) {sorted(missing)}"


def test_the_poller_follows_a_job_by_its_id(alignment_js_source):
    """Polling must ask the job manager about this job, not the DB for the latest run.

    GET /status without a job_id falls through to the persisted status of the
    latest run, which is why an in-flight job once read as finished. Only load()
    may omit it, because on entering the view there is no job id yet.
    """
    assert "fetchStatus(videoId, activeJobId)" in alignment_js_source
    assert "jobId ? { jobId } : {}" in alignment_js_source


def test_both_concurrent_outcomes_are_handled(alignment_js_source):
    """Two tabs hitting Align at once produce one of two outcomes; handle both.

    Measured against a copy of the UI fixture:
      * both requests force_reprocess=true -> one 202, the other 409 carrying the
        active job's id in its detail string (submit_or_coalesce refuses to
        coalesce when either side forces);
      * both requests plain -> two 202s, one with coalesced=true, sharing a job_id.
    """
    # 202 + coalesced=true: show the "already in progress" message, and follow the
    # job_id the response carries (which is the existing job's).
    assert "accepted.coalesced" in alignment_js_source
    assert "LIFECYCLE_MESSAGES.busy_conflict" in alignment_js_source
    assert "activeJobId = accepted.job_id" in alignment_js_source

    # 409: follow the active job. The job id must be cleared first, or the first
    # poll asks about the previous, already finished job and stops at once.
    start = alignment_js_source.index("if (err.status === 409)")
    window = alignment_js_source[start : start + 900]
    assert "activeJobId = null;" in window
    assert "startPolling(videoId);" in window
    assert "409" in _js_object_keys_numeric(alignment_js_source, "HTTP_MESSAGES")


def _js_object_keys_numeric(source: str, name: str) -> set[str]:
    match = re.search(rf"const {re.escape(name)} = \{{(.*?)\n  \}};", source, re.DOTALL)
    assert match, f"could not find the {name} object literal in alignment.js"
    return set(re.findall(r"^\s*(\d+):", match.group(1), re.MULTILINE))


def test_cancel_is_offered_from_the_process_response(alignment_js_source):
    """A warm run takes only a few seconds, so Cancel cannot wait for a poll."""
    start = alignment_js_source.index("const accepted = await PodLensApi.startCommentAlignment")
    window = alignment_js_source[start : start + 1200]
    assert "IN_FLIGHT_STATUSES.has(accepted.lifecycle_status)" in window
    assert "canCancel: true" in window


def test_every_execution_stage_has_a_label(alignment_js_source):
    from app.services.alignment_orchestration_service import AlignmentExecutionStage

    block = _js_object_keys(alignment_js_source, "STAGE_LABELS")
    missing = {stage.value for stage in AlignmentExecutionStage} - block
    assert not missing, f"alignment.js has no label for execution stage(s) {sorted(missing)}"


# Statuses that mean a run is still going. "queued", "running" and
# "cancellation_requested" are the job manager's own; "accepted"/"active" are the
# orchestrator's non-terminal members; "pending" is the persisted status of a run
# whose worker is still alive (an abandoned one reports "interrupted_pending").
EXPECTED_IN_FLIGHT = {
    "queued",
    "running",
    "cancellation_requested",
    "accepted",
    "active",
    "pending",
}


def test_the_poller_only_stays_alive_for_in_flight_statuses(alignment_js_source):
    """Treating a live status as finished is what broke manual steps 6 and 8.

    The view stopped polling on "running" -- the job manager's own state -- so the
    progress card and Cancel button vanished while the run was still going. The
    opposite error polls forever behind the user's back. Both directions are
    checked against the source-derived status list.
    """
    declared = _js_set_members(alignment_js_source, "IN_FLIGHT_STATUSES")
    assert declared == EXPECTED_IN_FLIGHT

    # Nothing finished may be treated as live ...
    finished = backend_lifecycle_statuses() - EXPECTED_IN_FLIGHT
    assert not (declared & finished)
    # ... and every live status the backend can report must be covered.
    assert EXPECTED_IN_FLIGHT <= backend_lifecycle_statuses() | {"pending"}


def _js_object_keys(source: str, name: str) -> set[str]:
    """Quoted and bare keys of a top-level `const <name> = { ... };` literal."""
    match = re.search(rf"const {re.escape(name)} = \{{(.*?)\n  \}};", source, re.DOTALL)
    assert match, f"could not find the {name} object literal in alignment.js"
    return set(re.findall(r'^\s*"?([a-z_0-9]+)"?:', match.group(1), re.MULTILINE))


def _js_set_members(source: str, name: str) -> set[str]:
    """String members of a top-level `const <name> = new Set([ ... ]);`."""
    match = re.search(rf"const {re.escape(name)} = new Set\(\[(.*?)\]\);", source, re.DOTALL)
    assert match, f"could not find the {name} set in alignment.js"
    return set(re.findall(r'"([^"]+)"', match.group(1)))


def test_alignment_module_polls_with_a_single_interval(alignment_js_source):
    """One interval at a time, and none left behind on leaving the view."""
    assert alignment_js_source.count("setInterval(") == 1, (
        "alignment.js must create its poll interval in exactly one place"
    )
    # startPolling clears before setting, so two intervals cannot coexist.
    start = alignment_js_source.index("function startPolling(")
    assert "stopPolling();" in alignment_js_source[start : start + 400]
    teardown = alignment_js_source.index("function teardown(")
    assert "stopPolling();" in alignment_js_source[teardown : teardown + 300]


# ---------------------------------------------------------------------------
# 5. Currentness strip and accounting panel (Stage F3)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def currentness_js_source() -> str:
    return (FRONTEND / "js" / "currentness.js").read_text(encoding="utf-8")


def backend_currentness_statuses() -> set[str]:
    """Every currentness status the backend can report, derived from source.

    Five come from the alignment overview, whose status literals are returned
    directly from `_compute_currentness_ro` / `currentness_prelude_ro`; the sixth
    exists only on the Phase 5 timeline endpoint.
    """
    from app.services import sentiment_timeline_service as svc

    source = COMMENT_ALIGNMENT_PY.read_text(encoding="utf-8")
    literals = set(re.findall(r'return "([a-z_]+)", reasons', source))
    assert literals == {
        "processing",
        "stale",
        "unavailable",
        "compatibility_unverified",
        "current_verified",
    }, f"the alignment currentness statuses changed: {sorted(literals)}"
    return literals | {svc.CURRENTNESS_CURRENT_UNVERIFIED}


def test_every_currentness_status_is_presented(currentness_js_source):
    missing = backend_currentness_statuses() - _js_object_keys(
        currentness_js_source, "STATUS_META"
    )
    assert not missing, f"currentness.js has no presentation for {sorted(missing)}"


def test_current_unverified_never_looks_like_all_good(currentness_js_source):
    """The whole point of keeping it: it must not be mistakable for verified.

    current_unverified means the source data was not re-checked. If it rendered
    like current_verified, a stale result would read as confirmed-good. Glyph,
    label and CSS class must all differ, so the distinction survives greyscale
    and screen readers alike.
    """
    verified = _js_meta_entry(currentness_js_source, "current_verified")
    unverified = _js_meta_entry(currentness_js_source, "current_unverified")
    for key in ("glyph", "label", "className"):
        assert verified[key] != unverified[key], (
            f"current_unverified shares its {key} with current_verified"
        )
    assert "not" in unverified["label"].lower()
    # And it must offer no action, per the F3 decision that the frontend always
    # requests the timeline with verify_currentness=true.
    assert _js_meta_action(currentness_js_source, "current_unverified") == "null"


def test_compatibility_unverified_offers_no_action(currentness_js_source):
    """Re-checking cannot resolve it; it needs the model loaded."""
    assert _js_meta_action(currentness_js_source, "compatibility_unverified") == "null"


@pytest.mark.parametrize("status", ["stale", "unavailable"])
def test_actionable_statuses_offer_plain_alignment(currentness_js_source, status):
    """stale offers incremental alignment, not a forced full re-run."""
    assert _js_meta_action(currentness_js_source, status) == '"align"'
    assert 'node("button", "cyber-btn-secondary currentness-action", "Align comments")' in (
        currentness_js_source
    )
    # currentness.js keeps the capability -- a caller that passes onAlign still
    # gets a plain-alignment button, never a forced full re-run -- but the
    # alignment view no longer passes one. A run now starts, is followed and is
    # retried by the view itself, and a second "Align comments" inside the
    # status box was a duplicate of the one in the action row.
    alignment_js = (FRONTEND / "js" / "alignment.js").read_text(encoding="utf-8")
    assert "onAlign" not in alignment_js, (
        "the alignment view is offering the status box's duplicate Align button again"
    )
    assert "trigger(false)" in alignment_js, "the view can no longer start a plain run"


def _js_meta_entry(source: str, status: str) -> dict[str, str]:
    match = re.search(rf"\n    {re.escape(status)}: \{{(.*?)\n    \}},", source, re.DOTALL)
    assert match, f"could not find the {status} entry in STATUS_META"
    body = match.group(1)
    out = {}
    for key in ("glyph", "label", "className"):
        found = re.search(rf'{key}:\s*"([^"]*)"', body)
        assert found, f"{status} has no {key}"
        out[key] = found.group(1)
    return out


def _js_meta_action(source: str, status: str) -> str:
    match = re.search(rf"\n    {re.escape(status)}: \{{(.*?)\n    \}},", source, re.DOTALL)
    assert match, f"could not find the {status} entry in STATUS_META"
    found = re.search(r"action:\s*(null|\"[a-z]+\")", match.group(1))
    assert found, f"{status} declares no action"
    return found.group(1)


def test_every_reason_code_has_prose(currentness_js_source):
    """Reason codes are shown to the user, so each must be translated.

    The two families that end in a run status are matched by prefix; everything
    else must be an exact key. An unrecognised code falls through to its raw
    text rather than being dropped, which is asserted separately.
    """
    sources = [
        COMMENT_ALIGNMENT_PY,
        Path(__file__).resolve().parents[1] / "app" / "services" / "sentiment_timeline_service.py",
    ]
    codes = set()
    for path in sources:
        text = path.read_text(encoding="utf-8")
        codes |= set(re.findall(r'reasons\.append\("([a-z_0-9]+)"\)', text))
        codes |= set(re.findall(r'extra_reasons\.append\("([a-z_0-9]+)"\)', text))
    # Emitted via an f-string, so not matched by the literal patterns above.
    assert 'reasons.append(f"latest_attempt_' in COMMENT_ALIGNMENT_PY.read_text(encoding="utf-8")
    assert 'reasons.append(f"newer_attempt_' in COMMENT_ALIGNMENT_PY.read_text(encoding="utf-8")

    from app.services import sentiment_timeline_service as svc

    codes.add(svc.REASON_NOT_VERIFIED)
    assert len(codes) >= 9, f"reason-code extraction looks broken: {sorted(codes)}"

    labelled = _js_object_keys(currentness_js_source, "REASON_LABELS")
    assert not (codes - labelled), f"currentness.js has no prose for {sorted(codes - labelled)}"

    for prefix in ("latest_attempt_", "newer_attempt_"):
        assert f'["{prefix}"' in currentness_js_source, f"no prefix handler for {prefix}"
    # Unknown codes are surfaced verbatim, not swallowed.
    assert "return code;" in currentness_js_source


def test_currentness_module_never_writes_html(currentness_js_source):
    code = strip_js_comments(currentness_js_source)
    for sink in HTML_SINKS:
        assert sink not in code, f"currentness.js must not use {sink}"


def test_accounting_identity_holds_for_the_overview_model():
    """The rendered identity must be one the real runs actually satisfy.

    Measured on all four fixture runs at the shipped defaults, these all held:
        matched + unmatched + excluded + failed == total
        eligible + excluded + failed           == total
        matched + unmatched                    == eligible
    currentness.js checks the first, because it partitions every comment into the
    four outcome buckets the panel displays. This test only pins that all five
    fields it needs exist on the response model -- the empirical check is
    recorded in the module comment and in the F3 report.
    """
    from app.api import schemas

    fields = set(schemas.CommentAlignmentOverviewResponse.model_fields)
    required = {
        "total_comments",
        "matched_comments",
        "unmatched_comments",
        "excluded_comments",
        "failed_comments",
    }
    assert required <= fields, f"overview lost {sorted(required - fields)}"


def test_accounting_panel_is_hidden_without_a_run(currentness_js_source):
    """Zeros would read as "nothing matched" instead of "nothing was analysed"."""
    start = currentness_js_source.index("function renderAccounting(")
    window = currentness_js_source[start : start + 400]
    assert "overview.run_id == null" in window
    assert "return;" in window


@pytest.mark.parametrize(
    "element_id", ["alignment-currentness", "alignment-accounting"]
)
def test_f3_containers_exist(index_html_source, element_id):
    assert f'id="{element_id}"' in index_html_source


def test_currentness_script_is_loaded_before_alignment(index_html_source):
    assert re.search(r'<script defer src="js/currentness\.js\?v=\d+"></script>', index_html_source)
    assert index_html_source.index("js/currentness.js") < index_html_source.index(
        "js/alignment.js"
    )


# ---------------------------------------------------------------------------
# 6. Sentiment timeline chart (Stage F4)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def timeline_js_source() -> str:
    return (FRONTEND / "js" / "timeline.js").read_text(encoding="utf-8")


def test_timeline_module_never_writes_html(timeline_js_source):
    code = strip_js_comments(timeline_js_source)
    for sink in HTML_SINKS:
        assert sink not in code, f"timeline.js must not use {sink}"
    # SVG must be built in the SVG namespace, or the elements render as unknown
    # HTML and the chart silently collapses.
    assert "createElementNS" in code
    assert 'const SVG_NS = "http://www.w3.org/2000/svg"' in timeline_js_source


def test_timeline_is_always_requested_verified(timeline_js_source):
    """The frontend never displays an unverified timeline.

    That is what lets the currentness strip report a single status from the
    overview alone, with no Verify-now action anywhere.
    """
    assert "verifyCurrentness: true" in timeline_js_source
    assert "verifyCurrentness: false" not in timeline_js_source


def test_timeline_mode_strings_match_the_service(timeline_js_source):
    from app.services import sentiment_timeline_service as svc

    assert f'const MODE_TIMESTAMP = "{svc.TimelineMode.TIMESTAMP.value}"' in timeline_js_source
    assert (
        f'const MODE_ESTIMATED = "{svc.TimelineMode.ESTIMATED_RELATIVE.value}"'
        in timeline_js_source
    )


def test_stack_order_and_legend_are_fixed(timeline_js_source):
    """positive / neutral / negative, bottom to top, always in that order."""
    keys = re.findall(r'\{ key: "(\w+)", label: "[^"]+", className: "[^"]+" \}', timeline_js_source)
    # "unlabeled" is stacked above the three so the bar height still equals
    # n_comments; it is not part of the required order.
    assert keys[:3] == ["positive", "neutral", "negative"], keys


def test_estimated_mode_never_mentions_seconds(timeline_js_source):
    """No seconds on the axis, in a tooltip, or in the table for estimated mode.

    formatMinutesSeconds is the only function that renders seconds, and every
    call site must be guarded by a timestamp-mode check.
    """
    for match in re.finditer(r"formatMinutesSeconds\(", timeline_js_source):
        line_start = timeline_js_source.rfind("\n", 0, match.start())
        context = timeline_js_source[max(0, line_start - 260) : match.end()]
        assert (
            "MODE_TIMESTAMP" in context or "function formatMinutesSeconds" in context
        ), f"unguarded formatMinutesSeconds call near offset {match.start()}"
    # The axis title itself is switched on the mode, never a fixed string.
    assert '"Time (minutes)" : "Episode progress (%)"' in timeline_js_source


def test_estimated_mode_is_captioned_and_hatched(timeline_js_source):
    assert "Estimated from transcript position, not real time" in timeline_js_source
    assert 'id: "tl-hatch"' in timeline_js_source
    assert 'fill: "url(#tl-hatch)"' in timeline_js_source
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    hatch_rule = re.search(r"\.tl-bar-hatch\s*\{([^}]*)\}", css)
    assert hatch_rule is not None
    assert "fill:" not in hatch_rule.group(1), (
        ".tl-bar-hatch CSS must not override fill='url(#tl-hatch)'"
    )


def test_low_sample_buckets_are_marked_not_just_faded(timeline_js_source):
    """Opacity alone is not a marker; there is an outline and a glyph too."""
    assert "tl-low-outline" in timeline_js_source
    assert "tl-low-marker" in timeline_js_source
    assert "Percentages hidden: fewer than" in timeline_js_source
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    assert ".tl-low-sample .tl-bar" in css
    assert ".tl-low-outline" in css


def test_net_sentiment_is_reported_for_unmasked_buckets_only(timeline_js_source):
    """A masked bucket says so; it never shows a score the server withheld.

    Nothing is drawn above a bar any more -- the chart is a shape, not a field
    of little numbers -- so the score lives in the blue label that hover, tap
    and keyboard focus all write. The low-sample branch of that sentence must
    say "hidden" rather than print a null.
    """
    start = timeline_js_source.index("function describeForLabel(")
    window = timeline_js_source[start : start + 1200]
    assert "m.low_sample" in window
    assert "sentiment hidden, fewer than" in window
    low, scored = window.index("sentiment hidden"), window.index("formatNetSentiment(m.net_sentiment)")
    assert low < scored, "the masked case must be the one that wins"
    # And nothing is painted above the bars.
    assert "tl-net-label" not in timeline_js_source


def test_unavailable_timeline_renders_no_chart(timeline_js_source):
    start = timeline_js_source.index("if (!timeline.timeline_available)")
    marker = "return; // no chart element at all"
    end = timeline_js_source.index(marker, start) + len(marker)
    window = timeline_js_source[start:end]
    assert "tl-empty" in window
    assert "tl-empty-title" in window
    # The branch returns before any chart is built, so the DOM gets no <svg> and
    # no table -- an absent chart, not an empty one.
    assert "buildChart" not in window
    assert "buildTable" not in window
    assert "svgNode" not in window


def test_parameter_warnings_are_surfaced(timeline_js_source):
    assert "timeline.parameters && timeline.parameters.warnings" in timeline_js_source
    assert "tl-chip" in timeline_js_source


def test_controls_match_the_backend_bounds(timeline_js_source):
    """Every offered value must be inside the endpoint's Query bounds.

    bucket_seconds 5-1800, bucket_count 1-200, min_sample 1-100, and the server
    defaults are reproduced so a first load matches the Stage 4 reference data.
    """
    seconds = [int(v) for v in re.search(
        r"BUCKET_SECONDS_CHOICES = \[([^\]]+)\]", timeline_js_source
    ).group(1).split(",")]
    counts = [int(v) for v in re.search(
        r"BUCKET_COUNT_CHOICES = \[([^\]]+)\]", timeline_js_source
    ).group(1).split(",")]
    samples = [int(v) for v in re.search(
        r"MIN_SAMPLE_CHOICES = \[([^\]]+)\]", timeline_js_source
    ).group(1).split(",")]

    assert all(5 <= v <= 1800 for v in seconds), seconds
    assert all(1 <= v <= 200 for v in counts), counts
    assert all(1 <= v <= 100 for v in samples), samples

    from app.config import Settings

    settings = Settings(_env_file=None)
    assert int(settings.sentiment_timeline_default_bucket_seconds) in seconds
    assert settings.sentiment_timeline_default_bucket_count in counts
    assert settings.sentiment_timeline_min_sample in samples
    assert (
        f"bucketSeconds: {int(settings.sentiment_timeline_default_bucket_seconds)}"
        in timeline_js_source
    )
    assert f"bucketCount: {settings.sentiment_timeline_default_bucket_count}" in timeline_js_source
    assert f"minSample: {settings.sentiment_timeline_min_sample}" in timeline_js_source


def test_only_the_mode_appropriate_control_is_offered(timeline_js_source):
    start = timeline_js_source.index("function buildControls(")
    window = timeline_js_source[start : start + 1600]
    assert "if (mode === MODE_TIMESTAMP)" in window
    assert "BUCKET_SECONDS_CHOICES" in window and "BUCKET_COUNT_CHOICES" in window


def test_only_the_mode_appropriate_bucket_parameter_is_sent(timeline_js_source):
    """Sending both would put an "ignored parameter" chip on every chart.

    Measured against the fixture: requesting bucket_seconds and bucket_count
    together makes the server echo one under parameters.ignored with a warning,
    for all four videos -- burying the chips that matter (a widened bucket width,
    the estimated-mode clamp). The mode is unknown until the first response, so
    the first request sends neither and takes the server defaults.
    """
    start = timeline_js_source.index("const knownMode = timeline ? timeline.timeline_mode : null;")
    window = timeline_js_source[start : start + 320]
    assert "if (knownMode === MODE_TIMESTAMP) request.bucketSeconds" in window
    assert "else if (knownMode === MODE_ESTIMATED) request.bucketCount" in window
    # Neither may be set unconditionally on the request object.
    build = timeline_js_source[
        timeline_js_source.index("const request = {") : start
    ]
    assert "bucketSeconds" not in build and "bucketCount" not in build


def test_table_view_is_accessible(timeline_js_source):
    """The table is the screen-reader and viva path, so it needs real semantics."""
    assert 'th.setAttribute("scope", "col")' in timeline_js_source
    assert 'th.setAttribute("scope", "row")' in timeline_js_source
    assert "tl-table-caption" in timeline_js_source
    assert 'aria-pressed' in timeline_js_source


def test_bucket_click_stores_segment_ids_for_f5(timeline_js_source):
    assert "function getSelection()" in timeline_js_source
    assert "segmentIds: selectedSegmentIds.slice()" in timeline_js_source
    assert "tl-selected" in timeline_js_source
    # Clicking must not filter anything yet.
    assert "getCommentAlignmentMatches" not in timeline_js_source


def test_timeline_refreshes_after_a_terminal_alignment_status():
    """Point 10: a finished run must not leave the previous timeline on screen."""
    source = (FRONTEND / "js" / "alignment.js").read_text(encoding="utf-8")
    assert "PodLensTimeline.refresh(viewVideoId, overview)" in source
    # The terminal branch of applyStatus refreshes the overview, which renders the
    # strip, the accounting panel and the timeline together.
    start = source.index("if (!IN_FLIGHT_STATUSES.has(lifecycle))")
    # The overview request may already be in flight (load() starts it with every
    # other read), so the terminal branch passes that promise down rather than
    # issuing a second request -- but it must still refresh the overview here.
    assert "refreshOverview(viewVideoId, startedOverview)" in source[start : start + 1400]
    assert "PodLensTimeline.reset()" in source


def test_timeline_script_is_loaded(index_html_source):
    assert re.search(r'<script defer src="js/timeline\.js\?v=\d+"></script>', index_html_source)
    assert index_html_source.index("js/timeline.js") < index_html_source.index("js/alignment.js")


def test_timeline_response_fields_the_chart_reads():
    """Fields beyond the F1 contract that the chart depends on."""
    from app.api import schemas

    bucket = set(schemas.SentimentTimelineBucketOut.model_fields)
    assert {"segment_ids", "reply_count", "like_sum"} <= bucket
    metrics = set(schemas.SentimentTimelineMetricsOut.model_fields)
    assert "mean_sentiment_confidence" in metrics
    counts = set(schemas.SentimentTimelineCountsOut.model_fields)
    assert {"unlabeled", "n_total"} <= counts


# --- Pure-function checks executed under node, when node is available --------

NODE_FORMAT_CHECK = r"""
const fs = require("fs");
class N {
  constructor(tag){ this.tag=tag; this.className=""; this._t=""; this.childNodes=[]; }
  set textContent(v){ this._t = String(v); this.childNodes=[]; }
  get textContent(){ return this._t + this.childNodes.map(c=>c.textContent).join(""); }
  appendChild(c){ this.childNodes.push(c); this._t=""; return c; }
  removeChild(c){ this.childNodes = this.childNodes.filter(x=>x!==c); }
  get firstChild(){ return this.childNodes[0] || null; }
  setAttribute(){} addEventListener(){}
}
global.document = {
  createElement: (t) => new N(t),
  createElementNS: (ns, t) => new N(t),
  getElementById: () => null,
};
eval(fs.readFileSync(process.argv[2], "utf8") + "\n;global.T = PodLensTimeline;");

const eq = (actual, expected, what) => {
  if (String(actual) !== String(expected)) {
    console.log(`FAIL ${what}: got ${JSON.stringify(actual)} want ${JSON.stringify(expected)}`);
    process.exitCode = 1;
  }
};

// m:ss, timestamp mode only
eq(T.formatMinutesSeconds(0), "0:00", "0s");
eq(T.formatMinutesSeconds(60), "1:00", "60s");
eq(T.formatMinutesSeconds(125), "2:05", "125s");
eq(T.formatMinutesSeconds(2820), "47:00", "2820s");

// 0-1 fraction -> percent, estimated mode only
eq(T.formatProgressPercent(0), "0%", "0.0");
eq(T.formatProgressPercent(0.05), "5%", "0.05");
eq(T.formatProgressPercent(0.7), "70%", "0.7");
eq(T.formatProgressPercent(0.125), "12.5%", "0.125");
// Float noise from the server: bucket_start arrives as 0.7000000000000001.
eq(T.formatProgressPercent(0.7000000000000001), "70%", "float noise");
eq(T.formatProgressPercent(1), "100%", "1.0");

// axis ticks and ranges switch units by mode
const tsB = { bucket_start: 60, bucket_end: 120 };
const esB = { bucket_start: 0.7, bucket_end: 0.75 };
eq(T.formatBucketStart(tsB, "timestamp"), "1:00", "ts tick");
eq(T.formatBucketStart(esB, "estimated_relative"), "70%", "est tick");
eq(T.formatBucketRange(tsB, "timestamp"), "1:00–2:00", "ts range");
eq(T.formatBucketRange(esB, "estimated_relative"), "70%–75% of the episode", "est range");

// signed net sentiment
eq(T.formatNetSentiment(0.75), "+0.75", "net +");
eq(T.formatNetSentiment(1), "+1.00", "net +1");
eq(T.formatNetSentiment(-0.4), "−0.40", "net -");
eq(T.formatNetSentiment(0), "0.00", "net 0");
eq(T.formatNetSentiment(null), "", "net null");

// Stage 4 reference bucket: rKpltaOMFdc bucket 0 -> 8 comments, 6 pos / 2 neu, +0.75
const ref = {
  bucket_index: 0, bucket_start: 0.0, bucket_end: 0.05, n_comments: 8,
  counts: { positive: 6, negative: 0, neutral: 2, unlabeled: 0, n_scored: 8, n_total: 8 },
  metrics: { low_sample: false, percent_positive: 75, percent_negative: 0,
             percent_neutral: 25, net_sentiment: 0.75 },
  reply_count: 1, like_sum: 1,
};
const desc = T.describeBucket(ref, "estimated_relative", 3);
if (!desc.includes("0%–5% of the episode")) { console.log("FAIL desc range: " + desc); process.exitCode = 1; }
if (!desc.includes("8 comments")) { console.log("FAIL desc count"); process.exitCode = 1; }
if (!desc.includes("positive 6 · neutral 2 · negative 0")) { console.log("FAIL desc counts"); process.exitCode = 1; }
if (!desc.includes("net sentiment +0.75")) { console.log("FAIL desc net"); process.exitCode = 1; }
if (/\d+:\d\d/.test(desc)) { console.log("FAIL: estimated tooltip contains a m:ss time: " + desc); process.exitCode = 1; }

// low-sample tooltip hides percentages and says why
const low = { bucket_index: 1, bucket_start: 0.05, bucket_end: 0.1, n_comments: 1,
  counts: { positive: 0, negative: 0, neutral: 1, unlabeled: 0, n_scored: 1, n_total: 1 },
  metrics: { low_sample: true, percent_positive: null, percent_negative: null,
             percent_neutral: null, net_sentiment: null }, reply_count: 0, like_sum: 0 };
const lowDesc = T.describeBucket(low, "estimated_relative", 3);
if (!lowDesc.includes("Percentages hidden: fewer than 3 comments")) { console.log("FAIL low msg"); process.exitCode = 1; }
if (lowDesc.includes("net sentiment")) { console.log("FAIL low shows net"); process.exitCode = 1; }
// The progress RANGE legitimately contains "%", so check for the withheld
// percentage METRICS line instead of for the character.
if (/positive \d+(\.\d+)?%/.test(lowDesc)) { console.log("FAIL low shows percentages: " + lowDesc); process.exitCode = 1; }
// ...and the unmasked bucket does show them.
if (!/positive 75\.0% · neutral 25\.0% · negative 0\.0%/.test(desc)) { console.log("FAIL desc percentages: " + desc); process.exitCode = 1; }

// y ticks always span 0..max and include the max
eq(T.yTicks(18).join(","), "0,5,10,15,18", "yTicks 18");
eq(T.yTicks(1).join(","), "0,1", "yTicks 1");

if (!process.exitCode) console.log("all formatting checks passed");
"""


def test_timeline_formatting_under_node(tmp_path):
    """Run the chart's pure formatters for real, if node is already on PATH.

    These are the functions that keep seconds out of estimated mode and keep the
    axis honest, so exercising them beats grepping for them. No runner is
    installed; the test skips when node is absent.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH; no JavaScript execution available")
    script = tmp_path / "format_check.js"
    script.write_text(NODE_FORMAT_CHECK, encoding="utf-8")
    result = subprocess.run(
        [node, str(script), str(FRONTEND / "js" / "timeline.js")],
        capture_output=True,
        text=True,
        # The checks print "·" and "–"; without this, Windows decodes the pipe as
        # cp1252 and the reader thread dies on the first non-ASCII byte.
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, f"formatting checks failed:\n{result.stdout}\n{result.stderr}"
    assert "all formatting checks passed" in result.stdout


# ---------------------------------------------------------------------------
# 7. Transcript spine and matched comments (Stage F5)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def matches_js_source() -> str:
    return (FRONTEND / "js" / "matches.js").read_text(encoding="utf-8")


def test_matches_module_never_writes_html(matches_js_source):
    """Transcript text, comment text, author names, evidence and topic labels."""
    code = strip_js_comments(matches_js_source)
    for sink in HTML_SINKS:
        assert sink not in code, f"matches.js must not use {sink}"


def test_matches_reads_only_fields_the_api_returns():
    """Every decision / match / transcript field the spine renders."""
    from app.api import schemas

    decision = set(schemas.CommentAlignmentDecisionOut.model_fields)
    assert {
        "comment_id",
        "current_comment_text",
        "current_text_note",
        "decision_status",
        "spam_status",
        "semantic_eligible",
        "timestamp_eligible",
        "primary_alignment_source",
        "top_similarity_score",
        "rejection_reason",
        "accepted_matches",
        "warnings",
    } <= decision

    match = set(schemas.CommentAlignmentSegmentMatchOut.model_fields)
    assert {
        "match_rank",
        "segment_id",
        "segment_index",
        "segment_start_seconds",
        "segment_end_seconds",
        "similarity_score",
        "alignment_source",
        "supporting_evidence",
        "explicit_timestamp_seconds",
        "timestamp_resolution_type",
        "discussion_relation",
        "topics",
        "warnings",
    } <= match

    topic = set(schemas.CommentAlignmentTopicRefOut.model_fields)
    assert {"topic_index", "label", "keywords"} <= topic

    segment = set(schemas.TranscriptSegmentOut.model_fields)
    assert {"id", "segment_index", "start_seconds", "end_seconds", "text"} <= segment

    summary = set(schemas.TranscriptSummaryOut.model_fields)
    assert {"id", "version_number", "segment_count", "timestamp_available"} <= summary


def test_sentiment_is_joined_from_the_phase_1_2_comments_endpoint():
    """CommentAlignmentDecisionOut has no sentiment; CommentOut does.

    CommentOut.id and CommentAlignmentDecisionOut.comment_id are both the Comment
    primary key, so the two join client-side with no backend change. Verified live
    against the UI fixture: all 52 matched comments of RR2bORcvzKs resolve to a
    sentiment row.
    """
    from app.api import schemas

    comment = set(schemas.CommentOut.model_fields)
    assert "id" in comment, "CommentOut.id is the join key for sentiment badges"
    assert "sentiment_label" in comment, (
        "the Phase 1-2 comments endpoint no longer returns sentiment_label; the "
        "matched-comment badges have no source and must be removed"
    )
    assert "comment_id" in schemas.CommentAlignmentDecisionOut.model_fields
    source = (FRONTEND / "js" / "matches.js").read_text(encoding="utf-8")
    assert "PodLensApi.getComments(analysisId" in source
    assert "map.set(item.id, item.sentiment_label)" in source


def test_transcript_version_mismatch_is_warned_not_joined(matches_js_source):
    """Joining segment ids across two transcripts would silently misplace comments."""
    assert "PodLensApi.segmentsMatchRun(detail, overview.transcript_id)" in matches_js_source
    start = matches_js_source.index("if (!PodLensApi.segmentsMatchRun(")
    marker = "        draw();\n        return;\n      }"
    window = matches_js_source[start : matches_js_source.index(marker, start) + len(marker)]
    assert "versionWarning =" in window
    assert "transcript = null;" in window
    # No grouping and no decision fetch is attempted in the mismatch branch.
    assert "groupByRank1Segment" not in window
    assert "fetchAllDecisions" not in window
    # ...and the render path stops before the spine is built.
    draw_start = matches_js_source.index("if (versionWarning) {")
    assert "return;" in matches_js_source[draw_start : draw_start + 400]


def test_decisions_are_paged_at_the_endpoint_maximum(matches_js_source):
    """The client's page size must be exactly the endpoint's maximum.

    Asking for less means extra round-trips; asking for more is a 422. The
    maximum is read from the live OpenAPI schema rather than hard-coded, so the
    two can only ever drift if the client stops matching the server.
    """
    operation = app.openapi()["paths"][
        "/api/videos/{video_id}/comment-alignment/matches"
    ]["get"]
    limit = next(p for p in operation["parameters"] if p["name"] == "limit")
    server_max = limit["schema"]["maximum"]
    assert server_max == 500, "the matches page limit changed"
    assert f"const PAGE_LIMIT = {server_max};" in matches_js_source, (
        f"matches.js PAGE_LIMIT must equal the endpoint maximum ({server_max})"
    )


def test_estimated_mode_segments_never_show_seconds(matches_js_source):
    """An untimestamped transcript has no clock, so the spine must show none."""
    start = matches_js_source.index("function segmentTimingLabel(")
    window = matches_js_source[start : start + 700]
    assert "if (timestamped) {" in window
    assert "formatMinutesSeconds" in window
    # The non-timestamped branch is after the early return and uses no seconds.
    tail = window[window.index("const pct =") :]
    assert "formatMinutesSeconds" not in tail
    assert "by segment order" in tail


def test_segments_without_matches_stay_reachable(matches_js_source):
    """A stretch nobody replied to is still there, one click away.

    "With comments" is the default view, so those rows start hidden; they are
    built into the document all the same, and "Full transcript" shows them
    without another request. The marker class is never display:none, so the
    toggle is the only thing that decides.
    """
    assert "mx-segment-empty" in matches_js_source
    assert '"no comments"' in matches_js_source
    assert '"Full transcript"' in matches_js_source
    assert "const quiet = !showAll && !(bySegment.get(segment.id) || []).length;" in matches_js_source
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    assert ".mx-segment-empty" in css
    block = css[css.index(".mx-segment-empty") : css.index(".mx-segment-empty") + 160]
    assert "display: none" not in block


def test_comment_chip_shows_the_required_facts(matches_js_source):
    assert "sentimentBadgeClass" in matches_js_source
    assert 'decision.primary_alignment_source === "explicit_timestamp"' in matches_js_source
    assert "mx-timestamp-marker" in matches_js_source
    # How strongly the comment matched: a meter plus the run's own score, which
    # formatScore renders. A comment the commenter timestamped has no
    # similarity to show, so it says so in words instead of drawing a bar.
    assert "matchMeter(decision.top_similarity_score)" in matches_js_source
    assert 'node("span", "mx-score", formatScore(score))' in matches_js_source
    assert '"Mentioned this time"' in matches_js_source
    # A long comment is still openable in place, but the affordance is now the
    # Overview's own "See more": the chip is built by the shared card builder
    # rather than by a second, slightly different truncation of its own.
    assert "PodLensDashboard.commentCard(" in matches_js_source
    dashboard_js = (FRONTEND / "js" / "dashboard.js").read_text(encoding="utf-8")
    assert '"important-more", "See more"' in dashboard_js


def test_detail_panel_uses_the_single_match_endpoint(matches_js_source):
    assert "PodLensApi.getCommentAlignmentMatch(videoId, commentId)" in matches_js_source
    for field in ("supporting_evidence", "topics", "warnings", "accepted_matches"):
        assert field in matches_js_source, f"detail panel does not render {field}"


def test_bucket_filter_is_wired_both_ways(matches_js_source, timeline_js_source):
    # Timeline notifies on every selection change, including clearing.
    assert "PodLensMatches.onTimelineSelectionChanged()" in timeline_js_source
    assert "function clearSelection()" in timeline_js_source
    assert "rangeLabel: selectedRangeLabel" in timeline_js_source
    # Matches reads the selection and offers a visible clear control.
    assert "PodLensTimeline.getSelection()" in matches_js_source
    assert "Filtered to ${appliedFilter.rangeLabel}" in matches_js_source
    assert "PodLensTimeline.clearSelection()" in matches_js_source


def test_filtering_redraws_from_loaded_data_only(matches_js_source):
    """A filter change re-pages the spine; it never asks the server again.

    The spine is built six moments at a time now, so changing the view starts
    again from the first page rather than toggling `hidden` on 206 rows that
    were all built up front. Everything it needs is already in memory.
    """
    start = matches_js_source.index("function applyFilter()")
    window = matches_js_source[start : start + 700]
    assert "renderMoments()" in window
    for sink in ("fetch(", "PodLensApi."):
        assert sink not in matches_js_source[start : matches_js_source.index("function onTimelineSelectionChanged")]
    # The page itself is cut from data already loaded, not re-requested.
    build = matches_js_source[
        matches_js_source.index("function showNextMoments(") : matches_js_source.index(
            "function updateMomentsFooter("
        )
    ]
    assert "queue.slice(built, built + MOMENTS_PAGE)" in build
    assert "PodLensApi." not in build


def test_nothing_is_refetched_on_every_poll(matches_js_source):
    """refresh() runs on each poll tick; it must no-op when nothing changed."""
    start = matches_js_source.index("async function refresh(")
    window = matches_js_source[start : start + 700]
    assert "if (loadedRunId === overview.run_id" in window
    assert "return; // same run, already built: leave the DOM alone" in window


def test_matches_resets_on_video_switch(matches_js_source):
    assert "if (nextVideoId !== videoId) reset();" in matches_js_source
    alignment = (FRONTEND / "js" / "alignment.js").read_text(encoding="utf-8")
    assert "PodLensMatches.reset()" in alignment
    assert "PodLensMatches.refresh(viewVideoId, overview)" in alignment


def test_matches_script_is_loaded_after_the_timeline(index_html_source):
    assert re.search(r'<script defer src="js/matches\.js\?v=\d+"></script>', index_html_source)
    assert index_html_source.index("js/matches.js") < index_html_source.index("js/alignment.js")


NODE_MATCHES_CHECK = r"""
const fs = require("fs");
class N {
  constructor(tag){ this.tag=tag; this.className=""; this._t=""; this.childNodes=[]; this.hidden=false; }
  set textContent(v){ this._t = String(v); this.childNodes=[]; }
  get textContent(){ return this._t + this.childNodes.map(c=>c.textContent).join(""); }
  appendChild(c){ this.childNodes.push(c); this._t=""; return c; }
  removeChild(c){ this.childNodes = this.childNodes.filter(x=>x!==c); }
  get firstChild(){ return this.childNodes[0] || null; }
  setAttribute(){} addEventListener(){} querySelector(){ return null; }
}
global.document = { createElement: (t) => new N(t), getElementById: () => null };
eval(fs.readFileSync(process.argv[2], "utf8") + "\n;global.M = PodLensMatches;");

const eq = (a, b, what) => {
  if (String(a) !== String(b)) { console.log(`FAIL ${what}: got ${JSON.stringify(a)} want ${JSON.stringify(b)}`); process.exitCode = 1; }
};

// --- grouping by the RANK-1 match only ---
const d = (id, matches, status, score) => ({
  comment_id: id, decision_status: status || "matched_semantic",
  top_similarity_score: score === undefined ? 0.5 : score,
  accepted_matches: matches, current_comment_text: "x", primary_alignment_source: "semantic",
});
const m = (rank, segId) => ({ match_rank: rank, segment_id: segId, segment_index: segId });

// A comment matched to three segments counts once, under its rank-1 segment.
const multi = d(1, [m(2, 20), m(1, 10), m(3, 30)]);
const g = M.groupByRank1Segment([multi]);
eq(g.size, 1, "multi-match groups once");
eq(g.has(10), true, "grouped under rank-1 segment 10");
eq(g.has(20), false, "not grouped under rank 2");
eq(g.has(30), false, "not grouped under rank 3");

// No accepted match -> not grouped at all.
eq(M.groupByRank1Segment([d(2, [], "unmatched")]).size, 0, "unmatched not grouped");
// Accepted matches present but none at rank 1 -> defensively not grouped.
eq(M.groupByRank1Segment([d(3, [m(2, 40)])]).size, 0, "no rank-1 means no group");
eq(M.rank1Match(d(4, [m(1, 7)])).segment_id, 7, "rank1Match picks rank 1");
eq(M.rank1Match(d(5, [])), null, "rank1Match of none");

// Several comments on one segment, strongest similarity first.
const same = M.groupByRank1Segment([
  d(10, [m(1, 99)], "matched_semantic", 0.41),
  d(11, [m(1, 99)], "matched_semantic", 0.88),
  d(12, [m(1, 99)], "matched_semantic", 0.63),
]);
eq(same.get(99).map(x => x.comment_id).join(","), "11,12,10", "sorted by similarity desc");

// --- tally: what is shown vs not shown ---
const t = M.tallyDecisions([
  d(1, [m(1, 1)]), d(2, [m(1, 2)]),
  d(3, [], "unmatched"), d(4, [], "unmatched"), d(5, [], "unmatched"),
  d(6, [], "excluded"), d(7, [], "failed"), d(8, [], "unresolved_conflict"),
]);
eq(t.total, 8, "tally total"); eq(t.matched, 2, "tally matched");
eq(t.unmatched, 3, "tally unmatched"); eq(t.excluded, 1, "tally excluded");
eq(t.failed, 1, "tally failed"); eq(t.other, 1, "tally other");

// --- timing labels per mode ---
const seg = { id: 5, segment_index: 141, start_seconds: 3725, end_seconds: 3780, text: "t" };
eq(M.segmentTimingLabel(seg, 141, 206, true), "62:05–63:00", "timestamp label");
const est = M.segmentTimingLabel(seg, 141, 206, false);
eq(est, "Segment 142 of 206 · 69% through the transcript (by segment order)", "estimated label");
if (/\d+:\d\d/.test(est)) { console.log("FAIL: estimated segment label contains m:ss: " + est); process.exitCode = 1; }
eq(M.segmentTimingLabel({start_seconds: 0, end_seconds: 60}, 0, 8, true), "0:00–1:00", "first segment");
eq(M.segmentTimingLabel({}, 7, 8, false), "Segment 8 of 8 · 100% through the transcript (by segment order)", "last segment");

// --- misc formatting ---
eq(M.formatScore(0.4123456), "0.412", "score");
eq(M.formatScore(null), "—", "score null");
eq(M.truncate("abcdefghij", 5), "abcde…", "truncate");
eq(M.truncate("abc", 5), "abc", "no truncate");
eq(M.sentimentBadgeClass("positive"), "terminal-badge badge-positive", "badge positive");
eq(M.sentimentBadgeClass(null), "terminal-badge badge-neutral", "badge missing");

if (!process.exitCode) console.log("all matches checks passed");
"""


def test_matches_grouping_under_node(tmp_path):
    """Exercise the rank-1 grouping and the timing labels for real, under node."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH; no JavaScript execution available")
    script = tmp_path / "matches_check.js"
    script.write_text(NODE_MATCHES_CHECK, encoding="utf-8")
    result = subprocess.run(
        [node, str(script), str(FRONTEND / "js" / "matches.js")],
        capture_output=True,
        text=True,
        # The checks print "·" and "–"; without this, Windows decodes the pipe as
        # cp1252 and the reader thread dies on the first non-ASCII byte.
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, f"matches checks failed:\n{result.stdout}\n{result.stderr}"
    assert "all matches checks passed" in result.stdout


# ---------------------------------------------------------------------------
# 8. Frontend file encoding
# ---------------------------------------------------------------------------

# Sequences that appear when UTF-8 bytes are read as cp1252 and written back as
# UTF-8 -- which is exactly what a careless PowerShell
# `Get-Content -Raw | Set-Content -Encoding utf8` round-trip does on Windows. The
# result is valid UTF-8, so nothing errors: the UI just renders "Â·" where a
# middle dot belongs. These glyphs are load-bearing here (the currentness strip's
# ✓ ! ⟳ ∅, the chart's ranges, the timestamp marker), so this is worth a test.
MOJIBAKE_SEQUENCES = ("Â·", "â€“", "â€”", "â€¦", "â€™", "âœ", "âŸ", "âˆ", "âš", "â±")


def frontend_text_files() -> list[Path]:
    return sorted(
        list((FRONTEND / "js").glob("*.js"))
        + list((FRONTEND / "css").glob("*.css"))
        + list(FRONTEND.glob("*.html"))
        + list(FRONTEND.glob("*.svg"))  # favicon.svg is hand-written text too
    )


@pytest.mark.parametrize("path", frontend_text_files(), ids=lambda p: p.name)
def test_frontend_file_encoding_is_clean(path):
    raw = path.read_bytes()
    assert raw[:3] != b"\xef\xbb\xbf", (
        f"{path.name} starts with a UTF-8 BOM; every other frontend file has none, "
        "and a BOM in a .js file is served to the browser verbatim"
    )
    text = raw.decode("utf-8")  # raises on invalid UTF-8, which is also a failure
    found = {seq: text.count(seq) for seq in MOJIBAKE_SEQUENCES if seq in text}
    assert not found, (
        f"{path.name} contains mis-encoded text {found}. It was probably round-tripped "
        "through a cp1252 reader; restore the intended characters."
    )


# ---------------------------------------------------------------------------
# 9. The UI fixture helper scripts
# ---------------------------------------------------------------------------


def test_fixture_state_script_refuses_the_live_database():
    """scripts/ui_fixture_state.py must never be able to touch podlens.db."""
    from scripts.ui_fixture_state import guard_path

    repo_root = Path(__file__).resolve().parents[1]
    with pytest.raises(SystemExit, match="REFUSED"):
        guard_path(repo_root / "podlens.db")


def test_fixture_state_script_refuses_paths_inside_the_repo(tmp_path):
    from scripts.ui_fixture_state import guard_path

    repo_root = Path(__file__).resolve().parents[1]
    with pytest.raises(SystemExit, match="inside the repository"):
        guard_path(repo_root / "frontend" / "anything.db")
    # A name-only match is refused too, wherever it lives.
    with pytest.raises(SystemExit, match="REFUSED"):
        guard_path(tmp_path / "podlens.db")


def test_fixture_state_script_reports_a_missing_fixture(tmp_path):
    from scripts.ui_fixture_state import guard_path

    with pytest.raises(SystemExit, match="Fixture not found"):
        guard_path(tmp_path / "nope.db")


def test_make_ui_test_db_refuses_to_write_into_the_repo():
    """The fixture must live outside the repository so it is never committed."""
    from scripts.make_ui_test_db import main

    repo_root = Path(__file__).resolve().parents[1]
    code = main(["--out", str(repo_root / "fixture.db")])
    assert code == 2


@pytest.mark.parametrize(
    "script",
    [
        "api.js",
        "app.js",
        "alignment.js",
        "currentness.js",
        "timeline.js",
        "matches.js",
        "dashboard.js",
        "wave.js",
    ],
)
def test_frontend_scripts_parse(script):
    """Syntax-check the hand-written frontend modules, if node happens to exist.

    There is no build step and no JS test runner in this project, and none is
    being added: this uses node only when it is already on PATH, and skips
    otherwise, so the suite never depends on it.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH; no JavaScript syntax check available")
    result = subprocess.run(
        [node, "--check", str(FRONTEND / "js" / script)],
        capture_output=True,
        text=True,
        # The checks print "·" and "–"; without this, Windows decodes the pipe as
        # cp1252 and the reader thread dies on the first non-ASCII byte.
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, f"{script} does not parse:\n{result.stderr}"


def test_app_js_stops_the_poller_when_leaving_the_alignment_view():
    source = APP_JS.read_text(encoding="utf-8")
    assert "PodLensAlignment.teardown()" in source
    assert "PodLensAlignment.onActiveVideoChanged" in source, (
        "app.js must notify the alignment view when the active video changes"
    )


def test_active_video_bridge_is_exposed():
    """app.js must keep handing the active video_id to the Module A views."""
    source = APP_JS.read_text(encoding="utf-8")
    for name in ("setActiveVideo", "getActiveVideoId", "getActiveVideoTitle"):
        assert name in source, f"app.js no longer defines {name}"
    assert "dashboardData.video.video_id" in source, (
        "app.js no longer derives the active video_id from the dashboard payload"
    )


# ---------------------------------------------------------------------------
# 10. Final polish: cache-busting, icons, and no unused CDN libraries (F6)
# ---------------------------------------------------------------------------

INDEX_HTML = FRONTEND / "index.html"


VERSIONED_PAGES = (INDEX_HTML, FRONTEND / "discovery.html", FRONTEND / "login.html")


def asset_versions(page=INDEX_HTML) -> list[tuple[str, str]]:
    """Every versioned asset reference in `page` as (href, version)."""
    html = page.read_text(encoding="utf-8")
    return re.findall(r'(?:href|src)="([^"]*?)\?v=(\d+)"', html)


def test_every_asset_version_across_the_pages_is_identical():
    """All three pages share css/styles.css and js/theme.js, so they share one version.

    Bumping index.html alone leaves a visitor who came through Discover or the
    sign-in page on the old stylesheet while the workspace has the new one.
    """
    pairs = [(page.name, v) for page in VERSIONED_PAGES for _, v in asset_versions(page)]
    distinct = sorted({v for _, v in pairs})
    assert len(distinct) == 1, (
        f"the frontend mixes asset versions {distinct}: "
        + ", ".join(f"{name}?v={v}" for name, v in pairs)
    )


def test_every_asset_version_in_index_html_is_identical():
    """Cache-busting here is a hand-maintained ?v=N on every asset.

    There is no build step to stamp hashes, so the version is bumped by hand at
    the end of each stage. Bumping some files and not others is the failure mode
    that actually happens, and it ships a mixed-age frontend: a stale cached
    app.js calling into a fresh matches.js. This test makes that a test failure
    rather than a bug report.
    """
    versions = asset_versions()
    assert versions, "no ?v= asset references found in index.html at all"
    distinct = sorted({version for _, version in versions})
    assert len(distinct) == 1, (
        f"index.html mixes asset versions {distinct}: "
        + ", ".join(f"{href}?v={version}" for href, version in versions)
    )


def test_every_local_script_and_stylesheet_is_versioned():
    """A new module must join the ?v=N convention, not sit outside it."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    unversioned = [
        ref
        for ref in re.findall(r'(?:href|src)="((?:js|css)/[^"]+)"', html)
        if "?v=" not in ref
    ]
    assert not unversioned, f"local assets without a cache-busting version: {unversioned}"


def test_every_versioned_local_asset_exists_on_disk():
    for href, _ in asset_versions():
        if href.startswith(("http://", "https://", "//")):
            continue
        assert (FRONTEND / href).is_file(), f"index.html references a missing asset: {href}"


def test_favicon_is_local_and_linked():
    """The browser's icon request must be answered by a local file.

    `/favicon.ico` was the only 404 left in the console. Both files live under
    the StaticFiles mount, so they are served without a route or any backend
    change.
    """
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'rel="icon"' in html, "index.html declares no favicon"
    assert "favicon.svg" in html and "favicon.ico" in html, (
        "index.html must link both the SVG icon and the .ico fallback"
    )
    assert (FRONTEND / "favicon.svg").is_file()
    assert (FRONTEND / "favicon.ico").is_file()
    # No remote icon: the UI must not need the network to render its tab icon.
    for match in re.findall(r'<link[^>]*rel="[^"]*icon[^"]*"[^>]*>', html):
        assert "http" not in match, f"favicon is loaded from the network: {match}"


def test_favicon_ico_is_a_valid_icon_matching_its_generator():
    """The committed binary must be reproducible from scripts/make_favicon_ico.py."""
    from scripts.make_favicon_ico import build_ico, build_pixels

    raw = (FRONTEND / "favicon.ico").read_bytes()
    # ICO header: reserved=0, type=1 (icon), count>=1.
    assert raw[:4] == b"\x00\x00\x01\x00", "favicon.ico is not an ICO file"
    assert raw == build_ico(build_pixels()), (
        "frontend/favicon.ico no longer matches a fresh render; "
        "re-run scripts/make_favicon_ico.py"
    )


def test_favicon_requests_are_served_by_the_static_mount():
    """Serve both icons through the real app, as a browser would ask for them."""
    client = TestClient(app)
    for path, expected in (
        ("/favicon.svg", "svg"),
        ("/favicon.ico", "icon"),
    ):
        response = client.get(path)
        assert response.status_code == 200, f"{path} returned {response.status_code}"
        assert expected in response.headers.get("content-type", ""), (
            f"{path} served as {response.headers.get('content-type')}"
        )


def test_chart_js_is_not_loaded_and_not_used():
    """Chart.js was loaded from a CDN but never used; F4 hand-rolled the SVG.

    `buildChart` in timeline.js is this project's own function and has nothing
    to do with the library, so the check looks for the library's global and its
    script tag, not for the word "chart".
    """
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "chart.js" not in html.lower(), "the unused Chart.js CDN script is back"
    assert "sentiment-chart" not in html, "the dead #sentiment-chart canvas is back"

    for path in sorted((FRONTEND / "js").glob("*.js")):
        source = strip_js_comments(path.read_text(encoding="utf-8"))
        assert not re.search(r"\bnew\s+Chart\b", source), f"{path.name} instantiates Chart.js"
        assert not re.search(r"\bChart\s*\.", source), f"{path.name} calls into Chart.js"
        assert "sentiment-chart" not in source, f"{path.name} still reads the dead canvas"


def test_html2pdf_is_still_loaded():
    """The report export genuinely uses html2pdf; removing it would break F-Phase 2.

    Recorded as a known offline limitation in the README rather than changed.
    """
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "html2pdf" in html, "the report view needs html2pdf"
    assert "html2pdf" in (FRONTEND / "js" / "report.js").read_text(encoding="utf-8")


def test_readme_documents_the_frontend():
    """The thesis and the viva both lean on the README; keep the section honest."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "Frontend (Module A)" in readme, "README has no frontend section"
    for needle in (
        "make_ui_test_db.py",
        "ui_fixture_state.py",
        "DATABASE_URL",
        "textContent",
        "html2pdf",
    ):
        assert needle in readme, f"README frontend section no longer mentions {needle}"


# ---------------------------------------------------------------------------
# 11. The consumer redesign: header, episode tabs, hero and the podcast wave
#
# These pin the decisions the redesign makes that a future change could quietly
# undo -- that the headline is chosen by rules from real counts rather than
# written by hand, that the wave adds real counts rather than resampling them,
# and that estimated-position buckets are never labelled as times.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def wave_js_source() -> str:
    return (FRONTEND / "js" / "wave.js").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def dashboard_js_source() -> str:
    return (FRONTEND / "js" / "dashboard.js").read_text(encoding="utf-8")


def test_wave_module_never_writes_html(wave_js_source):
    """Bucket counts and warnings come from the API and are untrusted."""
    code = strip_js_comments(wave_js_source)
    for sink in HTML_SINKS:
        assert sink not in code, f"wave.js must not use {sink}"


def test_wave_mode_string_matches_the_service(wave_js_source):
    from app.services import sentiment_timeline_service as svc

    assert f'const MODE_TIMESTAMP = "{svc.TimelineMode.TIMESTAMP.value}"' in wave_js_source


def test_wave_never_shows_seconds_without_timestamps(wave_js_source):
    """An estimated-position bucket has no clock, so the hero must show none.

    formatMinutesSeconds is the only function in the module that renders
    seconds, and every call site must sit behind a timestamp-mode check.
    """
    for match in re.finditer(r"formatMinutesSeconds\(", wave_js_source):
        line_start = wave_js_source.rfind("\n", 0, match.start())
        context = wave_js_source[max(0, line_start - 260) : match.end()]
        assert (
            "MODE_TIMESTAMP" in context or "function formatMinutesSeconds" in context
        ), f"unguarded formatMinutesSeconds call near offset {match.start()}"


def test_wave_reuses_the_timeline_endpoint_verified(wave_js_source):
    """One cached read serves both the hero wave and the Timeline page.

    A second, differently-parameterised request would double the work and could
    disagree with the chart on the Timeline page about the same episode.
    """
    assert "PodLensApi.getSentimentTimeline" in wave_js_source
    assert "verifyCurrentness: true" in wave_js_source
    assert "verifyCurrentness: false" not in wave_js_source
    # No bucket parameters: the server's own defaults are what Timeline's first
    # load uses too, so the two share a cache entry.
    assert "bucketSeconds" not in wave_js_source
    assert "bucketCount" not in wave_js_source


def test_wave_loads_after_the_overview_has_painted(dashboard_js_source):
    """Point of the whole arrangement: the Overview must not wait on a chart."""
    start = dashboard_js_source.index("PodLensWave.load(")
    window = dashboard_js_source[max(0, start - 500) : start + 300]
    assert "requestAnimationFrame" in window


def test_overview_states_every_chart_in_words_too(dashboard_js_source):
    """Neither chart may rely on colour alone to carry its finding."""
    # The donut and the dot field each write a full sentence into an sr-only
    # element that their role="img" container points at.
    for target in ("sentiment-donut-alt", "spam-dot-alt"):
        assert target in dashboard_js_source, f"no text alternative written for {target}"

    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    for target in ("sentiment-donut-alt", "spam-dot-alt"):
        assert f'aria-labelledby="{target}"' in html, f"{target} is not referenced by its chart"
        assert f'id="{target}"' in html


def test_the_four_episode_tabs_exist_and_history_is_merged(index_html_source):
    """Dashboard became Overview; History and Recent analyses became My videos."""
    for view in ("view-dashboard", "view-alignment", "view-comments", "view-report"):
        assert f'data-view="{view}"' in index_html_source, f"{view} has no tab"

    # The separate History page is gone, and its list with it.
    assert 'id="view-history"' not in index_html_source
    assert 'id="full-history-list"' not in index_html_source
    assert "view-history" not in (FRONTEND / "js" / "app.js").read_text(encoding="utf-8")

    # The tabs live in their own bar, which is hidden until an episode is open.
    assert 'id="episode-bar"' in index_html_source
    assert 'id="episode-tabs"' in index_html_source


def test_light_is_the_default_theme():
    """A first-time visitor gets light whatever their OS is set to.

    Two halves have to agree: theme.js must not consult the OS preference when
    nothing is stored, and the stylesheet's token layer must not carry a
    prefers-color-scheme block that would re-introduce it.
    """
    theme = (FRONTEND / "js" / "theme.js").read_text(encoding="utf-8")
    assert "prefers-color-scheme" not in strip_js_comments(theme), (
        "theme.js consults the OS preference again; light is the product default"
    )

    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    # Reduced motion and print are still legitimate media queries; a colour
    # scheme one is not.
    assert "@media (prefers-color-scheme" not in css, (
        "css/styles.css flips to dark on the OS preference again"
    )
    # Dark is still reachable, as an explicit choice.
    assert ':root[data-theme="dark"]' in css


def test_every_page_draws_the_optimized_logo():
    """One shared mark on every page, cut down from the master artwork.

    `PODLENS LOGO.webp` is the 668 KB master: the full 2048px lockup, mark plus
    wordmark. It stays in the repo as the source, but no page may load it to
    draw a 28px square. `logo.webp` is that artwork cropped to the mark and
    resized to 128px, which covers a 4x display at the size it is drawn.
    """
    logo = FRONTEND / "logo.webp"
    assert logo.is_file(), "frontend/logo.webp is missing"
    size = logo.stat().st_size
    assert size < 60_000, f"logo.webp has grown to {size} bytes; it is drawn at 28px"

    master = FRONTEND / "PODLENS LOGO.webp"
    if master.is_file():
        assert size < master.stat().st_size / 10, (
            "logo.webp is not meaningfully smaller than the master artwork"
        )

    for page in ("index.html", "login.html", "discovery.html"):
        source = (FRONTEND / page).read_text(encoding="utf-8")
        assert "logo.webp" in source, f"{page} does not show the shared logo"
        assert "PODLENS%20LOGO.webp" not in source, (
            f"{page} loads the 668 KB master artwork again"
        )


NODE_OVERVIEW_CHECK = r"""
const fs = require("fs");
class N {
  constructor(tag){ this.tag=tag; this.className=""; this._t=""; this.childNodes=[];
                    this.hidden=false; this.dataset={}; this.style={
                      setProperty(){}, getPropertyValue(){ return ""; } }; }
  set textContent(v){ this._t = String(v); this.childNodes=[]; }
  get textContent(){ return this._t + this.childNodes.map(c=>c.textContent).join(""); }
  appendChild(c){ this.childNodes.push(c); this._t=""; return c; }
  removeChild(c){ this.childNodes = this.childNodes.filter(x=>x!==c); }
  get firstChild(){ return this.childNodes[0] || null; }
  setAttribute(){} removeAttribute(){} addEventListener(){} querySelector(){ return null; }
}
global.document = {
  createElement: (t) => new N(t),
  createElementNS: (ns, t) => new N(t),
  createTextNode: (t) => { const n = new N("#text"); n.textContent = t; return n; },
  getElementById: () => null,
  addEventListener(){},
};
global.window = {};

eval(fs.readFileSync(process.argv[2], "utf8") + "\n;global.W = PodLensWave;");
eval(fs.readFileSync(process.argv[3], "utf8") + "\n;global.D = PodLensDashboard;");

const eq = (a, b, what) => {
  if (String(a) !== String(b)) {
    console.log(`FAIL ${what}: got ${JSON.stringify(a)} want ${JSON.stringify(b)}`);
    process.exitCode = 1;
  }
};

// --- condense(): neighbouring buckets are MERGED, their counts ADDED ---------
const bucket = (i, n, pos, neu, neg) => ({
  bucket_index: i, bucket_start: i, bucket_end: i + 1, n_comments: n,
  counts: { positive: pos, neutral: neu, negative: neg, unlabeled: 0 },
  metrics: {},
});

// Under the cap: one bar per bucket, nothing merged.
const small = W.condense([bucket(0, 3, 3, 0, 0), bucket(1, 1, 0, 1, 0)]);
eq(small.bars.length, 2, "small: one bar per bucket");
eq(small.groupSize, 1, "small: no merging");
eq(small.bars[0].n, 3, "small: count kept");

// 200 buckets of 1 comment each -> at most 60 bars, and every comment survives.
const many = [];
for (let i = 0; i < 200; i++) many.push(bucket(i, 1, 1, 0, 0));
const big = W.condense(many);
if (big.bars.length > 60) { console.log("FAIL: more than 60 bars: " + big.bars.length); process.exitCode = 1; }
eq(big.bars.reduce((s, b) => s + b.n, 0), 200, "merged counts add up to the real total");
eq(big.bars.reduce((s, b) => s + b.positive, 0), 200, "merged sentiment counts add up");
eq(big.bars[0].start, 0, "first bar starts at the first bucket");
eq(big.bars[big.bars.length - 1].end, 200, "last bar ends at the last bucket");
// No stretch of the episode is skipped: each bar starts where the last ended.
for (let i = 1; i < big.bars.length; i++) {
  if (big.bars[i].start !== big.bars[i - 1].end) {
    console.log("FAIL: gap between bar " + (i - 1) + " and " + i); process.exitCode = 1;
  }
}

// --- leadingSentiment(): the bar's colour, and its word -----------------------
eq(W.leadingSentiment({ n: 9, positive: 6, neutral: 2, negative: 1 }), "positive", "lead positive");
eq(W.leadingSentiment({ n: 9, positive: 1, neutral: 2, negative: 6 }), "negative", "lead negative");
eq(W.leadingSentiment({ n: 9, positive: 2, neutral: 6, negative: 1 }), "neutral", "lead neutral");
eq(W.leadingSentiment({ n: 0, positive: 0, neutral: 0, negative: 0 }), "none", "lead none");
// A bucket with comments but no labels is "none", not a silent "neutral".
eq(W.leadingSentiment({ n: 4, positive: 0, neutral: 0, negative: 0 }), "none", "unlabelled is none");
// Ties go to the calmer reading, deterministically.
eq(W.leadingSentiment({ n: 4, positive: 2, neutral: 2, negative: 0 }), "neutral", "tie -> neutral");
eq(W.leadingSentiment({ n: 4, positive: 2, neutral: 0, negative: 2 }), "positive", "pos/neg tie -> positive");

// --- positionLabel(): never a clock without timestamps ------------------------
const bar = { start: 0.7, end: 0.75 };
eq(W.positionLabel({ start: 60, end: 120 }, "timestamp"), "1:00-2:00", "timestamp range");
const est = W.positionLabel(bar, "estimated_relative");
eq(est, "70% in", "estimated position");
if (/\d+:\d\d/.test(est)) { console.log("FAIL: estimated label contains m:ss: " + est); process.exitCode = 1; }

// --- startLabel(): the moment a bar begins, for the axis and the note --------
// "Busiest moment: 52:00" must name a moment, not the range the bar covers, and
// it must obey the same no-clock-without-timestamps rule as positionLabel.
eq(W.startLabel({ start: 3120, end: 3150 }, "timestamp"), "52:00", "peak start as m:ss");
const estStart = W.startLabel(bar, "estimated_relative");
eq(estStart, "70% in", "peak start without timestamps");
if (/\d+:\d\d/.test(estStart)) {
  console.log("FAIL: estimated start label contains m:ss: " + estStart); process.exitCode = 1;
}

// --- chooseHeadline(): fixed rules over the real counts -----------------------
const head = (positive, neutral, negative) =>
  D.chooseHeadline({ positive, neutral, negative, total: positive + neutral + negative });

eq(head(0, 0, 0).mark, "scored", "no comments");
eq(head(0, 0, 0).cautious, true, "no comments is cautious");
eq(head(8, 1, 1).mark, "early", "small sample hedges");
eq(head(8, 1, 1).cautious, true, "small sample is cautious");
// A clearly positive episode says so outright: "Listeners loved this episode",
// with "loved" as the one highlighted word. The hedged readings below are
// unchanged -- only the >=60% case is allowed to be this plain.
eq(head(70, 20, 10).mark, "loved", "clearly positive");
eq(head(70, 20, 10).cautious, undefined, "a clear positive is not hedged");
eq(head(30, 25, 45).mark, "pushed back", "clearly negative");
eq(head(20, 70, 10).mark, "measured", "clearly neutral");
eq(head(40, 22, 38).mark, "split", "near-even split");
eq(head(40, 22, 38).cautious, true, "a split is cautious");
eq(head(50, 30, 20).mark, "warm", "warm with reservations");
eq(head(50, 30, 20).cautious, true, "warm is hedged");
eq(head(20, 45, 35).mark, "criticism", "more criticism than praise");

// Every outcome highlights exactly one non-empty word.
[[0,0,0],[8,1,1],[70,20,10],[30,25,45],[20,70,10],[40,22,38],[50,30,20],[20,45,35]]
  .forEach(([p, u, n]) => {
    const h = head(p, u, n);
    if (!h.mark || !h.mark.trim()) {
      console.log(`FAIL: no highlighted word for ${p}/${u}/${n}`); process.exitCode = 1;
    }
  });

if (!process.exitCode) console.log("all overview checks passed");
"""


def test_overview_rules_under_node(tmp_path):
    """Run the wave's bucketing and the headline rules for real, under node.

    These are the two places the Overview could silently start showing a number
    that is not in the data: a merged bar that resamples instead of adding, and
    a headline that asserts a mood the counts do not support. The skip when node
    is absent matches the rest of this suite.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH; no JavaScript execution available")
    script = tmp_path / "overview_check.js"
    script.write_text(NODE_OVERVIEW_CHECK, encoding="utf-8")
    result = subprocess.run(
        [
            node,
            str(script),
            str(FRONTEND / "js" / "wave.js"),
            str(FRONTEND / "js" / "dashboard.js"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, f"overview checks failed:\n{result.stdout}\n{result.stderr}"
    assert "all overview checks passed" in result.stdout


def test_pdf_export_paginates_itself_instead_of_slicing_one_picture():
    """The Download PDF must build real A4 pages, not slice one tall canvas.

    The old export handed the whole report to html2pdf, which rasterises it
    into a single very tall image and cuts that image at fixed intervals. The
    cuts fell through a row of theme pills, through a comment and a pixel into
    the top of a card, and left a gap and a blank final page behind. Measuring
    each block and placing it on a page that still has room is what fixes
    that, so the slicing options must not come back.
    """
    source = (FRONTEND / "js" / "report.js").read_text(encoding="utf-8")

    # The whole document is never handed to the library's own pager. Only the
    # option keys are checked, so the comment that explains the old bug can
    # keep naming it.
    assert "pagebreak:" not in source, "the html2pdf page-break slicer is back"
    assert '"avoid-all"' not in source, "the html2pdf page-break slicer is back"
    assert ".from(clone)" not in source, "the whole report is being rendered in one piece again"
    assert ".from(reportDoc)" not in source

    # Pages are built, measured and rendered one at a time.
    assert "function buildPages(" in source
    assert 'page.className = "pdf-page report-doc pdf-export-mode"' in source, (
        "each page must carry the paper's classes; the library renders a page "
        "by cloning it away from its ancestors"
    )
    assert "function overflows(" in source, "blocks must be measured, not estimated"
    assert "pdf.addPage()" in source and "pdf.addImage(" in source
    assert "pdf.deletePage(1)" in source, "the starter sheet must be dropped, or the PDF opens blank"

    # Only a single over-long comment may ever be cut, and only between words.
    assert "function splitComment(" in source
    assert "quote.textContent.split(/\\s+/)" in source

    # Nothing is measured before the display faces are in use.
    assert "document.fonts.ready" in source


def test_report_date_is_written_in_words():
    """The same "24 December 2026" on screen, in the PDF and in print."""
    source = (FRONTEND / "js" / "report.js").read_text(encoding="utf-8")
    assert 'day: "numeric", month: "long", year: "numeric"' in source
    assert 'toLocaleDateString("en-GB", DATE_FORMAT)' in source
    # The view count still uses toLocaleString; only the date must not.
    assert "new Date().toLocaleString()" not in source, "the short numeric date is back"
    assert "new Date(data.generated_at).toLocaleString()" not in source


# ---------------------------------------------------------------------------
# 11. First paint of the home layout, and a Google sign-in that fails silently
# ---------------------------------------------------------------------------


def test_home_layout_class_is_in_the_markup_not_added_after_a_request():
    """index.html opens on My videos, so .is-home must be there before any JS.

    It used to be put on <body> only by navigateTo(), which runs after the
    /auth/me await, so the hero was first painted inside the ordinary capped
    main column -- a narrow band with a gutter each side -- for as long as that
    request took.
    """
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    assert re.search(r'<body[^>]*class="[^"]*\bis-home\b', html), (
        "index.html must carry class=\"is-home\" on <body>"
    )
    # Leaving home still takes it off: the class is a toggle, not a constant.
    assert 'classList.toggle("is-home", atHome)' in APP_JS.read_text(encoding="utf-8")


def test_a_lost_google_session_reaches_the_login_page_with_a_message():
    """Signed out on the page the Google callback sent us to is not silence."""
    auth_js = (FRONTEND / "js" / "auth.js").read_text(encoding="utf-8")
    login_js = (FRONTEND / "js" / "login.js").read_text(encoding="utf-8")

    assert 'get("signin") === "google"' in auth_js
    assert 'redirectToLogin("google_session_lost")' in auth_js
    assert "google_session_lost:" in login_js, (
        "login.js must have wording for the code auth.js sends it"
    )


def test_signing_out_lands_on_the_landing_page_not_the_sign_in_form():
    """Sign out is not an error, and not a request to sign back in.

    Both sign-out buttons -- the workspace one in auth.js and the discovery
    one, which used to just reload the signed-in page -- must end on "/", the
    public landing page, and must do it with replace() so the signed-in view
    they just left is not one Back press away.
    """
    auth_js = (FRONTEND / "js" / "auth.js").read_text(encoding="utf-8")
    discovery_js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")

    sign_out = auth_js.split("async function signOut(", 1)[1].split("\n  }", 1)[0]
    assert 'const LANDING_PAGE = "/";' in auth_js
    assert "window.location.replace(LANDING_PAGE)" in sign_out
    assert "redirectToLogin()" not in sign_out, (
        "signing out must not be treated as a 401"
    )
    # The stale display hint still has to go, or "/" paints a signed-in header.
    assert "PodLensSessionHint" in sign_out

    # redirectToLogin itself is unchanged: a real 401 still reaches the form.
    redirect_fn = auth_js.split("function redirectToLogin(", 1)[1].split("\n  }", 1)[0]
    assert "LOGIN_PAGE" in redirect_fn

    disc_sign_out = discovery_js.split("signOutBtn.addEventListener(", 1)[1].split(
        "\n      });", 1
    )[0]
    assert 'window.location.replace("/")' in disc_sign_out
    assert "window.location.reload()" not in disc_sign_out


def test_the_two_nav_pills_sit_in_a_fixed_centre_column():
    """Their place must not depend on what the right-hand side weighs.

    The bar was a flex row with the nav flexing between brand and actions, so
    the pills sat somewhere else on each page and slid sideways the moment the
    Analyze button appeared. A 1fr auto 1fr grid gives the pills a column of
    their own, centred whatever is beside them.
    """
    css = (FRONTEND / "css" / "styles.css").read_text(encoding="utf-8")
    header_rule = css.split(".site-header .header-inner {", 1)[1].split("}", 1)[0]
    assert "display: grid" in header_rule
    assert "grid-template-columns: 1fr auto 1fr" in header_rule
    # The narrow layout is still the flex row with the Menu button in it.
    assert ".site-header[data-nav-open=\"true\"] .workspace-nav-bar" in css


def test_the_session_hint_is_a_display_hint_and_nothing_more():
    """One letter, for one tab. No identity, and it opens no door."""
    source = (FRONTEND / "js" / "session-hint.js").read_text(encoding="utf-8")

    # Comments say what it is not; the code is what is checked here.
    code = "\n".join(
        line for line in source.splitlines() if not line.strip().startswith("//")
    )

    assert "window.sessionStorage" in code
    assert "localStorage" not in code, "the hint must die with the tab"
    for forbidden in ("email", "role", "token", "is_admin", "is_approved", "user_id"):
        assert forbidden not in code, f"the hint must never carry {forbidden}"
    # What is written is one letter, nothing else.
    assert 'setItem(KEY, JSON.stringify({ i: letter }))' in code
    assert 'String(initial || "").slice(0, 2)' in code
    # It draws; it never navigates.
    assert "location" not in source
    assert "fetch(" not in source

    # Cleared on sign-out and on every 401, both of which go through
    # redirectToLogin, and never consulted in place of /auth/me.
    auth_js = (FRONTEND / "js" / "auth.js").read_text(encoding="utf-8")
    redirect_fn = auth_js.split("function redirectToLogin(", 1)[1].split("\n  }", 1)[0]
    assert "PodLensSessionHint.clear()" in redirect_fn
    assert "PodLensSessionHint" not in auth_js.split("async function init(", 1)[1].split(
        "currentUser = user", 1
    )[0], "init() must decide from /auth/me alone"
