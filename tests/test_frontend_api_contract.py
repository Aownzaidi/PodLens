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
    assert '<script src="js/alignment.js?v=12"></script>' in index_html_source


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
    # The strip's action calls trigger(false): plain, so still-valid decisions
    # are reused instead of everything being recomputed.
    assert "onAlign: () => trigger(false)" in (FRONTEND / "js" / "alignment.js").read_text(
        encoding="utf-8"
    )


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
    assert '<script src="js/currentness.js?v=12"></script>' in index_html_source
    assert index_html_source.index("js/currentness.js") < index_html_source.index(
        "js/alignment.js"
    )


@pytest.mark.parametrize("script", ["api.js", "app.js", "alignment.js", "currentness.js"])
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
