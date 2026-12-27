"""Phase 3 page-load guards: parallel start, single transcript read, cache staleness.

Two kinds of check:

* the read cache's runtime behaviour is exercised for real under node -- request
  de-duplication (A3), the generation counter (B2) and the prefetch-drop
  listeners (B3) are all timing-dependent, and asserting on them by reading the
  source would prove nothing;
* the wiring that cannot be executed without a DOM (which reads load() starts,
  and where clearCache() is called) is asserted against the source, the same way
  the rest of tests/test_frontend_api_contract.py does it.

Nothing here touches the database or the network: the node checks stub fetch and
skip when node is not on PATH.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


def _source(name: str) -> str:
    return (FRONTEND / "js" / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# A3 / B2 / B3 -- executed under node
# ---------------------------------------------------------------------------

NODE_CACHE_CHECK = r"""
const fs = require("fs");

// --- fetch stub -----------------------------------------------------------
let calls = [];
let gates = [];
global.fetch = (path) => {
  calls.push(path);
  return new Promise((resolve) => {
    gates.push(() =>
      resolve({ ok: true, status: 200, json: async () => ({ path, n: calls.length }) })
    );
  });
};
const flush = () => {
  const pending = gates;
  gates = [];
  pending.forEach((g) => g());
  // Two microtask turns: one for the fetch promise, one for handleResponse.
  return Promise.resolve().then(() => Promise.resolve());
};

eval(fs.readFileSync(process.argv[2], "utf8") + "\n;global.Api = PodLensApi;");

const fail = (msg) => {
  console.log("FAIL " + msg);
  process.exitCode = 1;
};

(async () => {
  // --- A3: two callers asking for the same transcript at the same moment make
  // one request. This is what keeps the Timeline view's six parallel reads from
  // fetching the transcript twice (the view needs it, and so does the matches
  // module).
  calls = [];
  const a = Api.getTranscript("vid1");
  const b = Api.getTranscript("vid1");
  if (calls.length !== 1) fail(`concurrent transcript reads issued ${calls.length} requests, want 1`);
  await flush();
  const [ra, rb] = [await a, await b];
  if (ra !== rb) fail("concurrent callers did not share one resolved value");

  // ...and once it has resolved it is served from the cache, still one request.
  const c = await Api.getTranscript("vid1");
  if (calls.length !== 1) fail(`cached transcript read issued ${calls.length} requests, want 1`);
  if (c !== ra) fail("cached value differs from the first value");

  // A different video is a different key.
  Api.getTranscript("vid2");
  if (calls.length !== 2) fail(`a second video did not issue its own request (${calls.length})`);
  await flush();

  // --- B2: a read that started before clearCache() must not store its result.
  Api.clearCache();
  calls = [];
  const stale = Api.getTranscript("vid3");
  if (calls.length !== 1) fail("expected one request for vid3");
  Api.clearCache();           // happens while the request above is in flight
  await flush();
  await stale;                // resolves normally, but must not be remembered
  const retried = Api.getTranscript("vid3");
  if (calls.length !== 2) {
    fail(`a result from before clearCache() was cached: ${calls.length} requests, want 2`);
  }
  await flush();
  await retried;

  // ...and an in-flight read from before the clear is not handed to a caller
  // that asks afterwards either.
  Api.clearCache();
  calls = [];
  const before = Api.getTranscript("vid4");
  Api.clearCache();
  const after = Api.getTranscript("vid4");
  if (calls.length !== 2) {
    fail(`an in-flight pre-clear read was reused after the clear (${calls.length} requests)`);
  }
  await flush();
  await Promise.all([before, after]);

  // --- B3: clearCache() notifies the modules holding speculative reads.
  let dropped = 0;
  Api.onCacheCleared(() => { dropped += 1; });
  Api.onCacheCleared(() => { throw new Error("a broken listener must not stop the others"); });
  let alsoDropped = 0;
  Api.onCacheCleared(() => { alsoDropped += 1; });
  Api.clearCache();
  if (dropped !== 1) fail(`cache-cleared listener ran ${dropped} times, want 1`);
  if (alsoDropped !== 1) fail("a throwing listener stopped a later one from running");

  // --- options.refresh bypasses and replaces a stored value, which is how the
  // timeline retries a prefetch that answered for the wrong run.
  calls = [];
  const first = Api.getSentimentTimeline("vid5", {});
  await flush();
  await first;
  const again = Api.getSentimentTimeline("vid5", { refresh: true });
  if (calls.length !== 2) fail(`refresh did not go to the server (${calls.length} requests)`);
  await flush();
  await again;
  const third = await Api.getSentimentTimeline("vid5", {});
  if (calls.length !== 2) fail("refresh did not replace the stored value");
  if (third.n !== 2) fail("the stored value is still the pre-refresh one");

  if (!process.exitCode) console.log("all read-cache checks passed");
})();
"""


def test_read_cache_behaviour_under_node(tmp_path):
    """A3, B2 and B3 for real: de-duplication, the generation counter, listeners."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH; no JavaScript execution available")

    script = tmp_path / "cache_check.js"
    script.write_text(NODE_CACHE_CHECK, encoding="utf-8")
    result = subprocess.run(
        [node, str(script), str(FRONTEND / "js" / "api.js")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "all read-cache checks passed" in result.stdout, result.stdout


# ---------------------------------------------------------------------------
# A1 -- every read starts at the same moment
# ---------------------------------------------------------------------------


def test_load_starts_all_six_reads_before_awaiting_any_of_them():
    """The transcript, the status and the overview are started together, and the
    timeline/matches/comments prefetches with them -- none behind an await."""
    src = _source("alignment.js")
    start = src.index("  async function load() {")
    end = src.index("  function teardown()")
    body = src[start:end]

    started_transcript = body.index("hold(PodLensApi.getTranscript(videoId))")
    started_status = body.index("hold(PodLensApi.getCommentAlignmentStatus(videoId))")
    started_overview = body.index("hold(PodLensApi.getCommentAlignmentOverview(videoId))")
    sections = body.index("startSectionReads(videoId)")
    first_await = body.index("await ")

    for name, pos in (
        ("transcript", started_transcript),
        ("status", started_status),
        ("overview", started_overview),
        ("section reads", sections),
    ):
        assert pos < first_await, f"load() awaits something before starting the {name} read"

    # The old shape -- awaiting the transcript, then issuing the status request,
    # then the overview -- must not come back.
    assert "await PodLensApi.getCommentAlignmentStatus(" not in body
    assert "await PodLensApi.getCommentAlignmentOverview(" not in body


def test_section_reads_show_a_placeholder_and_do_not_wait_for_the_overview():
    """A1 + E7: each section starts its own read and puts its placeholder up."""
    src = _source("alignment.js")
    block = src[src.index("function startSectionReads("): src.index("async function refreshOverview(")]
    for call in (
        "PodLensTimeline.prefetch(videoId)",
        "PodLensTimeline.showLoading(videoId)",
        "PodLensMatches.prefetch(videoId)",
        "PodLensMatches.showLoading(videoId)",
    ):
        assert call in block, f"startSectionReads does not call {call}"


def test_transcript_is_requested_only_once_per_video():
    """A3: the de-duplication the view relies on lives in getJson, and the
    transcript endpoint goes through it."""
    api = _source("api.js")
    assert "const inflight = new Map();" in api
    assert "if (inflight.has(path)) return inflight.get(path);" in api
    assert "inflight.set(path, promise);" in api
    # getTranscript must not bypass getJson with its own fetch.
    block = api[api.index("async function getTranscript("): api.index("async function getTranscriptVersions(")]
    assert "getJson(" in block and "fetch(" not in block


# ---------------------------------------------------------------------------
# B1 / B4 -- staleness
# ---------------------------------------------------------------------------


def test_cache_is_cleared_when_each_job_finishes():
    """B1: not only when a job starts. One clear per finishing job, before the
    new data is read."""
    alignment = _source("alignment.js")
    app = _source("app.js")

    # The alignment poller, when a run it was following goes terminal.
    terminal = alignment[alignment.index("const wasBusy = busy;"): alignment.index("refreshOverview(viewVideoId, startedOverview)")]
    assert "if (wasBusy) {" in terminal
    assert "PodLensApi.clearCache();" in terminal

    # The three transcript ingestion paths, after the upload/fetch returns.
    for marker in ("Saved transcript v", "Whisper transcript saved", "YouTube captions acquired"):
        idx = alignment.index(marker)
        following = alignment[idx: idx + 400]
        assert "PodLensApi.clearCache();" in following, f"no clear after {marker!r}"
        assert following.index("PodLensApi.clearCache();") < following.index("await load();"), (
            f"the clear after {marker!r} happens after the reload, not before it"
        )

    # The analysis job, when its status goes terminal.
    idx = app.index("await loadResults(analysisId, lastProcessingTime);")
    assert "PodLensApi.clearCache();" in app[idx - 400: idx]

    # Deletion clears on both sides. Matched without pinning the indentation:
    # the delete lives in its own buildDeleteButton helper.
    #
    # There used to be two call sites, because "Recent analyses" and the History
    # page were two lists of the same rows with a delete button each. They are
    # one list ("My videos") now, so there is one. What this guards is unchanged:
    # every delete, wherever it is called from, clears the read cache before and
    # after. The count is asserted so that a second list reappearing without its
    # clears fails here rather than shipping stale reads.
    deletes = [
        m.start() for m in re.finditer(r"await PodLensApi\.deleteHistory\(", app)
    ]
    assert len(deletes) == 1, f"expected one delete call site, found {len(deletes)}"
    for idx in deletes:
        before = app[max(0, idx - 200): idx]
        after = app[idx: idx + 200]
        assert "PodLensApi.clearCache();" in before, (
            "a delete is not preceded by a cache clear"
        )
        assert "PodLensApi.clearCache();" in after, (
            "a delete is not followed by a cache clear"
        )


def test_modules_drop_prefetched_reads_when_the_cache_is_cleared():
    """B3: a prefetch is not in the read cache, so it needs its own drop."""
    for name in ("matches.js", "timeline.js"):
        src = _source(name)
        assert "function dropPrefetch()" in src, f"{name} has no dropPrefetch"
        assert "PodLensApi.onCacheCleared(dropPrefetch)" in src, (
            f"{name} does not register dropPrefetch with the cache"
        )
        assert "dropPrefetch," in src, f"{name} does not export dropPrefetch"


def test_timeline_refetches_once_when_its_run_disagrees_with_the_overview():
    """B4: the guard the matched comments already had, applied to the timeline."""
    src = _source("timeline.js")
    block = src[src.index("async function load("): src.index("let prefetched = null;")]
    assert "data.run ? data.run.run_id : null" in block
    assert "Number(servedRunId) !== Number(overview.run_id)" in block
    # The retry must bypass the cache, or it would be served the same wrong-run
    # answer the prefetch just stored.
    retry = block[block.index("Number(servedRunId) !== Number(overview.run_id)"):]
    assert "refresh: true" in retry
    # Exactly one retry, not a loop.
    assert retry.count("getSentimentTimeline(") == 1


# ---------------------------------------------------------------------------
# A4 / D -- connections and page loading
# ---------------------------------------------------------------------------


def test_pool_is_sized_for_six_parallel_reads():
    from app.config import Settings

    cfg = Settings(_env_file=None)
    assert cfg.db_pool_size == 6
    assert cfg.db_max_overflow == 9
    assert cfg.db_pool_size + cfg.db_max_overflow == 15
    assert cfg.db_pool_pre_ping is True


def test_startup_warms_one_connection_per_pooled_slot():
    import inspect as _inspect

    from app.database.connection import warm_connection_pool

    assert _inspect.signature(warm_connection_pool).parameters["count"].default == 6


def test_page_scripts_are_deferred_and_html2pdf_is_not_in_the_head():
    import re

    for page in ("index.html", "discovery.html", "login.html"):
        html = (FRONTEND / page).read_text(encoding="utf-8")
        for tag in re.findall(r'<script[^>]*src="js/[^"]+"[^>]*>', html):
            if "theme.js" in tag or "session-hint.js" in tag:
                # Deliberately render-blocking: one applies the stored theme
                # before the first paint, the other decides whether the header
                # is drawn with an account in it. Both exist to make the first
                # paint final, which a deferred script cannot do.
                assert "defer" not in tag, f"{tag} must stay blocking in {page}"
            else:
                assert "defer" in tag, f"not deferred in {page}: {tag}"
        head = html.split("</head>")[0]
        assert not re.search(r'<script[^>]*html2pdf', head), (
            f"{page} still loads html2pdf in the head"
        )
        # Version-agnostic: every asset on a page must carry the same ?v=, so a
        # deploy can never ship a new HTML with a stale script or stylesheet.
        versions = set(re.findall(r"\?v=(\d+)", html))
        assert len(versions) == 1, f"{page} mixes asset versions: {sorted(versions)}"


def test_html_pages_are_served_no_cache():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        # "/" matters most: it is the URL people actually open, and StaticFiles
        # resolves it to "." rather than to a name ending in .html.
        for path in ("/", "/index.html", "/login.html", "/discovery.html"):
            response = client.get(path)
            assert response.status_code == 200, path
            assert response.headers.get("cache-control") == "no-cache", path
        # The cache-busted assets keep whatever caching they had.
        css = client.get("/css/styles.css")
        assert css.status_code == 200
        assert css.headers.get("cache-control") != "no-cache"
