"""The dashboard's "Processing time" tile must never show another video's number.

``loadResults`` used to fall back to a module-level ``lastProcessingTime`` that
the status poller had written for the run it had just finished. Opening a
different video from History calls ``loadResults`` without a duration -- there is
no measured one -- so the tile kept displaying the previous analysis's seconds as
if they belonged to the newly opened video.

The check runs ``frontend/js/app.js`` for real under node against a small DOM and
API stub, so it exercises the actual control flow (submit -> poll -> terminal
status -> render, then a History open -> render) rather than matching source
text. Nothing here touches the database, Supabase or the network: ``fetch`` is
never reached because ``PodLensApi`` is stubbed outright, and the test skips when
node is not on PATH.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
APP_JS = FRONTEND / "js" / "app.js"


# ---------------------------------------------------------------------------
# node harness
# ---------------------------------------------------------------------------

NODE_HARNESS = r"""
const fs = require("fs");

// --- minimal DOM ----------------------------------------------------------
// Every element is the same permissive fake: app.js only ever reads/writes
// textContent, innerHTML, hidden, disabled, value, style and listeners on them.
const listeners = {};          // id -> { event -> handler }
const elements = {};

function fakeElement(id) {
  const el = {
    id,
    textContent: "",
    innerHTML: "",
    value: "",
    hidden: false,
    disabled: false,
    title: "",
    className: "",
    dataset: {},
    style: {},
    children: [],
    classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
    addEventListener(event, handler) {
      listeners[id] = listeners[id] || {};
      listeners[id][event] = handler;
    },
    appendChild(child) { this.children.push(child); return child; },
    removeChild(child) { return child; },
    remove() {},
    closest: () => null,
    focus() {},
    click() {},
    querySelector: () => null,
    querySelectorAll: () => [],
    setAttribute() {},
    removeAttribute() {},
    get firstChild() { return this.children[0] || null; },
  };
  return el;
}

global.document = {
  getElementById(id) {
    if (!(id in elements)) elements[id] = fakeElement(id);
    return elements[id];
  },
  createElement: (tag) => fakeElement("<" + tag + ">"),
  createTextNode: (text) => {
    const node = fakeElement("#text");
    node.textContent = text;
    return node;
  },
  querySelectorAll: () => [],
  addEventListener(event, handler) {
    listeners.__document = listeners.__document || {};
    listeners.__document[event] = handler;
  },
};

global.window = { location: { search: "" } };
global.URLSearchParams = URLSearchParams;
global.setInterval = () => 1;         // the poller is driven by hand below
global.clearInterval = () => {};
global.confirm = () => false;
global.alert = () => {};

// --- stubbed collaborators ------------------------------------------------
const rendered = [];               // every processingTime handed to the dashboard

global.PodLensDashboard = {
  render(_data, processingTime) { rendered.push(processingTime); },
  escapeHtml: (s) => String(s == null ? "" : s),
};
global.PodLensComments = { init() {}, load() {} };

const DASHBOARD = { video: { video_id: "vid-1", title: "Episode one" } };

let statusQueue = [];
global.PodLensApi = {
  clearCache() {},
  startAnalysis: async () => ({ analysis_id: "an-1" }),
  getStatus: async () => statusQueue.shift(),
  getDashboard: async () => DASHBOARD,
  getHistory: async () => [],
  deleteHistory: async () => ({}),
};

// --- load the real module -------------------------------------------------
// app.js declares `const PodLensApp` at its top level. A direct eval keeps a
// const in its own scope, so the module is re-exported onto the global from
// inside the same eval, where the binding is visible.
eval(fs.readFileSync(process.argv[2], "utf8") + "\nglobal.PodLensApp = PodLensApp;");
const PodLensApp = global.PodLensApp;

(async () => {
  // 1. Run an analysis in this tab, exactly as the page does: fire the submit
  //    handler app.js registered, then let the poller see a completed status.
  await listeners.__document.DOMContentLoaded();

  const urlInput = document.getElementById("url-input");
  urlInput.value = "https://www.youtube.com/watch?v=abc12345678";

  statusQueue = [{ status: "completed", warnings: [] }];
  await listeners["analyze-form"].submit({ preventDefault() {} });
  // handleAnalyzeSubmit kicks off pollStatus without awaiting it.
  await new Promise((r) => setTimeout(r, 0));
  await new Promise((r) => setTimeout(r, 0));
  await new Promise((r) => setTimeout(r, 0));

  const measured = rendered.length ? rendered[rendered.length - 1] : null;

  // 2. Now open a different video from History. That path has no measured
  //    duration and calls loadResults with the analysis id only.
  await PodLensApp.loadResults("an-2");
  const fromHistory = rendered[rendered.length - 1];

  console.log(JSON.stringify({ rendered, measured, fromHistory }));
})().catch((err) => {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""


@pytest.fixture(scope="module")
def harness_result(tmp_path_factory) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not on PATH; no JavaScript execution available")

    script = tmp_path_factory.mktemp("proctime") / "check.js"
    script.write_text(NODE_HARNESS, encoding="utf-8")

    completed = subprocess.run(
        [node, str(script), str(APP_JS)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, (
        f"node harness failed:\n{completed.stdout}\n{completed.stderr}"
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_an_analysis_run_in_this_tab_reports_its_measured_duration(harness_result):
    """The stopwatch path still works: a run started here renders a number."""
    measured = harness_result["measured"]
    assert measured is not None, "a run finished in this tab rendered no duration"
    assert float(measured) >= 0.0


def test_a_video_opened_from_history_does_not_inherit_the_previous_duration(
    harness_result,
):
    """The bug: History reopened a video and showed the last run's seconds.

    ``loadResults`` is called without a duration there, so the dashboard must be
    handed null -- it renders a dash for that -- and never the number measured
    for the analysis before it.
    """
    measured = harness_result["measured"]
    from_history = harness_result["fromHistory"]

    assert from_history is None, (
        "a video opened from History was handed a processing time "
        f"({from_history!r}); it has no measured duration and must show a dash"
    )
    assert from_history != measured


def test_load_results_keeps_no_module_level_duration_to_fall_back_on():
    """No shared mutable duration survives between analyses in the source."""
    source = APP_JS.read_text(encoding="utf-8")
    assert "let lastProcessingTime" not in source, (
        "the per-run duration is module state again; it will leak across analyses"
    )
    body = source[source.index("async function loadResults("):source.index("async function handleAnalyzeSubmit(")]
    assert "lastProcessingTime" not in body, (
        "loadResults reads a duration it was not given"
    )
