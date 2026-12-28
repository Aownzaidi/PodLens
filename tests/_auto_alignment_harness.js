// Drives js/alignment.js -- the real module, in plain node -- against a fake
// clock, a fake DOM and a stubbed PodLensApi. Nothing here touches the network,
// the database or Supabase: PodLensApi is replaced outright, so no fetch exists
// to be called, and no paid endpoint can be reached.
//
// What is being checked is the automatic transcript/alignment driver added in
// the auto-transcript stage: that it starts the run exactly once per episode,
// that it never fetches a transcript by itself, that it stops when the reader
// leaves, and that the Timeline page shows the right state and the right
// (usually absent) button for each of them.
const fs = require("fs");
const vm = require("vm");

const SOURCE = process.argv[2];

// --- a fake clock, with repeating timers for setInterval ------------------
let now = 0;
let nextTimerId = 1;
const timers = new Map(); // id -> { fn, at, every }

function setTimeoutFake(fn, ms) {
  const id = nextTimerId++;
  timers.set(id, { fn, at: now + (ms || 0), every: null });
  return id;
}
function setIntervalFake(fn, ms) {
  const id = nextTimerId++;
  timers.set(id, { fn, at: now + (ms || 0), every: ms || 1 });
  return id;
}
function clearTimerFake(id) {
  timers.delete(id);
}

const flush = () => new Promise((r) => setImmediate(r));

async function settle(rounds) {
  for (let i = 0; i < (rounds || 8); i += 1) await flush();
}

async function advance(ms) {
  const target = now + ms;
  for (;;) {
    let dueId = null;
    let dueAt = Infinity;
    for (const [id, t] of timers) {
      if (t.at <= target && t.at < dueAt) {
        dueId = id;
        dueAt = t.at;
      }
    }
    if (dueId === null) break;
    const t = timers.get(dueId);
    now = t.at;
    if (t.every) t.at = now + t.every;
    else timers.delete(dueId);
    t.fn();
    await settle(6);
  }
  now = target;
  await settle(4);
}

// --- a fake document ------------------------------------------------------
const listeners = new Map(); // id -> { event -> [fn] }

function makeEl(id) {
  const el = {
    id,
    hidden: false,
    disabled: false,
    textContent: "",
    value: "",
    className: "",
    type: "",
    title: "",
    files: null,
    style: { setProperty() {}, flex: "" },
    dataset: {},
    children: [],
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setAttribute() {},
    removeAttribute() {},
    getAttribute: () => null,
    addEventListener(event, fn) {
      if (!listeners.has(id)) listeners.set(id, {});
      const forId = listeners.get(id);
      forId[event] = forId[event] || [];
      forId[event].push(fn);
    },
    removeEventListener() {},
    appendChild(child) {
      this.children.push(child);
      return child;
    },
    removeChild(child) {
      this.children = this.children.filter((c) => c !== child);
      return child;
    },
    get firstChild() {
      return this.children[0] || null;
    },
    get childNodes() {
      return this.children;
    },
    focus() {},
    click() {
      const forId = listeners.get(id) || {};
      (forId.click || []).forEach((fn) => fn({ preventDefault() {} }));
    },
    closest: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
  };
  return el;
}

const byId = new Map();
const documentFake = {
  getElementById(id) {
    if (!byId.has(id)) byId.set(id, makeEl(id));
    return byId.get(id);
  },
  createElement: (tag) => makeEl("new:" + tag),
  createElementNS: (ns, tag) => makeEl("svg:" + tag),
  createTextNode: (text) => ({ nodeType: 3, textContent: text }),
  addEventListener() {},
  querySelector: () => null,
  querySelectorAll: () => [],
};

// --- the stubbed API ------------------------------------------------------
// Every answer is set per scenario. The counters are what the checks read: a
// request that should never happen is caught by its count staying at zero.
const calls = {
  transcriptStatus: 0,
  alignmentStatus: 0,
  overview: 0,
  start: 0,
  acquire: 0,
  transcript: 0,
};

let answers = {};

function resetAnswers(over) {
  answers = Object.assign(
    {
      // A queue, so "preparing, preparing, ready" can be played out.
      transcriptStates: ["ready"],
      alignmentStatuses: [{ lifecycle_status: "not_started" }],
      overview: { currentness_status: "unavailable", run_id: null },
      startResult: { job_id: "job-1", lifecycle_status: "queued" },
      startError: null,
      acquireResult: { outcome_status: "available", message: "ok" },
      transcript: { transcript: { id: 7, version_number: 1, segment_count: 10, timestamp_available: true } },
      transcriptError: null,
    },
    over || {}
  );
}

function nextOf(list, fallback) {
  if (!list || list.length === 0) return fallback;
  return list.length === 1 ? list[0] : list.shift();
}

const apiStub = {
  clearCache() {},
  onCacheCleared() {},
  async getTranscriptStatus() {
    calls.transcriptStatus += 1;
    const state = nextOf(answers.transcriptStates, "none");
    if (state === null) {
      const err = new Error("status unavailable");
      err.status = 500;
      throw err;
    }
    return { transcript_state: state, whisper_available: true };
  },
  async getCommentAlignmentStatus() {
    calls.alignmentStatus += 1;
    return nextOf(answers.alignmentStatuses, { lifecycle_status: "not_started" });
  },
  async getCommentAlignmentOverview() {
    calls.overview += 1;
    return answers.overview;
  },
  async startCommentAlignment() {
    calls.start += 1;
    if (answers.startError) throw answers.startError;
    return answers.startResult;
  },
  async acquireTranscriptCaptions() {
    calls.acquire += 1;
    return answers.acquireResult;
  },
  async getTranscript() {
    calls.transcript += 1;
    if (answers.transcriptError) throw answers.transcriptError;
    return answers.transcript;
  },
  async cancelCommentAlignment() {
    return { cancel_requested: true };
  },
};

const windowListeners = new Map();
const sandbox = {
  console,
  document: documentFake,
  window: {
    addEventListener(type, fn) {
      if (!windowListeners.has(type)) windowListeners.set(type, []);
      windowListeners.get(type).push(fn);
    },
    removeEventListener() {},
    confirm: () => true,
  },
  PodLensApi: apiStub,
  PodLensApp: {
    getActiveVideoId: () => sandbox.__activeVideoId || null,
    getActiveVideoTitle: () => "An Episode",
  },
  PodLensCurrentness: {
    renderStrip() {},
    renderAccounting() {},
    STATUS_META: {},
  },
  PodLensTimeline: { prefetch() {}, showLoading() {}, refresh() {}, reset() {} },
  PodLensMatches: { prefetch() {}, showLoading() {}, refresh() {}, reset() {} },
  setTimeout: setTimeoutFake,
  clearTimeout: clearTimerFake,
  setInterval: setIntervalFake,
  clearInterval: clearTimerFake,
  Date: new Proxy(Date, {
    get: (target, prop) => (prop === "now" ? () => now : Reflect.get(target, prop)),
  }),
  Promise,
  Error,
  Symbol,
  Array,
  Object,
  JSON,
  Math,
  String,
  Number,
  Boolean,
  Set,
  Map,
  URLSearchParams,
  encodeURIComponent,
};
sandbox.globalThis = sandbox;

vm.createContext(sandbox);
vm.runInContext(
  fs.readFileSync(SOURCE, "utf8") + "\n;globalThis.__pla = PodLensAlignment;",
  sandbox,
  { filename: "alignment.js" }
);

const A = sandbox.__pla;
const T = A._testing;
A.init();

// --- the checks -----------------------------------------------------------
const failures = [];
function check(name, condition, detail) {
  if (!condition) failures.push(`${name}${detail ? " -- " + detail : ""}`);
}

function el(id) {
  return documentFake.getElementById(id);
}

function stageText() {
  const box = el("alignment-stage");
  return box.hidden === false ? box.textContent : "";
}

function visibleButtons() {
  return ["alignment-run-btn", "alignment-force-btn", "alignment-cancel-btn", "alignment-refresh-btn",
    "alignment-manage-transcript-btn"]
    .filter((id) => el(id).hidden === false)
    .map((id) => el(id).textContent || id);
}

function resetWorld(over) {
  byId.clear();
  listeners.clear();
  timers.clear();
  now = 0;
  Object.keys(calls).forEach((k) => {
    calls[k] = 0;
  });
  resetAnswers(over);
  T.reset();
  A.init();
  // The retired controls live inside a wrapper that is hidden in the page, so
  // the harness starts them hidden too; the checks below are about whether the
  // module reveals anything.
  el("alignment-force-btn").hidden = true;
  el("alignment-cancel-btn").hidden = true;
  el("alignment-refresh-btn").hidden = true;
  el("alignment-run-btn").hidden = true;
  el("alignment-manage-transcript-btn").hidden = true;
  // The label index.html ships with; the module only ever flips its `hidden`.
  el("alignment-manage-transcript-btn").textContent = "Upload / manage transcript";
}

/** Open the Timeline page on this episode, as app.js would. */
async function openView(videoId) {
  sandbox.__activeVideoId = videoId;
  el("view-alignment").hidden = false;
  T.setView(videoId);
  await A.load();
  await settle();
}

// 1. preparing, then ready, then exactly one automatic start.
async function scenarioPreparingThenReady() {
  resetWorld({
    transcriptStates: ["preparing", "preparing", "ready"],
    alignmentStatuses: [{ lifecycle_status: "not_started" }],
    overview: { currentness_status: "unavailable", run_id: null },
  });
  sandbox.__activeVideoId = "vid0000001";
  el("view-alignment").hidden = false;
  T.setView("vid0000001");

  A.autoPrepare("vid0000001");
  await settle();
  check("preparing is announced", stageText().indexOf("Transcript is being prepared") === 0, stageText());
  check("preparing offers no button", visibleButtons().length === 0, visibleButtons().join(","));
  check("nothing started while preparing", calls.start === 0, `start=${calls.start}`);

  // Two more checks, three seconds apart, then the transcript is ready.
  await advance(3000);
  check("checked again after 3s", calls.transcriptStatus === 2, `checks=${calls.transcriptStatus}`);
  await advance(3000);
  check("checked a third time", calls.transcriptStatus === 3, `checks=${calls.transcriptStatus}`);
  check("one run started once it was ready", calls.start === 1, `start=${calls.start}`);

  // And it is not started a second time, however long the page stays open.
  await advance(60000);
  check("still exactly one start", calls.start === 1, `start=${calls.start}`);
}

// 2. a run that failed is not started again by itself.
async function scenarioNoSecondStartAfterFailure() {
  resetWorld({
    transcriptStates: ["ready"],
    alignmentStatuses: [
      { lifecycle_status: "not_started" },
      { lifecycle_status: "failed", error_message: "the worker gave up" },
    ],
    overview: { currentness_status: "unavailable", run_id: null },
    startResult: { job_id: "job-f", lifecycle_status: "queued" },
  });
  await openView("vid0000002");
  A.autoPrepare("vid0000002");
  await settle();
  check("one start", calls.start === 1, `start=${calls.start}`);

  // The poller sees it fail.
  await advance(3000);
  check("the failure is not retried on its own", calls.start === 1, `start=${calls.start}`);
  await advance(120000);
  check("still not retried", calls.start === 1, `start=${calls.start}`);
  check("and Try again is offered", visibleButtons().indexOf("Try again") !== -1,
    visibleButtons().join(","));
}

// 3. a run already going is followed, not duplicated.
async function scenarioAlreadyActiveRun() {
  resetWorld({
    transcriptStates: ["ready"],
    alignmentStatuses: [{ lifecycle_status: "running", job_id: "job-other" }],
    overview: { currentness_status: "processing", run_id: 4 },
  });
  sandbox.__activeVideoId = "vid0000003";
  el("view-alignment").hidden = true; // the reader is on Overview
  T.setView(null);

  A.autoPrepare("vid0000003");
  await settle();
  check("an active run is not duplicated", calls.start === 0, `start=${calls.start}`);
  check("and it is followed", T.state().autoPhase === "alignment", T.state().autoPhase);
  await advance(3000);
  check("the follow keeps asking", calls.alignmentStatus >= 2, `status=${calls.alignmentStatus}`);
  check("and still starts nothing", calls.start === 0, `start=${calls.start}`);
}

// 4. "none": no transcript is ever fetched without a press, and a double click
//    sends exactly one request.
async function scenarioNoneNeedsAPress() {
  const notFound = new Error("no transcript");
  notFound.status = 404;
  resetWorld({
    transcriptStates: ["none"],
    transcriptError: notFound,
    alignmentStatuses: [{ lifecycle_status: "not_started" }],
    overview: { currentness_status: "unavailable", run_id: null },
  });
  await openView("vid0000004");
  A.autoPrepare("vid0000004");
  await settle();
  await advance(30000);

  check("no transcript was fetched by itself", calls.acquire === 0, `acquire=${calls.acquire}`);
  check("and no run was started", calls.start === 0, `start=${calls.start}`);
  check("one button is offered", visibleButtons().join(",") === "Align comments",
    visibleButtons().join(","));

  // A double click: two presses, one request.
  el("alignment-run-btn").click();
  el("alignment-run-btn").click();
  await settle(12);
  check("a double click sends one request", calls.acquire === 1, `acquire=${calls.acquire}`);
}

// 5. leaving the page stops the checks.
async function scenarioLeavingStopsTheChecks() {
  resetWorld({
    transcriptStates: ["preparing"],
    alignmentStatuses: [{ lifecycle_status: "not_started" }],
  });
  sandbox.__activeVideoId = "vid0000005";
  T.setView("vid0000005");
  A.autoPrepare("vid0000005");
  await settle();
  const before = calls.transcriptStatus;
  check("checking while preparing", before >= 1, `checks=${before}`);

  (windowListeners.get("pagehide") || []).forEach((fn) => fn({ type: "pagehide" }));
  await advance(30000);
  check("leaving stops the checks", calls.transcriptStatus === before,
    `checks=${calls.transcriptStatus} before=${before}`);
  check("and leaves no timer behind", timers.size === 0, `pending=${timers.size}`);
}

// 5b. opening another video stops the checks for the first one.
async function scenarioAnotherVideoStopsTheChecks() {
  resetWorld({ transcriptStates: ["preparing"] });
  sandbox.__activeVideoId = "vid0000051";
  T.setView("vid0000051");
  A.autoPrepare("vid0000051");
  await settle();
  const before = calls.transcriptStatus;

  sandbox.__activeVideoId = "vid0000052";
  A.onActiveVideoChanged("vid0000052");
  await settle();
  await advance(30000);
  check("another video stops the first one's checks", calls.transcriptStatus === before,
    `checks=${calls.transcriptStatus} before=${before}`);
}

// 6. "unavailable": the upload panel, and no automatic fetching.
async function scenarioUnavailableOffersUpload() {
  const notFound = new Error("no transcript");
  notFound.status = 404;
  resetWorld({
    transcriptStates: ["unavailable"],
    transcriptError: notFound,
    alignmentStatuses: [{ lifecycle_status: "not_started" }],
    overview: { currentness_status: "unavailable", run_id: null },
  });
  await openView("vid0000006");
  A.autoPrepare("vid0000006");
  await settle();

  check("the reader is told no English transcript was found",
    stageText().indexOf("We could not find an English transcript") === 0, stageText());
  check("the upload panel is open", el("alignment-transcript-panel").hidden === false);
  check("and it is the only thing offered",
    visibleButtons().join(",") === "Upload / manage transcript", visibleButtons().join(","));
  check("nothing was fetched", calls.acquire === 0, `acquire=${calls.acquire}`);
}

// 7. a finished alignment shows the results and no buttons at all.
async function scenarioFinishedShowsNoButtons() {
  resetWorld({
    transcriptStates: ["ready"],
    alignmentStatuses: [{ lifecycle_status: "completed" }],
    overview: { currentness_status: "current_verified", run_id: 11, total_comments: 10 },
  });
  await openView("vid0000007");
  A.autoPrepare("vid0000007");
  await settle();
  await advance(5000);

  check("a current result starts nothing", calls.start === 0, `start=${calls.start}`);
  check("a finished page offers no buttons", visibleButtons().length === 0,
    visibleButtons().join(","));
  check("and says nothing above the chart", stageText() === "", stageText());
  check("the action row is hidden", el("alignment-action-row").hidden === true);
}

// 8. preparing for over two minutes gives up and offers Try again.
async function scenarioPreparingTimesOut() {
  resetWorld({
    transcriptStates: ["preparing"],
    alignmentStatuses: [{ lifecycle_status: "not_started" }],
  });
  await openView("vid0000008");
  A.autoPrepare("vid0000008");
  await settle();

  await advance(119000);
  check("still waiting just under two minutes",
    stageText().indexOf("Transcript is being prepared") === 0, stageText());
  check("and nothing has been started", calls.start === 0, `start=${calls.start}`);

  await advance(4000);
  check("gives up after two minutes",
    stageText().indexOf("The transcript is taking longer than expected") === 0, stageText());
  check("offers Try again", visibleButtons().indexOf("Try again") !== -1,
    visibleButtons().join(","));
  check("and stops checking", timers.size === 0, `pending=${timers.size}`);
  const after = calls.transcriptStatus;
  await advance(60000);
  check("for good", calls.transcriptStatus === after,
    `checks=${calls.transcriptStatus} after=${after}`);
}

// 9. an out-of-date result is brought up to date once, by itself.
async function scenarioStaleIsRealignedOnce() {
  resetWorld({
    transcriptStates: ["ready"],
    alignmentStatuses: [{ lifecycle_status: "not_started" }],
    overview: { currentness_status: "stale", run_id: 3 },
    startResult: { job_id: "job-s", lifecycle_status: "queued" },
  });
  await openView("vid0000009");
  A.autoPrepare("vid0000009");
  await settle();
  check("an out-of-date result is realigned", calls.start === 1, `start=${calls.start}`);
  await advance(60000);
  check("exactly once", calls.start === 1, `start=${calls.start}`);
}

// 11. the panel's Close button is only ever offered with the panel open.
async function scenarioCloseButtonFollowsThePanel() {
  const notFound = new Error("no transcript");
  notFound.status = 404;
  const panelOpen = () => el("alignment-transcript-panel").hidden === false;
  const closeOffered = () => el("alignment-close-ingest-btn").hidden === false;

  // a) A transcript exists: the panel is shut, so there is nothing to close.
  resetWorld({
    transcriptStates: ["ready"],
    alignmentStatuses: [{ lifecycle_status: "completed" }],
    overview: { currentness_status: "current_verified", run_id: 2 },
  });
  await openView("vid000000c");
  check("a finished page keeps the panel shut", panelOpen() === false);
  check("and offers no Close button", closeOffered() === false);

  // b) No English transcript: the panel is opened, so Close belongs with it.
  resetWorld({
    transcriptStates: ["unavailable"],
    transcriptError: notFound,
    alignmentStatuses: [{ lifecycle_status: "not_started" }],
    overview: { currentness_status: "unavailable", run_id: null },
  });
  await openView("vid000000d");
  A.autoPrepare("vid000000d");
  await settle();
  check("an open panel offers Close", panelOpen() === true && closeOffered() === true,
    `open=${panelOpen()} close=${closeOffered()}`);

  // c) Nothing tried yet: the panel is shut again, and so is Close.
  resetWorld({
    transcriptStates: ["none"],
    transcriptError: notFound,
    alignmentStatuses: [{ lifecycle_status: "not_started" }],
    overview: { currentness_status: "unavailable", run_id: null },
  });
  await openView("vid000000e");
  A.autoPrepare("vid000000e");
  await settle();
  check("a shut panel offers no Close", panelOpen() === false && closeOffered() === false,
    `open=${panelOpen()} close=${closeOffered()}`);
}

// 10. coming back to an episode in the same page load does not start it again.
//     This is the one-start budget itself: the driver is restarted from scratch
//     for every episode opened, so only a record of which videos have already
//     had their automatic start can stop a second one here.
async function scenarioComingBackStartsNothing() {
  resetWorld({
    transcriptStates: ["ready"],
    alignmentStatuses: [{ lifecycle_status: "not_started" }],
    overview: { currentness_status: "unavailable", run_id: null },
  });
  await openView("vid000000a");
  A.autoPrepare("vid000000a");
  await settle();
  check("the first episode is aligned", calls.start === 1, `start=${calls.start}`);

  // Another episode is opened ...
  sandbox.__activeVideoId = "vid000000b";
  A.onActiveVideoChanged("vid000000b");
  await openView("vid000000b");
  A.autoPrepare("vid000000b");
  await settle();
  check("the second episode is aligned too", calls.start === 2, `start=${calls.start}`);

  // ... and then the reader goes back to the first one.
  sandbox.__activeVideoId = "vid000000a";
  A.onActiveVideoChanged("vid000000a");
  await openView("vid000000a");
  A.autoPrepare("vid000000a");
  await settle();
  await advance(30000);
  check("coming back does not start it again", calls.start === 2, `start=${calls.start}`);
}

(async () => {
  await scenarioPreparingThenReady();
  await scenarioNoSecondStartAfterFailure();
  await scenarioAlreadyActiveRun();
  await scenarioNoneNeedsAPress();
  await scenarioLeavingStopsTheChecks();
  await scenarioAnotherVideoStopsTheChecks();
  await scenarioUnavailableOffersUpload();
  await scenarioFinishedShowsNoButtons();
  await scenarioPreparingTimesOut();
  await scenarioStaleIsRealignedOnce();
  await scenarioComingBackStartsNothing();
  await scenarioCloseButtonFollowsThePanel();

  if (failures.length) {
    console.log("FAILURES:\n" + failures.map((f) => " - " + f).join("\n"));
    process.exit(1);
  }
  console.log("ALL_BEHAVIOUR_CHECKS_PASSED");
})().catch((err) => {
  console.log("HARNESS_ERROR: " + (err && err.stack ? err.stack : err));
  process.exit(2);
});
