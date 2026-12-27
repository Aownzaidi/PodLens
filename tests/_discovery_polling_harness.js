// Drives the Discover page's "building" polling with a fake clock and fake
// answers, in plain node with no extra packages.
const fs = require("fs");
const vm = require("vm");

const SOURCE = process.argv[2];

// --- a fake clock -------------------------------------------------------
let now = 0;
let nextTimerId = 1;
const timers = new Map();
let maxPending = 0;

function setTimeoutFake(fn, ms) {
  const id = nextTimerId++;
  timers.set(id, { fn, at: now + (ms || 0) });
  if (timers.size > maxPending) maxPending = timers.size;
  return id;
}
function clearTimeoutFake(id) {
  timers.delete(id);
}
const flush = () => new Promise((r) => setImmediate(r));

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
    timers.delete(dueId);
    now = t.at;
    t.fn();
    await flush();
    await flush();
  }
  now = target;
}

// --- a fake document ----------------------------------------------------
function makeEl(id) {
  return {
    id,
    hidden: false,
    disabled: false,
    textContent: "",
    value: "",
    className: "",
    title: "",
    type: "",
    href: "",
    src: "",
    alt: "",
    loading: "",
    style: { setProperty() {} },
    dataset: {},
    children: [],
    firstChild: null,
    get childNodes() {
      return this.children;
    },
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setAttribute() {},
    removeAttribute() {},
    getAttribute: () => null,
    addEventListener() {},
    removeEventListener() {},
    appendChild(child) {
      this.children.push(child);
      this.firstChild = this.children[0];
      return child;
    },
    removeChild(child) {
      this.children = this.children.filter((c) => c !== child);
      this.firstChild = this.children[0] || null;
      return child;
    },
    insertBefore(child) {
      return this.appendChild(child);
    },
    replaceChildren() {
      this.children = [];
      this.firstChild = null;
    },
    // A removed stand-in must not be handed back again: the page asks for the
    // skeleton to tell a first load from a later one.
    remove() {
      if (this.id) {
        removedIds.add(this.id);
        byId.delete(this.id);
      }
    },
    closest: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
    focus() {},
    scrollIntoView() {},
  };
}

const byId = new Map();
// The stand-in cards are removed before the first real list, so they must not
// be handed back for ever.
const removedIds = new Set();

const documentFake = {
  getElementById(id) {
    if (removedIds.has(id)) return null;
    if (!byId.has(id)) byId.set(id, makeEl(id));
    return byId.get(id);
  },
  createElement: (tag) => makeEl("new:" + tag),
  createElementNS: (ns, tag) => makeEl("svg:" + tag),
  createTextNode: (text) => ({ nodeType: 3, textContent: text }),
  createDocumentFragment: () => makeEl("fragment"),
  addEventListener() {},
  querySelector: () => null,
  querySelectorAll: () => [],
  body: makeEl("body"),
  documentElement: makeEl("html"),
};

function noticeText() {
  const box = byId.get("discovery-notice-banner");
  if (!box) return "";
  const own = box.textContent || "";
  const kids = box.children.map((c) => c.textContent || "").join(" ");
  return (own + " " + kids).trim();
}

function hasRetryButton() {
  const box = byId.get("discovery-notice-banner");
  if (!box) return false;
  return box.children.some((c) => (c.textContent || "") === "Try again");
}

// --- fake answers -------------------------------------------------------
let answer = { state: "building" };
let fetchCalls = 0;
let holdNext = null;
// How many columns the grid "has" right now, and the page's window listeners.
let fakeColumns = 4;
const windowListeners = new Map();

function fireWindow(type) {
  (windowListeners.get(type) || []).forEach((fn) => fn({ type }));
}

function jsonResponse(body) {
  return { ok: true, status: 200, json: async () => body };
}

async function fetchFake() {
  fetchCalls += 1;
  if (holdNext) {
    const gate = holdNext;
    holdNext = null;
    await gate.promise;
  }
  return jsonResponse(answer);
}

const sandbox = {
  console,
  document: documentFake,
  window: {
    addEventListener(type, fn) {
      if (!windowListeners.has(type)) windowListeners.set(type, []);
      windowListeners.get(type).push(fn);
    },
    removeEventListener() {},
    location: { href: "", search: "" },
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    // The layout engine the page reads its column count from.
    innerWidth: 1440,
    scrollY: 0,
    scrollTo() {},
    getComputedStyle: () => ({
      gridTemplateColumns: new Array(fakeColumns).fill("240px").join(" "),
    }),
  },
  navigator: { userAgent: "node" },
  localStorage: {
    _d: {},
    getItem(k) {
      return Object.prototype.hasOwnProperty.call(this._d, k) ? this._d[k] : null;
    },
    setItem(k, v) {
      this._d[k] = String(v);
    },
    removeItem(k) {
      delete this._d[k];
    },
  },
  fetch: fetchFake,
  setTimeout: setTimeoutFake,
  clearTimeout: clearTimeoutFake,
  setInterval: () => 0,
  clearInterval: () => {},
  // A real Date, but "now" is the fake clock.
  Date: new Proxy(Date, {
    get: (target, prop) => (prop === "now" ? () => now : Reflect.get(target, prop)),
  }),
  URLSearchParams,
  Promise,
  Error,
  Array,
  Object,
  JSON,
  Math,
  String,
  Number,
  Boolean,
  Set,
  Map,
  isNaN,
  parseInt,
  parseFloat,
  encodeURIComponent,
  decodeURIComponent,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox;

vm.createContext(sandbox);
// `const PodLensDiscovery = ...` is lexical, so it never becomes a property of
// the context; the trailing line hands it over.
vm.runInContext(
  fs.readFileSync(SOURCE, "utf8") + "\n;globalThis.__pld = PodLensDiscovery;",
  sandbox,
  { filename: "discovery.js" }
);

const T = sandbox.__pld._testing;

// --- the checks ---------------------------------------------------------
const failures = [];
function check(name, condition, detail) {
  if (!condition) failures.push(`${name}${detail ? " -- " + detail : ""}`);
}

const fakeVideo = {
  video_id: "vid0000001",
  title: "An Episode",
  channel_title: "A Channel",
  channel_id: "UC_X",
  description: "",
  published_at: "2026-12-01T00:00:00+00:00",
  thumbnail_url: "https://i.ytimg.com/vi/vid0000001/hqdefault.jpg",
  view_count: 1,
  like_count: 1,
  comment_count: 1,
  duration_seconds: 3600,
  timestamp_count: 0,
  has_description_timestamps: false,
  has_cached_summary: false,
  matched_interests: [],
  youtube_url: "https://www.youtube.com/watch?v=vid0000001",
};

function errorText() {
  const t = byId.get("discovery-error-text");
  return t ? t.textContent || "" : "";
}

function resetWorld(opts) {
  byId.clear();
  removedIds.clear();
  timers.clear();
  fetchCalls = 0;
  maxPending = 0;
  now = 0;
  holdNext = null;
  windowListeners.clear();
  T.reset(opts || {});
  // The player is closed on a normal page; setDiscoverTab bails out if it is open.
  documentFake.getElementById("discovery-player-view").hidden = true;
}

async function scenarioSixtySeconds() {
  resetWorld();
  answer = { state: "building" };

  await T.loadFeed();
  await flush();
  check("building shows the waiting message", noticeText().includes("Getting the latest podcasts"), noticeText());
  check("one timer after the first answer", timers.size === 1, `pending=${timers.size}`);
  const startedAt = T.state().waitStartedAt;

  // Twenty-nine polls: still inside the minute.
  await advance(58000);
  check("the clock is not reset by polling", T.state().waitStartedAt === startedAt,
    `started=${startedAt} now=${T.state().waitStartedAt}`);
  check("still waiting at 58s", noticeText().includes("Getting the latest podcasts"), noticeText());
  check("never more than one timer", maxPending === 1, `maxPending=${maxPending}`);

  // Past the minute.
  await advance(6000);
  check("gives up after 60s", noticeText().includes("This is taking longer than usual"), noticeText());
  check("offers a Try again button", hasRetryButton());
  check("no timer left after giving up", timers.size === 0, `pending=${timers.size}`);
  check("never more than one timer (end)", maxPending === 1, `maxPending=${maxPending}`);
}

async function scenarioReturnFromSaved() {
  resetWorld();
  answer = { state: "building" };

  await T.loadFeed();
  await flush();
  check("polling while building", timers.size === 1);

  T.setDiscoverTab("saved");
  check("Saved stops the polling", timers.size === 0, `pending=${timers.size}`);
  const callsBefore = fetchCalls;

  T.setDiscoverTab("foryou");
  await flush();
  await flush();
  check("coming back asks again", fetchCalls > callsBefore, `calls=${fetchCalls} before=${callsBefore}`);
  check("and polling runs again", timers.size === 1, `pending=${timers.size}`);
  check("still only one timer", maxPending === 1, `maxPending=${maxPending}`);
}

async function scenarioDoNotReloadWhenShown() {
  resetWorld();
  answer = { state: "fresh", videos: [fakeVideo], visible_count: 8, available_interests: [] };

  await T.loadFeed();
  await flush();
  check("a list arrived", T.state().videoCount === 1, `videos=${T.state().videoCount}`);
  check("the clock is reset once a list arrives", T.state().waitStartedAt === null);
  const callsBefore = fetchCalls;

  T.setDiscoverTab("saved");
  T.setDiscoverTab("foryou");
  await flush();
  await flush();
  check("no reload when a list is already shown", fetchCalls === callsBefore,
    `calls=${fetchCalls} before=${callsBefore}`);
}

async function scenarioLateAnswerIsDropped() {
  resetWorld();
  answer = { state: "fresh", videos: [fakeVideo], visible_count: 8, available_interests: [] };

  let release;
  holdNext = { promise: new Promise((r) => (release = r)) };
  const inFlight = T.loadFeed();
  await flush();

  // The reader starts something else while that answer is on its way.
  T.stopBuildPolling();
  release();
  await inFlight;
  await flush();

  check("a late answer does not fill the page", T.state().videoCount === 0,
    `videos=${T.state().videoCount}`);
  check("a late answer starts no timer", timers.size === 0, `pending=${timers.size}`);
}

async function scenarioHiddenTopicsTitle() {
  resetWorld({ interests: ["cybersecurity"], topics: [{ id: "cybersecurity", label: "Cybersecurity & Systems", description: "" }] });
  answer = {
    state: "fresh",
    videos: [fakeVideo],
    visible_count: 8,
    active_interests: ["cybersecurity"],
    available_interests: [],
  };

  await T.loadFeed();
  await flush();
  check("hidden topics do not claim the page", T.state().feedTitle === "Featured podcasts",
    `title=${T.state().feedTitle}`);
  check("and the count does not say from your topics",
    !T.state().feedMeta.includes("from your topics"), `meta=${T.state().feedMeta}`);
  check("no error on the way", errorText() === "", errorText());
}

async function scenarioShownTopicsTitle() {
  resetWorld({ interests: ["health"], topics: [{ id: "health", label: "Health", description: "" }] });
  answer = {
    state: "fresh",
    videos: [fakeVideo],
    visible_count: 8,
    active_interests: ["health"],
    available_interests: ["health"],
  };
  await T.loadFeed();
  await flush();
  check("an offered topic still says Picked for you", T.state().feedTitle === "Picked for you",
    `title=${T.state().feedTitle}`);
  check("and says from your topics", T.state().feedMeta.includes("from your topics"),
    `meta=${T.state().feedMeta}`);
}

function manyVideos(n) {
  const out = [];
  for (let i = 0; i < n; i += 1) {
    out.push(Object.assign({}, fakeVideo, {
      video_id: "vid000000" + i,
      title: "Episode " + i,
    }));
  }
  return out;
}

// The grid's first card spans the row, so the cards behind it must come in
// whole rows: 4 columns show 1 + 8, 3 show 1 + 9, 2 show 1 + 8, 1 shows 1 + 7.
async function scenarioFullRowsBeforeSeeMore() {
  const expected = { 4: 9, 3: 10, 2: 9, 1: 8 };
  for (const cols of [4, 3, 2, 1]) {
    resetWorld();
    fakeColumns = cols;
    answer = { state: "fresh", videos: manyVideos(25), visible_count: 8, available_interests: [] };
    await T.loadFeed();
    await flush();
    check(`${cols} columns fill whole rows`, T.state().cardCount === expected[cols],
      `columns=${cols} cards=${T.state().cardCount} wanted=${expected[cols]}`);
  }
  fakeColumns = 4;
}

// Changing the width changes the column count, and the grid is drawn again
// from the episodes already in hand -- without going back to the server.
async function scenarioResizeRedrawsWithoutARequest() {
  resetWorld();
  fakeColumns = 4;
  answer = { state: "fresh", videos: manyVideos(25), visible_count: 8, available_interests: [] };
  T.watchGridColumns();
  await T.loadFeed();
  await flush();
  check("four columns to start", T.state().cardCount === 9, `cards=${T.state().cardCount}`);
  const callsBefore = fetchCalls;

  fakeColumns = 3;
  fireWindow("resize");
  await advance(200);
  check("a resize refills the rows", T.state().cardCount === 10, `cards=${T.state().cardCount}`);
  check("and asks the server for nothing", fetchCalls === callsBefore,
    `calls=${fetchCalls} before=${callsBefore}`);
  fakeColumns = 4;
}

// A topic pressed, then Saved opened before the answer arrives: the answer is
// dropped, so coming back has to ask again and clear the waiting sign.
async function scenarioDroppedTopicRequestIsRetried() {
  resetWorld();
  answer = { state: "fresh", videos: [fakeVideo], visible_count: 8, available_interests: [] };
  await T.loadFeed();
  await flush();
  check("the first list is shown", T.state().videoCount === 1);

  // The reader presses a topic; the answer is still on its way.
  T.setInterests(["health"]);
  let release;
  holdNext = { promise: new Promise((r) => (release = r)) };
  const inFlight = T.loadFeed();
  await flush();

  T.setDiscoverTab("saved");
  release();
  await inFlight;
  await flush();
  check("the dropped answer did not land", T.state().loadedInterestsKey === "",
    `key=${T.state().loadedInterestsKey}`);

  const callsBefore = fetchCalls;
  answer = {
    state: "fresh",
    videos: manyVideos(3),
    visible_count: 8,
    available_interests: ["health"],
  };
  T.setDiscoverTab("foryou");
  await flush();
  await flush();
  check("coming back asks for the current topics again", fetchCalls > callsBefore,
    `calls=${fetchCalls} before=${callsBefore}`);
  check("and the list is the topic's", T.state().loadedInterestsKey === "health",
    `key=${T.state().loadedInterestsKey}`);
  check("the waiting sign is gone", T.state().loadingHidden === true);
}

(async () => {
  await scenarioSixtySeconds();
  await scenarioReturnFromSaved();
  await scenarioDoNotReloadWhenShown();
  await scenarioLateAnswerIsDropped();
  await scenarioHiddenTopicsTitle();
  await scenarioShownTopicsTitle();
  await scenarioFullRowsBeforeSeeMore();
  await scenarioResizeRedrawsWithoutARequest();
  await scenarioDroppedTopicRequestIsRetried();

  if (failures.length) {
    console.log("FAILURES:\n" + failures.map((f) => " - " + f).join("\n"));
    process.exit(1);
  }
  console.log("ALL_BEHAVIOUR_CHECKS_PASSED");
})().catch((err) => {
  console.log("HARNESS_ERROR: " + (err && err.stack ? err.stack : err));
  process.exit(2);
});
