// Drives the Discover page's column beside the player -- the real
// js/discovery.js, in plain node, with a fake DOM. Nothing here reaches the
// network: no fetch is called, because only the render functions are used, and
// the whole point of the change is that this column asks for nothing of its
// own and is drawn from the topics the page has already loaded.
const fs = require("fs");
const vm = require("vm");

const SOURCE = process.argv[2];

function makeEl(id) {
  return {
    id,
    hidden: false,
    disabled: false,
    textContent: "",
    value: "",
    className: "",
    type: "",
    style: { setProperty() {} },
    dataset: {},
    children: [],
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setAttribute() {},
    removeAttribute() {},
    getAttribute: () => null,
    addEventListener() {},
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
    closest: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
  };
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
  body: makeEl("body"),
  documentElement: makeEl("html"),
};

let fetchCalls = 0;

const sandbox = {
  console,
  document: documentFake,
  window: {
    addEventListener() {},
    removeEventListener() {},
    location: { href: "", search: "" },
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    innerWidth: 1440,
    scrollY: 0,
    scrollTo() {},
    getComputedStyle: () => ({ gridTemplateColumns: "240px 240px 240px 240px" }),
    setTimeout: () => 0,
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
  fetch: async () => {
    fetchCalls += 1;
    return { ok: true, status: 200, json: async () => ({}) };
  },
  setTimeout: () => 0,
  clearTimeout: () => {},
  setInterval: () => 0,
  clearInterval: () => {},
  Date,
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
  URLSearchParams,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox;

vm.createContext(sandbox);
vm.runInContext(
  fs.readFileSync(SOURCE, "utf8") + "\n;globalThis.__pld = PodLensDiscovery;",
  sandbox,
  { filename: "discovery.js" }
);

const T = sandbox.__pld._testing;

const failures = [];
function check(name, condition, detail) {
  if (!condition) failures.push(`${name}${detail ? " -- " + detail : ""}`);
}

function reset() {
  byId.clear();
  fetchCalls = 0;
  T.reset({});
}

function topic(id, label, starts) {
  return {
    id,
    label,
    keywords: [],
    summary: "",
    spans: starts.map((s) => ({ start_seconds: s, end_seconds: s + 60, segment_count: 1 })),
  };
}

// 1. The description's own chapters stay the first choice and are unchanged.
function scenarioDescriptionChaptersWin() {
  reset();
  T.renderSummaryOffer("");
  T.renderTimestamps([
    { seconds: 0, formatted_time: "0:00", label: "Intro" },
    { seconds: 600, formatted_time: "10:00", label: "The guest" },
  ]);
  // Topics with times also exist, and must not displace the description's.
  T.renderTopics([topic(1, "Consensus", [120])], "ready", { timestampAvailable: true });

  const s = T.chaptersState();
  check("the description's chapters are listed", s.descriptionCount === 2,
    `count=${s.descriptionCount}`);
  check("the topic times stay out of the way", s.topicTimesHidden === true);
  check("and nothing is explained away", s.note === "", s.note);
}

// 2. No chapters and no summary: say what would produce some.
function scenarioNoSummaryYet() {
  reset();
  T.renderTimestamps([]);
  T.renderSummaryOffer("");
  const s = T.chaptersState();
  check("the reader is pointed at the summary",
    s.note === "Get summary to see topics with times.", s.note);
  check("nothing is listed", s.descriptionCount === 0 && s.topicTimes.length === 0);
}

// 3. A summary being made, and topics still being worked out, both read the same.
function scenarioTopicsBeingPrepared() {
  reset();
  T.renderTimestamps([]);
  T.renderSummaryLoading("queued");
  check("a summary in progress says the topics are coming",
    T.chaptersState().note === "Topics are being prepared.", T.chaptersState().note);

  reset();
  T.renderTimestamps([]);
  T.renderSummaryLoading("queued");
  T.renderTopics([], "pending", { timestampAvailable: true });
  check("and so does a pending topics answer",
    T.chaptersState().note === "Topics are being prepared.", T.chaptersState().note);
}

// 4. Topics with real times are listed here, in time order.
function scenarioTopicTimesAreListedInOrder() {
  reset();
  T.renderTimestamps([]);
  T.renderTopics(
    [
      topic(1, "Later thing", [900, 1200]),
      topic(2, "Early thing", [60]),
      topic(3, "Middle thing", [305]),
    ],
    "ready",
    { timestampAvailable: true }
  );

  const s = T.chaptersState();
  check("the topics stand in for the chapters", s.topicTimesHidden === false);
  check("in time order, one per topic",
    s.topicTimes.join(" | ") === "1:00 Early thing | 5:05 Middle thing | 15:00 Later thing",
    s.topicTimes.join(" | "));
  check("and nothing is explained away", s.note === "", s.note);
  check("no request was made for them", fetchCalls === 0, `fetches=${fetchCalls}`);
}

// 5. Topics that carry no usable times say so plainly.
function scenarioFinishedWithoutTimes() {
  reset();
  T.renderTimestamps([]);
  T.renderTopics([topic(1, "A topic", [30])], "ready", { timestampAvailable: false });
  check("an episode with no clock says so",
    T.chaptersState().note === "No timestamps available for this video.",
    T.chaptersState().note);

  reset();
  T.renderTimestamps([]);
  T.renderTopics([{ id: 2, label: "No spans", keywords: [], summary: "", spans: [] }], "ready", {
    timestampAvailable: true,
  });
  check("and so does one whose topics have no spans",
    T.chaptersState().note === "No timestamps available for this video.",
    T.chaptersState().note);
}

// 6. The earliest start of each topic is the one shown.
function scenarioEarliestStartPerTopic() {
  const picked = T.topicStartTimes([topic(1, "A", [500, 20, 900])], true);
  check("the earliest start wins", picked.length === 1 && picked[0].seconds === 20,
    JSON.stringify(picked));
  check("no times without a clock", T.topicStartTimes([topic(1, "A", [20])], false).length === 0);
}

scenarioDescriptionChaptersWin();
scenarioNoSummaryYet();
scenarioTopicsBeingPrepared();
scenarioTopicTimesAreListedInOrder();
scenarioFinishedWithoutTimes();
scenarioEarliestStartPerTopic();

if (failures.length) {
  console.log("FAILURES:\n" + failures.map((f) => " - " + f).join("\n"));
  process.exit(1);
}
console.log("ALL_BEHAVIOUR_CHECKS_PASSED");
