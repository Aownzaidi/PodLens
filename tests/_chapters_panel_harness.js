// Drives the Discover page's column beside the player, and where opening an
// episode leaves the page -- the real js/discovery.js, in plain node, with a
// fake DOM and a measurable layout. Nothing here reaches a real service: the
// only request made is the episode detail, answered from a routing table.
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
    clickHandlers: [],
    addEventListener(event, fn) {
      if (event === "click") this.clickHandlers.push(fn);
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
    closest: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
    // A measurable layout: an element's own document position minus however far
    // the window is scrolled, which is what getBoundingClientRect reports.
    getBoundingClientRect() {
      const box = layout[this.id] || { top: 0, height: 0 };
      const top = box.top - (sandbox.window.scrollY || 0);
      return { top, bottom: top + box.height, height: box.height, left: 0, right: 0, width: 0 };
    },
  };
}

// Where things sit on the page, in document coordinates. The header is sticky,
// so its rect is reported relative to the viewport whatever the scroll is.
let layout = {};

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
  querySelector: (sel) => (sel === ".site-header" ? stickyHeader : null),
  querySelectorAll: () => [],
  head: makeEl("head"),
  body: makeEl("body"),
  documentElement: makeEl("html"),
};

// The sticky header never moves with the scroll, so it gets its own rect.
const stickyHeader = makeEl("site-header");
stickyHeader.getBoundingClientRect = () => ({ top: 0, bottom: 64, height: 64, left: 0, right: 0, width: 0 });

let fetchCalls = 0;
const scrollLog = [];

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
    scrollTo(a, b) {
      const target = typeof a === "object" && a !== null ? a.top : b;
      const smooth = typeof a === "object" && a !== null ? a.behavior === "smooth" : false;
      scrollLog.push({ top: target, smooth });
      sandbox.window.scrollY = target;
    },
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
  fetch: async (url) => {
    fetchCalls += 1;
    return { ok: true, status: 200, json: async () => sandbox.__route(String(url)) };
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
  scrollLog.length = 0;
  layout = {};
  sandbox.window.scrollY = 0;
  sandbox.__route = () => ({});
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

const CHAPTERS = [
  { seconds: 0, formatted_time: "0:00", label: "Introduction" },
  { seconds: 4000, formatted_time: "1:06:40", label: "Aliens" },
  { seconds: 5000, formatted_time: "1:23:20", label: "God" },
  { seconds: 6000, formatted_time: "1:40:00", label: "Diablo 4 and video games" },
];

const AI_TOPICS = [topic(1, "War & Wars", [100]), topic(2, "Grok & Questions", [200])];

function savedSummary(topics, status) {
  return {
    video_id: "lex400xxxxx",
    executive_summary: "x",
    detailed_summary: "y",
    key_takeaways: [],
    summary_mode: "transcript",
    topics_status: status || "ready",
    timestamp_available: true,
    topics: topics || [],
  };
}

// 1. The episode's own chapters stay, before, during and after a summary, and
//    the AI topics never appear in this card.
function scenarioChaptersSurviveASummary() {
  reset();
  T.renderSummaryOffer("");
  T.renderTimestamps(CHAPTERS);
  let s = T.chaptersState();
  check("the chapters are listed before a summary", s.descriptionCount === 4,
    `count=${s.descriptionCount}`);

  T.renderSummaryLoading("queued");
  s = T.chaptersState();
  check("and while one is being made", s.descriptionCount === 4, `count=${s.descriptionCount}`);

  T.renderSummaryResult(savedSummary(AI_TOPICS));
  s = T.chaptersState();
  check("and after it is ready", s.descriptionCount === 4, `count=${s.descriptionCount}`);
  check("the count is the chapters'", s.countShown === true && s.sourceShown === true);
  check("no AI topic is listed beside the player",
    s.listed.join(" | ").indexOf("War") === -1 && s.listed.join(" | ").indexOf("Grok") === -1,
    s.listed.join(" | "));
  check("the chapters are the episode's own",
    s.listed.join(" | ") ===
      "0:00 Introduction | 1:06:40 Aliens | 1:23:20 God | 1:40:00 Diablo 4 and video games",
    s.listed.join(" | "));
  check("and no button down to the topics is needed", s.seeTopicsShown === false);
}

// 2. No chapters and no summary.
function scenarioNoSummaryYet() {
  reset();
  T.renderTimestamps([]);
  T.renderSummaryOffer("");
  const s = T.chaptersState();
  check("the reader is pointed at the summary",
    s.note === "Get summary to see topics with times.", s.note);
  check("with no count", s.countShown === false);
  check("and no claim that anything came from YouTube", s.sourceShown === false);
  check("and nothing listed", s.descriptionCount === 0 && s.seeTopicsShown === false);
}

// 3. Topics being created.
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
  const s = T.chaptersState();
  check("and so does a pending topics answer", s.note === "Topics are being prepared.", s.note);
  check("still with no count or source line", s.countShown === false && s.sourceShown === false);
}

// 4. Topics ready: one small button down to the cards, and no list.
function scenarioTopicsReadyOffersTheButton() {
  reset();
  T.renderTimestamps([]);
  T.renderSummaryResult(savedSummary(AI_TOPICS));
  const s = T.chaptersState();
  check("a button down to the topic cards is offered", s.seeTopicsShown === true);
  check("nothing is listed here", s.descriptionCount === 0, `count=${s.descriptionCount}`);
  check("and no line is needed", s.note === "", s.note);
  check("no count or source line", s.countShown === false && s.sourceShown === false);

  // And it takes the reader to the cards, clear of the sticky header.
  layout["discovery-topics-wrap"] = { top: 2400, height: 800 };
  scrollLog.length = 0;
  // bindEvents() is not run here (it boots the whole page); the button's wiring
  // is checked in the Python test, and what it does is checked here.
  T.scrollToTopicCards();
  check("pressing it scrolls to the topic cards", scrollLog.length === 1, JSON.stringify(scrollLog));
  check("and clears the sticky header", scrollLog[0] && scrollLog[0].top === 2400 - 64 - 16,
    JSON.stringify(scrollLog));
}

// 5. A summary whose topics carry nothing to jump to.
function scenarioNoTopicsAtAll() {
  reset();
  T.renderTimestamps([]);
  T.renderSummaryResult(savedSummary([]));
  const s = T.chaptersState();
  check("an episode with no topics says so",
    s.note === "No timestamps available for this video.", s.note);
  check("and offers no button", s.seeTopicsShown === false);
}

// 6. Opening an episode leaves the player in view, not the top of the page.
async function scenarioOpeningStopsAtThePlayer() {
  reset();
  // The player frame sits below the browse chrome; the reader is part way down
  // the feed when they press an episode.
  layout["discovery-player-frame-wrap"] = { top: 300, height: 540 };
  sandbox.window.scrollY = 1800;
  sandbox.__route = (url) =>
    url.indexOf("/discovery/videos/") !== -1
      ? {
          video: {
            video_id: "lex400xxxxx", title: "Elon Musk: War, AI, Aliens", channel_title: "Lex",
            description: "d", youtube_url: "u", duration_seconds: 30000, view_count: 1,
            published_at: null,
          },
          embed_url: "e",
          timestamps: CHAPTERS,
          summary_status: "available",
          summary: savedSummary(AI_TOPICS),
          active_job_id: null,
          bookmarked: false,
          from_cache: true,
        }
      : {};

  await sandbox.__pld.openVideoPlayer("lex400xxxxx");
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));

  check("the page is not sent to the very top",
    scrollLog.every((entry) => entry.top !== 0), JSON.stringify(scrollLog));
  const last = scrollLog[scrollLog.length - 1];
  // 300 in the document, minus the 64px sticky header, minus the 12px gap.
  check("it stops with the player just below the sticky header",
    last && last.top === 300 - 64 - 12, JSON.stringify(scrollLog));
  check("and it is set again once the detail has rendered", scrollLog.length >= 2,
    JSON.stringify(scrollLog));
  const s = T.chaptersState();
  check("the real chapters are the ones beside the player", s.descriptionCount === 4,
    `count=${s.descriptionCount}`);
  check("and no AI topic reached that card",
    s.listed.join(" ").indexOf("Grok") === -1, s.listed.join(" "));
}

// 7. Reduced motion gets a jump, not a smooth scroll.
async function scenarioReducedMotionJumps() {
  reset();
  layout["discovery-player-frame-wrap"] = { top: 300, height: 540 };
  sandbox.window.matchMedia = () => ({ matches: true, addEventListener() {} });
  sandbox.__route = () => ({});
  await sandbox.__pld.openVideoPlayer("lex400xxxxx");
  await new Promise((r) => setImmediate(r));
  check("reduced motion is honoured", scrollLog.every((entry) => entry.smooth === false),
    JSON.stringify(scrollLog));
  sandbox.window.matchMedia = () => ({ matches: false, addEventListener() {} });
}

// 8. The topic-listing code is gone from this module altogether.
function scenarioNoTopicListingCodeRemains() {
  const source = fs.readFileSync(SOURCE, "utf8");
  check("no topic-times list element is filled",
    source.indexOf("discovery-topic-times-list") === -1);
  check("and no helper builds one", source.indexOf("topicTimeButton") === -1
    && source.indexOf("topicStartTimes") === -1);
}

(async () => {
  scenarioChaptersSurviveASummary();
  scenarioNoSummaryYet();
  scenarioTopicsBeingPrepared();
  scenarioTopicsReadyOffersTheButton();
  scenarioNoTopicsAtAll();
  await scenarioOpeningStopsAtThePlayer();
  await scenarioReducedMotionJumps();
  scenarioNoTopicListingCodeRemains();

  if (failures.length) {
    console.log("FAILURES:\n" + failures.map((f) => " - " + f).join("\n"));
    process.exit(1);
  }
  console.log("ALL_BEHAVIOUR_CHECKS_PASSED");
})().catch((err) => {
  console.log("HARNESS_ERROR: " + (err && err.stack ? err.stack : err));
  process.exit(2);
});
