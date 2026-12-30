// Drives the shared run-progress popup -- the real js/progress-modal.js, in
// plain node, with a fake DOM. Nothing here reaches a service: the module
// only reads and writes elements, so a stub DOM is the whole world it needs.
const fs = require("fs");
const vm = require("vm");

const SOURCE = process.argv[2];

function makeEl(id) {
  return {
    id,
    hidden: false,
    textContent: "",
    className: "",
    dataset: {},
    children: [],
    handlers: {},
    addEventListener(event, fn) {
      (this.handlers[event] = this.handlers[event] || []).push(fn);
    },
    click() {
      (this.handlers.click || []).forEach((fn) => fn({}));
    },
    setAttribute() {},
    removeAttribute() {},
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
  };
}

const elements = new Map();
[
  "progress-modal",
  "progress-pill",
  "progress-pill-text",
  "progress-title",
  "progress-text",
  "progress-note",
  "progress-steps",
  "progress-close",
].forEach((id) => elements.set(id, makeEl(id)));

const documentHandlers = {};
const sandbox = {
  console,
  document: {
    readyState: "complete",
    getElementById: (id) => elements.get(id) || null,
    createElement: () => makeEl(""),
    addEventListener(event, fn) {
      (documentHandlers[event] = documentHandlers[event] || []).push(fn);
    },
  },
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(
  fs.readFileSync(SOURCE, "utf8") + "\n;globalThis.__plp = PodLensProgress;",
  sandbox
);
const progress = sandbox.__plp;

const failures = [];
function check(label, ok) {
  if (!ok) failures.push(label);
}

const el = (id) => elements.get(id);
const stepStates = () => el("progress-steps").children.map((c) => c.dataset.state);
const pressEscape = () =>
  (documentHandlers.keydown || []).forEach((fn) => fn({ key: "Escape" }));

const ANALYSIS = [
  ["collecting", "Collecting"],
  ["preprocessing", "Cleaning"],
  ["spam_detection", "Filtering spam"],
  ["sentiment_analysis", "Reading sentiment"],
  ["generating_insights", "Writing insights"],
];

function scenarioStepsWalkForward() {
  progress.start({ id: "analysis", title: "Analyzing episode", steps: ANALYSIS });
  check("the popup opens", el("progress-modal").hidden === false);
  check("the pill stays down while it is open", el("progress-pill").hidden === true);
  check("one row per stage", el("progress-steps").children.length === 5);
  check("the title is the run's", el("progress-title").textContent === "Analyzing episode");

  progress.update({ id: "analysis", stage: "collecting", text: "Collecting comments…" });
  check(
    "the first stage is current and nothing is done yet",
    stepStates().join(",") === "current,pending,pending,pending,pending"
  );
  check("the sentence is shown", el("progress-text").textContent === "Collecting comments…");

  progress.update({ id: "analysis", stage: "spam_detection", text: "Filtering…" });
  check(
    "earlier stages are done, later ones are not",
    stepStates().join(",") === "done,done,current,pending,pending"
  );

  progress.update({ id: "analysis", stage: "completed", finished: true });
  check("a finished run has every stage done", stepStates().every((s) => s === "done"));
}

function scenarioBeforeTheFirstStage() {
  progress.stop("analysis");
  progress.start({ id: "analysis", title: "Analyzing episode", steps: ANALYSIS });
  // "pending" is the queued status, not one of the pipeline's own stages, so
  // no row may claim to be current yet.
  progress.update({ id: "analysis", stage: "pending", text: "Queued…" });
  check(
    "a queued run highlights nothing",
    stepStates().every((s) => s === "pending")
  );
}

function scenarioWarningsAreRepeated() {
  progress.update({ id: "analysis", stage: "collecting", text: "x", note: "Note: 2 skipped." });
  check("a warning shows", el("progress-note").hidden === false);
  check("and says what the server said", el("progress-note").textContent === "Note: 2 skipped.");
  progress.update({ id: "analysis", stage: "collecting", text: "x" });
  check("and goes when there is none", el("progress-note").hidden === true);
}

function scenarioClosingDoesNotStopTheRun() {
  progress.start({ id: "analysis", title: "Analyzing episode", steps: ANALYSIS });
  progress.update({ id: "analysis", stage: "sentiment_analysis", text: "Reading…" });

  el("progress-close").click();
  check("the popup goes", el("progress-modal").hidden === true);
  check("the pill arrives", el("progress-pill").hidden === false);
  check("and still names the step", el("progress-pill-text").textContent === "Reading sentiment");
  check("the run is still owned", progress.isRunning("analysis") === true);

  // The run keeps reporting while minimised, and the pill keeps up.
  progress.update({ id: "analysis", stage: "generating_insights", text: "Writing…" });
  check("the pill follows the run", el("progress-pill-text").textContent === "Writing insights");
  check("the popup stays closed", el("progress-modal").hidden === true);

  el("progress-pill").click();
  check("clicking the pill brings it back", el("progress-modal").hidden === false);
  check("and the pill goes", el("progress-pill").hidden === true);
}

function scenarioEscapeMinimisesRatherThanEnds() {
  progress.start({ id: "analysis", title: "Analyzing episode", steps: ANALYSIS });
  progress.update({ id: "analysis", stage: "collecting", text: "x" });
  pressEscape();
  check("Escape closes the popup", el("progress-modal").hidden === true);
  check("to the pill", el("progress-pill").hidden === false);
  check("without ending the run", progress.isRunning("analysis") === true);
}

function scenarioStopClearsBoth() {
  progress.stop("analysis");
  check("the popup is gone", el("progress-modal").hidden === true);
  check("the pill is gone", el("progress-pill").hidden === true);
  check("and nothing is running", progress.isRunning() === false);
}

function scenarioOneRunCannotCloseAnother() {
  progress.start({ id: "alignment", title: "Aligning comments", steps: ANALYSIS });
  // The analysis finished and hid its own card; that must not take down the
  // alignment run's popup, which now owns the surface.
  progress.stop("analysis");
  check("the other run's popup survives", el("progress-modal").hidden === false);
  check("and it still owns it", progress.isRunning("alignment") === true);

  progress.update({ id: "analysis", stage: "collecting", text: "stale" });
  check(
    "a stale update from the finished run is ignored",
    el("progress-text").textContent !== "stale"
  );

  progress.stop("alignment");
  check("its own stop does close it", el("progress-modal").hidden === true);
}

scenarioStepsWalkForward();
scenarioBeforeTheFirstStage();
scenarioWarningsAreRepeated();
scenarioClosingDoesNotStopTheRun();
scenarioEscapeMinimisesRatherThanEnds();
scenarioStopClearsBoth();
scenarioOneRunCannotCloseAnother();

if (failures.length) {
  console.log("FAILURES:\n" + failures.map((f) => " - " + f).join("\n"));
  process.exit(1);
}
console.log("ALL_BEHAVIOUR_CHECKS_PASSED");
