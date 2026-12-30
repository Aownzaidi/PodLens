// The popup that names the step a long run is on, shared by the analysis
// pipeline (js/app.js) and the comment alignment run (js/alignment.js).
//
// It reports; it never drives. Closing it does not stop the run, and the run
// is not waiting on it: both callers keep their own poller and their own
// in-page status card, and simply tell this module what the server last said.
// Closed, the run moves to a pill in the corner that still names the step, so
// dismissing the popup never means losing track of it.
//
// Every string that reaches the DOM goes through textContent.
const PodLensProgress = (() => {
  "use strict";

  // Which caller the popup is currently showing. A second caller cannot
  // quietly steal it mid-run, and close() from a finished run cannot take
  // down a popup that now belongs to another one.
  let owner = null;
  let steps = [];
  let stepNodes = [];
  let minimised = false;
  let lastStepLabel = "";

  const el = (id) => document.getElementById(id);

  function setText(id, value) {
    const node = el(id);
    if (node) node.textContent = value || "";
  }

  /** Build the step rows once per run, in the order the server runs them. */
  function renderSteps() {
    const list = el("progress-steps");
    if (!list) return;
    while (list.firstChild) list.removeChild(list.firstChild);

    stepNodes = steps.map(([, label]) => {
      const item = document.createElement("li");
      item.className = "pl-step";
      item.dataset.state = "pending";

      const dot = document.createElement("span");
      dot.className = "pl-step-dot";
      // The tick is only visible once the step is done; until then the glyph
      // is there but transparent, so the row never changes width.
      dot.textContent = "\u2713";
      item.appendChild(dot);

      const text = document.createElement("span");
      text.textContent = label;
      item.appendChild(text);

      list.appendChild(item);
      return item;
    });
  }

  /**
   * Mark the steps from the one the server says it is on.
   *
   * A step is reached or it is not. Nothing here estimates how far through a
   * step the run is, because the server reports no such thing.
   */
  function markSteps(stage, finished) {
    const index = steps.findIndex(([key]) => key === stage);
    stepNodes.forEach((item, i) => {
      if (finished || (index >= 0 && i < index)) item.dataset.state = "done";
      else if (index >= 0 && i === index) item.dataset.state = "current";
      else item.dataset.state = "pending";
    });

    const current = index >= 0 ? steps[index][1] : "";
    if (current) lastStepLabel = current;
    else if (finished) lastStepLabel = "Finishing up";
  }

  function paintPill() {
    const pill = el("progress-pill");
    if (!pill) return;
    pill.hidden = !(owner && minimised);
    setText("progress-pill-text", lastStepLabel || "Working…");
  }

  function paintModal() {
    const modal = el("progress-modal");
    if (!modal) return;
    modal.hidden = !(owner && !minimised);
  }

  /**
   * Start, or update, the popup for a run.
   *
   * @param {object} options
   * @param {string} options.id     which caller this is; see `owner`
   * @param {string} options.title  what the run is, e.g. "Analyzing episode"
   * @param {Array}  options.steps  [[stageKey, label], ...] in running order
   */
  function start({ id, title, steps: sequence }) {
    if (owner !== id) {
      owner = id;
      minimised = false;
      lastStepLabel = "";
      steps = Array.isArray(sequence) ? sequence.slice() : [];
      renderSteps();
    }
    setText("progress-title", title || "Working");
    paintModal();
    paintPill();
  }

  /**
   * What the server last said: which stage, in this run's own vocabulary, the
   * sentence to show under the title, and any warnings worth repeating.
   */
  function update({ id, stage, text, note, finished }) {
    if (owner !== id) return;
    markSteps(stage, !!finished);
    setText("progress-text", text || "");
    const noteEl = el("progress-note");
    if (noteEl) {
      noteEl.textContent = note || "";
      noteEl.hidden = !note;
    }
    paintPill();
  }

  /** The run ended, one way or another. */
  function stop(id) {
    if (owner !== id) return;
    owner = null;
    minimised = false;
    lastStepLabel = "";
    paintModal();
    paintPill();
  }

  function minimise() {
    if (!owner) return;
    minimised = true;
    paintModal();
    paintPill();
  }

  function restore() {
    if (!owner) return;
    minimised = false;
    paintModal();
    paintPill();
  }

  function isRunning(id) {
    return id === undefined ? owner !== null : owner === id;
  }

  function bind() {
    el("progress-close")?.addEventListener("click", minimise);
    el("progress-pill")?.addEventListener("click", restore);
    // Escape closes the popup the same way the button does: to the pill, with
    // the run still going.
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && owner && !minimised) minimise();
    });
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", bind);
    } else {
      bind();
    }
  }

  return { start, update, stop, minimise, restore, isRunning };
})();
