// Entrance and value animations for the workspace.
//
// Purely presentational: every animation reads a value the rendering modules
// have *already* written, plays it back, and leaves the DOM exactly as it found
// it. In particular the count-up restores the precise string dashboard.js or
// report.js set, so no displayed number is ever this module's own formatting.
//
// Honours prefers-reduced-motion by doing nothing at all -- not by animating
// faster -- so a reduced-motion user never sees a value start at zero.
const PodLensMotion = (() => {
  "use strict";

  const COUNT_MS = 700;
  const STAGGER_MS = 40;
  const MAX_STAGGER_STEPS = 12; // beyond this the wait is longer than the payoff

  // Cards that fade in, in document order, per view.
  const CARD_SELECTOR = [
    ".hero",
    ".tile",
    ".tile-ink",
    ".breakdown-card",
    ".insight-card",
    ".cyber-card",
    ".important-card",
    ".video-card",
    ".empty-state-box",
    ".active-target-banner",
    ".report-kpi-card",
    ".tl-panel",
    ".mx-panel",
    ".accounting-panel",
  ].join(",");

  // Figures that count up once when their page appears. The donut's centre
  // percentage and the two spam-tile totals are the only big numbers on the
  // Overview; the report keeps its own.
  const NUMBER_SELECTOR = ".donut-centre-value, .dot-stat strong, .report-kpi-val";
  const BAR_SELECTOR = ".bar-fill, .report-bar-fill";

  // Element -> requestAnimationFrame handle, so a re-render mid-count cancels the
  // previous one instead of two loops fighting over the same textContent.
  const running = new WeakMap();

  function prefersReducedMotion() {
    return (
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  function easeOut(t) {
    return 1 - Math.pow(1 - t, 3);
  }

  // --- Count-up ------------------------------------------------------------

  /**
   * Split a rendered value into the bits around its number.
   * "1,234" -> {prefix:"", digits:"1,234", suffix:"", value:1234, decimals:0}
   * "3.8s"  -> {prefix:"", digits:"3.8",   suffix:"s", value:3.8, decimals:1}
   * "-"     -> null (nothing to count)
   */
  function parseValue(text) {
    const match = /^(\D*?)(\d[\d,]*(?:\.\d+)?)(.*)$/.exec(text);
    if (!match) return null;

    const [, prefix, digits, suffix] = match;
    const plain = digits.replace(/,/g, "");
    const value = Number(plain);
    if (!isFinite(value)) return null;

    const dot = plain.indexOf(".");
    return {
      prefix,
      suffix,
      value,
      decimals: dot === -1 ? 0 : plain.length - dot - 1,
      grouped: digits.indexOf(",") !== -1,
    };
  }

  function formatStep(parts, current) {
    const body = parts.grouped
      ? current.toLocaleString(undefined, {
          minimumFractionDigits: parts.decimals,
          maximumFractionDigits: parts.decimals,
        })
      : current.toFixed(parts.decimals);
    return `${parts.prefix}${body}${parts.suffix}`;
  }

  function countUp(el) {
    const finalText = el.textContent;
    const parts = parseValue(finalText.trim());

    // Cancel any count already running on this element before starting another.
    const previous = running.get(el);
    if (previous) {
      window.cancelAnimationFrame(previous);
      running.delete(el);
    }

    // Nothing numeric ("-", "n/a"), or a plain zero: leave it alone.
    if (!parts || parts.value === 0) return;

    const start = performance.now();

    const tick = (now) => {
      const progress = Math.min(1, (now - start) / COUNT_MS);
      if (progress >= 1) {
        // Restore the exact string that was there before, character for
        // character, rather than reformatting the final value.
        el.textContent = finalText;
        running.delete(el);
        return;
      }
      el.textContent = formatStep(parts, parts.value * easeOut(progress));
      running.set(el, window.requestAnimationFrame(tick));
    };

    el.textContent = formatStep(parts, 0);
    running.set(el, window.requestAnimationFrame(tick));
  }

  function animateNumbers(scope) {
    scope.querySelectorAll(NUMBER_SELECTOR).forEach(countUp);
  }

  // --- Bars and the spam ring ---------------------------------------------

  /**
   * Replay each bar's width from 0. The widths are read off the elements, so the
   * rendering modules stay the only thing that decides what a bar means.
   */
  function animateBars(scope) {
    const bars = Array.prototype.slice.call(scope.querySelectorAll(BAR_SELECTOR));

    const targets = bars.map((bar) => bar.style.width).filter(Boolean);
    if (!targets.length) return;

    bars.forEach((bar) => {
      if (bar.style.width) bar.style.width = "0%";
    });

    // One forced reflow for the whole batch, so the browser has a start value to
    // transition from; doing it per element would be a reflow per bar.
    void scope.offsetWidth;

    bars.forEach((bar, index) => {
      const target = targets[index];
      if (!target) return;
      const delay = Math.min(index, MAX_STAGGER_STEPS) * STAGGER_MS;
      window.setTimeout(() => {
        bar.style.width = target;
      }, delay);
    });
  }

  // --- Card entrance -------------------------------------------------------

  function animateCards(scope) {
    const cards = scope.querySelectorAll(CARD_SELECTOR);
    cards.forEach((card, index) => {
      // Restart cleanly if the card is still mid-animation from a previous visit.
      card.classList.remove("pl-enter");
      card.style.animationDelay = `${Math.min(index, MAX_STAGGER_STEPS) * STAGGER_MS}ms`;

      const done = () => {
        card.classList.remove("pl-enter");
        card.style.animationDelay = "";
        card.removeEventListener("animationend", done);
      };
      card.addEventListener("animationend", done);
      card.classList.add("pl-enter");
    });
  }

  // --- Entry points --------------------------------------------------------

  /** Animate everything inside one element. */
  function animateScope(scope) {
    if (!scope || prefersReducedMotion()) return;
    animateCards(scope);
    animateNumbers(scope);
    animateBars(scope);
  }

  /** Called by app.js whenever a view becomes the visible one. */
  function animateView(viewId) {
    if (prefersReducedMotion()) return;
    const view = document.getElementById(viewId);
    if (!view) return;
    animateScope(view);
  }

  /**
   * The report and the history list arrive after their view is already on
   * screen, so they are animated when their container gains children rather
   * than when the view opens.
   */
  function observeLateContent() {
    if (prefersReducedMotion() || typeof MutationObserver !== "function") return;

    // The wave is deliberately not here: its bars grow via a CSS animation with
    // a per-bar delay, which needs no JavaScript at all.
    ["report-content", "quick-history-list"].forEach((id) => {
      const target = document.getElementById(id);
      if (!target) return;
      const observer = new MutationObserver((mutations) => {
        const added = mutations.some((m) => m.addedNodes && m.addedNodes.length);
        if (added) animateScope(target);
      });
      observer.observe(target, { childList: true });
    });
  }

  // --- Scroll reveal -------------------------------------------------------

  // The Overview's stacked sections, each of which fades up ONCE as it comes
  // into view. The hero is excluded: it is already animated by animateCards
  // when the view opens, and two animations on one element fight over opacity.
  const REVEAL_SELECTOR = ".overview > *:not(.hero)";

  /**
   * Fade each section up the first time it is scrolled into view.
   *
   * The hiding class is added by JavaScript, never by the stylesheet: if this
   * never runs -- scripts blocked, no IntersectionObserver, reduced motion --
   * the sections are simply visible, rather than permanently invisible.
   */
  function observeReveals() {
    const nodes = document.querySelectorAll(REVEAL_SELECTOR);
    if (!nodes.length) return;

    if (prefersReducedMotion() || typeof IntersectionObserver !== "function") return;

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("is-revealed");
          // Once only: a section does not fade again on the way back up.
          observer.unobserve(entry.target);
        });
      },
      { threshold: 0.08 }
    );

    nodes.forEach((el) => {
      el.classList.add("will-reveal");
      observer.observe(el);
    });
  }

  if (typeof document !== "undefined" && document.addEventListener) {
    document.addEventListener("DOMContentLoaded", observeLateContent);
    document.addEventListener("DOMContentLoaded", observeReveals);
  }

  return { animateView, animateScope, animateNumbers, animateBars, prefersReducedMotion };
})();
