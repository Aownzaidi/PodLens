// The hero decoration shared by My videos and Discover.
//
// Both pages open with the same gradient hero, the same bar wave across its
// foot and the same white sheet sliding over it. The look lives in
// css/styles.css (.home-hero / .home-wave / .home-sheet); the two moving parts
// live here, so neither page keeps its own copy of them.
//
// Nothing in this file reads, writes or displays data. The wave is a podcast
// motif drawn from a fixed formula, which is why its element is aria-hidden
// and carries no labels: there is nothing in it to read.
const PodLensHero = (() => {
  const BARS = 72;

  /**
   * Fill a .home-wave element with decorative bars.
   *
   * Every height comes from the bar's own index, never from an analysis:
   * `edge` lifts the two ends so the middle stays low and clear of the search
   * pill above it, and the sine term gives the row its ragged look. Runs once
   * per element; a second call is a no-op, because re-running it would only
   * draw the same shape again.
   */
  function buildWave(wave) {
    if (!wave || wave.dataset.built === "1") return;
    wave.dataset.built = "1";

    for (let i = 0; i < BARS; i += 1) {
      const x = i / (BARS - 1);
      const edge = Math.abs(x - 0.5) * 2;
      const bar = document.createElement("i");
      bar.style.height = `${42 + edge * 32 + Math.abs(Math.sin(i * 1.7) * Math.cos(i * 0.6)) * 30}%`;
      bar.style.animationDelay = `${-((i * 37) % 26) / 10}s`;
      wave.appendChild(bar);
    }
  }

  /**
   * Park the hero's drift and beat while it is off screen.
   *
   * The animations only move transform and opacity, so this is about not
   * burning frames on something nobody can see rather than about correctness:
   * with no IntersectionObserver the hero simply keeps animating.
   *
   * `shouldAnimate` lets the caller veto as well -- My videos uses it to keep
   * the hero parked while another view is open.
   */
  function watch(hero, shouldAnimate) {
    if (!hero || typeof window.IntersectionObserver !== "function") return;

    const allowed = typeof shouldAnimate === "function" ? shouldAnimate : () => true;

    new window.IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          hero.classList.toggle("is-paused", !allowed() || !entry.isIntersecting);
        });
      },
      { rootMargin: "80px" }
    ).observe(hero);
  }

  /**
   * Keep the focus ring off a tab that was clicked with a mouse.
   *
   * :focus-visible already does this for most controls, but a tab that swaps
   * the panel under it keeps focus, and browsers disagree about whether that
   * counts as keyboard focus -- Edge rings it, on top of the tab's own selected
   * fill. The mark lasts exactly as long as the pointer-initiated focus, so
   * reaching the same tab with Tab still draws the ring.
   */
  function noRingOnClick(selector) {
    document.addEventListener(
      "pointerdown",
      (event) => {
        const target = event.target && event.target.closest ? event.target.closest(selector) : null;
        if (target) target.dataset.pointerFocus = "true";
      },
      true
    );
    // The mark is dropped only when focus really moves to something else.
    // Switching to another window also blurs the button, and clearing the mark
    // there brought the ring back on a tab the user had clicked, the moment
    // they came back. `relatedTarget` names the element focus went to;
    // document.hasFocus() tells a click on empty page apart from the window
    // itself going away, where both are absent.
    document.addEventListener(
      "focusout",
      (event) => {
        const el = event.target;
        if (!el || !el.dataset || !el.dataset.pointerFocus) return;
        if (event.relatedTarget || document.hasFocus()) delete el.dataset.pointerFocus;
      },
      true
    );
  }

  return { buildWave, watch, noRingOnClick };
})();
