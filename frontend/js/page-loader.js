// The logo overlay that covers a page while it is coming up.
//
// The overlay is in the markup, already visible, so the first paint is the
// loader rather than a half-drawn page. This file only decides when to take
// it away, and css/loader.css has a keyframe that hands the page back at 8s
// whatever happens here -- a loader that can trap the site is worse than no
// loader at all.
//
// It reads nothing, fetches nothing and navigates nowhere: it shows and hides
// one element.
(() => {
  "use strict";

  // Long enough to register as a deliberate pause rather than a flicker,
  // short enough not to be a toll on every navigation.
  const MIN_VISIBLE_MS = 620;
  const FADE_MS = 320;

  const startedAt = Date.now();
  let done = false;

  function remove(overlay) {
    if (done) return;
    done = true;
    overlay.classList.add("is-leaving");
    // Taken out of the DOM rather than left invisible on top of the page: an
    // overlay that is merely transparent still swallows every click.
    window.setTimeout(() => {
      if (overlay.parentNode) overlay.parentNode.removeChild(overlay);
    }, FADE_MS);
  }

  function finish() {
    const overlay = document.getElementById("page-loader");
    if (!overlay) return;
    const waited = Date.now() - startedAt;
    const remaining = Math.max(0, MIN_VISIBLE_MS - waited);
    window.setTimeout(() => remove(overlay), remaining);
  }

  // window.load, not DOMContentLoaded: the point of covering the page is to
  // hide it being assembled, and the stylesheet and the logo are part of that.
  if (document.readyState === "complete") finish();
  else window.addEventListener("load", finish);

  // A page restored from the back/forward cache fires neither, and would
  // otherwise come back with a loader frozen on top of it.
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) finish();
  });
})();
