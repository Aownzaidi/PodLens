// A one-tab display hint: "this tab was signed in, and the avatar's letter is X".
//
// Loaded in <head> on index.html and discovery.html, before <body> is parsed,
// for the same reason js/theme.js is: the header has to be drawn in its final
// shape at the first paint, not rearranged a second later when /auth/me or
// /discovery/topics answers.
//
// What it is NOT: it is not an authentication state. It never opens a page,
// never gates anything, and never replaces the server's answer -- every page
// still asks the server who you are and corrects itself from that. It holds no
// email, id, role or token: one letter, in sessionStorage, so it dies with the
// tab. Sign out and any 401 clear it.
const PodLensSessionHint = (() => {
  "use strict";

  const KEY = "podlens_session_hint_v1";
  const root = document.documentElement;

  function read() {
    try {
      const raw = window.sessionStorage.getItem(KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      const initial = parsed && typeof parsed.i === "string" ? parsed.i.slice(0, 2) : "";
      return initial ? { initial } : null;
    } catch (_) {
      // Private mode, or site data blocked. The page then simply has no hint.
      return null;
    }
  }

  /** Put the hint on <html>, where the stylesheet can see it. */
  function apply() {
    const hint = read();
    if (!hint) {
      root.removeAttribute("data-auth-hint");
      return;
    }
    root.setAttribute("data-auth-hint", "in");
    // JSON.stringify, so the letter reaches CSS as a properly quoted string
    // whatever it is; it is only ever drawn by a ::after on the avatar.
    root.style.setProperty("--avatar-initial", JSON.stringify(hint.initial));
  }

  function remember(initial) {
    const letter = String(initial || "").slice(0, 2);
    try {
      window.sessionStorage.setItem(KEY, JSON.stringify({ i: letter }));
    } catch (_) {
      // Remembering is a convenience; this page is already correct without it.
    }
    apply();
  }

  function clear() {
    try {
      window.sessionStorage.removeItem(KEY);
    } catch (_) {
      // Nothing to do: the attribute below is what the stylesheet reads.
    }
    root.removeAttribute("data-auth-hint");
    root.style.removeProperty("--avatar-initial");
  }

  /**
   * The server has answered. From here the page shows the truth, so the
   * reserved-but-invisible slots either fill or collapse.
   */
  function markKnown() {
    root.setAttribute("data-auth-known", "1");
  }

  apply();

  return { read, remember, clear, markKnown };
})();
