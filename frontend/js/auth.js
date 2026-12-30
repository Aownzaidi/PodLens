// Signed-in state for the workspace page (index.html).
//
// Three jobs:
//   1. On load, ask /auth/me. A 401 sends the browser to the sign-in page.
//   2. An account that exists but is not approved yet gets the waiting screen
//      instead of the workspace.
//   3. Put the signed-in name and a Sign out button in the existing header.
//
// Every value that came from the server reaches the DOM through textContent, and
// each element is built with createElement -- no innerHTML anywhere in this file.
// No existing element id is touched; everything added here is new and prefixed
// "auth-".
const PodLensAuth = (() => {
  "use strict";

  const LOGIN_PAGE = "/login.html";
  // Where signing out lands: the public landing page, not the sign-in form.
  const LANDING_PAGE = "/";

  let currentUser = null;
  // Set once a redirect to the sign-in page is under way, so that several
  // in-flight API calls failing at once cannot each start their own navigation.
  let redirecting = false;
  // True once init() has resolved a signed-out visitor as a guest rather than
  // bouncing them to the sign-in page. The landing page is public; only
  // starting an analysis requires an account.
  let guestMode = false;

  function isGuest() {
    return guestMode;
  }

  /**
   * True when the Google callback is what sent the browser to this page.
   *
   * The callback redirects to "/?signin=google". Arriving here signed out with
   * that marker means Google accepted the sign-in but the session did not
   * survive the hop back, which must not look like an ordinary signed-out
   * visit: the login page is told to say what happened.
   */
  function cameFromGoogle() {
    try {
      return new URLSearchParams(window.location.search).get("signin") === "google";
    } catch (_) {
      return false;
    }
  }

  function redirectToLogin(errorCode) {
    if (redirecting) return;
    redirecting = true;
    // Every route to this function is a 401 or a sign-out, so the tab's
    // display hint is stale: drop it, or the sign-in page's own next load
    // would draw a signed-in header.
    if (typeof PodLensSessionHint !== "undefined") PodLensSessionHint.clear();
    window.location.href = errorCode
      ? `${LOGIN_PAGE}?error=${encodeURIComponent(errorCode)}`
      : LOGIN_PAGE;
  }

  /** Drop ?signin=google once the workspace is up, without reloading. */
  function clearGoogleMarker() {
    if (!cameFromGoogle()) return;
    try {
      const url = new URL(window.location.href);
      url.searchParams.delete("signin");
      window.history.replaceState(null, "", url.pathname + url.search + url.hash);
    } catch (_) {
      // Cosmetic only: a browser that refuses this just keeps the parameter.
    }
  }

  function getUser() {
    return currentUser;
  }

  function isApproved() {
    return !!(currentUser && currentUser.is_approved);
  }

  function isAdmin() {
    return !!(currentUser && currentUser.is_admin);
  }

  function getRole() {
    if (!currentUser) return "guest";
    return currentUser.role || (currentUser.is_admin ? "admin" : "user");
  }

  async function signOut() {
    // Drop every cached read before leaving: the next account to use this
    // browser must never see the previous one's data.
    if (typeof PodLensApi !== "undefined") PodLensApi.clearCache();
    try {
      await fetch("/auth/logout", { method: "POST", credentials: "same-origin" });
    } catch (_) {
      // Even if the request fails, send the user to the landing page: the local
      // view of "signed in" is gone either way.
    }
    // Home, not the sign-in page. Signing out is not an error and does not mean
    // the person wants back in; "/" is the public landing page, which they can
    // read as a guest and which carries the way back in when they do want it.
    if (redirecting) return;
    redirecting = true;
    // The tab's display hint is now stale: drop it, or the landing page's own
    // next paint would draw a signed-in header before the server answers.
    if (typeof PodLensSessionHint !== "undefined") PodLensSessionHint.clear();
    // replace, not href: the signed-in page they just left must not be one
    // Back press away.
    window.location.replace(LANDING_PAGE);
  }

  // --- Header --------------------------------------------------------------

  /**
   * The signed-in person's initial, for the header avatar.
   *
   * Taken from the name they already have rendered beside it, so nothing new is
   * fetched and no image is uploaded anywhere. Falls back to the email, and
   * then to a neutral glyph, rather than rendering an empty circle.
   */
  function initialFor(user) {
    const source = (user.name || user.email || "").trim();
    if (!source) return "?";
    // codePointAt, not [0]: a name starting with an emoji or an astral-plane
    // letter would otherwise be cut in half and render as a replacement box.
    return String.fromCodePoint(source.codePointAt(0)).toUpperCase();
  }

  /**
   * A door with an arrow leaving it, to sit beside "Sign out" the way the
   * moon sits beside "Dark mode" above it.
   *
   * Built with createElementNS, like every other icon in this project, so
   * this file still contains no HTML sink. Decorative: the word beside it is
   * what names the action, hence aria-hidden.
   */
  function signOutIcon() {
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
    [
      ["path", { d: "M10 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5" }],
      ["polyline", { points: "17 16 22 12 17 8" }],
      ["line", { x1: 22, y1: 12, x2: 10, y2: 12 }],
    ].forEach(([tag, attrs]) => {
      const node = document.createElementNS(NS, tag);
      Object.keys(attrs).forEach((key) => node.setAttribute(key, String(attrs[key])));
      svg.appendChild(node);
    });
    return svg;
  }

  function renderHeader(user) {
    const avatar = document.getElementById("account-avatar");
    if (avatar) {
      avatar.textContent = initialFor(user);
    }

    // One letter, for this tab only, so the next page it opens draws the
    // account and the Analyze button at the first paint instead of a second
    // later. It is a hint about what to draw, never about what is allowed.
    if (typeof PodLensSessionHint !== "undefined") {
      PodLensSessionHint.remember(initialFor(user));
      PodLensSessionHint.markKnown();
    }

    const trigger = document.getElementById("account-menu-btn");
    if (trigger) {
      // The button's only visible content is the initial, so the accessible
      // name has to say whose account it opens.
      trigger.setAttribute(
        "aria-label",
        `Account menu for ${user.name || user.email}`
      );
    }

    const slot = document.getElementById("auth-header-slot");
    if (slot) {
      while (slot.firstChild) slot.removeChild(slot.firstChild);

      const name = document.createElement("span");
      name.className = "auth-header-name";
      name.id = "auth-header-name";
      // Untrusted: this is whatever the user typed at sign-up, or Google sent.
      name.textContent = user.name || user.email;
      name.title = user.email;
      slot.appendChild(name);

      const roleBadge = document.createElement("span");
      roleBadge.className = user.is_admin
        ? "auth-header-role auth-role-admin"
        : "auth-header-role";
      roleBadge.id = "auth-header-role";
      roleBadge.textContent = user.is_admin ? "Admin" : "Member";
      slot.appendChild(roleBadge);
    }

    // Sign out is the last row of the menu, below the theme switch, rather than
    // sitting inside the identity block above it.
    const actions = document.getElementById("account-menu-actions");
    if (actions) {
      while (actions.firstChild) actions.removeChild(actions.firstChild);

      const button = document.createElement("button");
      button.type = "button";
      button.className = "auth-header-signout";
      button.id = "auth-header-signout";
      button.appendChild(signOutIcon());
      // A span, not bare text: the row is a flex line with the icon, and a
      // text node cannot be spaced against it.
      const label = document.createElement("span");
      label.textContent = "Sign out";
      button.appendChild(label);
      button.addEventListener("click", signOut);
      actions.appendChild(button);
    }
  }

  // --- Waiting-for-approval screen ------------------------------------------

  function renderPendingScreen(user) {
    // Replace the whole workspace rather than overlay it: an unapproved account
    // gets 403 from every /api/* call, so leaving the views reachable underneath
    // would only produce a screen full of errors.
    const existing = document.getElementById("auth-pending-screen");
    if (existing) return;

    const screen = document.createElement("div");
    screen.id = "auth-pending-screen";
    screen.className = "auth-pending-screen";

    const card = document.createElement("div");
    card.className = "auth-pending-card";

    const heading = document.createElement("h1");
    heading.className = "auth-pending-title";
    heading.textContent = "Your account is waiting for approval";
    card.appendChild(heading);

    const body = document.createElement("p");
    body.className = "auth-pending-text";
    body.textContent =
      "The project team approves new accounts before the first analysis. " +
      "You will be able to sign in and start working as soon as yours is approved.";
    card.appendChild(body);

    const who = document.createElement("p");
    who.className = "auth-pending-email";
    who.textContent = user.email;
    card.appendChild(who);

    const button = document.createElement("button");
    button.type = "button";
    button.className = "auth-pending-signout";
    button.id = "auth-pending-signout";
    button.textContent = "Sign out";
    button.addEventListener("click", signOut);
    card.appendChild(button);

    screen.appendChild(card);

    // Hide the workspace itself; the header stays so the account menu, with the
    // name and Sign out in it, remains reachable. The episode bar and the
    // Analyze button go too: neither leads anywhere for an account that gets
    // 403 from every /api/* call.
    document
      .querySelectorAll(
        ".workspace-nav-bar, main, .view, .episode-bar, #header-analyze-btn"
      )
      .forEach((node) => {
        node.hidden = true;
      });
    document.body.appendChild(screen);
  }

  // --- Where a signed-in visitor belongs --------------------------------------

  const DISCOVER_PAGE = "/discovery.html";

  /**
   * True when this signed-in load of "/" should go to Discover instead.
   *
   * "/" is two things now: the public landing page for a signed-out visitor,
   * and the way in for a signed-in one, whose home is the Discover feed. Two
   * arrivals stay here rather than being sent on:
   *   ?view=videos -- the "My videos" nav item, which is this page;
   *   ?url=...     -- a guest who pasted a link, signed up, and is being
   *                   returned to the analyze field with it.
   * Both would otherwise bounce straight back out of the page they asked for.
   */
  function shouldGoToDiscover() {
    try {
      const params = new URLSearchParams(window.location.search);
      if (params.get("view") === "videos") return false;
      if (params.get("url")) return false;
    } catch (_) {
      // No URLSearchParams: stay put rather than redirect on a guess.
      return false;
    }
    return true;
  }

  // --- Guest header ----------------------------------------------------------

  /**
   * A signed-out visitor on the landing page: no "My videos" or "Discover"
   * tabs (there is no account behind them) and no account menu. The brand
   * mark and the Analyze field stay -- Analyze is what sends a guest to sign
   * up, it is not itself account-gated.
   */
  function renderGuestHeader() {
    const nav = document.getElementById("workspace-nav");
    if (nav) nav.hidden = true;
    const navToggle = document.getElementById("nav-menu-toggle");
    if (navToggle) navToggle.hidden = true;
    const account = document.querySelector(".account");
    if (account) account.hidden = true;
    if (typeof PodLensSessionHint !== "undefined") PodLensSessionHint.clear();
  }

  // --- Boot ----------------------------------------------------------------

  async function fetchMe() {
    const response = await fetch("/auth/me", { credentials: "same-origin" });
    if (response.status === 401) return null;
    if (!response.ok) throw new Error(`/auth/me returned ${response.status}`);
    return response.json();
  }

  /**
   * Resolve the signed-in account before the workspace does anything.
   *
   * The landing page itself is public: a signed-out visitor is shown it as a
   * guest rather than bounced to the sign-in page. Only the Google round trip
   * still redirects when it finds no session, since silence there would leave
   * a blank page at the end of a sign-in attempt.
   * @returns {Promise<boolean>} true when the caller may render the page
   *   (either an approved user or a guest); false when a redirect or the
   *   waiting-for-approval screen has already taken over.
   */
  async function init() {
    let user;
    try {
      user = await fetchMe();
    } catch (_) {
      if (cameFromGoogle()) {
        redirectToLogin("google_session_lost");
        return false;
      }
      guestMode = true;
      renderGuestHeader();
      return true;
    }

    if (!user) {
      if (cameFromGoogle()) {
        redirectToLogin("google_session_lost");
        return false;
      }
      guestMode = true;
      renderGuestHeader();
      return true;
    }

    clearGoogleMarker();
    currentUser = user;
    renderHeader(user);

    if (!user.is_approved) {
      renderPendingScreen(user);
      return false;
    }

    // replace, not assign: the landing page was never a destination for this
    // visitor, so it must not sit in history as the thing Back returns to.
    if (shouldGoToDiscover()) {
      window.location.replace(DISCOVER_PAGE);
      return false;
    }
    return true;
  }

  return { init, signOut, getUser, isApproved, isAdmin, getRole, isGuest, redirectToLogin };
})();
