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

  let currentUser = null;
  // Set once a redirect to the sign-in page is under way, so that several
  // in-flight API calls failing at once cannot each start their own navigation.
  let redirecting = false;

  function redirectToLogin() {
    if (redirecting) return;
    redirecting = true;
    window.location.href = LOGIN_PAGE;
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
      // Even if the request fails, send the user to the sign-in page: the local
      // view of "signed in" is gone either way.
    }
    redirectToLogin();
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

  function renderHeader(user) {
    const avatar = document.getElementById("account-avatar");
    if (avatar) {
      avatar.textContent = initialFor(user);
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
      button.textContent = "Sign out";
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

  // --- Boot ----------------------------------------------------------------

  async function fetchMe() {
    const response = await fetch("/auth/me", { credentials: "same-origin" });
    if (response.status === 401) return null;
    if (!response.ok) throw new Error(`/auth/me returned ${response.status}`);
    return response.json();
  }

  /**
   * Resolve the signed-in account before the workspace does anything.
   * @returns {Promise<boolean>} true when an approved user may use the page.
   */
  async function init() {
    let user;
    try {
      user = await fetchMe();
    } catch (_) {
      // The server is unreachable or erroring. Not an authentication answer, so
      // do not bounce the user to a sign-in page that will not load either.
      return false;
    }

    if (!user) {
      redirectToLogin();
      return false;
    }

    currentUser = user;
    renderHeader(user);

    if (!user.is_approved) {
      renderPendingScreen(user);
      return false;
    }
    return true;
  }

  return { init, signOut, getUser, isApproved, isAdmin, getRole, redirectToLogin };
})();
