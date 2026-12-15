// Sign-in / sign-up page behaviour.
//
// Talks only to /auth/*, never to /api/* -- a signed-out visitor has no access to
// the API by definition. Every server-supplied string reaches the DOM through
// textContent; this file contains no innerHTML.
const PodLensLogin = (() => {
  "use strict";

  const AUTH = "/auth";

  // One message per code the backend can return, so the user never sees a raw
  // code or a bare HTTP status. Anything unlisted falls back to the server's own
  // message, then to a generic line.
  const MESSAGES = {
    no_account: "No account found for this email. Create one first.",
    bad_credentials: "Incorrect email or password. Try again.",
    locked:
      "Too many failed attempts. This account is locked for 15 minutes. " +
      "Try again later, or contact the project team.",
    email_taken: "An account with this email already exists. Sign in instead.",
    weak_password: "Choose a password with at least 8 characters.",
    password_too_long: "That password is too long. Use 72 characters or fewer.",
    google_not_configured:
      "Google sign-in is not set up on this server. Use your email and password.",
    google_failed: "Google sign-in did not complete. Try again.",
    email_not_verified:
      "That Google account has no verified email address. Verify it with Google first.",
    pending_approval: "Your account is waiting for approval by the project team.",
  };

  const el = (id) => document.getElementById(id);

  let elements = {};

  // --- Alert ---------------------------------------------------------------

  function hideAlert() {
    elements.alert.hidden = true;
    elements.alertText.textContent = "";
    elements.alertAction.hidden = true;
    elements.alertAction.textContent = "";
    elements.alertAction.onclick = null;
  }

  /**
   * Show an inline alert.
   * @param {string} message plain text, inserted with textContent
   * @param {{label: string, onClick: Function}=} action optional button
   */
  function showAlert(message, action) {
    elements.alertText.textContent = message;
    elements.alert.hidden = false;
    if (action) {
      elements.alertAction.textContent = action.label;
      elements.alertAction.hidden = false;
      elements.alertAction.onclick = action.onClick;
    } else {
      elements.alertAction.hidden = true;
      elements.alertAction.onclick = null;
    }
  }

  function describe(code, serverMessage) {
    return MESSAGES[code] || serverMessage || "Something went wrong. Try again.";
  }

  // --- Tabs ----------------------------------------------------------------

  function showPanel(which) {
    const signingIn = which === "signin";

    elements.signinForm.hidden = !signingIn;
    elements.signupForm.hidden = signingIn;

    elements.signinTab.classList.toggle("is-active", signingIn);
    elements.signupTab.classList.toggle("is-active", !signingIn);
    elements.signinTab.setAttribute("aria-selected", String(signingIn));
    elements.signupTab.setAttribute("aria-selected", String(!signingIn));

    elements.forgotHelp.hidden = true;
    hideAlert();
  }

  /** Switch to sign-up, carrying the address the user already typed. */
  function switchToSignupWithEmail(email) {
    showPanel("signup");
    if (email) elements.signupEmail.value = email;
    const next = email ? elements.signupName : elements.signupEmail;
    next.focus();
  }

  // --- Requests ------------------------------------------------------------

  async function postJson(path, body) {
    const response = await fetch(`${AUTH}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // The session cookie is same-origin, but being explicit keeps this working
      // if the page is ever served from a different origin than the API.
      credentials: "same-origin",
      body: JSON.stringify(body),
    });

    let payload = null;
    try {
      payload = await response.json();
    } catch (_) {
      payload = null;
    }

    if (response.ok) return { ok: true, data: payload };

    // Errors are {"detail": {"code", "message"}}; a 422 from pydantic is a list of
    // field errors instead, which has no code.
    const detail = payload && payload.detail;
    if (detail && typeof detail === "object" && !Array.isArray(detail)) {
      return { ok: false, status: response.status, code: detail.code, message: detail.message };
    }
    if (Array.isArray(detail) && detail.length && detail[0] && detail[0].msg) {
      return {
        ok: false,
        status: response.status,
        code: "invalid_input",
        message: String(detail[0].msg).replace(/^Value error,\s*/i, ""),
      };
    }
    return { ok: false, status: response.status, code: null, message: null };
  }

  function setBusy(busy) {
    [
      elements.signinSubmit,
      elements.signupSubmit,
      elements.googleSignin,
      elements.googleSignup,
    ].forEach((button) => {
      button.disabled = busy;
    });
  }

  /** A successful sign-in lands on the workspace, which re-checks /auth/me. */
  function goToApp() {
    window.location.href = "/";
  }

  // --- Submit handlers -----------------------------------------------------

  async function handleSignin(event) {
    event.preventDefault();
    hideAlert();

    const email = elements.signinEmail.value.trim();
    const password = elements.signinPassword.value;

    if (!email || !password) {
      showAlert("Enter your email and password.");
      return;
    }

    setBusy(true);
    try {
      const result = await postJson("/login", { email, password });
      if (result.ok) {
        goToApp();
        return;
      }

      if (result.code === "no_account") {
        // The requested path: say so plainly and offer the way forward, keeping
        // the address the user already typed.
        showAlert(MESSAGES.no_account, {
          label: "Create my account →",
          onClick: () => switchToSignupWithEmail(email),
        });
        return;
      }

      showAlert(describe(result.code, result.message));
    } catch (_) {
      showAlert("Could not reach the server. Check that PodLens is running.");
    } finally {
      setBusy(false);
    }
  }

  async function handleSignup(event) {
    event.preventDefault();
    hideAlert();

    const name = elements.signupName.value.trim();
    const email = elements.signupEmail.value.trim();
    const password = elements.signupPassword.value;

    if (!name) {
      showAlert("Enter your full name.");
      elements.signupName.focus();
      return;
    }
    if (!email) {
      showAlert("Enter your email address.");
      elements.signupEmail.focus();
      return;
    }
    // Checked here too so the common mistake does not need a round trip; the
    // server enforces the same minimum regardless.
    if (password.length < 8) {
      showAlert(MESSAGES.weak_password);
      elements.signupPassword.focus();
      return;
    }

    setBusy(true);
    try {
      const result = await postJson("/signup", { name, email, password });
      if (result.ok) {
        goToApp();
        return;
      }

      if (result.code === "email_taken") {
        showAlert(MESSAGES.email_taken, {
          label: "Sign in instead",
          onClick: () => {
            showPanel("signin");
            elements.signinEmail.value = email;
            elements.signinPassword.focus();
          },
        });
        return;
      }

      showAlert(describe(result.code, result.message));
    } catch (_) {
      showAlert("Could not reach the server. Check that PodLens is running.");
    } finally {
      setBusy(false);
    }
  }

  async function handleLogout() {
    await postJson("/logout", {});
  }

  // --- Init ----------------------------------------------------------------

  function init() {
    elements = {
      signinTab: el("auth-tab-signin"),
      signupTab: el("auth-tab-signup"),
      signinForm: el("auth-signin-form"),
      signupForm: el("auth-signup-form"),
      signinEmail: el("auth-signin-email"),
      signinPassword: el("auth-signin-password"),
      signinSubmit: el("auth-signin-submit"),
      signupName: el("auth-signup-name"),
      signupEmail: el("auth-signup-email"),
      signupPassword: el("auth-signup-password"),
      signupSubmit: el("auth-signup-submit"),
      googleSignin: el("auth-google-signin"),
      googleSignup: el("auth-google-signup"),
      forgotBtn: el("auth-forgot-btn"),
      forgotHelp: el("auth-forgot-help"),
      alert: el("auth-alert"),
      alertText: el("auth-alert-text"),
      alertAction: el("auth-alert-action"),
    };

    elements.signinTab.addEventListener("click", () => showPanel("signin"));
    elements.signupTab.addEventListener("click", () => showPanel("signup"));

    elements.signinForm.addEventListener("submit", handleSignin);
    elements.signupForm.addEventListener("submit", handleSignup);

    elements.forgotBtn.addEventListener("click", () => {
      elements.forgotHelp.hidden = !elements.forgotHelp.hidden;
    });

    const startGoogle = () => {
      // A full navigation, not fetch: the OAuth flow needs the browser to follow
      // redirects to Google and back.
      window.location.href = `${AUTH}/google/login`;
    };
    elements.googleSignin.addEventListener("click", startGoogle);
    elements.googleSignup.addEventListener("click", startGoogle);

    // A failed Google round trip comes back as /login.html?error=<code>.
    const params = new URLSearchParams(window.location.search);
    const error = params.get("error");
    if (error) {
      showAlert(describe(error, null));
      // Drop the parameter so a reload does not show a stale message.
      window.history.replaceState({}, "", window.location.pathname);
    }

    showPanel(params.get("mode") === "signup" ? "signup" : "signin");
    (params.get("mode") === "signup" ? elements.signupName : elements.signinEmail).focus();
  }

  if (typeof document !== "undefined" && document.addEventListener) {
    document.addEventListener("DOMContentLoaded", init);
  }

  return { init, showPanel, switchToSignupWithEmail, describe, handleLogout, MESSAGES };
})();
