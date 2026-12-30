// Sign-in / sign-up page behaviour.
//
// Talks only to /auth/*, never to /api/* -- a signed-out visitor has no access to
// the API by definition. Every server-supplied string reaches the DOM through
// textContent; this file contains no innerHTML.
const PodLensLogin = (() => {
  "use strict";

  const AUTH = "/auth";
  const PASSWORD_RULE_MESSAGE =
    "Password must be at least 8 characters with at least one uppercase letter and one special character.";
  const SPECIAL_CHAR_RE = /[!@#$%^&*(),.?":{}|<>_\-+=\[\]\\/'`~;]/;

  const MESSAGES = {
    no_account: "No account found for this email. Create one first.",
    bad_credentials: "Incorrect email or password. Try again.",
    locked:
      "Too many failed attempts. This account is locked for 15 minutes. " +
      "Try again later, or contact the project team.",
    email_taken: "An account with this email already exists. Please sign in instead.",
    weak_password: PASSWORD_RULE_MESSAGE,
    password_too_long: "That password is too long. Use 72 characters or fewer.",
    google_not_configured:
      "Google sign-in is not set up on this server. Use your email and password.",
    google_failed: "Google sign-in did not complete. Try again.",
    google_session_lost:
      "Google signed you in, but the session did not reach this browser. " +
      "Try again, and allow cookies for this site if the problem repeats.",
    email_not_verified:
      "That Google account has no verified email address. Verify it with Google first.",
    pending_approval: "Your account is waiting for approval by the project team.",
  };

  const el = (id) => document.getElementById(id);

  let elements = {};
  let signupPasswordTouched = false;

  // --- Validation helpers --------------------------------------------------

  function validatePasswordStrength(password) {
    const pw = password || "";
    if (pw.length < 8) return PASSWORD_RULE_MESSAGE;
    if (!/[A-Z]/.test(pw)) return PASSWORD_RULE_MESSAGE;
    if (!SPECIAL_CHAR_RE.test(pw)) return PASSWORD_RULE_MESSAGE;
    if (new TextEncoder().encode(pw).length > 72) return MESSAGES.password_too_long;
    return "";
  }

  function setFieldError(inputEl, errorEl, message) {
    if (!inputEl || !errorEl) return;
    if (message) {
      inputEl.setAttribute("aria-invalid", "true");
      errorEl.textContent = message;
      errorEl.hidden = false;
    } else {
      inputEl.removeAttribute("aria-invalid");
      errorEl.textContent = "";
      errorEl.hidden = true;
    }
  }

  function setPasswordHintError(message) {
    const inputEl = elements.signupPassword;
    const hintEl = elements.signupPasswordHint;
    if (!inputEl || !hintEl) return;
    if (message) {
      inputEl.setAttribute("aria-invalid", "true");
      hintEl.textContent = message;
      hintEl.classList.add("is-error");
    } else {
      inputEl.removeAttribute("aria-invalid");
      hintEl.textContent = PASSWORD_RULE_MESSAGE;
      hintEl.classList.remove("is-error");
    }
  }

  function clearSignupFieldErrors() {
    setFieldError(elements.signupEmail, elements.signupEmailError, "");
    setPasswordHintError("");
  }

  // --- Alert ---------------------------------------------------------------

  function hideAlert() {
    elements.alert.hidden = true;
    elements.alertText.textContent = "";
    elements.alertAction.hidden = true;
    elements.alertAction.textContent = "";
    elements.alertAction.onclick = null;
  }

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

  // --- Password visibility toggle ------------------------------------------

  function initPasswordToggles() {
    document.querySelectorAll("[data-toggle-password]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute("data-toggle-password");
        const input = el(targetId);
        if (!input) return;
        const showing = input.type === "text";
        input.type = showing ? "password" : "text";
        btn.setAttribute("aria-pressed", String(!showing));
        btn.setAttribute("aria-label", showing ? "Show password" : "Hide password");
        const openIcon = btn.querySelector(".auth-eye-open");
        const closedIcon = btn.querySelector(".auth-eye-closed");
        if (openIcon) openIcon.hidden = !showing;
        if (closedIcon) closedIcon.hidden = showing;
      });
    });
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
    clearSignupFieldErrors();
    hideAlert();
  }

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

  // Where to go once signed in. The only thing a caller may ask for is a
  // Discover episode, and only as a bare 11-character YouTube video id: the
  // page builds the address itself, so ?video= can never carry a host, a path
  // or a protocol and turn this into an open redirect.
  const VIDEO_ID_RE = /^[A-Za-z0-9_-]{11}$/;

  function returnVideoId() {
    const raw = (new URLSearchParams(window.location.search).get("video") || "").trim();
    return VIDEO_ID_RE.test(raw) ? raw : null;
  }

  // The landing page's own analyze field accepts the same link shapes it
  // would validate itself, so a guest who was sent here from it lands back
  // with the link still in the field instead of retyping it.
  const YOUTUBE_URL_RE = /^(https?:\/\/)?(www\.|m\.|music\.)?(youtube\.com|youtu\.be)\//i;

  function returnUrl() {
    const raw = (new URLSearchParams(window.location.search).get("url") || "").trim();
    return YOUTUBE_URL_RE.test(raw) ? raw : null;
  }

  function goToApp() {
    const video = returnVideoId();
    if (video) {
      // Back to the episode they were on. No summary is started by arriving --
      // they press "Get summary" there themselves.
      window.location.href = `/discovery.html?video=${encodeURIComponent(video)}`;
      return;
    }
    const url = returnUrl();
    window.location.href = url ? `/?url=${encodeURIComponent(url)}` : "/";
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
    clearSignupFieldErrors();

    const name = elements.signupName.value.trim();
    const email = elements.signupEmail.value.trim().toLowerCase();
    const password = elements.signupPassword.value;

    if (!name) {
      showAlert("Enter your full name.");
      elements.signupName.focus();
      return;
    }
    if (!email) {
      setFieldError(elements.signupEmail, elements.signupEmailError, "Enter your email address.");
      elements.signupEmail.focus();
      return;
    }

    signupPasswordTouched = true;
    const pwErr = validatePasswordStrength(password);
    if (pwErr) {
      setPasswordHintError(pwErr);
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
        setFieldError(elements.signupEmail, elements.signupEmailError, MESSAGES.email_taken);
        elements.signupEmail.focus();
        return;
      }

      if (result.code === "weak_password" || result.code === "password_too_long") {
        const msg = describe(result.code, result.message);
        setPasswordHintError(msg);
        elements.signupPassword.focus();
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
      signupEmailError: el("auth-signup-email-error"),
      signupPassword: el("auth-signup-password"),
      signupPasswordHint: el("auth-signup-password-hint"),
      signupSubmit: el("auth-signup-submit"),
      googleSignin: el("auth-google-signin"),
      googleSignup: el("auth-google-signup"),
      forgotBtn: el("auth-forgot-btn"),
      forgotHelp: el("auth-forgot-help"),
      alert: el("auth-alert"),
      alertText: el("auth-alert-text"),
      alertAction: el("auth-alert-action"),
    };

    // Decoration only: the same bar wave as the home page, drawn by the shared
    // hero module from a fixed formula. Nothing on this page depends on it.
    if (typeof PodLensHero !== "undefined") {
      PodLensHero.buildWave(document.getElementById("auth-wave"));
    }

    initPasswordToggles();

    elements.signinTab.addEventListener("click", () => showPanel("signin"));
    elements.signupTab.addEventListener("click", () => showPanel("signup"));

    elements.signinForm.addEventListener("submit", handleSignin);
    elements.signupForm.addEventListener("submit", handleSignup);

    elements.signupEmail.addEventListener("input", () => {
      setFieldError(elements.signupEmail, elements.signupEmailError, "");
    });

    elements.signupPassword.addEventListener("blur", () => {
      signupPasswordTouched = true;
      const err = validatePasswordStrength(elements.signupPassword.value);
      setPasswordHintError(err);
    });

    elements.signupPassword.addEventListener("input", () => {
      if (!signupPasswordTouched && !elements.signupPassword.value) return;
      const err = validatePasswordStrength(elements.signupPassword.value);
      setPasswordHintError(err);
    });

    elements.forgotBtn.addEventListener("click", () => {
      elements.forgotHelp.hidden = !elements.forgotHelp.hidden;
    });

    const startGoogle = () => {
      // The episode id goes to the server, which keeps it in the session for
      // the round trip; it is never part of the redirect Google sends back to.
      const video = returnVideoId();
      window.location.href = video
        ? `${AUTH}/google/login?video=${encodeURIComponent(video)}`
        : `${AUTH}/google/login`;
    };
    elements.googleSignin.addEventListener("click", startGoogle);
    elements.googleSignup.addEventListener("click", startGoogle);

    const params = new URLSearchParams(window.location.search);
    const error = params.get("error");
    if (error) {
      showAlert(describe(error, null));
      // Drop the error from the address bar but keep the episode or link to
      // return to, so a retry after a failed attempt still lands back on it.
      const keepVideo = returnVideoId();
      const keepUrl = returnUrl();
      let next = window.location.pathname;
      if (keepVideo) next += `?video=${encodeURIComponent(keepVideo)}`;
      else if (keepUrl) next += `?url=${encodeURIComponent(keepUrl)}`;
      window.history.replaceState({}, "", next);
    }

    showPanel(params.get("mode") === "signup" ? "signup" : "signin");
    (params.get("mode") === "signup" ? elements.signupName : elements.signinEmail).focus();
  }

  if (typeof document !== "undefined" && document.addEventListener) {
    document.addEventListener("DOMContentLoaded", init);
  }

  return {
    init,
    showPanel,
    switchToSignupWithEmail,
    validatePasswordStrength,
    describe,
    handleLogout,
    MESSAGES,
  };
})();
