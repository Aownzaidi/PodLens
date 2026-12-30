// Top-level application controller: navigation, polling lifecycle, My videos.
const PodLensApp = (() => {
  const STATUS_LABELS = {
    pending: "Queued in pipeline…",
    collecting: "Collecting podcast video and comments from YouTube…",
    preprocessing: "Cleaning and normalizing comment data…",
    spam_detection: "Executing spam & bot pattern filtering…",
    sentiment_analysis: "Running deep sentiment analysis…",
    generating_insights: "Generating LLM audience insights & topic suggestions…",
    completed: "Analysis complete.",
    partial: "Analysis complete with some limitations.",
    failed: "Analysis pipeline failed.",
  };

  // The pipeline's stages in the order the backend runs them
  // (AnalysisStatus in app/models/database_models.py), with the short label
  // each gets in the status card. This is a running order, NOT a progress
  // measure: a stage is drawn as reached or not reached, and nothing here
  // estimates how far through a stage the run is, because the server reports
  // no such thing.
  // Which run owns the shared progress popup while this one is going.
  const ANALYSIS_RUN = "analysis";

  const STAGE_SEQUENCE = [
    ["collecting", "Collecting"],
    ["preprocessing", "Cleaning"],
    ["spam_detection", "Filtering spam"],
    ["sentiment_analysis", "Reading sentiment"],
    ["generating_insights", "Writing insights"],
  ];

  const TERMINAL_STATUSES = new Set(["completed", "partial", "failed"]);
  const POLL_INTERVAL_MS = 2500;

  let pollTimer = null;
  let currentAnalysisId = null;
  let activeVideoData = null;
  let analysisStartTime = null;

  // Module A (Phase 4 alignment, Phase 5 timeline) endpoints are keyed on the
  // YouTube video_id, while Phases 1-2 are keyed on analysis_id. Keep both for
  // the active selection so the alignment view never has to guess or re-derive
  // one from the other.
  let activeVideoId = null;
  let activeVideoTitle = null;

  /**
   * Record which video the Module A views should operate on.
   * `title` is untrusted (it comes from YouTube) and is only ever handed back to
   * callers as a plain string -- it is never written into innerHTML here.
   */
  function setActiveVideo(videoId, title) {
    const changed = (videoId || null) !== activeVideoId;
    activeVideoId = videoId || null;
    activeVideoTitle = title || null;
    if (changed && typeof PodLensAlignment !== "undefined") {
      // The alignment view may be open, or polling a run for the previous video.
      // It stops, clears and reloads itself.
      PodLensAlignment.onActiveVideoChanged(activeVideoId);
    }
    if (changed && typeof PodLensWave !== "undefined") {
      // The wave belongs to one episode; it must not survive a switch.
      PodLensWave.reset();
    }
    if (!activeVideoId) setEpisodeBar(null);
  }

  function getActiveVideoId() {
    return activeVideoId;
  }

  function getActiveVideoTitle() {
    return activeVideoTitle;
  }

  function getActiveAnalysisId() {
    return currentAnalysisId;
  }

  // --- The episode bar -------------------------------------------------------

  /**
   * A YouTube thumbnail URL for a video id.
   *
   * The dashboard payload carries `video.thumbnail_url`, but the /api/history
   * list does not, and this is a frontend-only change -- so for the episode
   * cards the URL is derived from the video id, which is the public, documented
   * form YouTube serves every video's thumbnail at. Nothing about the user is
   * sent: the id is the same one already in the page.
   */
  function thumbnailFor(videoId) {
    if (!videoId) return null;
    return `https://i.ytimg.com/vi/${encodeURIComponent(videoId)}/mqdefault.jpg`;
  }

  /**
   * Show (or hide) the bar that names the open episode and offers its four
   * pages. Hidden when nothing is open: Overview, Timeline, Comments and Report
   * have nothing to show without an episode, so offering them would be an
   * invitation to four empty states.
   */
  function setEpisodeBar(video) {
    const bar = document.getElementById("episode-bar");
    if (!bar) return;

    if (!video) {
      episodeBarReady = false;
      bar.hidden = true;
      return;
    }

    const titleEl = document.getElementById("episode-title");
    if (titleEl) {
      const title = video.title || video.video_id || "This episode";
      // textContent, never innerHTML: the title comes from YouTube. The same
      // string goes in the title attribute, so a title the bar had to cut with
      // an ellipsis is still readable in full on hover or long-press.
      titleEl.textContent = title;
      titleEl.title = title;
    }

    const channelEl = document.getElementById("episode-channel");
    if (channelEl) channelEl.textContent = video.channel_title || "";

    const thumb = document.getElementById("episode-thumb");
    if (thumb) {
      const src = video.thumbnail_url || thumbnailFor(video.video_id);
      if (src) {
        thumb.src = src;
        thumb.hidden = false;
        // A thumbnail that 404s must leave a gap, not a broken-image glyph.
        thumb.onerror = () => {
          thumb.hidden = true;
        };
      } else {
        thumb.hidden = true;
      }
    }

    episodeBarReady = true;
    applyEpisodeBarVisibility();
    moveTabIndicator();
  }

  // Which view is on screen, and whether an episode has been loaded at all.
  // The bar names the open episode and offers its four pages, so it belongs to
  // those four pages: on My videos it would label a page that is about every
  // episode with the title of one of them.
  let currentViewId = "view-target";
  let episodeBarReady = false;
  let videosScrollY = 0;

  const EPISODE_BAR_VIEWS = [
    "view-dashboard",
    "view-alignment",
    "view-comments",
    "view-report",
  ];

  function applyEpisodeBarVisibility() {
    const bar = document.getElementById("episode-bar");
    if (!bar) return;
    bar.hidden = !episodeBarReady || EPISODE_BAR_VIEWS.indexOf(currentViewId) === -1;
    // The episode and the four product tabs share the header's middle column,
    // so one of them has to stand down. While an episode is open the brand
    // mark and the back arrow are the way out of it.
    if (document.body) document.body.classList.toggle("is-episode-open", !bar.hidden);
  }

  // --- The home hero -------------------------------------------------------

  /**
   * The hero's gradient reaches the edges of the window and runs up behind the
   * floating header, both of which need the page shell to behave differently.
   * Rather than let the stylesheet guess, one class on <body> says "the home
   * page is the open view" and the stylesheet keys off that. Leaving the page
   * takes the class off again, so no other view ever sees it.
   *
   * It also parks the hero's decoration: another page open means nothing in
   * the hero should still be animating.
   */
  function applyHomeChrome() {
    const atHome = currentViewId === "view-target";
    if (document.body) document.body.classList.toggle("is-home", atHome);
    // The full hero -- headline, lede, decoration -- is the pitch, and it is
    // for someone who has not signed up yet. A signed-in visitor asked for
    // My videos, so the same hero collapses to the paste field alone and the
    // list starts at the top of the page instead of a screen below it.
    const signedIn = typeof PodLensAuth !== "undefined" && !PodLensAuth.isGuest();
    if (document.body) {
      document.body.classList.toggle("is-workspace-home", atHome && signedIn);
    }
    const hero = document.getElementById("home-hero");
    if (hero) hero.classList.toggle("is-paused", !atHome);
  }

  /**
   * The wave and the off-screen pause are js/hero.js's, shared with Discover,
   * which opens with the same hero. The veto passed to watch() is what keeps
   * this page's copy parked while another view is open.
   */
  function buildHomeWave() {
    if (typeof PodLensHero === "undefined") return;
    PodLensHero.buildWave(document.getElementById("home-wave"));
    PodLensHero.noRingOnClick(".nav-tab-btn, .tl-seg button, .mx-seg button");
  }

  function watchHomeHero() {
    if (typeof PodLensHero === "undefined") return;
    PodLensHero.watch(
      document.getElementById("home-hero"),
      () => currentViewId === "view-target"
    );
  }

  /**
   * Put the sliding underline under the active tab.
   *
   * Measured from the button itself, so the indicator cannot disagree with
   * which tab is active. With nothing measurable yet -- the bar is hidden, or
   * this is a non-browser environment -- the width stays 0 and the indicator is
   * simply invisible, which is why the active tab is also marked by weight and
   * colour rather than by the bar alone.
   */
  function moveTabIndicator() {
    const tabs = document.getElementById("episode-tabs");
    if (!tabs || typeof tabs.querySelector !== "function") return;

    const active = tabs.querySelector(".nav-tab-btn.active");
    const indicator = tabs.querySelector(".episode-tab-indicator");
    if (!indicator || !indicator.style) return;

    if (!active || !Number.isFinite(active.offsetWidth) || active.offsetWidth === 0) {
      indicator.style.setProperty("--tab-w", "0px");
      return;
    }
    indicator.style.setProperty("--tab-x", `${active.offsetLeft}px`);
    indicator.style.setProperty("--tab-w", `${active.offsetWidth}px`);
  }

  // --- View navigation -------------------------------------------------------

  function navigateTo(viewId) {
    // Leaving the alignment view must stop its poller before anything else, so a
    // navigation can never leave an interval running in the background.
    if (viewId !== "view-alignment" && typeof PodLensAlignment !== "undefined") {
      PodLensAlignment.teardown();
    }

    // Where My videos was scrolled to when it was left, so the back button can
    // put the reader back where they were instead of at the top of the list.
    // Purely a scroll offset: history, the URL and the browser's own Back
    // button are untouched.
    if (currentViewId === "view-target" && viewId !== "view-target") {
      videosScrollY = window.scrollY || window.pageYOffset || 0;
    }
    const restoreVideosScroll = viewId === "view-target" && currentViewId !== "view-target";

    currentViewId = viewId;
    applyEpisodeBarVisibility();
    applyHomeChrome();

    document.querySelectorAll(".view").forEach((el) => {
      el.hidden = el.id !== viewId;
    });

    document.querySelectorAll(".nav-tab-btn").forEach((btn) => {
      const isActive = btn.dataset.view === viewId;
      btn.classList.toggle("active", isActive);
      // aria-current, not role="tab": these buttons switch whole pages rather
      // than panels inside a tablist, and claiming the tab pattern without its
      // keyboard contract would be worse than not claiming it.
      if (isActive) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });

    if (viewId === "view-dashboard") {
      const hasData = !!currentAnalysisId;
      const emptyBox = document.getElementById("dashboard-empty-state");
      const contentWrap = document.getElementById("dashboard-content-wrap");
      if (emptyBox) emptyBox.hidden = hasData;
      if (contentWrap) contentWrap.hidden = !hasData;
    } else if (viewId === "view-comments") {
      const hasData = !!currentAnalysisId;
      const emptyBox = document.getElementById("comments-empty-state");
      const contentWrap = document.getElementById("comments-content-wrap");
      if (emptyBox) emptyBox.hidden = hasData;
      if (contentWrap) contentWrap.hidden = !hasData;
      if (hasData) {
        PodLensComments.load();
      }
    } else if (viewId === "view-alignment") {
      // Module A is keyed on video_id, so this view needs an active video rather
      // than an active analysis.
      const hasData = !!activeVideoId;
      const emptyBox = document.getElementById("alignment-empty-state");
      const contentWrap = document.getElementById("alignment-content-wrap");
      if (emptyBox) emptyBox.hidden = hasData;
      if (contentWrap) contentWrap.hidden = !hasData;
      if (hasData) {
        PodLensAlignment.load();
      }
    } else if (viewId === "view-report") {
      const hasData = !!currentAnalysisId;
      const emptyBox = document.getElementById("report-empty-state");
      const contentWrap = document.getElementById("report-content-wrap");
      if (emptyBox) emptyBox.hidden = hasData;
      if (contentWrap) contentWrap.hidden = !hasData;
      if (hasData) {
        PodLensReport.load(currentAnalysisId);
      }
    } else if (viewId === "view-target") {
      // A guest has no account behind "My videos" -- hide the section rather
      // than fetching a list that would come back 401.
      if (typeof PodLensAuth !== "undefined" && PodLensAuth.isGuest()) {
        const videosBlock = document.querySelector(".videos-block");
        if (videosBlock) videosBlock.hidden = true;
      } else {
        loadVideos();
      }
    }

    moveTabIndicator();

    // Back on My videos: put the page back where it was. After the next frame,
    // so the list and the bars above it have been laid out and the offset
    // still means what it meant when it was recorded. A larger offset than the
    // page now has simply scrolls to the bottom, which is why nothing has to
    // be clamped here.
    if (restoreVideosScroll && videosScrollY > 0) {
      const target = videosScrollY;
      const restore = () => window.scrollTo(0, target);
      if (typeof window.requestAnimationFrame === "function") {
        window.requestAnimationFrame(restore);
      } else {
        restore();
      }
    }

    // Presentation only, and always last: replays the cards, counters and bars
    // the branches above have just rendered. Does nothing under
    // prefers-reduced-motion, and never changes a rendered value.
    if (typeof PodLensMotion !== "undefined") {
      PodLensMotion.animateView(viewId);
    }
  }

  // --- URL field validation ------------------------------------------------
  // The same check handleAnalyzeSubmit already made, moved to where the user can
  // act on it: under the field, as they type, instead of only after pressing
  // Analyze. The pattern itself is unchanged.
  const YOUTUBE_URL_RE = /^(https?:\/\/)?(www\.|m\.|music\.)?(youtube\.com|youtu\.be)\//i;
  // Written once: the inline version while typing and the card after Analyze
  // say exactly the same thing, in the same words.
  const URL_NOT_YOUTUBE_MESSAGE =
    "That is not a YouTube link. Paste a youtube.com or youtu.be episode URL.";
  // The neutral hint, in two parts: the constraint, in bold ink with an info
  // icon drawn by the stylesheet, and the instruction in the softer grey. Built
  // as nodes rather than assigned as markup -- this element also receives
  // validation messages, so it must never become an HTML sink.
  const URL_FIELD_HINT_LEAD = "English podcast videos only.";
  const URL_FIELD_HINT = " Paste a youtube.com or youtu.be link.";

  function setUrlFieldMessage(message) {
    const input = document.getElementById("url-input");
    const hint = document.getElementById("url-input-hint");
    if (hint) {
      if (message) {
        hint.textContent = message;
      } else {
        while (hint.firstChild) hint.removeChild(hint.firstChild);
        const lead = document.createElement("strong");
        lead.className = "hint-lead";
        lead.textContent = URL_FIELD_HINT_LEAD;
        hint.appendChild(lead);
        hint.appendChild(document.createTextNode(URL_FIELD_HINT));
      }
      hint.classList.toggle("is-invalid", !!message);
    }
    if (input) {
      if (message) input.setAttribute("aria-invalid", "true");
      else input.removeAttribute("aria-invalid");
    }
  }

  /**
   * Validate the URL field.
   *
   * `reportEmpty` is false while typing -- an empty field is not yet a mistake --
   * and true on submit, where it is the thing standing in the way.
   * Returns the trimmed URL, or null when it is not usable.
   */
  function validateUrlField(reportEmpty) {
    const input = document.getElementById("url-input");
    const url = input ? input.value.trim() : "";

    if (!url) {
      setUrlFieldMessage(reportEmpty ? "Enter a YouTube video URL to analyze." : null);
      return null;
    }
    if (!YOUTUBE_URL_RE.test(url)) {
      setUrlFieldMessage(URL_NOT_YOUTUBE_MESSAGE);
      return null;
    }
    setUrlFieldMessage(null);
    return url;
  }

  // --- Confirm dialog --------------------------------------------------------
  // Replaces window.confirm for destructive actions. The <dialog> in index.html
  // is opened with showModal(), so the browser supplies the modal role, the
  // focus trap, the inert page behind it and Escape-to-dismiss. Resolves true
  // only when the user picks the confirming button.
  let pendingConfirm = null;

  function confirmDeletion(subject) {
    const dialog = document.getElementById("confirm-dialog");
    if (!dialog || typeof dialog.showModal !== "function") {
      // No <dialog> support: fall back rather than silently deleting or
      // silently refusing.
      return Promise.resolve(
        window.confirm(`Delete "${subject}" and all its comments?`)
      );
    }

    const textEl = document.getElementById("confirm-dialog-text");
    if (textEl) {
      // Built as nodes, not markup: `subject` is a YouTube title.
      while (textEl.firstChild) textEl.removeChild(textEl.firstChild);
      textEl.appendChild(document.createTextNode("Deleting "));
      const name = document.createElement("span");
      name.className = "confirm-dialog-subject";
      name.textContent = subject;
      textEl.appendChild(name);
      textEl.appendChild(
        document.createTextNode(
          " also removes every comment and analysis stored for it. This cannot be undone."
        )
      );
    }

    // A dialog left open from an earlier row must not strand its promise.
    if (pendingConfirm) pendingConfirm(false);
    dialog.returnValue = "";
    dialog.showModal();
    return new Promise((resolve) => {
      pendingConfirm = resolve;
    });
  }

  function setupConfirmDialog() {
    const dialog = document.getElementById("confirm-dialog");
    if (!dialog) return;

    const confirmBtn = document.getElementById("confirm-dialog-confirm");
    const cancelBtn = document.getElementById("confirm-dialog-cancel");
    if (confirmBtn) confirmBtn.addEventListener("click", () => dialog.close("confirm"));
    if (cancelBtn) cancelBtn.addEventListener("click", () => dialog.close("cancel"));

    // Fires for every way out, Escape included.
    dialog.addEventListener("close", () => {
      const resolve = pendingConfirm;
      pendingConfirm = null;
      if (resolve) resolve(dialog.returnValue === "confirm");
    });
  }

  // --- Narrow-viewport navigation menu --------------------------------------
  function setNavMenuOpen(open) {
    const header = document.querySelector(".site-header");
    const toggle = document.getElementById("nav-menu-toggle");
    if (header) header.dataset.navOpen = open ? "true" : "false";
    if (toggle) toggle.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function isNavMenuOpen() {
    const header = document.querySelector(".site-header");
    return !!header && header.dataset.navOpen === "true";
  }

  // --- Account menu ----------------------------------------------------------

  function setAccountMenuOpen(open) {
    const menu = document.getElementById("account-menu");
    const trigger = document.getElementById("account-menu-btn");
    if (menu) menu.hidden = !open;
    if (trigger) trigger.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function isAccountMenuOpen() {
    const menu = document.getElementById("account-menu");
    return !!menu && menu.hidden === false;
  }

  function setupAccountMenu() {
    const trigger = document.getElementById("account-menu-btn");
    if (!trigger) return;

    trigger.addEventListener("click", (e) => {
      e.stopPropagation();
      setAccountMenuOpen(!isAccountMenuOpen());
    });

    // Clicking anywhere else closes it, as a menu should; a click inside it
    // must not, or choosing the theme switch would close the menu first.
    const menu = document.getElementById("account-menu");
    if (menu) menu.addEventListener("click", (e) => e.stopPropagation());
    document.addEventListener("click", () => {
      if (isAccountMenuOpen()) setAccountMenuOpen(false);
    });
  }

  // --- The rejected-submission card ----------------------------------------
  //
  // One card, under the field, saying in plain words what kind of problem this
  // is and offering the next step. The server's own sentence is always printed
  // underneath, unchanged: the title is our reading of the problem, never a
  // replacement for what the backend actually said.
  //
  // The kind is worked out from that sentence because the API gives no error
  // code. Order matters -- "Only podcast videos are supported" would match the
  // server pattern on the word "supported" if that ran first -- so the
  // specific causes are tested before the catch-all.

  const OOPS_KINDS = [
    {
      kind: "link",
      test: /youtube link|youtube video url|invalid youtube|not a valid url/i,
      title: "That link doesn't look right",
    },
    {
      kind: "english",
      test: /english|not in .*language|language is not/i,
      title: "This one isn't in English",
    },
    {
      kind: "podcast",
      test: /podcast/i,
      title: "This doesn't look like a podcast",
    },
    {
      kind: "server",
      test: /could not (verify|load|reach|delete)|network|timeout|timed out|failed to fetch|unavailable|server error|internal error|\b5\d\d\b/i,
      title: "Something went wrong on our side",
    },
  ];

  const OOPS_FALLBACK_TITLE = "We couldn't analyze this video";

  function classifyFormError(message) {
    const text = String(message || "");
    for (const entry of OOPS_KINDS) {
      if (entry.test.test(text)) return entry;
    }
    return { kind: "other", title: OOPS_FALLBACK_TITLE };
  }

  /* A microphone with five sound bars beside it, in the product's own two
     colours. Inline and constant -- no library, no image request, and no
     interpolation, so this assignment can never become an HTML sink. The art
     is decorative: the title and message beside it carry the whole meaning. */
  const OOPS_ART =
    '<svg class="oops-art" viewBox="0 0 72 72" role="img" aria-hidden="true" focusable="false">' +
    '<g class="oops-mic">' +
    '<rect x="14" y="10" width="16" height="28" rx="8" fill="#1557D6"></rect>' +
    '<path d="M8 32a14 14 0 0 0 28 0" fill="none" stroke="#1557D6" stroke-width="4" stroke-linecap="round"></path>' +
    '<line x1="22" y1="46" x2="22" y2="58" stroke="#1557D6" stroke-width="4" stroke-linecap="round"></line>' +
    '<line x1="14" y1="58" x2="30" y2="58" stroke="#1557D6" stroke-width="4" stroke-linecap="round"></line>' +
    "</g>" +
    '<g fill="#FF7547">' +
    // The microphone's bell ends at x=36, so the first bar starts at 44: a
    // clear 8px of air between the two objects.
    '<rect class="oops-bar" style="--bar:0" x="44" y="32" width="4" height="6" rx="2"></rect>' +
    '<rect class="oops-bar" style="--bar:1" x="50" y="32" width="4" height="6" rx="2"></rect>' +
    '<rect class="oops-bar" style="--bar:2" x="56" y="32" width="4" height="6" rx="2"></rect>' +
    '<rect class="oops-bar" style="--bar:3" x="62" y="32" width="4" height="6" rx="2"></rect>' +
    '<rect class="oops-bar" style="--bar:4" x="68" y="32" width="4" height="6" rx="2"></rect>' +
    "</g>" +
    "</svg>";

  function oopsButton(label, variant, onClick) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `oops-btn${variant ? ` oops-btn-${variant}` : ""}`;
    btn.textContent = label;
    btn.addEventListener("click", onClick);
    return btn;
  }

  /** Clear the field, close the card and put the cursor back in the field. */
  function resetUrlField() {
    const input = document.getElementById("url-input");
    setFormError(null);
    if (input) {
      input.value = "";
      validateUrlField(false);
      input.focus();
    }
  }

  /**
   * Show, or clear, the one card that reports a problem with starting or
   * running an analysis.
   *
   * `onRetry` replaces what "Try again" does. Without it the button submits
   * the form, which is right when the analysis never started. When a poll
   * fails mid-run the caller passes a handler that resumes watching the run
   * that is ALREADY going, because submitting again would start a second
   * analysis of the same episode.
   */
  function setFormError(message, onRetry) {
    const el = document.getElementById("form-error");
    if (!el) return;

    const form = document.getElementById("analyze-form");
    const input = document.getElementById("url-input");

    while (el.firstChild) el.removeChild(el.firstChild);

    if (!message) {
      el.hidden = true;
      if (form) form.classList.remove("has-form-error");
      if (input) input.classList.remove("is-rejected", "is-shaking");
      return;
    }

    const { kind, title } = classifyFormError(message);

    // Unhidden before it is filled: this is a live region, and content added
    // to a hidden one is not reliably announced when it is later revealed.
    el.hidden = false;

    const card = document.createElement("div");
    card.className = "oops-card";

    const art = document.createElement("div");
    art.className = "oops-art-wrap";
    art.innerHTML = OOPS_ART; // constant markup, no interpolation
    card.appendChild(art);

    const body = document.createElement("div");
    body.className = "oops-body";

    const heading = document.createElement("p");
    heading.className = "oops-title";
    heading.textContent = title;
    body.appendChild(heading);

    // The server's sentence, verbatim and escaped by textContent.
    const detail = document.createElement("p");
    detail.className = "oops-message";
    detail.textContent = String(message);
    body.appendChild(detail);

    const actions = document.createElement("div");
    actions.className = "oops-actions";
    actions.appendChild(oopsButton("Try another link", "primary", resetUrlField));

    if (kind === "podcast" || kind === "english") {
      actions.appendChild(
        oopsButton("Find a podcast", null, () => {
          window.location.href = "/discovery.html";
        })
      );
    }
    if (kind === "server") {
      actions.appendChild(
        oopsButton("Try again", null, () => {
          if (onRetry) {
            // Resume the run that is already going. No new request is started
            // and no second analysis of the same episode is created.
            setFormError(null);
            onRetry();
            return;
          }
          // Nothing was started, so the same link is submitted again through
          // the form's own handler: validation and the request are unchanged.
          if (!form) return;
          if (typeof form.requestSubmit === "function") form.requestSubmit();
          else form.dispatchEvent(new Event("submit", { cancelable: true }));
        })
      );
    }

    body.appendChild(actions);
    card.appendChild(body);
    el.appendChild(card);

    if (form) form.classList.add("has-form-error");

    const reduced =
      typeof PodLensMotion !== "undefined" && PodLensMotion.prefersReducedMotion();

    // The field keeps the link and takes a coral border. The shake is a class
    // dropped on animationend, so a second rejection can replay it; under
    // reduced motion it is never added at all, which also means nothing is
    // waiting for an animationend that would never fire.
    if (input) {
      input.classList.add("is-rejected");
      // Only the link case is a problem with what is IN the field; a podcast
      // or server rejection is about the video behind a perfectly valid URL.
      if (kind === "link") input.setAttribute("aria-invalid", "true");
      input.classList.remove("is-shaking");
      if (!reduced) {
        void input.offsetWidth; // restart the animation rather than ignore it
        input.classList.add("is-shaking");
        input.addEventListener(
          "animationend",
          () => input.classList.remove("is-shaking"),
          { once: true }
        );
      }
    }

    scrollCardIntoView(el);
  }

  /** Only scrolls when the card is actually out of sight; scroll-margin-top in
   *  the stylesheet keeps it clear of the two sticky bars. */
  function scrollCardIntoView(el) {
    if (typeof el.getBoundingClientRect !== "function") return;
    const box = el.getBoundingClientRect();
    const viewport = window.innerHeight || document.documentElement.clientHeight;
    if (box.top >= 0 && box.bottom <= viewport) return;

    const reduced =
      typeof PodLensMotion !== "undefined" && PodLensMotion.prefersReducedMotion();
    el.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "nearest" });
  }

  /**
   * The stage chips under the status sentence.
   *
   * `reached` is the stage the status endpoint actually reported. Stages before
   * it are drawn as done, that one as current, and the rest as not yet reached.
   * When the reported status is not one of the pipeline stages at all (it is
   * "pending", or a terminal status), nothing is marked current -- the UI does
   * not guess which stage a queued run is "really" on.
   */
  // The <li> elements, built once. The poller calls renderStages on every tick,
  // so rebuilding the list each time would churn the DOM several times a second
  // for five nodes whose text never changes -- only their state does.
  let stageNodes = null;

  function renderStages(reached) {
    const list = document.getElementById("status-stages");
    if (!list) return;

    if (!stageNodes) {
      stageNodes = STAGE_SEQUENCE.map(([, label]) => {
        const item = document.createElement("li");
        item.className = "status-stage";
        item.textContent = label;
        item.dataset.state = "pending";
        list.appendChild(item);
        return item;
      });
    }

    const index = STAGE_SEQUENCE.findIndex(([key]) => key === reached);
    // A finished run has been through every stage; a failed one has not, and
    // which stage it got to is reported separately as an error message.
    const allDone = TERMINAL_STATUSES.has(reached) && reached !== "failed";

    stageNodes.forEach((item, i) => {
      if (allDone || (index >= 0 && i < index)) item.dataset.state = "done";
      else if (index >= 0 && i === index) item.dataset.state = "current";
      else item.dataset.state = "pending";
    });
  }

  function setStatusPanel(visible, text, warnings, stage) {
    const panel = document.getElementById("status-panel");
    if (!panel) return;
    panel.hidden = !visible;
    panel.style.display = visible ? "block" : "none";
    if (text) {
      const textEl = document.getElementById("status-text");
      if (textEl) textEl.textContent = text;
    }
    const note = warnings && warnings.length ? "Note: " + warnings.join(" ") : "";
    const warnEl = document.getElementById("status-warnings");
    if (warnEl) warnEl.textContent = note;
    if (visible) renderStages(stage);

    // The same facts, in the foreground. The card above stays where it is and
    // keeps saying the same thing: it is the page's own record, and it is
    // what the reader still sees after closing the popup.
    if (typeof PodLensProgress === "undefined") return;
    if (!visible) {
      PodLensProgress.stop(ANALYSIS_RUN);
      return;
    }
    PodLensProgress.start({
      id: ANALYSIS_RUN,
      title: "Analyzing episode",
      steps: STAGE_SEQUENCE,
    });
    PodLensProgress.update({
      id: ANALYSIS_RUN,
      stage,
      text,
      note,
      finished: TERMINAL_STATUSES.has(stage) && stage !== "failed",
    });
  }

  async function pollStatus(analysisId) {
    try {
      const status = await PodLensApi.getStatus(analysisId);
      // The endpoint reports both: `current_stage` is the finer-grained one, so
      // it is preferred, and `status` is the fallback. Neither is ever
      // substituted with a guess.
      const stage = status.current_stage || status.status;
      const label = STATUS_LABELS[stage] || STATUS_LABELS[status.status] || status.status;
      setStatusPanel(true, label, status.warnings, stage);

      if (TERMINAL_STATUSES.has(status.status)) {
        clearInterval(pollTimer);
        pollTimer = null;

        if (status.status === "failed") {
          setStatusPanel(false);
          setFormError(status.error_message || "Analysis failed.");
          const btn = document.getElementById("analyze-btn");
          if (btn) btn.disabled = false;
          return;
        }

        // Measured, never invented, and scoped to this run alone. The client-side
        // stopwatch is used when this tab started the run; otherwise the server's
        // own created_at/completed_at span is used, and if neither is usable the
        // Overview says the time was not recorded.
        //
        // Deliberately a local, not module state: a duration belongs to the one
        // analysis it was measured for. A module-level copy used to survive here
        // and be used as a fallback by loadResults, so a video reopened from
        // My videos -- which has no measured duration of its own -- displayed the
        // previous video's time as if it were its own.
        const lastProcessingTime = analysisStartTime
          ? ((Date.now() - analysisStartTime) / 1000).toFixed(1)
          : serverProcessingSeconds(status);

        // The analysis job has just finished, so anything read while it was
        // running (including a dashboard fetched for a partially written
        // analysis) describes the old state. Cleared here, before loadResults
        // fetches the dashboard, so the new data cannot come from the cache.
        PodLensApi.clearCache();
        await loadResults(analysisId, lastProcessingTime);
      }
    } catch (err) {
      clearInterval(pollTimer);
      pollTimer = null;
      setStatusPanel(false);
      // The run itself is still going on the server -- only our watching of it
      // stopped. "Try again" therefore resumes polling THIS analysis; it must
      // never resubmit the form, which would start a second analysis of the
      // same episode.
      setFormError(`Could not verify pipeline status: ${err.message}`, () => {
        if (!analysisId) return;
        setStatusPanel(true, "Checking on the analysis again…", [], "pending");
        const btn = document.getElementById("analyze-btn");
        if (btn) btn.disabled = true;
        if (pollTimer) clearInterval(pollTimer);
        pollTimer = setInterval(() => pollStatus(analysisId), POLL_INTERVAL_MS);
        pollStatus(analysisId);
      });
      const btn = document.getElementById("analyze-btn");
      if (btn) btn.disabled = false;
    }
  }

  /**
   * Processing time from the server's own timestamps, or null.
   *
   * Returns null rather than a guess whenever the span cannot be trusted:
   * a missing completed_at (the run never finished), an unparseable date, a
   * negative span (clock skew) or one longer than a day (a resumed or stale
   * record). The caller shows "Not recorded" for null.
   */
  function serverProcessingSeconds(status) {
    if (!status || !status.created_at || !status.completed_at) return null;
    const started = Date.parse(status.created_at);
    const finished = Date.parse(status.completed_at);
    if (!Number.isFinite(started) || !Number.isFinite(finished)) return null;
    const seconds = (finished - started) / 1000;
    if (!(seconds >= 0) || seconds > 86400) return null;
    return seconds.toFixed(1);
  }

  async function loadResults(analysisId, procTime) {
    try {
      const dashboardData = await PodLensApi.getDashboard(analysisId);
      activeVideoData = dashboardData;
      currentAnalysisId = analysisId;
      setActiveVideo(
        dashboardData.video ? dashboardData.video.video_id : null,
        dashboardData.video ? dashboardData.video.title : null
      );
      setStatusPanel(false);

      // The episode bar: thumbnail, title, channel, and the four page tabs.
      setEpisodeBar(dashboardData.video || null);

      // The hidden header pill, kept so anything still reading it finds a value.
      const headerPill = document.getElementById("active-video-header-pill");
      const titlePill = document.getElementById("active-video-title-pill");
      if (headerPill && titlePill && dashboardData.video) {
        titlePill.textContent = dashboardData.video.title || "Target Podcast";
        headerPill.hidden = false;
      }

      // The dashboard answered, so this episode's comment analysis is finished.
      // That is the moment the transcript and the alignment can be prepared
      // without anyone pressing anything -- and it is done from here, not from
      // the Timeline view, so it runs whichever of the four pages is open.
      if (dashboardData.video && dashboardData.video.video_id
          && typeof PodLensAlignment !== "undefined"
          && typeof PodLensAlignment.autoPrepare === "function") {
        PodLensAlignment.autoPrepare(dashboardData.video.video_id);
      }

      // Render Overview & init Comments.
      // Only the duration measured for *this* analysis is ever shown. An episode
      // opened from My videos is called without one, so nothing is passed.
      PodLensDashboard.render(dashboardData, procTime || null);
      // The summary goes with it so the filter pills can show counts the
      // browser already holds, without a request of their own.
      PodLensComments.init(analysisId, dashboardData);

      navigateTo("view-dashboard");

      const btn = document.getElementById("analyze-btn");
      if (btn) btn.disabled = false;

      // Refresh the episode list in the background.
      loadVideos();
    } catch (err) {
      setStatusPanel(false);
      // Not an analysis that failed to start: a saved result that would not
      // open. "We couldn't analyze this video" would be untrue, so this is
      // reported as a line in the list the episode was opened from.
      setVideosNotice(`Could not open that analysis: ${err.message}`);
      const btn = document.getElementById("analyze-btn");
      if (btn) btn.disabled = false;
    }
  }

  /**
   * A quiet line in the My videos block, for failures that belong to a row in
   * that list rather than to the analyze form. Cleared on the next successful
   * load of the list.
   */
  function setVideosNotice(message) {
    const el = document.getElementById("videos-notice");
    if (!el) return;
    el.textContent = message || "";
    el.hidden = !message;
  }

  async function handleAnalyzeSubmit(event) {
    event.preventDefault();
    setFormError(null);

    const urlInput = document.getElementById("url-input");
    const typed = urlInput ? urlInput.value.trim() : "";

    const url = validateUrlField(true);
    if (!url) {
      // An empty field is reported inline -- it is a prompt, not a refusal.
      // A link that is not YouTube is a refusal, and gets the card: the user
      // pressed Analyze and deserves the same answer shape as a rejection
      // that came back from the server.
      if (typed) {
        setUrlFieldMessage(null);
        setFormError(URL_NOT_YOUTUBE_MESSAGE);
      }
      if (urlInput) urlInput.focus();
      return;
    }

    // A guest has pasted a valid link, but there is no account yet to run the
    // analysis against -- send them to sign up, carrying the link so it is
    // still in the field when they land back here signed in.
    if (typeof PodLensAuth !== "undefined" && PodLensAuth.isGuest()) {
      window.location.href = `/login.html?mode=signup&url=${encodeURIComponent(url)}`;
      return;
    }

    const btn = document.getElementById("analyze-btn");
    if (btn) btn.disabled = true;
    setStatusPanel(true, "Validating podcast video criteria…", [], "pending");
    analysisStartTime = Date.now();

    try {
      PodLensApi.clearCache(); // a new analysis supersedes every cached read
      const result = await PodLensApi.startAnalysis(url);
      currentAnalysisId = result.analysis_id;
      pollTimer = setInterval(() => pollStatus(currentAnalysisId), POLL_INTERVAL_MS);
      pollStatus(currentAnalysisId);
    } catch (err) {
      setStatusPanel(false);
      setFormError(err.message);
      if (btn) btn.disabled = false;
    }
  }

  function formatDate(dateStr) {
    if (!dateStr) return "";
    const d = new Date(dateStr);
    if (isNaN(d.getTime())) return "";
    return d.toLocaleDateString(undefined, {
      day: "numeric",
      month: "short",
      year: "numeric",
    });
  }

  // --- My videos -------------------------------------------------------------
  //
  // Was two lists: "Recent analyses" under the analyze form and a separate
  // History page in the rail, both reading /api/history and showing the same
  // rows. One list now.

  /** Trash glyph for the quiet row action. Decorative: the button is labelled. */
  function trashIconSvg() {
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    [
      "M4 7h16",
      "M10 11v6",
      "M14 11v6",
      "M6 7l1 13a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-13",
      "M9 7V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v3",
    ].forEach((d) => {
      const path = document.createElementNS(NS, "path");
      path.setAttribute("d", d);
      svg.appendChild(path);
    });
    return svg;
  }

  /** The "no thumbnail" glyph, for an episode YouTube serves no image for. */
  function filmIconSvg() {
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    const rect = document.createElementNS(NS, "rect");
    rect.setAttribute("x", "3");
    rect.setAttribute("y", "5");
    rect.setAttribute("width", "18");
    rect.setAttribute("height", "14");
    rect.setAttribute("rx", "2");
    svg.appendChild(rect);
    const play = document.createElementNS(NS, "polygon");
    play.setAttribute("points", "11 9.5 15 12 11 14.5");
    svg.appendChild(play);
    return svg;
  }

  /**
   * The delete action for one episode card.
   *
   * A quiet icon button that only takes the danger colour on hover, with the
   * episode name in its accessible label so the action is unambiguous out of
   * context, and the accessible dialog instead of window.confirm.
   */
  function buildDeleteButton(item, card) {
    const title = item.title || item.video_id;
    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "icon-btn icon-btn-danger";
    delBtn.setAttribute("aria-label", `Delete ${title} and its stored comments`);
    delBtn.title = "Delete this episode and its stored comments";
    delBtn.appendChild(trashIconSvg());

    delBtn.onclick = async (e) => {
      e.stopPropagation();
      const ok = await confirmDeletion(title);
      if (!ok) return;

      try {
        delBtn.disabled = true;
        // Cleared on both sides of the delete: before, so a read started
        // after this point cannot be answered from pre-delete data, and
        // after, so anything that landed while it ran is dropped too.
        PodLensApi.clearCache();
        await PodLensApi.deleteHistory(item.video_id);
        PodLensApi.clearCache(); // the deleted video's cached reads are stale
        if (activeVideoId && activeVideoId === item.video_id) {
          // The active selection no longer exists; Module A views must not
          // keep polling or querying a deleted video, and the episode bar must
          // stop offering pages for it.
          currentAnalysisId = null;
          activeVideoData = null;
          setActiveVideo(null, null);
        }
        card.remove();
        loadVideos();
      } catch (err) {
        // Reported where the action was taken, not as an "analysis failed"
        // card on a form the user never touched.
        setVideosNotice(`Could not delete that episode: ${err.message}`);
        delBtn.disabled = false;
      }
    };

    return delBtn;
  }

  function openEpisode(item) {
    if (item.analysis_id) {
      currentAnalysisId = item.analysis_id;
      setActiveVideo(item.video_id, item.title);
      loadResults(item.analysis_id);
      return;
    }
    // No stored analysis: fall back to re-running it from its URL.
    const input = document.getElementById("url-input");
    if (input) input.value = item.url;
    navigateTo("view-target");
    const btn = document.getElementById("analyze-btn");
    if (btn) btn.click();
  }

  function buildVideoCard(item) {
    const card = document.createElement("div");
    card.className = "video-card";
    card.dataset.videoId = item.video_id;

    // --- thumbnail ---
    const thumbWrap = document.createElement("div");
    thumbWrap.className = "video-card-thumb-wrap";

    const fallback = document.createElement("div");
    fallback.className = "video-card-thumb-fallback";
    fallback.appendChild(filmIconSvg());
    thumbWrap.appendChild(fallback);

    const src = thumbnailFor(item.video_id);
    if (src) {
      // The glyph is a stand-in for a picture, not a badge drawn over one. With
      // a thumbnail on the way it stays out of the card entirely and appears
      // only if that request actually fails, rather than sitting behind every
      // image and showing through its transparent edges.
      fallback.hidden = true;

      const img = document.createElement("img");
      img.className = "video-card-thumb";
      img.src = src;
      img.loading = "lazy";
      img.width = 320;
      img.height = 180;
      // Decorative: the title beside it already names the episode, so an alt
      // repeating it would be read twice.
      img.alt = "";
      // If YouTube serves no image for this id, the glyph underneath shows
      // through instead of a broken-image box.
      img.onerror = () => {
        img.remove();
        fallback.hidden = false;
      };
      thumbWrap.appendChild(img);
    }
    card.appendChild(thumbWrap);

    // --- body ---
    const body = document.createElement("div");
    body.className = "video-card-body";

    // The title is the only control in the tab order for opening the card; its
    // ::after overlay covers the whole card, so the card still reads as one
    // clickable object without a keyboard user having to pass the delete icon.
    const title = document.createElement("button");
    title.type = "button";
    title.className = "video-card-title";
    title.textContent = item.title || item.video_id;
    title.onclick = () => openEpisode(item);
    body.appendChild(title);

    const channel = document.createElement("span");
    channel.className = "video-card-channel";
    channel.textContent = item.channel_title || "Unknown channel";
    body.appendChild(channel);

    const meta = document.createElement("span");
    meta.className = "video-card-meta";
    const commentCount = Number(item.comment_count) || 0;
    const date = formatDate(item.analyzed_at);
    meta.textContent = [
      `${commentCount.toLocaleString()} ${commentCount === 1 ? "comment" : "comments"}`,
      date,
    ]
      .filter(Boolean)
      .join(" \u00b7 ");
    body.appendChild(meta);

    card.appendChild(body);

    const actions = document.createElement("div");
    actions.className = "video-card-actions";
    actions.appendChild(buildDeleteButton(item, card));
    card.appendChild(actions);

    return card;
  }

  async function loadVideos() {
    const listEl = document.getElementById("quick-history-list");
    const emptyEl = document.getElementById("quick-history-empty");
    const skeletonEl = document.getElementById("quick-history-skeleton");
    const countEl = document.getElementById("videos-count");
    if (!listEl) return;

    try {
      const items = await PodLensApi.getHistory();
      if (skeletonEl) skeletonEl.hidden = true;
      // A fresh list supersedes whatever went wrong with the last one.
      setVideosNotice(null);
      listEl.innerHTML = "";

      const count = items ? items.length : 0;
      if (countEl) {
        countEl.textContent = count
          ? `${count} ${count === 1 ? "episode" : "episodes"}`
          : "";
      }

      if (!count) {
        if (emptyEl) emptyEl.hidden = false;
        return;
      }
      if (emptyEl) emptyEl.hidden = true;

      items.forEach((item) => listEl.appendChild(buildVideoCard(item)));
    } catch (err) {
      if (skeletonEl) skeletonEl.hidden = true;
      console.warn("Could not load your videos:", err);
    }
  }

  /**
   * No focus ring after a mouse click on the three header controls that keep
   * focus once clicked: Options, Menu and the avatar.
   *
   * :focus-visible is the right rule and is already what draws the ring, but
   * browsers disagree about a <summary> and about a control whose activation
   * opens a panel, and all three of these ended up ringed after a plain click.
   * This marks the element for exactly as long as that pointer-initiated focus
   * lasts; the stylesheet drops the ring only while the mark is there, so
   * reaching any of them by keyboard still rings as before.
   */
  function setupPointerFocus() {
    const ids = ["analyze-options", "nav-menu-toggle", "account-menu-btn"];
    ids.forEach((id) => {
      const host = document.getElementById(id);
      if (!host) return;
      // The <details> is the element with the id; the thing that takes focus is
      // its <summary>.
      const el = host.tagName === "DETAILS" ? host.querySelector("summary") : host;
      if (!el) return;
      el.addEventListener("pointerdown", () => {
        el.dataset.pointerFocus = "true";
      });
      el.addEventListener("blur", () => {
        delete el.dataset.pointerFocus;
      });
    });
  }

  function setupEventListeners() {
    // Nav and tab buttons.
    document.querySelectorAll(".nav-tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        // On a narrow viewport the primary nav is a menu; choosing from it
        // closes it, as a menu should. On desktop there is nothing to close.
        setNavMenuOpen(false);
        if (btn.dataset.view) navigateTo(btn.dataset.view);
      });
    });

    // Narrow-viewport menu
    const navToggle = document.getElementById("nav-menu-toggle");
    if (navToggle) {
      navToggle.addEventListener("click", () => setNavMenuOpen(!isNavMenuOpen()));
    }
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if (isNavMenuOpen()) {
        setNavMenuOpen(false);
        if (navToggle) navToggle.focus();
      }
      if (isAccountMenuOpen()) {
        setAccountMenuOpen(false);
        const trigger = document.getElementById("account-menu-btn");
        if (trigger) trigger.focus();
      }
    });

    setupConfirmDialog();
    setupAccountMenu();
    setupPointerFocus();

    // Inline URL validation: corrected as you type, reported on leaving the
    // field. Never on the first keystroke of an empty field.
    const urlField = document.getElementById("url-input");
    if (urlField) {
      urlField.addEventListener("input", () => {
        // Editing the link is the user answering the card, so it closes. The
        // small inline hint underneath is untouched and keeps working exactly
        // as before: the card only ever appears after Analyze is pressed.
        setFormError(null);
        validateUrlField(false);
      });
      urlField.addEventListener("blur", () => validateUrlField(false));
    }

    // First-run empty state: puts the cursor where the user needs it.
    const emptyCta = document.getElementById("quick-history-empty-cta");
    if (emptyCta) {
      emptyCta.addEventListener("click", () => {
        const input = document.getElementById("url-input");
        if (input) input.focus();
      });
    }

    // Brand logo home link
    const brandLink = document.getElementById("brand-home-link");
    if (brandLink) {
      brandLink.addEventListener("click", () => navigateTo("view-target"));
    }

    // The episode bar's back button. Same navigation the brand mark does; the
    // scroll restore is handled inside navigateTo.
    const episodeBack = document.getElementById("episode-back-btn");
    if (episodeBack) {
      episodeBack.addEventListener("click", () => navigateTo("view-target"));
    }

    // The header's primary action: go to the field and put the cursor in it.
    const headerAnalyze = document.getElementById("header-analyze-btn");
    if (headerAnalyze) {
      headerAnalyze.addEventListener("click", () => {
        navigateTo("view-target");
        const input = document.getElementById("url-input");
        if (input) {
          input.value = "";
          input.focus();
        }
      });
    }

    // Form submit
    const form = document.getElementById("analyze-form");
    if (form) form.addEventListener("submit", handleAnalyzeSubmit);

    // Max Comments Slider
    const slider = document.getElementById("max-comments-slider");
    const sliderVal = document.getElementById("max-comments-val");
    if (slider && sliderVal) {
      slider.addEventListener("input", () => {
        sliderVal.textContent = slider.value;
      });
    }

    // The tab indicator is measured, so it has to be re-measured when the
    // layout changes under it.
    if (typeof window.addEventListener === "function") {
      window.addEventListener("resize", moveTabIndicator);
    }
  }

  document.addEventListener("DOMContentLoaded", async () => {
    // Before the /auth/me await: the hero is on screen from the first paint
    // (body carries .is-home in the markup), so waiting for the network here
    // would let its wave appear a second or two after everything around it.
    buildHomeWave();

    // Resolve who is signed in before any /api/* call. init() returns false when
    // it has already redirected to the sign-in page or shown the waiting-for-
    // approval screen, in which case loading workspace data would only produce
    // 401s and 403s.
    if (typeof PodLensAuth !== "undefined") {
      const mayProceed = await PodLensAuth.init();
      if (!mayProceed) return;
    }

    setupEventListeners();
    if (typeof PodLensAlignment !== "undefined") PodLensAlignment.init();
    setStatusPanel(false);
    setFormError(null);
    navigateTo("view-target");
    watchHomeHero();

    const prefillUrl = new URLSearchParams(window.location.search).get("url");
    const urlInput = document.getElementById("url-input");
    if (prefillUrl && urlInput) {
      urlInput.value = prefillUrl;
    }
  });

  return {
    navigateTo,
    loadResults,
    setActiveVideo,
    getActiveVideoId,
    getActiveVideoTitle,
    getActiveAnalysisId,
  };
})();
