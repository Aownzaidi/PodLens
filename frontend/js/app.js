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
    if (titleEl) titleEl.textContent = video.title || video.video_id || "This episode";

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

    currentViewId = viewId;
    applyEpisodeBarVisibility();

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
      loadVideos();
    }

    moveTabIndicator();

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
  const URL_FIELD_HINT = "Any youtube.com or youtu.be episode link works.";

  function setUrlFieldMessage(message) {
    const input = document.getElementById("url-input");
    const hint = document.getElementById("url-input-hint");
    if (hint) {
      hint.textContent = message || URL_FIELD_HINT;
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
      setUrlFieldMessage("That is not a YouTube link. Paste a youtube.com or youtu.be episode URL.");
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

  function setFormError(message) {
    const el = document.getElementById("form-error");
    if (!el) return;
    if (message) {
      el.innerHTML = `<span>⚠</span> <span>${PodLensDashboard.escapeHtml(message)}</span>`;
      el.hidden = false;
    } else {
      el.textContent = "";
      el.hidden = true;
    }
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
    const warnEl = document.getElementById("status-warnings");
    if (warnEl) {
      warnEl.textContent = warnings && warnings.length ? "Note: " + warnings.join(" ") : "";
    }
    if (visible) renderStages(stage);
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
      setFormError(`Could not verify pipeline status: ${err.message}`);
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

      // Render Overview & init Comments.
      // Only the duration measured for *this* analysis is ever shown. An episode
      // opened from My videos is called without one, so nothing is passed.
      PodLensDashboard.render(dashboardData, procTime || null);
      PodLensComments.init(analysisId);

      navigateTo("view-dashboard");

      const btn = document.getElementById("analyze-btn");
      if (btn) btn.disabled = false;

      // Refresh the episode list in the background.
      loadVideos();
    } catch (err) {
      setStatusPanel(false);
      setFormError(`Could not load analysis results: ${err.message}`);
      const btn = document.getElementById("analyze-btn");
      if (btn) btn.disabled = false;
    }
  }

  async function handleAnalyzeSubmit(event) {
    event.preventDefault();
    setFormError(null);

    // Both the empty and the not-a-YouTube-link cases are reported inline,
    // under the field they are about, rather than as a banner below the form.
    const url = validateUrlField(true);
    if (!url) {
      const urlInput = document.getElementById("url-input");
      if (urlInput) urlInput.focus();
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
        setFormError(`Could not delete that episode: ${err.message}`);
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
      urlField.addEventListener("input", () => validateUrlField(false));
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
