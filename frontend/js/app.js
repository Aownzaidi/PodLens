// Top-level application controller: multi-page workspace, polling lifecycle, history management.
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

  const TERMINAL_STATUSES = new Set(["completed", "partial", "failed"]);
  const POLL_INTERVAL_MS = 2500;

  let pollTimer = null;
  let currentAnalysisId = null;
  let activeVideoData = null;
  let analysisStartTime = null;
  let lastProcessingTime = null;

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

  // View Navigation
  function navigateTo(viewId) {
    // Leaving the alignment view must stop its poller before anything else, so a
    // navigation can never leave an interval running in the background.
    if (viewId !== "view-alignment" && typeof PodLensAlignment !== "undefined") {
      PodLensAlignment.teardown();
    }

    document.querySelectorAll(".view").forEach((el) => {
      el.hidden = el.id !== viewId;
    });

    document.querySelectorAll(".nav-tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewId);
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
    } else if (viewId === "view-history") {
      loadFullHistory();
    }

    // Presentation only, and always last: replays the cards, counters and bars
    // the branches above have just rendered. Does nothing under
    // prefers-reduced-motion, and never changes a rendered value.
    if (typeof PodLensMotion !== "undefined") {
      PodLensMotion.animateView(viewId);
    }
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

  function setStatusPanel(visible, text, warnings) {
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
  }

  async function pollStatus(analysisId) {
    try {
      const status = await PodLensApi.getStatus(analysisId);
      const label = STATUS_LABELS[status.status] || status.status;
      setStatusPanel(true, label, status.warnings);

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

        // Measured, never invented. The client-side stopwatch is used when this
        // tab started the run; otherwise the server's own created_at/completed_at
        // span is used, and if neither is usable the dashboard shows a dash.
        lastProcessingTime = analysisStartTime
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
   * record). The caller shows a dash for null.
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

      // Update Top Header Active Video Pill
      const headerPill = document.getElementById("active-video-header-pill");
      const titlePill = document.getElementById("active-video-title-pill");
      if (headerPill && titlePill && dashboardData.video) {
        titlePill.textContent = dashboardData.video.title || "Target Podcast";
        headerPill.hidden = false;
      }

      // Render Dashboard & Init Comments
      // No made-up number: a dashboard opened from history has no measured
      // duration, and PodLensDashboard renders "-" for a null.
      PodLensDashboard.render(dashboardData, procTime || lastProcessingTime || null);
      PodLensComments.init(analysisId);

      // Navigate smoothly to Dashboard
      navigateTo("view-dashboard");

      const btn = document.getElementById("analyze-btn");
      if (btn) btn.disabled = false;

      // Refresh history lists in background
      loadQuickHistory();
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

    const urlInput = document.getElementById("url-input");
    const url = urlInput ? urlInput.value.trim() : "";
    if (!url) {
      setFormError("Please enter a YouTube video URL.");
      return;
    }

    // Client-side quick check: must be a YouTube URL
    if (!/^(https?:\/\/)?(www\.|m\.|music\.)?(youtube\.com|youtu\.be)\//i.test(url)) {
      setFormError("Invalid URL: Please enter a valid YouTube video URL (e.g. https://www.youtube.com/watch?v=...).");
      return;
    }

    const btn = document.getElementById("analyze-btn");
    if (btn) btn.disabled = true;
    setStatusPanel(true, "Validating podcast video criteria…", []);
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
    return isNaN(d.getTime()) ? "" : `${d.getMonth() + 1}/${d.getDate()}/${d.getFullYear()}`;
  }

  // Quick History Panel in Target Hub (Screenshot 1)
  let isQuickHistoryExpanded = true;

  function updateQuickHistoryUI(count) {
    const historyPanel = document.getElementById("quick-history-panel");
    const toggleIcon = document.getElementById("history-toggle-icon");
    const labelText = document.getElementById("history-btn-label");
    if (!historyPanel) return;

    historyPanel.hidden = !isQuickHistoryExpanded;
    historyPanel.style.display = isQuickHistoryExpanded ? "block" : "none";

    if (toggleIcon) toggleIcon.textContent = isQuickHistoryExpanded ? "▾" : "▸";
    if (labelText) {
      const countStr = count > 0 ? ` (${count})` : "";
      labelText.textContent = `Recent analyses${countStr}`;
    }
  }

  async function loadQuickHistory() {
    const listEl = document.getElementById("quick-history-list");
    const emptyEl = document.getElementById("quick-history-empty");
    if (!listEl) return;

    try {
      const items = await PodLensApi.getHistory();
      listEl.innerHTML = "";
      const count = items ? items.length : 0;
      updateQuickHistoryUI(count);

      if (!items || items.length === 0) {
        if (emptyEl) emptyEl.hidden = false;
        return;
      }
      if (emptyEl) emptyEl.hidden = true;

      const esc = PodLensDashboard.escapeHtml;

      items.forEach((item) => {
        const row = document.createElement("div");
        row.className = "history-item-row";
        row.dataset.videoId = item.video_id;

        const mainDiv = document.createElement("div");
        mainDiv.className = "history-main-click";
        mainDiv.role = "button";
        mainDiv.tabIndex = 0;
        mainDiv.title = "Click to inspect audience intelligence";
        mainDiv.innerHTML = `
          <span class="history-video-title">${esc(item.title || item.video_id)}</span>
          <span class="history-meta-text">${item.comment_count || 0} comments • ${formatDate(item.analyzed_at)}</span>
        `;
        mainDiv.onclick = () => {
          if (item.analysis_id) {
            currentAnalysisId = item.analysis_id;
            setActiveVideo(item.video_id, item.title);
            loadResults(item.analysis_id);
          } else {
            document.getElementById("url-input").value = item.url;
            navigateTo("view-target");
            document.getElementById("analyze-btn").click();
          }
        };

        const actionsDiv = document.createElement("div");
        actionsDiv.className = "history-actions";

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "cyber-btn-del";
        delBtn.textContent = "DEL";
        delBtn.title = "Delete video & comment intelligence from database";
        delBtn.onclick = async (e) => {
          e.stopPropagation();
          const title = item.title || item.video_id;
          if (!confirm(`Are you sure you want to delete "${title}" and all its comments?`)) return;

          try {
            delBtn.disabled = true;
            delBtn.textContent = "...";
            // Cleared on both sides of the delete: before, so a read started
            // after this point cannot be answered from pre-delete data, and
            // after, so anything that landed while it ran is dropped too.
            PodLensApi.clearCache();
            await PodLensApi.deleteHistory(item.video_id);
            PodLensApi.clearCache(); // the deleted video's cached reads are stale
            if (activeVideoId && activeVideoId === item.video_id) {
              // The active selection no longer exists; Module A views must not
              // keep polling or querying a deleted video.
              setActiveVideo(null, null);
            }
            row.remove();
            loadQuickHistory();
            loadFullHistory();
          } catch (err) {
            alert(`Failed to delete: ${err.message}`);
            delBtn.disabled = false;
            delBtn.textContent = "DEL";
          }
        };

        actionsDiv.appendChild(delBtn);
        row.appendChild(mainDiv);
        row.appendChild(actionsDiv);
        listEl.appendChild(row);
      });
    } catch (err) {
      console.warn("Could not load quick history:", err);
    }
  }

  // Full History View (Page 5)
  async function loadFullHistory() {
    const listEl = document.getElementById("full-history-list");
    const emptyEl = document.getElementById("full-history-empty");
    if (!listEl) return;

    try {
      const items = await PodLensApi.getHistory();
      listEl.innerHTML = "";

      if (!items || items.length === 0) {
        if (emptyEl) emptyEl.hidden = false;
        return;
      }
      if (emptyEl) emptyEl.hidden = true;

      const esc = PodLensDashboard.escapeHtml;

      items.forEach((item) => {
        const row = document.createElement("div");
        row.className = "history-item-row";

        const mainDiv = document.createElement("div");
        mainDiv.className = "history-main-click";
        mainDiv.innerHTML = `
          <span class="history-video-title">${esc(item.title || item.video_id)}</span>
          <span class="history-meta-text">
            Channel: <strong>${esc(item.channel_title || "Unknown")}</strong> &middot;
            Comments: <strong>${item.comment_count || 0}</strong> &middot;
            Date: <strong>${formatDate(item.analyzed_at)}</strong>
          </span>
        `;
        mainDiv.onclick = () => {
          if (item.analysis_id) {
            currentAnalysisId = item.analysis_id;
            setActiveVideo(item.video_id, item.title);
            loadResults(item.analysis_id);
          }
        };

        const actionsDiv = document.createElement("div");
        actionsDiv.className = "history-actions";

        const viewBtn = document.createElement("button");
        viewBtn.type = "button";
        viewBtn.className = "cyber-btn-secondary";
        viewBtn.textContent = "View Overview";
        viewBtn.onclick = () => {
          if (item.analysis_id) {
            currentAnalysisId = item.analysis_id;
            setActiveVideo(item.video_id, item.title);
            loadResults(item.analysis_id);
          }
        };

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "cyber-btn-del";
        delBtn.textContent = "DEL";
        delBtn.onclick = async (e) => {
          e.stopPropagation();
          const title = item.title || item.video_id;
          if (!confirm(`Delete "${title}" and all its comments from the database?`)) return;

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
              // keep polling or querying a deleted video.
              setActiveVideo(null, null);
            }
            row.remove();
            loadQuickHistory();
            loadFullHistory();
          } catch (err) {
            alert(`Failed to delete: ${err.message}`);
            delBtn.disabled = false;
          }
        };

        actionsDiv.appendChild(viewBtn);
        actionsDiv.appendChild(delBtn);
        row.appendChild(mainDiv);
        row.appendChild(actionsDiv);
        listEl.appendChild(row);
      });
    } catch (err) {
      console.warn("Could not load full history:", err);
    }
  }

  function setupEventListeners() {
    // Nav Tabs switching
    document.querySelectorAll(".nav-tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        navigateTo(btn.dataset.view);
      });
    });

    // Brand logo home link
    const brandLink = document.getElementById("brand-home-link");
    if (brandLink) {
      brandLink.addEventListener("click", () => navigateTo("view-target"));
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

    // New target button on dashboard
    const newTargetBtn = document.getElementById("dashboard-new-analysis-btn");
    if (newTargetBtn) {
      newTargetBtn.addEventListener("click", () => {
        navigateTo("view-target");
        const urlInput = document.getElementById("url-input");
        if (urlInput) {
          urlInput.value = "";
          urlInput.focus();
        }
      });
    }

    // Quick History accordion toggle
    const histToggle = document.getElementById("history-toggle-btn");
    if (histToggle) {
      histToggle.addEventListener("click", () => {
        isQuickHistoryExpanded = !isQuickHistoryExpanded;
        updateQuickHistoryUI();
      });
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
    loadQuickHistory();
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
