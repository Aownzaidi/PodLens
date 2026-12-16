// PodLens — Podcast Discovery & Whole-Video AI Summary frontend controller.
// Security discipline: every server/YouTube string is inserted exclusively via
// element.textContent (zero innerHTML usage).
const PodLensDiscovery = (() => {
  "use strict";

  const GUEST_INTERESTS_KEY = "podlens_discovery_guest_interests_v1";
  const POLL_INTERVAL_MS = 2000;

  const STAGE_LABELS = {
    queued: "Queued for whole-video summarization…",
    fetching_metadata: "Loading episode metadata…",
    acquiring_transcript: "Acquiring English transcript captions…",
    analyzing_topics_and_summary:
      "Extracting topics & generating whole-video summary with Groq…",
    generating_metadata_overview:
      "Captions unavailable — generating Quick Overview from episode metadata with Groq…",
    completed: "Summary ready.",
    failed: "Summary unavailable.",
  };

  let topics = [];
  let userState = {
    authenticated: false,
    name: null,
    email: null,
    is_approved: false,
    saved_interests: [],
  };
  let activeInterests = [];
  let activeQuery = null;
  let currentVideos = [];
  let bookmarks = [];
  let activeDetail = null;
  let pollTimer = null;
  let activeJobId = null;
  let ytPlayer = null;
  let ytApiLoaded = false;

  // --- Storage helpers (guests use sessionStorage only) --------------------

  function readGuestInterests() {
    try {
      const raw = window.sessionStorage.getItem(GUEST_INTERESTS_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.map(String) : [];
    } catch (_) {
      return [];
    }
  }

  function writeGuestInterests(tags) {
    try {
      window.sessionStorage.setItem(GUEST_INTERESTS_KEY, JSON.stringify(tags));
    } catch (_) {
      // ignore restricted storage contexts
    }
  }

  // --- Formatting helpers --------------------------------------------------

  function formatDuration(seconds) {
    if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) {
      return "";
    }
    const sec = Math.max(0, Math.floor(Number(seconds)));
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    const mm = h > 0 ? String(m).padStart(2, "0") : String(m);
    const ss = String(s).padStart(2, "0");
    return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
  }

  function formatCount(n, suffix) {
    if (n === null || n === undefined) return "";
    const num = Number(n);
    if (Number.isNaN(num)) return "";
    if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M ${suffix}`;
    if (num >= 1_000) return `${(num / 1_000).toFixed(1)}K ${suffix}`;
    return `${num} ${suffix}`;
  }

  function formatDate(isoStr) {
    if (!isoStr) return "";
    const dt = new Date(isoStr);
    if (Number.isNaN(dt.getTime())) return "";
    return dt.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
  }

  function formatSecondsClock(seconds) {
    return formatDuration(seconds) || "0:00";
  }

  // --- Network helpers -----------------------------------------------------

  async function apiJson(path, options = {}) {
    const resp = await fetch(path, {
      credentials: "same-origin",
      ...options,
      headers: {
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.headers || {}),
      },
    });
    if (!resp.ok) {
      let msg = `Request failed (${resp.status})`;
      try {
        const data = await resp.json();
        if (data && typeof data.detail === "string") msg = data.detail;
        else if (data && data.detail && typeof data.detail.message === "string") {
          msg = data.detail.message;
        }
      } catch (_) {
        // keep default message
      }
      const err = new Error(msg);
      err.status = resp.status;
      throw err;
    }
    return resp.json();
  }

  function showNotice(msg) {
    const box = document.getElementById("discovery-notice-banner");
    if (!box) return;
    if (!msg) {
      box.hidden = true;
      box.textContent = "";
      return;
    }
    box.textContent = msg;
    box.hidden = false;
  }

  function showError(msg) {
    const box = document.getElementById("discovery-error-banner");
    if (!box) return;
    if (!msg) {
      box.hidden = true;
      box.textContent = "";
      return;
    }
    box.textContent = msg;
    box.hidden = false;
  }

  // --- Header & Interest UI ------------------------------------------------

  function renderAuthHeader() {
    const slot = document.getElementById("discovery-auth-slot");
    const analyzerLink = document.getElementById("discovery-analyzer-link");
    const bookmarksBtn = document.getElementById("discovery-bookmarks-toggle");
    const storageHint = document.getElementById("discovery-storage-hint");
    if (!slot) return;

    while (slot.firstChild) slot.removeChild(slot.firstChild);

    if (userState.authenticated) {
      const pill = document.createElement("span");
      pill.className = "discovery-mode-pill";
      pill.textContent = userState.name || userState.email || "Signed in";
      pill.title = userState.email || "";
      slot.appendChild(pill);

      const signOutBtn = document.createElement("button");
      signOutBtn.type = "button";
      signOutBtn.className = "discovery-btn-secondary";
      signOutBtn.textContent = "Sign out";
      signOutBtn.addEventListener("click", async () => {
        try {
          await fetch("/auth/logout", { method: "POST", credentials: "same-origin" });
        } catch (_) {
          // reload regardless
        }
        window.location.reload();
      });
      slot.appendChild(signOutBtn);

      if (analyzerLink) analyzerLink.hidden = !userState.is_approved;
      if (bookmarksBtn) bookmarksBtn.hidden = false;
      if (storageHint) {
        storageHint.textContent =
          "Signed in: your topic interests and saved episodes stay stored on your account.";
      }
    } else {
      const pill = document.createElement("span");
      pill.className = "discovery-mode-pill";
      pill.textContent = "Guest session";
      slot.appendChild(pill);

      const signInLink = document.createElement("a");
      signInLink.href = "/login.html";
      signInLink.className = "discovery-btn-secondary";
      signInLink.textContent = "Sign in";
      slot.appendChild(signInLink);

      if (analyzerLink) analyzerLink.hidden = true;
      if (bookmarksBtn) bookmarksBtn.hidden = true;
      if (storageHint) {
        storageHint.textContent =
          "Guest mode: topic interests are kept temporarily for this browser session. Sign in to save them.";
      }
    }
  }

  function renderInterestChips() {
    const container = document.getElementById("discovery-interest-chips");
    const resetBtn = document.getElementById("discovery-reset-interests");
    if (!container) return;

    while (container.firstChild) container.removeChild(container.firstChild);
    const selectedSet = new Set(activeInterests);

    topics.forEach((topic) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "discovery-chip" + (selectedSet.has(topic.id) ? " is-active" : "");
      btn.textContent = topic.label;
      btn.title = topic.description;
      btn.setAttribute("aria-pressed", selectedSet.has(topic.id) ? "true" : "false");
      btn.addEventListener("click", () => toggleInterest(topic.id));
      container.appendChild(btn);
    });

    if (resetBtn) resetBtn.hidden = activeInterests.length === 0;
  }

  async function persistInterests(nextTags) {
    activeInterests = nextTags.slice();
    renderInterestChips();

    if (userState.authenticated) {
      try {
        const res = await apiJson("/discovery/interests", {
          method: "PUT",
          body: JSON.stringify({ interests: activeInterests }),
        });
        activeInterests = res.interests || [];
      } catch (err) {
        showError(err.message);
      }
    } else {
      writeGuestInterests(activeInterests);
    }

    if (!activeQuery) {
      await loadFeed();
    }
  }

  function toggleInterest(tagId) {
    const next = activeInterests.includes(tagId)
      ? activeInterests.filter((t) => t !== tagId)
      : [...activeInterests, tagId];
    persistInterests(next);
  }

  // --- Video Cards & Grid --------------------------------------------------

  function isBookmarked(videoId) {
    return bookmarks.some((b) => b.video_id === videoId);
  }

  function buildVideoCard(video) {
    const card = document.createElement("article");
    card.className = "discovery-video-card";

    const thumbBtn = document.createElement("button");
    thumbBtn.type = "button";
    thumbBtn.className = "discovery-thumb-btn";
    thumbBtn.setAttribute("aria-label", `Play ${video.title}`);
    thumbBtn.addEventListener("click", () => openVideoPlayer(video.video_id));

    const img = document.createElement("img");
    img.className = "discovery-thumb-img";
    img.src = video.thumbnail_url || "";
    img.alt = video.title || "Podcast thumbnail";
    img.loading = "lazy";
    thumbBtn.appendChild(img);

    const durLabel = formatDuration(video.duration_seconds);
    if (durLabel) {
      const durBadge = document.createElement("span");
      durBadge.className = "discovery-duration-badge";
      durBadge.textContent = durLabel;
      thumbBtn.appendChild(durBadge);
    }
    card.appendChild(thumbBtn);

    const body = document.createElement("div");
    body.className = "discovery-card-body";

    const badges = document.createElement("div");
    badges.className = "discovery-card-badges";
    if (video.has_description_timestamps) {
      const tsBadge = document.createElement("span");
      tsBadge.className = "discovery-badge discovery-badge-accent";
      tsBadge.textContent = `${video.timestamp_count} chapters`;
      badges.appendChild(tsBadge);
    }
    if (video.has_cached_summary) {
      const sumBadge = document.createElement("span");
      sumBadge.className = "discovery-badge discovery-badge-success";
      sumBadge.textContent = "AI summary ready";
      badges.appendChild(sumBadge);
    }
    (video.matched_interests || []).slice(0, 2).forEach((tag) => {
      const topic = topics.find((t) => t.id === tag);
      const b = document.createElement("span");
      b.className = "discovery-badge";
      b.textContent = topic ? topic.label : tag;
      badges.appendChild(b);
    });
    if (badges.childNodes.length > 0) body.appendChild(badges);

    const titleBtn = document.createElement("button");
    titleBtn.type = "button";
    titleBtn.className = "discovery-video-title-btn";
    titleBtn.textContent = video.title;
    titleBtn.addEventListener("click", () => openVideoPlayer(video.video_id));
    body.appendChild(titleBtn);

    const meta = document.createElement("div");
    meta.className = "discovery-card-meta";
    const parts = [
      video.channel_title,
      formatCount(video.view_count, "views"),
      formatDate(video.published_at),
    ].filter(Boolean);
    meta.textContent = parts.join(" · ");
    body.appendChild(meta);

    const footer = document.createElement("div");
    footer.className = "discovery-card-footer";

    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = "discovery-btn-primary";
    playBtn.textContent = "Play & summarize";
    playBtn.addEventListener("click", () => openVideoPlayer(video.video_id));
    footer.appendChild(playBtn);

    if (userState.authenticated) {
      const saveBtn = document.createElement("button");
      saveBtn.type = "button";
      saveBtn.className = "discovery-btn-secondary";
      saveBtn.textContent = isBookmarked(video.video_id) ? "Saved" : "Save";
      saveBtn.addEventListener("click", () => toggleBookmark(video));
      footer.appendChild(saveBtn);
    }

    body.appendChild(footer);
    card.appendChild(body);
    return card;
  }

  function renderVideoGrid(videos, { title, metaText }) {
    const grid = document.getElementById("discovery-video-grid");
    const empty = document.getElementById("discovery-empty-state");
    const titleEl = document.getElementById("discovery-feed-title");
    const metaEl = document.getElementById("discovery-result-meta");

    if (titleEl) titleEl.textContent = title;
    if (metaEl) metaEl.textContent = metaText || "";
    if (!grid) return;

    while (grid.firstChild) grid.removeChild(grid.firstChild);
    if (!videos || videos.length === 0) {
      if (empty) empty.hidden = false;
      return;
    }
    if (empty) empty.hidden = true;
    videos.forEach((v) => grid.appendChild(buildVideoCard(v)));
  }

  // --- Feed & Search Loaders ----------------------------------------------

  async function loadFeed() {
    showError("");
    const loading = document.getElementById("discovery-loading-grid");
    if (loading) loading.hidden = false;

    try {
      const params = new URLSearchParams();
      if (activeInterests.length > 0) {
        params.set("interests", activeInterests.join(","));
      } else if (!userState.authenticated) {
        params.set("interests", "");
      }
      const qs = params.toString();
      const data = await apiJson(`/discovery/feed${qs ? "?" + qs : ""}`);
      currentVideos = data.videos || [];
      showNotice(data.notice || (data.from_cache ? "Loaded from PodLens quota-safe feed cache." : ""));
      const title =
        activeInterests.length > 0
          ? "Recommended for your selected topics"
          : "Featured podcasts from YouTube";
      renderVideoGrid(currentVideos, {
        title,
        metaText: `${currentVideos.length} episodes`,
      });
    } catch (err) {
      showError(err.message);
      renderVideoGrid([], { title: "Recommended podcasts", metaText: "" });
    } finally {
      if (loading) loading.hidden = true;
    }
  }

  async function submitSearch(query) {
    const cleaned = (query || "").trim();
    if (cleaned.length < 2) {
      showError("Please enter at least 2 characters to search YouTube.");
      return;
    }
    showError("");
    activeQuery = cleaned;
    const clearBtn = document.getElementById("discovery-search-clear");
    if (clearBtn) clearBtn.hidden = false;

    showBrowseView();
    const loading = document.getElementById("discovery-loading-grid");
    if (loading) loading.hidden = false;

    try {
      const data = await apiJson("/discovery/search", {
        method: "POST",
        body: JSON.stringify({ query: cleaned, interests: activeInterests }),
      });
      currentVideos = data.videos || [];
      showNotice(data.notice || "");
      renderVideoGrid(currentVideos, {
        title: `Search results for "${data.query}"`,
        metaText: `${currentVideos.length} episodes`,
      });
    } catch (err) {
      showError(err.message);
      renderVideoGrid([], { title: `Search results for "${cleaned}"`, metaText: "" });
    } finally {
      if (loading) loading.hidden = true;
    }
  }

  // --- Bookmarks (Signed-in Users) ----------------------------------------

  async function loadBookmarks() {
    if (!userState.authenticated) {
      bookmarks = [];
      return;
    }
    try {
      const res = await apiJson("/discovery/bookmarks");
      bookmarks = res.bookmarks || [];
      renderBookmarksUI();
    } catch (_) {
      bookmarks = [];
    }
  }

  function renderBookmarksUI() {
    const countEl = document.getElementById("discovery-bookmarks-count");
    if (countEl) countEl.textContent = String(bookmarks.length);

    const listEl = document.getElementById("discovery-bookmarks-list");
    const emptyEl = document.getElementById("discovery-bookmarks-empty");
    if (!listEl) return;

    while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
    if (bookmarks.length === 0) {
      if (emptyEl) emptyEl.hidden = false;
      return;
    }
    if (emptyEl) emptyEl.hidden = true;

    bookmarks.forEach((b) => {
      listEl.appendChild(
        buildVideoCard({
          video_id: b.video_id,
          title: b.title || `YouTube Video (${b.video_id})`,
          channel_title: b.channel_title,
          thumbnail_url: b.thumbnail_url,
          has_description_timestamps: false,
          timestamp_count: 0,
          has_cached_summary: false,
          matched_interests: [],
        })
      );
    });
  }

  async function toggleBookmark(video) {
    if (!userState.authenticated) return;
    try {
      if (isBookmarked(video.video_id)) {
        await apiJson(`/discovery/bookmarks/${encodeURIComponent(video.video_id)}`, {
          method: "DELETE",
        });
      } else {
        await apiJson("/discovery/bookmarks", {
          method: "POST",
          body: JSON.stringify({
            video_id: video.video_id,
            title: video.title,
            channel_title: video.channel_title,
            thumbnail_url: video.thumbnail_url,
          }),
        });
      }
      await loadBookmarks();
      if (!document.getElementById("discovery-browse-view").hidden) {
        renderVideoGrid(currentVideos, {
          title: document.getElementById("discovery-feed-title").textContent,
          metaText: document.getElementById("discovery-result-meta").textContent,
        });
      }
      if (activeDetail && activeDetail.video.video_id === video.video_id) {
        updatePlayerBookmarkBtn(video.video_id);
      }
    } catch (err) {
      showError(err.message);
    }
  }

  function updatePlayerBookmarkBtn(videoId) {
    const btn = document.getElementById("discovery-player-bookmark-btn");
    if (!btn) return;
    if (!userState.authenticated) {
      btn.hidden = true;
      return;
    }
    btn.hidden = false;
    btn.textContent = isBookmarked(videoId) ? "Saved" : "Save episode";
  }

  // --- Embedded YouTube Player & Timestamps --------------------------------

  function ensureYouTubeIframeApi() {
    if (ytApiLoaded) return;
    ytApiLoaded = true;
    const tag = document.createElement("script");
    tag.src = "https://www.youtube.com/iframe_api";
    document.head.appendChild(tag);
  }

  function mountYouTubePlayer(videoId) {
    const mount = document.getElementById("discovery-yt-player-mount");
    if (!mount) return;

    while (mount.firstChild) mount.removeChild(mount.firstChild);
    ytPlayer = null;

    ensureYouTubeIframeApi();

    if (window.YT && typeof window.YT.Player === "function") {
      const targetDiv = document.createElement("div");
      targetDiv.id = "discovery-yt-iframe-target";
      mount.appendChild(targetDiv);
      ytPlayer = new window.YT.Player(targetDiv.id, {
        videoId,
        playerVars: { autoplay: 1, rel: 0, modestbranding: 1 },
      });
      return;
    }

    const iframe = document.createElement("iframe");
    iframe.id = "discovery-yt-fallback-iframe";
    iframe.src = `https://www.youtube.com/embed/${encodeURIComponent(videoId)}?enablejsapi=1&rel=0&autoplay=1`;
    iframe.title = "YouTube podcast player";
    iframe.allow =
      "accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture";
    iframe.allowFullscreen = true;
    mount.appendChild(iframe);
  }

  function seekPlayerTo(seconds, activeBtn) {
    const sec = Math.max(0, Math.floor(Number(seconds) || 0));
    document.querySelectorAll(".discovery-ts-btn.is-active").forEach((el) => {
      el.classList.remove("is-active");
    });
    if (activeBtn) activeBtn.classList.add("is-active");

    if (ytPlayer && typeof ytPlayer.seekTo === "function") {
      ytPlayer.seekTo(sec, true);
      if (typeof ytPlayer.playVideo === "function") ytPlayer.playVideo();
      return;
    }

    const iframe = document.getElementById("discovery-yt-fallback-iframe");
    if (iframe && activeDetail) {
      iframe.src = `https://www.youtube.com/embed/${encodeURIComponent(
        activeDetail.video.video_id
      )}?enablejsapi=1&rel=0&autoplay=1&start=${sec}`;
    }
  }

  function renderTimestamps(timestamps) {
    const list = document.getElementById("discovery-timestamps-list");
    const empty = document.getElementById("discovery-timestamps-empty");
    const countPill = document.getElementById("discovery-timestamps-count");
    if (!list) return;

    while (list.firstChild) list.removeChild(list.firstChild);
    if (countPill) countPill.textContent = String((timestamps || []).length);

    if (!timestamps || timestamps.length === 0) {
      if (empty) empty.hidden = false;
      return;
    }
    if (empty) empty.hidden = true;

    timestamps.forEach((ts) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "discovery-ts-btn";

      const timeSpan = document.createElement("span");
      timeSpan.className = "discovery-ts-time";
      timeSpan.textContent = ts.formatted_time;
      btn.appendChild(timeSpan);

      const labelSpan = document.createElement("span");
      labelSpan.className = "discovery-ts-label";
      labelSpan.textContent = ts.label;
      btn.appendChild(labelSpan);

      btn.addEventListener("click", () => seekPlayerTo(ts.seconds, btn));
      list.appendChild(btn);
    });
  }

  // --- Whole-Video AI Summary Rendering & Polling --------------------------

  function stopPolling() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function renderSummaryLoading(stage) {
    const badge = document.getElementById("discovery-summary-status-badge");
    const loading = document.getElementById("discovery-summary-loading");
    const stageText = document.getElementById("discovery-summary-stage-text");
    const errBox = document.getElementById("discovery-summary-error");
    const content = document.getElementById("discovery-summary-content");
    const regenBtn = document.getElementById("discovery-summary-regenerate-btn");

    if (badge) {
      badge.className = "discovery-status-badge is-running";
      badge.textContent = "Summarizing…";
    }
    if (stageText) {
      stageText.textContent = STAGE_LABELS[stage] || "Generating whole-video summary…";
    }
    if (loading) loading.hidden = false;
    if (errBox) errBox.hidden = true;
    if (content) content.hidden = true;
    if (regenBtn) regenBtn.hidden = true;
  }

  function renderSummaryError(msg) {
    const badge = document.getElementById("discovery-summary-status-badge");
    const loading = document.getElementById("discovery-summary-loading");
    const errBox = document.getElementById("discovery-summary-error");
    const errText = document.getElementById("discovery-summary-error-text");
    const content = document.getElementById("discovery-summary-content");
    const regenBtn = document.getElementById("discovery-summary-regenerate-btn");

    if (badge) {
      badge.className = "discovery-status-badge is-failed";
      badge.textContent = "Unavailable";
    }
    if (errText) errText.textContent = msg || "Whole-video summary could not be generated.";
    if (loading) loading.hidden = true;
    if (errBox) errBox.hidden = false;
    if (content) content.hidden = true;
    if (regenBtn) regenBtn.hidden = true;
  }

  function renderSummaryResult(summary) {
    const badge = document.getElementById("discovery-summary-status-badge");
    const loading = document.getElementById("discovery-summary-loading");
    const errBox = document.getElementById("discovery-summary-error");
    const content = document.getElementById("discovery-summary-content");
    const regenBtn = document.getElementById("discovery-summary-regenerate-btn");
    const sumTitle = document.getElementById("discovery-summary-title");
    const sumSub = document.getElementById("discovery-summary-subtitle");
    const fallbackNote = document.getElementById("discovery-summary-fallback-note");

    const isMetadataFallback = summary.summary_mode === "metadata_fallback";
    if (sumTitle) {
      sumTitle.textContent = isMetadataFallback
        ? "Quick overview (metadata-based)"
        : "Whole-video AI summary";
    }
    if (sumSub) {
      sumSub.textContent = isMetadataFallback
        ? "Generated by Groq from YouTube title, description, and chapters (captions unavailable)."
        : "Generated by Groq from the full video transcript and extracted topics (not comments).";
    }
    if (fallbackNote) {
      if (isMetadataFallback) {
        fallbackNote.textContent =
          "Captions could not be retrieved for this episode; showing a metadata-based Quick Overview instead of failing.";
        fallbackNote.hidden = false;
      } else {
        fallbackNote.hidden = true;
        fallbackNote.textContent = "";
      }
    }

    if (badge) {
      badge.className = "discovery-status-badge is-ready";
      if (isMetadataFallback) {
        badge.textContent = summary.cached ? "Metadata (cached)" : "Metadata overview";
      } else {
        badge.textContent = summary.cached ? "Transcript (cached)" : "Transcript ready";
      }
    }
    if (loading) loading.hidden = true;
    if (errBox) errBox.hidden = true;
    if (content) content.hidden = false;
    if (regenBtn) regenBtn.hidden = false;

    document.getElementById("discovery-executive-summary").textContent =
      summary.executive_summary || "";
    document.getElementById("discovery-detailed-summary").textContent =
      summary.detailed_summary || "";

    const takeawaysList = document.getElementById("discovery-takeaways-list");
    const takeawaysWrap = document.getElementById("discovery-takeaways-wrap");
    while (takeawaysList.firstChild) takeawaysList.removeChild(takeawaysList.firstChild);
    const takeaways = summary.key_takeaways || [];
    takeawaysWrap.hidden = takeaways.length === 0;
    takeaways.forEach((pt) => {
      const li = document.createElement("li");
      li.textContent = pt;
      takeawaysList.appendChild(li);
    });

    const topicsList = document.getElementById("discovery-topics-list");
    const topicsWrap = document.getElementById("discovery-topics-wrap");
    while (topicsList.firstChild) topicsList.removeChild(topicsList.firstChild);
    const topicItems = summary.topics || [];
    topicsWrap.hidden = topicItems.length === 0;
    topicItems.forEach((t) => {
      const card = document.createElement("div");
      card.className = "discovery-topic-card";

      const title = document.createElement("p");
      title.className = "discovery-topic-title";
      title.textContent = t.label;
      card.appendChild(title);

      if (t.summary) {
        const desc = document.createElement("p");
        desc.className = "discovery-topic-summary";
        desc.textContent = t.summary;
        card.appendChild(desc);
      }

      if (t.spans && t.spans.length > 0 && summary.timestamp_available) {
        const spansWrap = document.createElement("div");
        spansWrap.className = "discovery-topic-spans";
        t.spans.slice(0, 3).forEach((sp) => {
          if (sp.start_seconds === null || sp.start_seconds === undefined) return;
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "discovery-topic-span-btn";
          btn.textContent = `Jump ${formatSecondsClock(sp.start_seconds)}`;
          btn.addEventListener("click", () => seekPlayerTo(sp.start_seconds, null));
          spansWrap.appendChild(btn);
        });
        if (spansWrap.childNodes.length > 0) card.appendChild(spansWrap);
      }

      topicsList.appendChild(card);
    });

    const footer = document.getElementById("discovery-summary-meta");
    const sourceLabel = isMetadataFallback
      ? "Source: YouTube metadata fallback (no captions)"
      : `Source: ${summary.transcript_source} (v${summary.transcript_version})`;
    const metaParts = [
      summary.model_used ? `Model: ${summary.model_used}` : null,
      sourceLabel,
    ].filter(Boolean);
    footer.textContent = metaParts.join(" · ");
  }

  async function pollSummaryJob(jobId, videoId) {
    stopPolling();
    try {
      const job = await apiJson(`/discovery/jobs/${encodeURIComponent(jobId)}`);
      if (!activeDetail || activeDetail.video.video_id !== videoId) return;

      if (job.status === "completed" && job.summary) {
        renderSummaryResult(job.summary);
        return;
      }
      if (job.status === "failed") {
        renderSummaryError(job.error_message);
        return;
      }
      renderSummaryLoading(job.stage);
      pollTimer = setTimeout(() => pollSummaryJob(jobId, videoId), POLL_INTERVAL_MS);
    } catch (err) {
      renderSummaryError(err.message);
    }
  }

  async function triggerWholeVideoSummary(videoId, { forceReprocess = false } = {}) {
    stopPolling();
    renderSummaryLoading("queued");
    try {
      const job = await apiJson(
        `/discovery/videos/${encodeURIComponent(videoId)}/summarize`,
        {
          method: "POST",
          body: JSON.stringify({ force_reprocess: !!forceReprocess }),
        }
      );
      if (!activeDetail || activeDetail.video.video_id !== videoId) return;
      activeJobId = job.job_id;
      if (job.status === "completed" && job.summary) {
        renderSummaryResult(job.summary);
      } else if (job.status === "failed") {
        renderSummaryError(job.error_message);
      } else {
        renderSummaryLoading(job.stage);
        pollTimer = setTimeout(() => pollSummaryJob(job.job_id, videoId), POLL_INTERVAL_MS);
      }
    } catch (err) {
      renderSummaryError(err.message);
    }
  }

  // --- Player View Navigation ---------------------------------------------

  function showBrowseView() {
    stopPolling();
    activeDetail = null;
    ytPlayer = null;
    const mount = document.getElementById("discovery-yt-player-mount");
    if (mount) {
      while (mount.firstChild) mount.removeChild(mount.firstChild);
    }
    document.getElementById("discovery-player-view").hidden = true;
    document.getElementById("discovery-browse-view").hidden = false;
  }

  async function openVideoPlayer(videoId) {
    showError("");
    stopPolling();
    document.getElementById("discovery-browse-view").hidden = true;
    document.getElementById("discovery-player-view").hidden = false;
    window.scrollTo({ top: 0, behavior: "smooth" });

    try {
      const detail = await apiJson(`/discovery/videos/${encodeURIComponent(videoId)}`);
      activeDetail = detail;

      const v = detail.video;
      document.getElementById("discovery-player-title").textContent = v.title;
      document.getElementById("discovery-player-channel").textContent = v.channel_title || "";
      const statParts = [
        formatDuration(v.duration_seconds),
        formatCount(v.view_count, "views"),
        formatDate(v.published_at),
      ].filter(Boolean);
      document.getElementById("discovery-player-stats").textContent = statParts.join(" · ");
      document.getElementById("discovery-player-description").textContent =
        v.description || "No episode description provided.";

      const ytLink = document.getElementById("discovery-open-youtube-link");
      ytLink.href = v.youtube_url;

      const analyzerLink = document.getElementById("discovery-open-analyzer-link");
      analyzerLink.hidden = !(userState.authenticated && userState.is_approved);
      analyzerLink.href = `/?url=${encodeURIComponent(v.youtube_url)}`;

      updatePlayerBookmarkBtn(v.video_id);
      mountYouTubePlayer(v.video_id);
      renderTimestamps(detail.timestamps || []);

      if (detail.summary_status === "available" && detail.summary) {
        renderSummaryResult(detail.summary);
      } else if (detail.summary_status === "processing" && detail.active_job_id) {
        renderSummaryLoading("analyzing_topics_and_summary");
        pollSummaryJob(detail.active_job_id, v.video_id);
      } else {
        // Auto-generate whole-video summary when the user clicks & starts playing
        triggerWholeVideoSummary(v.video_id);
      }
    } catch (err) {
      showError(err.message);
      renderSummaryError(err.message);
    }
  }

  // --- Boot & Event Wiring ------------------------------------------------

  function bindEvents() {
    const form = document.getElementById("discovery-search-form");
    const input = document.getElementById("discovery-search-input");
    const clearBtn = document.getElementById("discovery-search-clear");

    if (form && input) {
      form.addEventListener("submit", (evt) => {
        evt.preventDefault();
        submitSearch(input.value);
      });
    }

    if (clearBtn && input) {
      clearBtn.addEventListener("click", () => {
        input.value = "";
        activeQuery = null;
        clearBtn.hidden = true;
        showBrowseView();
        loadFeed();
      });
    }

    document.getElementById("discovery-reset-interests")?.addEventListener("click", () => {
      persistInterests([]);
    });

    document.getElementById("discovery-back-btn")?.addEventListener("click", () => {
      showBrowseView();
    });

    document.getElementById("discovery-summary-retry-btn")?.addEventListener("click", () => {
      if (activeDetail) triggerWholeVideoSummary(activeDetail.video.video_id);
    });

    document.getElementById("discovery-summary-regenerate-btn")?.addEventListener("click", () => {
      if (activeDetail) {
        triggerWholeVideoSummary(activeDetail.video.video_id, { forceReprocess: true });
      }
    });

    document.getElementById("discovery-player-bookmark-btn")?.addEventListener("click", () => {
      if (activeDetail) toggleBookmark(activeDetail.video);
    });

    document.getElementById("discovery-bookmarks-toggle")?.addEventListener("click", () => {
      const panel = document.getElementById("discovery-bookmarks-panel");
      if (panel) panel.hidden = !panel.hidden;
    });

    document.getElementById("discovery-bookmarks-close")?.addEventListener("click", () => {
      const panel = document.getElementById("discovery-bookmarks-panel");
      if (panel) panel.hidden = true;
    });
  }

  async function init() {
    bindEvents();
    try {
      const bootstrap = await apiJson("/discovery/topics");
      topics = bootstrap.topics || [];
      userState = bootstrap.user || userState;
    } catch (err) {
      showError(err.message);
    }

    renderAuthHeader();
    activeInterests = userState.authenticated
      ? listOrEmpty(userState.saved_interests)
      : readGuestInterests();
    renderInterestChips();

    await Promise.all([loadFeed(), loadBookmarks()]);
  }

  function listOrEmpty(val) {
    return Array.isArray(val) ? val.slice() : [];
  }

  if (typeof document !== "undefined") {
    document.addEventListener("DOMContentLoaded", init);
  }

  return {
    init,
    formatDuration,
    formatSecondsClock,
    openVideoPlayer,
    showBrowseView,
  };
})();
