// PodLens — Podcast Discovery & Whole-Video AI Summary frontend controller.
// Security discipline: every server/YouTube string is inserted exclusively via
// element.textContent (zero innerHTML usage).
const PodLensDiscovery = (() => {
  "use strict";

  const GUEST_INTERESTS_KEY = "podlens_discovery_guest_interests_v1";
  // The first check comes quickly, because a summary that was already saved
  // or that fails immediately should not sit on a spinner for two seconds;
  // after that the usual interval, so a long run is not polled needlessly.
  const FIRST_POLL_MS = 600;
  const POLL_INTERVAL_MS = 2000;
  // The topics arrive after the summary, on their own. This is how often the
  // page asks for them while the line below the summary says it is looking.
  const TOPICS_POLL_INTERVAL_MS = 2500;

  // Plain words for the step the server says it is on. The server may append
  // a part counter ("writing_summary|2|4"); the wording below then gains
  // ", part 2 of 4" so the reader can see it moving rather than just waiting.
  const STAGE_LABELS = {
    queued: "Getting ready…",
    fetching_metadata: "Loading the episode details…",
    acquiring_transcript: "Reading the transcript…",
    extracting_topics: "Finding the topics…",
    analyzing_topics_and_summary: "Writing the summary…",
    writing_summary: "Writing the summary…",
    generating_metadata_overview:
      "No transcript for this episode — writing an overview from its description",
    completed: "Summary ready.",
    failed: "Summary unavailable.",
  };

  function stageLabel(stage) {
    const [name, part, total] = String(stage || "").split("|");
    const base = STAGE_LABELS[name] || "Working on your summary";
    if (part && total) return `${base}, part ${part} of ${total}`;
    return base;
  }

  // Only an 11-character YouTube id is ever accepted as a return address, so a
  // crafted ?video= can never send the reader (or the sign-in round trip)
  // anywhere but an episode on this page.
  const VIDEO_ID_RE = /^[A-Za-z0-9_-]{11}$/;

  function safeVideoId(raw) {
    const candidate = String(raw || "").trim();
    return VIDEO_ID_RE.test(candidate) ? candidate : null;
  }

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
  // The home page shows this many cards and keeps the rest behind "See more";
  // they are already loaded, so revealing them asks the server for nothing.
  let gridVisibleCount = 8;
  let gridExpanded = false;
  // The column count the grid was last drawn at, so a resize only redraws when
  // the number of columns actually changed.
  let gridColumnsDrawn = 0;
  // Which topics the list on screen belongs to, so a request that was dropped
  // while the reader was elsewhere can be recognised and made again.
  let loadedInterestsKey = null;
  let bookmarks = [];
  let activeDetail = null;
  let pollTimer = null;
  let topicsPollTimer = null;
  // Six cards fill two rows on a desktop; the rest are one press away.
  const TOPICS_COLLAPSED_COUNT = 6;
  let topicsExpanded = false;
  let shownTopics = [];
  let shownTopicsHaveTimes = false;
  // What the column beside the player is showing. The description's own
  // chapters come first; when there are none, the topics the summary worked out
  // stand in for them, so these three facts are kept as they arrive and the
  // column is redrawn from them. Nothing here is ever requested separately: the
  // topics are the ones the summary block already loaded.
  let chapterTimestamps = [];
  let summaryPhase = "none"; // none | working | ready | failed
  let topicsPhase = "none"; // none | pending | ready | failed
  // The time the player was last sent to, so the right button still reads as
  // active after the cards are drawn again by "Show all".
  let activeSeek = null;
  // Where the "Back" button under the player leads.
  let returnTo = null;
  let ytPlayerReady = false;
  let pendingSeekSeconds = null;
  let activeJobId = null;
  // True from the moment "Get summary" is pressed until the POST has been
  // answered. A second click while it is true does nothing, so an impatient
  // double click cannot start two jobs.
  let summaryStartInFlight = false;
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
    const text = document.getElementById("discovery-error-text");
    if (!box) return;
    if (!msg) {
      box.hidden = true;
      if (text) text.textContent = "";
      return;
    }
    // The server's own sentence, unchanged, through textContent.
    if (text) text.textContent = msg;
    box.hidden = false;
  }

  // --- Header & Interest UI ------------------------------------------------

  /**
   * A door with an arrow through it, to sit beside "Sign out" and "Sign in"
   * the way the moon sits beside "Dark mode" between them. `out` flips the
   * arrow, so leaving and entering are not the same picture.
   *
   * Decorative: the word beside it names the action, hence aria-hidden.
   */
  function doorIcon(out) {
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
    const parts = out
      ? [
          ["path", { d: "M10 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5" }],
          ["polyline", { points: "17 16 22 12 17 8" }],
          ["line", { x1: 22, y1: 12, x2: 10, y2: 12 }],
        ]
      : [
          ["path", { d: "M14 3h5a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-5" }],
          ["polyline", { points: "9 16 14 12 9 8" }],
          ["line", { x1: 14, y1: 12, x2: 2, y2: 12 }],
        ];
    parts.forEach(([tag, attrs]) => {
      const node = document.createElementNS(NS, tag);
      Object.keys(attrs).forEach((key) => node.setAttribute(key, String(attrs[key])));
      svg.appendChild(node);
    });
    return svg;
  }

  /** One row of the account menu: its icon, then its word. */
  function menuRowLabel(text) {
    const label = document.createElement("span");
    label.textContent = text;
    return label;
  }

  /**
   * The two header items that need an account: My videos, which is the
   * workspace, and Saved, which reads this reader's own bookmarks. Discover
   * and Trending work signed out and stay.
   */
  function setAccountNavVisible(visible) {
    ["nav-link-myvideos", "nav-link-saved"].forEach((id) => {
      const item = document.getElementById(id);
      if (item) item.hidden = !visible;
    });
  }

  /**
   * Fill the account menu in the shared header.
   *
   * Everything here comes from the bootstrap this page already fetches for its
   * topics, so the menu costs no extra request. Signed out, it still offers
   * exactly the Sign in link it offered before.
   */
  function renderAuthHeader() {
    const slot = document.getElementById("discovery-auth-slot");
    const actions = document.getElementById("discovery-account-actions");
    const avatar = document.getElementById("account-avatar");
    const analyzerLink = document.getElementById("discovery-analyzer-link");
    const bookmarksBtn = document.getElementById("discovery-bookmarks-toggle");
    const storageHint = document.getElementById("discovery-storage-hint");
    if (!slot) return;

    while (slot.firstChild) slot.removeChild(slot.firstChild);
    if (actions) {
      while (actions.firstChild) actions.removeChild(actions.firstChild);
    }

    if (userState.authenticated) {
      const who = userState.name || userState.email || "Signed in";

      const name = document.createElement("span");
      name.className = "auth-header-name";
      name.textContent = who;
      slot.appendChild(name);

      if (userState.email) {
        const mail = document.createElement("span");
        mail.className = "auth-header-email";
        mail.textContent = userState.email;
        slot.appendChild(mail);
      }

      if (avatar) avatar.textContent = who.trim().charAt(0).toUpperCase() || "?";

      const signOutBtn = document.createElement("button");
      signOutBtn.type = "button";
      signOutBtn.className = "account-menu-item";
      signOutBtn.appendChild(doorIcon(true));
      signOutBtn.appendChild(menuRowLabel("Sign out"));
      signOutBtn.addEventListener("click", async () => {
        if (typeof PodLensSessionHint !== "undefined") PodLensSessionHint.clear();
        try {
          await fetch("/auth/logout", { method: "POST", credentials: "same-origin" });
        } catch (_) {
          // leave regardless
        }
        // The landing page, not this one reloaded: signing out should end on
        // the public page, the same place the workspace's Sign out lands.
        // replace, so the signed-in view is not one Back press away.
        window.location.replace("/");
      });
      if (actions) actions.appendChild(signOutBtn);

      document.documentElement.setAttribute("data-auth-state", "in");
      if (analyzerLink) analyzerLink.hidden = !userState.is_approved;
      if (bookmarksBtn) bookmarksBtn.hidden = false;
      setAccountNavVisible(true);
      if (storageHint) storageHint.dataset.state = "in";
      // One letter, for this tab, so the next page in it draws the header
      // whole at the first paint. Never consulted instead of this answer.
      if (typeof PodLensSessionHint !== "undefined") {
        PodLensSessionHint.remember(who.trim().charAt(0).toUpperCase() || "?");
      }
    } else {
      const name = document.createElement("span");
      name.className = "auth-header-name";
      name.textContent = "Guest session";
      slot.appendChild(name);

      if (avatar) avatar.textContent = "?";

      const signInLink = document.createElement("a");
      signInLink.href = "/login.html";
      signInLink.className = "account-menu-item";
      signInLink.id = "discovery-signin-link";
      signInLink.appendChild(doorIcon(false));
      signInLink.appendChild(menuRowLabel("Sign in"));
      if (actions) actions.appendChild(signInLink);

      // The bar shows "Sign in" where a signed-in visitor has their avatar.
      // The slot is the same width either way, so this moves nothing.
      document.documentElement.setAttribute("data-auth-state", "out");

      if (analyzerLink) analyzerLink.hidden = true;
      if (bookmarksBtn) bookmarksBtn.hidden = true;
      setAccountNavVisible(false);
      if (storageHint) storageHint.dataset.state = "out";
      // The server says this browser is not signed in, so a hint left over
      // from an earlier session in this tab is wrong and goes.
      if (typeof PodLensSessionHint !== "undefined") PodLensSessionHint.clear();
    }

    // The answer is in: the reserved slots stop being reserved and the page
    // shows what is actually true, Analyze button and all.
    if (typeof PodLensSessionHint !== "undefined") PodLensSessionHint.markKnown();
  }

  // One dot colour per topic, cycled by position. Decoration: the label beside
  // the dot is what names the topic, and the selected state is a solid blue
  // pill with a tick, so nothing here is carried by colour alone.
  const TOPIC_DOTS = [
    "#1557D6",
    "#FFD45C",
    "#1FB56B",
    "#A9C8FF",
    "#FF7547",
    "#C3A6FF",
    "#6F82A3",
    "#8FE0B5",
  ];

  // Which topics the server says are worth offering. Null until the first feed
  // answer arrives, which means "nothing is known to be thin yet, show them all".
  let availableInterests = null;

  function renderInterestChips() {
    const container = document.getElementById("discovery-interest-chips");
    const resetBtn = document.getElementById("discovery-reset-interests");
    if (!container) return;

    // The stand-in pills have done their job the moment there are real ones
    // to put in their place; with none (the request failed) they stay, rather
    // than collapsing the row they were holding open.
    const ghosts = document.getElementById("discovery-topics-skeleton");
    if (ghosts && topics.length > 0) ghosts.remove();

    while (container.firstChild) container.removeChild(container.firstChild);
    const selectedSet = new Set(activeInterests);

    // A topic with too few saved episodes behind it is a dead end, so its
    // button is left out until enough match again. A reader who had already
    // chosen it keeps that setting; it is simply ignored while hidden.
    const offered = availableInterests
      ? topics.filter((t) => availableInterests.includes(t.id))
      : topics;

    offered.forEach((topic, index) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "disc-topic" + (selectedSet.has(topic.id) ? " is-active" : "");
      btn.textContent = topic.label;
      btn.title = topic.description;
      btn.style.setProperty("--c", TOPIC_DOTS[index % TOPIC_DOTS.length]);
      btn.setAttribute("aria-pressed", selectedSet.has(topic.id) ? "true" : "false");
      btn.addEventListener("click", () => toggleInterest(topic.id));
      container.appendChild(btn);
    });

    if (resetBtn) resetBtn.hidden = activeInterests.length === 0;
  }

  // --- The three lists -----------------------------------------------------

  /**
   * Switch between "For you", "Trending" and "Saved".
   *
   * For you and Trending are one panel and one grid in two orderings; Saved is
   * its own panel. The header's four nav items and the tab row above the grid
   * are two controls for the same choice, so both are written from here and
   * cannot disagree. The player is a further state and is left alone.
   */
  function setDiscoverTab(name) {
    const tab = name === "saved" || name === "trending" ? name : "foryou";
    const forYouBtn = document.getElementById("discovery-tab-foryou");
    const trendingBtn = document.getElementById("discovery-tab-trending");
    const savedBtn = document.getElementById("discovery-bookmarks-toggle");
    const browse = document.getElementById("discovery-browse-view");
    const saved = document.getElementById("discovery-bookmarks-panel");
    const player = document.getElementById("discovery-player-view");
    const title = document.getElementById("discovery-feed-title");
    const onSaved = tab === "saved";

    if (player && !player.hidden) return;

    if (onSaved) stopBuildPolling(); // saved tab
    const previousTab = activeTab;
    activeTab = tab;
    if (forYouBtn) forYouBtn.setAttribute("aria-selected", String(tab === "foryou"));
    if (trendingBtn) trendingBtn.setAttribute("aria-selected", String(tab === "trending"));
    if (savedBtn) savedBtn.setAttribute("aria-selected", String(onSaved));
    document.querySelectorAll("[data-disc-tab]").forEach((item) => {
      const selected = item.getAttribute("data-disc-tab") === tab;
      item.classList.toggle("active", selected);
      if (selected) item.setAttribute("aria-current", "page");
      else item.removeAttribute("aria-current");
    });
    if (browse) browse.hidden = onSaved;
    if (saved) saved.hidden = !onSaved;
    // Saved is a list of what you already kept, so the hero that searches for
    // something new comes off and the kept episodes start at the top.
    if (document.body) document.body.classList.toggle("is-saved-tab", onSaved);

    // Swapping between the two orderings of the browse grid means redrawing
    // it; arriving at Saved leaves it alone behind its hidden panel.
    if (!onSaved && previousTab !== tab && currentVideos.length > 0) {
      renderActiveBrowseList();
    }

    if (title && onSaved) title.textContent = "Saved episodes";
    else if (title) title.textContent = currentFeedTitle;
    const meta = document.getElementById("discovery-result-meta");
    if (meta) meta.textContent = onSaved ? savedMetaText() : currentFeedMeta;

    // Leaving the feed made any request in flight stale, so its answer was
    // dropped and could not clear the waiting sign. Clear it on the way in and
    // out: whoever asks next shows it again.
    const loading = document.getElementById("discovery-loading-grid");
    if (loading) loading.hidden = true;

    // Coming back to the grid with nothing to show, or with a list that
    // belongs to topics the reader has since changed, means the answer they
    // were waiting for never landed. Ask again; with the right list or with
    // search results already on screen there is nothing to wait for. Trending
    // reads the same list, so it needs the same rescue.
    if (
      !onSaved &&
      feedEverRequested &&
      !activeQuery &&
      (currentVideos.length === 0 || loadedInterestsKey !== interestsKey()) &&
      !buildPollTimer
    ) {
      loadFeed();
    }
  }

  // What is drawn right now...
  let currentFeedTitle = "Picked for you";
  let currentFeedMeta = "";
  // ...and the heading the feed or search gave its own list, kept apart so
  // that Trending can borrow the grid without losing the words to come back
  // to. Both orderings show the same episodes; only the sort differs.
  let browseTitle = "Picked for you";
  let browseMeta = "";
  let activeTab = "foryou";

  const MS_PER_DAY = 86400000;

  function savedMetaText() {
    return `${bookmarks.length} ${bookmarks.length === 1 ? "episode" : "episodes"} you kept`;
  }

  /**
   * Views per day since publication, from fields every card already carries,
   * so Trending costs no request and no YouTube quota.
   *
   * The floor of one day stops an episode posted an hour ago from topping the
   * list on a handful of views. A card whose date will not parse falls back to
   * its raw view count rather than dropping out of the ranking entirely.
   */
  function trendingScore(video) {
    const views = Number(video && video.view_count) || 0;
    if (views <= 0) return 0;
    const published = video.published_at ? Date.parse(video.published_at) : NaN;
    if (!Number.isFinite(published)) return views;
    return views / Math.max(1, (Date.now() - published) / MS_PER_DAY);
  }

  function rankByTrending(videos) {
    return (videos || [])
      .map((video, index) => ({ video, index, score: trendingScore(video) }))
      // The index breaks ties, so episodes that score the same keep the order
      // the server sent rather than shuffling between redraws.
      .sort((a, b) => b.score - a.score || a.index - b.index)
      .map((entry) => entry.video);
  }

  /**
   * Draw the browse grid in whichever ordering is selected.
   *
   * Every redraw of that grid goes through here -- the feed landing, a search
   * answering, "See more", a column count change -- so none of them can lose
   * the Trending sort or put the wrong heading above it.
   */
  function renderActiveBrowseList() {
    if (activeTab === "trending") {
      const ranked = rankByTrending(currentVideos);
      renderVideoGrid(ranked, {
        title: "Trending",
        metaText: ranked.length
          ? `${ranked.length} ${ranked.length === 1 ? "episode" : "episodes"} by views per day`
          : "",
      });
      return;
    }
    renderVideoGrid(currentVideos, { title: browseTitle, metaText: browseMeta });
  }

  async function persistInterests(nextTags) {
    stopBuildPolling(); // topics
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

  // A microphone, drawn here rather than loaded, for an episode whose
  // thumbnail is missing or will not load. Decorative: the title underneath
  // names the episode.
  function buildMicFallback(index) {
    const box = document.createElement("div");
    box.className = "disc-pic-fallback";
    box.style.setProperty("--c", TOPIC_DOTS[(index + 3) % TOPIC_DOTS.length]);
    box.setAttribute("aria-hidden", "true");

    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.8");
    svg.setAttribute("stroke-linecap", "round");

    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", "9");
    rect.setAttribute("y", "2");
    rect.setAttribute("width", "6");
    rect.setAttribute("height", "12");
    rect.setAttribute("rx", "3");
    svg.appendChild(rect);

    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", "M5 11a7 7 0 0 0 14 0M12 18v4");
    svg.appendChild(path);

    box.appendChild(svg);
    return box;
  }

  function buildVideoCard(video, index = 0) {
    const card = document.createElement("article");
    card.className = "disc-ep";

    const thumbBtn = document.createElement("button");
    thumbBtn.type = "button";
    thumbBtn.className = "disc-pic";
    thumbBtn.setAttribute("aria-label", `Play ${video.title}`);
    thumbBtn.addEventListener("click", () => openVideoPlayer(video.video_id));

    if (video.thumbnail_url) {
      const img = document.createElement("img");
      img.className = "disc-pic-img";
      img.src = video.thumbnail_url;
      img.alt = "";
      img.loading = "lazy";
      // A thumbnail that 404s leaves an empty box otherwise; the coloured
      // panel takes its place, exactly as a missing one does.
      img.addEventListener("error", () => {
        if (img.parentNode === thumbBtn) thumbBtn.replaceChild(buildMicFallback(index), img);
      });
      thumbBtn.appendChild(img);
    } else {
      thumbBtn.appendChild(buildMicFallback(index));
    }

    const durLabel = formatDuration(video.duration_seconds);
    if (durLabel) {
      const durBadge = document.createElement("span");
      durBadge.className = "discovery-duration-badge";
      durBadge.textContent = durLabel;
      thumbBtn.appendChild(durBadge);
    }
    card.appendChild(thumbBtn);

    // Save, as a bookmark on the thumbnail. Same toggleBookmark, same
    // signed-in-only rule as the text button it replaces; aria-pressed and the
    // label say which state it is in, so the fill is not doing that alone.
    if (userState.authenticated) {
      const saved = isBookmarked(video.video_id);
      const saveBtn = document.createElement("button");
      saveBtn.type = "button";
      saveBtn.className = "disc-save";
      saveBtn.setAttribute("aria-pressed", saved ? "true" : "false");
      saveBtn.setAttribute("aria-label", saved ? "Saved — remove from saved" : "Save episode");
      saveBtn.title = saved ? "Saved" : "Save episode";

      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", "0 0 24 24");
      svg.setAttribute("width", "20");
      svg.setAttribute("height", "20");
      svg.setAttribute("fill", saved ? "currentColor" : "none");
      svg.setAttribute("stroke", "currentColor");
      svg.setAttribute("stroke-width", "2.2");
      svg.setAttribute("stroke-linejoin", "round");
      svg.setAttribute("aria-hidden", "true");
      const mark = document.createElementNS("http://www.w3.org/2000/svg", "path");
      mark.setAttribute("d", "M6 3h12v18l-6-5-6 5z");
      svg.appendChild(mark);
      saveBtn.appendChild(svg);

      saveBtn.addEventListener("click", () => toggleBookmark(video));
      card.appendChild(saveBtn);
    }

    const body = document.createElement("div");
    body.className = "disc-txt";

    // Chapters first, then the first topic, and everything else folded into a
    // "+N" whose title lists it: one row of badges, never two.
    const facts = [];
    if (video.has_description_timestamps) {
      facts.push({ text: `${video.timestamp_count} chapters`, cls: " discovery-badge-accent" });
    }
    (video.matched_interests || []).slice(0, 2).forEach((tag) => {
      const topic = topics.find((t) => t.id === tag);
      facts.push({ text: topic ? topic.label : tag, cls: "" });
    });
    if (video.has_cached_summary) {
      facts.push({ text: "AI summary ready", cls: " discovery-badge-success" });
    }
    const badges = document.createElement("div");
    badges.className = "discovery-card-badges";
    facts.slice(0, 2).forEach((fact) => {
      const b = document.createElement("span");
      b.className = `discovery-badge${fact.cls}`;
      b.textContent = fact.text;
      badges.appendChild(b);
    });
    const rest = facts.slice(2);
    if (rest.length) {
      const more = document.createElement("span");
      more.className = "discovery-badge";
      more.textContent = `+${rest.length}`;
      more.title = rest.map((fact) => fact.text).join(", ");
      badges.appendChild(more);
    }
    if (badges.childNodes.length > 0) body.appendChild(badges);

    const titleBtn = document.createElement("button");
    titleBtn.type = "button";
    titleBtn.className = "disc-ep-title";
    titleBtn.textContent = video.title;
    titleBtn.addEventListener("click", () => openVideoPlayer(video.video_id));
    body.appendChild(titleBtn);

    const meta = document.createElement("div");
    meta.className = "disc-ep-meta";
    if (video.channel_title) {
      const channel = document.createElement("span");
      channel.className = "disc-ep-channel";
      channel.textContent = video.channel_title;
      meta.appendChild(channel);
    }
    const views = formatCount(video.view_count, "views");
    const date = formatDate(video.published_at);
    if (views || date) {
      const stats = document.createElement("span");
      stats.className = "disc-ep-stats";
      if (views) stats.appendChild(document.createTextNode(date ? `${views} · ` : views));
      if (date) {
        const dateEl = document.createElement("span");
        dateEl.className = "disc-ep-date";
        dateEl.textContent = date;
        stats.appendChild(dateEl);
      }
      meta.appendChild(stats);
    }
    body.appendChild(meta);

    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = "disc-go";
    playBtn.textContent = "Play & summarize";
    playBtn.addEventListener("click", () => openVideoPlayer(video.video_id));
    body.appendChild(playBtn);

    card.appendChild(body);
    return card;
  }

  /**
   * How many columns the episode grid really has right now, read from the grid
   * itself rather than guessed: the CSS owns the breakpoints, so counting the
   * tracks of `grid-template-columns` stays right if they ever change. The
   * width fallback is only for environments without a layout engine.
   */
  function gridColumnCount() {
    const grid = document.getElementById("discovery-video-grid");
    if (grid && typeof window.getComputedStyle === "function") {
      const style = window.getComputedStyle(grid);
      const tracks = style && style.gridTemplateColumns;
      if (tracks && tracks !== "none") {
        const n = tracks.trim().split(/\s+/).filter(Boolean).length;
        if (n >= 1) return n;
      }
    }
    const w = window.innerWidth || 1280;
    if (w <= 620) return 1;
    if (w <= 1100) return 2;
    return 4;
  }

  /**
   * The first card spans the whole row, so the cards behind it have to come in
   * whole rows or the last one ends in a gap. Round the server's number up to
   * the next full row: four columns show 1 + 8, three 1 + 9, two 1 + 8 and one
   * 1 + 7. Rounding only ever adds cards, so nothing is hidden to square a row.
   */
  function homeVisibleCount() {
    const base = Math.max(1, gridVisibleCount);
    const cols = gridColumnCount();
    return 1 + Math.ceil((base - 1) / cols) * cols;
  }

  /**
   * A narrower window means fewer columns, and a different number of cards then
   * makes up whole rows. Redraw from the episodes already in hand -- no new
   * request -- and put the scroll position back, so adding or dropping a row
   * above the fold does not move the page under the reader.
   */
  let gridResizeTimer = null;
  function watchGridColumns() {
    window.addEventListener("resize", () => {
      if (gridResizeTimer) clearTimeout(gridResizeTimer);
      gridResizeTimer = setTimeout(() => {
        gridResizeTimer = null;
        if (gridExpanded || currentVideos.length === 0) return;
        // Only the browse grid is ours to redraw; Saved and the player own the
        // heading while they are open.
        const browse = document.getElementById("discovery-browse-view");
        if (!browse || browse.hidden) return;
        if (gridColumnCount() === gridColumnsDrawn) return;
        const y = window.scrollY;
        renderActiveBrowseList();
        if (typeof window.scrollTo === "function") window.scrollTo(0, y);
      }, 150);
    });
  }

  function renderVideoGrid(videos, { title, metaText }) {
    const grid = document.getElementById("discovery-video-grid");
    const empty = document.getElementById("discovery-empty-state");
    const titleEl = document.getElementById("discovery-feed-title");
    const metaEl = document.getElementById("discovery-result-meta");

    currentFeedTitle = title;
    currentFeedMeta = metaText || "";
    if (titleEl) titleEl.textContent = title;
    if (metaEl) metaEl.textContent = currentFeedMeta;
    if (!grid) return;

    // The first real answer replaces the stand-in cards; from here the grid
    // is the only thing in that space.
    const ghosts = document.getElementById("discovery-grid-skeleton");
    if (ghosts) ghosts.remove();

    while (grid.firstChild) grid.removeChild(grid.firstChild);
    if (!videos || videos.length === 0) {
      renderSeeMore(0);
      if (empty) empty.hidden = false;
      updateEmptyAction();
      return;
    }
    if (empty) empty.hidden = true;

    gridColumnsDrawn = gridColumnCount();
    const cap = gridExpanded ? videos.length : homeVisibleCount();
    const shown = videos.slice(0, cap);
    shown.forEach((v, i) => grid.appendChild(buildVideoCard(v, i)));
    renderSeeMore(videos.length - shown.length);
  }

  /**
   * The button under the grid that reveals the episodes already loaded. It is
   * removed, not hidden, when there is nothing left to reveal, so the page ends
   * on the last card.
   */
  function renderSeeMore(remaining) {
    const old = document.getElementById("discovery-see-more");
    if (old) old.remove();
    if (remaining <= 0) return;

    const wrap = document.createElement("div");
    wrap.className = "disc-see-more";
    wrap.id = "discovery-see-more";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "discovery-btn-primary";
    btn.textContent = `See more (${remaining})`;
    btn.addEventListener("click", () => {
      gridExpanded = true;
      renderActiveBrowseList();
    });
    wrap.appendChild(btn);
    const grid = document.getElementById("discovery-video-grid");
    if (grid && grid.parentNode) grid.parentNode.insertBefore(wrap, grid.nextSibling);
  }

  /**
   * The empty state offers the one thing that will actually change the result:
   * drop the search when there is one, drop the topic filter when there is
   * not, and otherwise simply look again.
   */
  function updateEmptyAction() {
    const btn = document.getElementById("discovery-empty-action");
    const copy = document.getElementById("discovery-empty-copy");
    const titleEl = document.getElementById("discovery-empty-title");
    if (!btn) return;

    if (activeQuery) {
      if (titleEl) titleEl.textContent = "Nothing matched that search";
      if (copy) {
        copy.textContent =
          "No English podcast episodes found. Try the show name or the guest's name.";
      }
      btn.textContent = "Clear search";
    } else if (activeInterests.length > 0) {
      if (titleEl) titleEl.textContent = "No episodes for this topic yet.";
      if (copy) copy.textContent = "Pick different topics, or clear them to see everything.";
      btn.textContent = "Reset topics";
    } else {
      if (titleEl) titleEl.textContent = "No episodes found";
      if (copy) copy.textContent = "YouTube returned nothing this time.";
      btn.textContent = "Try again";
    }
  }

  // --- Feed & Search Loaders ----------------------------------------------

  // --- waiting for the first list to be built ----------------------------
  // The server answers "building" straight away rather than making the visitor
  // wait for the whole build, so the page keeps its stand-in cards and asks
  // again every couple of seconds until the list arrives.
  const BUILD_POLL_MS = 2000;
  const BUILD_GIVE_UP_MS = 60000;
  let buildPollTimer = null;
  // When the waiting began, or null when we are not waiting. Deliberately not
  // a plain 0 default: a zero timestamp is falsy, which would have made every
  // poll look like the first one and the 60-second limit unreachable.
  let buildWaitStartedAt = null;
  // Every feed request carries a number. Anything the reader does that replaces
  // the feed bumps it, so an answer that arrives afterwards is thrown away
  // instead of overwriting what they are now looking at.
  let feedRequestId = 0;
  // Whether the feed has ever been asked for. Until it has, returning to a tab
  // must not start a request of its own; init does that.
  let feedEverRequested = false;

  // Cancels the pending poll without touching the clock, so the 60-second
  // limit keeps counting from when the waiting actually began.
  function cancelBuildTimer() {
    if (buildPollTimer) {
      clearTimeout(buildPollTimer);
      buildPollTimer = null;
    }
  }

  // The reader has started something else: stop waiting altogether, forget how
  // long we had been waiting, and make any request still in flight out of date.
  function stopBuildPolling() {
    cancelBuildTimer();
    buildWaitStartedAt = null;
    feedRequestId += 1;
  }

  function showBuildingState(tooLong) {
    const box = document.getElementById("discovery-notice-banner");
    if (!box) return;
    box.hidden = false;
    while (box.firstChild) box.removeChild(box.firstChild);
    if (!tooLong) {
      box.textContent = "Getting the latest podcasts...";
      return;
    }
    const text = document.createElement("span");
    text.textContent = "This is taking longer than usual. Please try again.";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "disc-btn disc-btn-sm";
    button.id = "discovery-retry-build";
    button.textContent = "Try again";
    button.addEventListener("click", () => {
      buildWaitStartedAt = null;
      loadFeed();
    });
    box.appendChild(text);
    box.appendChild(document.createTextNode(" "));
    box.appendChild(button);
  }

  // Which topics a list belongs to. Comparing this to the list on screen is
  // how a dropped request is told apart from one that arrived.
  function interestsKey() {
    return activeInterests.slice().sort().join(",");
  }

  async function loadFeed() {
    // Only one timer ever exists: starting a load cancels the pending one and
    // makes every earlier request stale. The waiting clock is deliberately
    // left alone, so polling every two seconds cannot keep resetting it.
    cancelBuildTimer();
    feedEverRequested = true;
    const myFeedRequest = ++feedRequestId;
    showError("");
    const loading = document.getElementById("discovery-loading-grid");
    // On the very first load the stand-in cards are the waiting state, and
    // they are already the right height; adding the spinner block above them
    // would push the page down, which is the jump this is here to prevent.
    const firstLoad = !!document.getElementById("discovery-grid-skeleton");
    if (loading && !firstLoad) loading.hidden = false;

    try {
      const params = new URLSearchParams();
      if (activeInterests.length > 0) {
        params.set("interests", activeInterests.join(","));
      } else if (!userState.authenticated) {
        params.set("interests", "");
      }
      const qs = params.toString();
      const data = await apiJson(`/discovery/feed${qs ? "?" + qs : ""}`);
      if (feedRequestId !== myFeedRequest) return; // a late answer; drop it

      if (data.state === "building") {
        // Leave the stand-in cards exactly where they are and come back soon.
        if (buildWaitStartedAt === null) buildWaitStartedAt = Date.now();
        const waited = Date.now() - buildWaitStartedAt;
        if (waited >= BUILD_GIVE_UP_MS) {
          showBuildingState(true);
          buildPollTimer = null;
          return;
        }
        showBuildingState(false);
        buildPollTimer = setTimeout(loadFeed, BUILD_POLL_MS);
        return;
      }
      cancelBuildTimer();
      buildWaitStartedAt = null;

      availableInterests = Array.isArray(data.available_interests)
        ? data.available_interests
        : null;
      renderInterestChips();
      // Topics the reader saved that are hidden for being too thin are ignored
      // by the server, so the page must not claim to be picked for them.
      const shownInterests = availableInterests
        ? activeInterests.filter((t) => availableInterests.includes(t))
        : activeInterests;
      currentVideos = data.videos || [];
      gridVisibleCount = Number(data.visible_count) || 8;
      gridExpanded = false;
      loadedInterestsKey = interestsKey();
      // Only what the reader needs. Whether the feed came from our own cache
      // is housekeeping, not news, so it is no longer announced; a real
      // warning from the server still is.
      showNotice(data.notice || "");
      const count = currentVideos.length;
      browseTitle = shownInterests.length > 0 ? "Picked for you" : "Featured podcasts";
      browseMeta = count
        ? `${count} ${count === 1 ? "episode" : "episodes"}${
            shownInterests.length > 0 ? " from your topics" : " from YouTube"
          }`
        : "";
      renderActiveBrowseList();
    } catch (err) {
      if (feedRequestId !== myFeedRequest) return; // a late failure; drop it
      showError(err.message);
      browseTitle = "Picked for you";
      browseMeta = "";
      renderVideoGrid([], { title: browseTitle, metaText: browseMeta });
    } finally {
      // A late answer must not clear the waiting state of a newer request.
      if (loading && feedRequestId === myFeedRequest) loading.hidden = true;
    }
  }

  async function submitSearch(query) {
    const cleaned = (query || "").trim();
    if (cleaned.length < 2) {
      showError("Please enter at least 2 characters to search YouTube.");
      return;
    }
    showError("");
    stopBuildPolling(); // search
    activeQuery = cleaned;
    const clearBtn = document.getElementById("discovery-search-clear");
    if (clearBtn) clearBtn.hidden = false;

    // A search answers with its own list in its own order. Ranking that by
    // views per day would bury the best match, so searching leaves Trending.
    setDiscoverTab("foryou");
    showBrowseView();
    const loading = document.getElementById("discovery-loading-grid");
    if (loading) loading.hidden = false;

    try {
      const data = await apiJson("/discovery/search", {
        method: "POST",
        body: JSON.stringify({ query: cleaned, interests: activeInterests }),
      });
      currentVideos = data.videos || [];
      // A search result list is short already; nothing is held back.
      gridExpanded = true;
      showNotice(data.notice || "");
      const count = currentVideos.length;
      browseTitle = `Results for “${data.query}”`;
      browseMeta = count ? `${count} ${count === 1 ? "episode" : "episodes"}` : "";
      renderActiveBrowseList();
    } catch (err) {
      showError(`That search did not go through: ${err.message}`);
      browseTitle = `Results for “${cleaned}”`;
      browseMeta = "";
      renderVideoGrid([], { title: browseTitle, metaText: browseMeta });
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

    // The line under the heading belongs to whichever tab is open. Refreshing
    // it here is what keeps it right when the list arrives after the tab did,
    // and when a bookmark is added or dropped with Saved already on screen.
    if (activeTab === "saved") {
      const meta = document.getElementById("discovery-result-meta");
      if (meta) meta.textContent = savedMetaText();
    }

    const listEl = document.getElementById("discovery-bookmarks-list");
    const emptyEl = document.getElementById("discovery-bookmarks-empty");
    if (!listEl) return;

    while (listEl.firstChild) listEl.removeChild(listEl.firstChild);
    if (bookmarks.length === 0) {
      if (emptyEl) emptyEl.hidden = false;
      return;
    }
    if (emptyEl) emptyEl.hidden = true;

    bookmarks.forEach((b, i) => {
      listEl.appendChild(
        buildVideoCard(
          {
            video_id: b.video_id,
            title: b.title || `YouTube Video (${b.video_id})`,
            channel_title: b.channel_title,
            thumbnail_url: b.thumbnail_url,
            has_description_timestamps: false,
            timestamp_count: 0,
            has_cached_summary: false,
            matched_interests: [],
          },
          i
        )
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
      // Redrawn from the remembered feed heading, not from whatever the
      // heading says right now -- on the Saved tab that would be "Saved
      // episodes" and the For you list would come back wearing it.
      if (!document.getElementById("discovery-browse-view").hidden) {
        renderVideoGrid(currentVideos, {
          title: currentFeedTitle,
          metaText: currentFeedMeta,
        });
      } else {
        setDiscoverTab("saved");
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
    ytPlayerReady = false;
    pendingSeekSeconds = null;

    ensureYouTubeIframeApi();

    if (window.YT && typeof window.YT.Player === "function") {
      const targetDiv = document.createElement("div");
      targetDiv.id = "discovery-yt-iframe-target";
      mount.appendChild(targetDiv);
      ytPlayer = new window.YT.Player(targetDiv.id, {
        videoId,
        playerVars: { autoplay: 1, rel: 0, modestbranding: 1 },
        events: {
          // A time pressed while the player was still loading is honoured
          // here rather than lost: seekTo does not exist until now.
          onReady: () => {
            ytPlayerReady = true;
            if (pendingSeekSeconds !== null) {
              const sec = pendingSeekSeconds;
              pendingSeekSeconds = null;
              playFrom(sec);
            }
          },
        },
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

  /**
   * Put the player on a second and play from there.
   *
   * The YouTube object exists before its API methods do, so a press made in
   * that first second is remembered and applied the moment the player is
   * ready rather than being dropped on the floor.
   */
  function playFrom(sec) {
    if (ytPlayer && ytPlayerReady && typeof ytPlayer.seekTo === "function") {
      ytPlayer.seekTo(sec, true);
      if (typeof ytPlayer.playVideo === "function") ytPlayer.playVideo();
      return;
    }
    if (ytPlayer) {
      pendingSeekSeconds = sec;
      return;
    }
    const iframe = document.getElementById("discovery-yt-fallback-iframe");
    if (iframe && activeDetail) {
      iframe.src = `https://www.youtube.com/embed/${encodeURIComponent(
        activeDetail.video.video_id
      )}?enablejsapi=1&rel=0&autoplay=1&start=${sec}`;
    }
  }

  function prefersReducedMotion() {
    return (
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  function scrollWindowTo(top) {
    const target = Math.max(0, Math.round(top));
    if (prefersReducedMotion()) {
      window.scrollTo(0, target);
      return;
    }
    window.scrollTo({ top: target, behavior: "smooth" });
  }

  /**
   * Bring the player into view under the sticky header.
   *
   * The header's own bottom edge is measured rather than assumed, so this
   * stays right if the bar ever changes height. Aligning the top of the
   * player just below it shows the whole player whenever it fits, and the
   * top of it when it does not.
   */
  function scrollPlayerIntoView() {
    const frame = document.getElementById("discovery-player-frame-wrap");
    if (!frame) return;
    const header = document.querySelector(".site-header");
    const headerBottom = header ? header.getBoundingClientRect().bottom : 0;
    const top = window.scrollY + frame.getBoundingClientRect().top - headerBottom - 12;
    scrollWindowTo(top);
    // Focus follows the eye, but must not scroll a second time on its own.
    frame.focus({ preventScroll: true });
  }

  /**
   * Press a time: play from it, say so under the player, and take the reader
   * to the video. `origin` describes where the press came from, so the bar
   * can offer the way back to it.
   */
  function seekPlayerTo(seconds, activeBtn, origin) {
    const sec = Math.max(0, Math.floor(Number(seconds) || 0));
    document
      .querySelectorAll(".discovery-ts-btn.is-active, .disc-tt button.is-active")
      .forEach((el) => el.classList.remove("is-active"));
    if (activeBtn) activeBtn.classList.add("is-active");

    const from = origin || { kind: "timestamp" };
    activeSeek = from.kind === "topic" ? { topicId: from.topicId, seconds: sec } : null;
    playFrom(sec);
    // Shown before anything is measured: revealing it moves what is below the
    // player, and a scroll worked out before that would land in the wrong place.
    showNowPlaying(sec, from);
    scrollPlayerIntoView();
  }

  function showNowPlaying(sec, from) {
    const bar = document.getElementById("discovery-now-playing");
    const text = document.getElementById("discovery-now-playing-text");
    const back = document.getElementById("discovery-now-playing-back");
    if (!bar || !text || !back) return;

    const clock = formatSecondsClock(sec);
    const isTopic = from.kind === "topic" && from.label;
    text.textContent = isTopic
      ? `Playing from ${clock} · ${from.label}`
      : `Playing from ${clock}`;
    back.textContent = isTopic ? "Back to topics" : "Back";
    returnTo = isTopic
      ? { kind: "topic", topicId: from.topicId, seconds: sec }
      : { kind: "scroll", scrollY: from.scrollY || 0, button: from.button || null };
    bar.hidden = false;
  }

  function hideNowPlaying() {
    const bar = document.getElementById("discovery-now-playing");
    if (bar) bar.hidden = true;
    returnTo = null;
    activeSeek = null;
  }

  /** Go back to whatever started the last press. The video keeps playing. */
  function goBackFromPlayer() {
    if (!returnTo) return;

    if (returnTo.kind === "scroll") {
      scrollWindowTo(returnTo.scrollY);
      if (returnTo.button && returnTo.button.isConnected) {
        returnTo.button.focus({ preventScroll: true });
      }
      return;
    }

    // The card may be in the part "Show all" is hiding, or may have been
    // redrawn since: it is found again by its topic, not by holding on to the
    // element that was pressed.
    let card = findTopicCard(returnTo.topicId);
    if (!card && !topicsExpanded) {
      topicsExpanded = true;
      renderTopicCards(shownTopics, shownTopicsHaveTimes);
      card = findTopicCard(returnTo.topicId);
    }
    const anchor = card || document.getElementById("discovery-topics-wrap");
    if (!anchor) return;

    const header = document.querySelector(".site-header");
    const headerBottom = header ? header.getBoundingClientRect().bottom : 0;
    scrollWindowTo(window.scrollY + anchor.getBoundingClientRect().top - headerBottom - 16);

    if (!card) return;
    const btn =
      card.querySelector(`.disc-tt button[data-start="${returnTo.seconds}"]`) ||
      card.querySelector(".disc-tt button");
    if (btn) btn.focus({ preventScroll: true });

    card.classList.add("is-returned");
    window.setTimeout(() => card.classList.remove("is-returned"), 1500);
  }

  function findTopicCard(topicId) {
    const list = document.getElementById("discovery-topics-list");
    if (!list) return null;
    return list.querySelector(`.disc-tcard[data-topic-id="${topicId}"]`);
  }

  /**
   * Draw the column beside the player.
   *
   * It shows the episode's OWN chapters and nothing else. The AI topics are
   * never listed here -- they are not "parsed from YouTube description
   * metadata", and listing them under that heading was what replaced a real
   * chapter list with topic labels. With no chapters there is one line, or one
   * small button down to the topic cards, and no count or source line.
   */
  function renderChaptersPanel() {
    const list = document.getElementById("discovery-timestamps-list");
    const empty = document.getElementById("discovery-timestamps-empty");
    const countPill = document.getElementById("discovery-timestamps-count");
    const source = document.getElementById("discovery-timestamps-source");
    const seeTopics = document.getElementById("discovery-timestamps-see-topics");
    if (!list) return;

    while (list.firstChild) list.removeChild(list.firstChild);
    if (seeTopics) seeTopics.hidden = true;

    // 1. The episode's own chapters: the only thing ever listed in this card.
    if (chapterTimestamps.length > 0) {
      if (countPill) countPill.hidden = false;
      if (countPill) countPill.textContent = String(chapterTimestamps.length);
      if (source) source.hidden = false;
      if (empty) empty.hidden = true;
      chapterTimestamps.forEach((ts) => list.appendChild(descriptionTimeButton(ts)));
      return;
    }

    // 2. No chapters: nothing here was parsed from YouTube, so the count and
    //    the source line go away and one line says where the reader stands.
    if (countPill) countPill.hidden = true;
    if (source) source.hidden = true;
    if (!empty) return;

    // The topics' own answer is read first where there is one: it arrives after
    // the summary, so "ready" or "failed" here means a summary exists whatever
    // else is on the page.
    if (topicsPhase === "pending" || summaryPhase === "working") {
      empty.hidden = false;
      empty.textContent = "Topics are being prepared.";
      return;
    }
    if (topicsPhase === "none" && summaryPhase === "none") {
      empty.hidden = false;
      empty.textContent = "Get summary to see topics with times.";
      return;
    }
    if (shownTopics.length > 0 && seeTopics) {
      // The topics exist; they are read on their own cards, not here.
      empty.hidden = true;
      seeTopics.hidden = false;
      return;
    }
    empty.hidden = false;
    empty.textContent = "No timestamps available for this video.";
  }

  /** Take the reader down to the topic cards, clear of the sticky header. */
  function scrollToTopicCards() {
    const wrap = document.getElementById("discovery-topics-wrap");
    if (!wrap) return;
    const header = document.querySelector(".site-header");
    const headerBottom = header ? header.getBoundingClientRect().bottom : 0;
    scrollWindowTo(window.scrollY + wrap.getBoundingClientRect().top - headerBottom - 16);
  }

  function renderTimestamps(timestamps) {
    chapterTimestamps = (timestamps || []).slice();
    renderChaptersPanel();
  }

  function descriptionTimeButton(ts) {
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

    // A chapter from the description: the same trip to the player, and the
    // way back is to wherever in the page the reader pressed from.
    btn.addEventListener("click", () =>
      seekPlayerTo(ts.seconds, btn, {
        kind: "timestamp",
        scrollY: window.scrollY,
        button: btn,
      })
    );
    return btn;
  }

  // --- Whole-Video AI Summary Rendering & Polling --------------------------

  function stopPolling() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
    stopTopicsPolling();
  }

  function stopTopicsPolling() {
    if (topicsPollTimer) {
      clearTimeout(topicsPollTimer);
      topicsPollTimer = null;
    }
  }

  /** Show or hide the whole summary card. Hidden is the resting state. */
  function setSummaryCardVisible(visible) {
    const card = document.getElementById("discovery-summary-card");
    if (card) card.hidden = !visible;
  }

  /**
   * The offer, and nothing else: no transcript, no AI call. `copy` replaces the
   * standing one-liner when there is something specific to say (a guest being
   * sent to sign in, an account still waiting for approval).
   */
  function renderSummaryOffer(copy) {
    const cta = document.getElementById("discovery-summary-cta");
    const line = document.getElementById("discovery-summary-cta-line");
    const btn = document.getElementById("discovery-get-summary-btn");
    if (cta) cta.hidden = false;
    if (line && copy) line.textContent = copy;
    if (btn) btn.disabled = false;
    setSummaryCardVisible(false);
    summaryPhase = "none";
    topicsPhase = "none";
    renderChaptersPanel();
  }

  function renderSummaryLoading(stage) {
    const cta = document.getElementById("discovery-summary-cta");
    const badge = document.getElementById("discovery-summary-status-badge");
    const loading = document.getElementById("discovery-summary-loading");
    const stageText = document.getElementById("discovery-summary-stage-text");
    const errBox = document.getElementById("discovery-summary-error");
    const content = document.getElementById("discovery-summary-content");
    const regenBtn = document.getElementById("discovery-summary-regenerate-btn");

    setSummaryCardVisible(true);
    if (cta) cta.hidden = true;
    if (badge) {
      badge.className = "discovery-status-badge is-running";
      badge.textContent = "Working…";
    }
    if (stageText) stageText.textContent = stageLabel(stage);
    if (loading) loading.hidden = false;
    if (errBox) errBox.hidden = true;
    if (content) content.hidden = true;
    if (regenBtn) regenBtn.hidden = true;
    summaryPhase = "working";
    renderChaptersPanel();
  }

  function renderSummaryError(msg) {
    const cta = document.getElementById("discovery-summary-cta");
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
    setSummaryCardVisible(true);
    if (cta) cta.hidden = true;
    if (errText) {
      errText.textContent =
        msg || "The summary could not be made for this episode. You can try again.";
    }
    if (loading) loading.hidden = true;
    if (errBox) errBox.hidden = false;
    if (content) content.hidden = true;
    if (regenBtn) regenBtn.hidden = true;
    summaryPhase = "failed";
    renderChaptersPanel();
  }

  function renderSummaryResult(summary) {
    const cta = document.getElementById("discovery-summary-cta");
    const badge = document.getElementById("discovery-summary-status-badge");
    const loading = document.getElementById("discovery-summary-loading");
    const errBox = document.getElementById("discovery-summary-error");
    const content = document.getElementById("discovery-summary-content");
    const regenBtn = document.getElementById("discovery-summary-regenerate-btn");
    const sumTitle = document.getElementById("discovery-summary-title");
    const sumSub = document.getElementById("discovery-summary-subtitle");
    const fallbackNote = document.getElementById("discovery-summary-fallback-note");

    const isMetadataFallback = summary.summary_mode === "metadata_fallback";
    summaryPhase = "ready";
    setSummaryCardVisible(true);
    if (cta) cta.hidden = true;
    if (sumTitle) {
      sumTitle.textContent = isMetadataFallback
        ? "Quick overview"
        : "The short version";
    }
    if (sumSub) {
      sumSub.textContent = isMetadataFallback
        ? "Made from the episode's own description, because it has no transcript."
        : "Made from parts across the whole video.";
    }
    if (fallbackNote) {
      if (isMetadataFallback) {
        fallbackNote.textContent =
          "This episode has no transcript to read, so this overview comes from what the episode says about itself.";
        fallbackNote.hidden = false;
      } else {
        fallbackNote.hidden = true;
        fallbackNote.textContent = "";
      }
    }

    if (badge) {
      badge.className = "discovery-status-badge is-ready";
      badge.textContent = "Ready";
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

    renderTopics(summary.topics || [], summary.topics_status || "ready", {
      timestampAvailable: !!summary.timestamp_available,
    });
    if ((summary.topics_status || "ready") === "pending") {
      scheduleTopicsPoll(summary.video_id, !!summary.timestamp_available, 0);
    }

    // Which vendor and model wrote this is not the reader's concern and never
    // leaves the server; what matters to them is what it was made from.
    const footer = document.getElementById("discovery-summary-meta");
    footer.textContent = isMetadataFallback
      ? "Made from the episode's own description."
      : "Made from parts across the whole video.";
  }

  /**
   * Fill the topics block in place.
   *
   * Nothing above it moves, so a reader half-way through the summary is not
   * jumped anywhere when the topics land; while they are still being worked
   * out the block carries one short line instead of an empty heading.
   */
  function renderTopics(topicItems, status, { timestampAvailable = false } = {}) {
    const topicsList = document.getElementById("discovery-topics-list");
    const topicsWrap = document.getElementById("discovery-topics-wrap");
    const note = document.getElementById("discovery-topics-note");
    if (!topicsList || !topicsWrap) return;

    while (topicsList.firstChild) topicsList.removeChild(topicsList.firstChild);
    const items = topicItems || [];
    const waiting = items.length === 0 && (status === "pending" || status === "failed");
    topicsWrap.hidden = items.length === 0 && !waiting;

    if (note) {
      if (items.length === 0 && status === "pending") {
        note.textContent = "Finding the topics…";
        note.hidden = false;
      } else if (items.length === 0 && status === "failed") {
        note.textContent =
          "The topics could not be worked out for this episode. The summary above is complete.";
        note.hidden = false;
      } else {
        note.hidden = true;
        note.textContent = "";
      }
    }

    shownTopics = items;
    shownTopicsHaveTimes = timestampAvailable;
    topicsPhase = status || "none";
    renderTopicCards(items, timestampAvailable);
    // The column beside the player stands in for the description's chapters
    // when the episode had none, so it is redrawn from the same topics.
    renderChaptersPanel();
  }

  /**
   * Draw the topic cards: six of them, then a button for the rest.
   *
   * Everything is built with createElement/textContent -- a topic title or a
   * quoted sentence is the episode's text, and it is never parsed as markup.
   */
  function renderTopicCards(items, timestampAvailable) {
    const topicsList = document.getElementById("discovery-topics-list");
    const moreBtn = document.getElementById("discovery-topics-more");
    if (!topicsList) return;

    while (topicsList.firstChild) topicsList.removeChild(topicsList.firstChild);

    const total = items.length;
    const visible = topicsExpanded ? total : Math.min(TOPICS_COLLAPSED_COUNT, total);
    items.slice(0, visible).forEach((t, index) => {
      topicsList.appendChild(buildTopicCard(t, index, timestampAvailable));
    });

    if (moreBtn) {
      moreBtn.hidden = total <= TOPICS_COLLAPSED_COUNT;
      moreBtn.textContent = topicsExpanded
        ? "Show fewer"
        : `Show all ${total} topics`;
      moreBtn.setAttribute("aria-expanded", topicsExpanded ? "true" : "false");
    }
  }

  function buildTopicCard(t, index, timestampAvailable) {
    const card = document.createElement("article");
    card.className = `disc-tcard c${index % 4}`;
    card.dataset.topicId = String(t.id);
    // The cards fade in one after another; the stagger stops at the eighth so
    // a long list does not take most of a second to finish arriving.
    card.style.setProperty("--i", String(Math.min(index, 7)));

    const head = document.createElement("header");
    const number = document.createElement("span");
    number.className = "disc-tn";
    number.setAttribute("aria-hidden", "true");
    number.textContent = String(index + 1);
    head.appendChild(number);

    const title = document.createElement("h5");
    title.textContent = t.label || "";
    head.appendChild(title);
    card.appendChild(head);

    // One sentence of the episode's own words, or -- when it had none to give
    // -- the words that came up, so no card is ever blank.
    if (t.summary) {
      const quote = document.createElement("p");
      quote.className = "disc-tq";
      quote.textContent = t.summary;
      card.appendChild(quote);
    } else if (t.keywords && t.keywords.length > 0) {
      const words = document.createElement("div");
      words.className = "disc-tk";
      const caption = document.createElement("small");
      caption.textContent = "Words that came up";
      words.appendChild(caption);
      t.keywords.slice(0, 4).forEach((kw) => {
        const chip = document.createElement("span");
        chip.textContent = kw;
        words.appendChild(chip);
      });
      card.appendChild(words);
    }

    const spans = (t.spans || []).filter(
      (sp) => sp.start_seconds !== null && sp.start_seconds !== undefined
    );

    if (spans.length > 0 && timestampAvailable) {
      const times = document.createElement("div");
      times.className = "disc-tt";
      spans.slice(0, 3).forEach((sp) => {
        const sec = Math.max(0, Math.floor(Number(sp.start_seconds) || 0));
        const clock = formatSecondsClock(sp.start_seconds);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.dataset.start = String(sec);
        btn.setAttribute("aria-label", `Play from ${clock}`);
        btn.appendChild(playIcon());
        btn.appendChild(document.createTextNode(clock));
        if (activeSeek && activeSeek.topicId === t.id && activeSeek.seconds === sec) {
          btn.classList.add("is-active");
        }
        btn.addEventListener("click", () =>
          seekPlayerTo(sp.start_seconds, btn, {
            kind: "topic",
            topicId: t.id,
            label: t.label || "",
          })
        );
        times.appendChild(btn);
      });
      card.appendChild(times);
    }

    return card;
  }

  function playIcon() {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 10 10");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M2 1l7 4-7 4z");
    svg.appendChild(path);
    return svg;
  }

  function scheduleTopicsPoll(videoId, timestampAvailable, delayMs) {
    stopTopicsPolling();
    topicsPollTimer = setTimeout(
      () => pollTopics(videoId, timestampAvailable),
      delayMs
    );
  }

  /** Ask for the topics of this episode until they are in, or gave up. */
  async function pollTopics(videoId, timestampAvailable) {
    stopTopicsPolling();
    try {
      const data = await apiJson(
        `/discovery/videos/${encodeURIComponent(videoId)}/topics`
      );
      if (!activeDetail || activeDetail.video.video_id !== videoId) return;
      renderTopics(data.topics || [], data.status || "none", { timestampAvailable });
      if ((data.status || "none") === "pending") {
        scheduleTopicsPoll(videoId, timestampAvailable, TOPICS_POLL_INTERVAL_MS);
      }
    } catch (err) {
      if (!activeDetail || activeDetail.video.video_id !== videoId) return;
      // The summary stays exactly as it is; only this block says so.
      renderTopics([], "failed", { timestampAvailable });
    }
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

  /**
   * Send a guest to sign in and bring them back to this very episode.
   *
   * Only the 11-character video id travels, never a URL: login.js turns it back
   * into /discovery.html?video=<id> itself, and the Google round trip keeps it
   * in the server session rather than in the redirect address. Signing in does
   * not start a summary — the reader presses the button again when they land.
   */
  function goSignInAndReturn(videoId) {
    const safe = safeVideoId(videoId);
    window.location.href = safe
      ? `/login.html?video=${encodeURIComponent(safe)}`
      : "/login.html";
  }

  /**
   * The button. A summary is only ever started from here or from Regenerate,
   * both of which need a press.
   */
  async function onGetSummaryClick() {
    if (!activeDetail) return;
    const videoId = activeDetail.video.video_id;

    if (!userState.authenticated) {
      goSignInAndReturn(videoId);
      return;
    }
    if (!userState.is_approved) {
      renderSummaryOffer(
        "Your account is waiting for approval by the project team. Summaries open up once it is approved."
      );
      return;
    }
    await triggerWholeVideoSummary(videoId);
  }

  async function triggerWholeVideoSummary(videoId, { forceReprocess = false } = {}) {
    if (summaryStartInFlight) return;
    summaryStartInFlight = true;
    const getBtn = document.getElementById("discovery-get-summary-btn");
    const regenBtn = document.getElementById("discovery-summary-regenerate-btn");
    if (getBtn) getBtn.disabled = true;
    if (regenBtn) regenBtn.disabled = true;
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
        pollTimer = setTimeout(() => pollSummaryJob(job.job_id, videoId), FIRST_POLL_MS);
      }
    } catch (err) {
      // 401/403 mean the session went away under us (expired, signed out in
      // another tab). Offer the sign-in route again rather than an error.
      if (err.status === 401) {
        goSignInAndReturn(videoId);
        return;
      }
      renderSummaryError(err.message);
    } finally {
      summaryStartInFlight = false;
      if (getBtn) getBtn.disabled = false;
      if (regenBtn) regenBtn.disabled = false;
    }
  }

  // --- Player View Navigation ---------------------------------------------

  function showBrowseView() {
    stopPolling();
    activeDetail = null;
    ytPlayer = null;
    ytPlayerReady = false;
    pendingSeekSeconds = null;
    hideNowPlaying();
    const mount = document.getElementById("discovery-yt-player-mount");
    if (mount) {
      while (mount.firstChild) mount.removeChild(mount.firstChild);
    }
    document.getElementById("discovery-player-view").hidden = true;
    const top = document.querySelector(".disc-top");
    if (top) top.hidden = false;
    // Back to whichever tab was open when the player was entered.
    setDiscoverTab(activeTab);
  }

  async function openVideoPlayer(videoId) {
    showError("");
    stopBuildPolling(); // player
    stopPolling();
    // Each episode starts with its first six topics, never the previous one's,
    // and with no part of the last episode still "playing from".
    topicsExpanded = false;
    shownTopics = [];
    shownTopicsHaveTimes = false;
    // The previous episode's chapters must not stand under this episode's
    // title while its own detail request is in flight.
    chapterTimestamps = [];
    topicsPhase = "none";
    hideNowPlaying();
    // Start from the offer, so the previous episode's summary never shows
    // under this episode's title while the detail request is in flight.
    renderSummaryOffer(
      "Read the whole episode in a minute: the gist, the key points and the topics covered."
    );
    document.getElementById("discovery-browse-view").hidden = true;
    const savedPanel = document.getElementById("discovery-bookmarks-panel");
    if (savedPanel) savedPanel.hidden = true;
    const topRow = document.querySelector(".disc-top");
    if (topRow) topRow.hidden = true;
    document.getElementById("discovery-player-view").hidden = false;
    // Stop with the player in view, just below the sticky header -- not at the
    // very top of the page, which left the reader scrolling down to the video
    // they had just pressed play on. The frame has a fixed 16/9 aspect ratio,
    // so its height is known before the embed loads; only what sits ABOVE it
    // can still move, which is why this is done again once the detail has
    // rendered. scrollWindowTo honours prefers-reduced-motion.
    scrollPlayerIntoView();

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

      // Opening an episode starts nothing. A summary already saved is shown
      // (that is a database read, not a new AI call); one already running is
      // picked back up; otherwise the reader is simply offered the button.
      if (detail.summary_status === "available" && detail.summary) {
        renderSummaryResult(detail.summary);
      } else if (detail.summary_status === "processing" && detail.active_job_id) {
        renderSummaryLoading("queued");
        pollSummaryJob(detail.active_job_id, v.video_id);
      } else if (detail.summary_status === "locked") {
        renderSummaryOffer(
          userState.authenticated
            ? "Your account is waiting for approval by the project team. Summaries open up once it is approved."
            : "Read the whole episode in a minute. Sign in and it is yours."
        );
      } else {
        renderSummaryOffer(
          "Read the whole episode in a minute: the gist, the key points and the topics covered."
        );
      }

      // The title, the channel line and the badges above the player have their
      // real text now, so the player may have moved since the first scroll.
      // A press made in between is not overridden: that one is the reader's.
      if (returnTo === null) scrollPlayerIntoView();
    } catch (err) {
      showError(err.message);
      renderSummaryError(err.message);
    }
  }

  // --- Boot & Event Wiring ------------------------------------------------

  function bindEvents() {
    watchGridColumns();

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

    // The one button each state offers. All three end in a reload of the list,
    // so nothing here is a dead end.
    document.getElementById("discovery-empty-action")?.addEventListener("click", () => {
      if (activeQuery) {
        if (clearBtn) clearBtn.hidden = true;
        if (input) input.value = "";
        activeQuery = null;
        loadFeed();
      } else if (activeInterests.length > 0) {
        persistInterests([]);
      } else {
        loadFeed();
      }
    });

    document.getElementById("discovery-error-retry")?.addEventListener("click", () => {
      showError("");
      if (activeQuery) submitSearch(activeQuery);
      else loadFeed();
    });

    document.getElementById("discovery-bookmarks-browse")?.addEventListener("click", () => {
      setDiscoverTab("foryou");
    });

    document.getElementById("discovery-tab-foryou")?.addEventListener("click", () => {
      setDiscoverTab("foryou");
    });

    document.getElementById("discovery-tab-trending")?.addEventListener("click", () => {
      setDiscoverTab("trending");
    });

    // The header's Discover, Trending and Saved. All three are this page's own
    // lists, so they select a tab instead of reloading the page; My videos is
    // an ordinary link out and is not wired here.
    document.querySelectorAll("[data-disc-tab]").forEach((item) => {
      item.addEventListener("click", () => {
        setDiscoverTab(item.getAttribute("data-disc-tab"));
      });
    });

    // The account menu, the same one the workspace header has. app.js is not
    // loaded here, so the open/close lives with this page's own wiring.
    const accountBtn = document.getElementById("account-menu-btn");
    const accountMenu = document.getElementById("account-menu");
    if (accountBtn && accountMenu) {
      const setOpen = (open) => {
        accountMenu.hidden = !open;
        accountBtn.setAttribute("aria-expanded", open ? "true" : "false");
      };
      accountBtn.addEventListener("click", () => setOpen(accountMenu.hidden));
      document.addEventListener("click", (evt) => {
        if (accountMenu.hidden) return;
        if (!accountMenu.contains(evt.target) && !accountBtn.contains(evt.target)) setOpen(false);
      });
      document.addEventListener("keydown", (evt) => {
        if (evt.key === "Escape" && !accountMenu.hidden) {
          setOpen(false);
          accountBtn.focus();
        }
      });
    }

    document.getElementById("discovery-back-btn")?.addEventListener("click", () => {
      showBrowseView();
    });

    document.getElementById("discovery-get-summary-btn")?.addEventListener("click", () => {
      onGetSummaryClick();
    });

    document.getElementById("discovery-summary-retry-btn")?.addEventListener("click", () => {
      onGetSummaryClick();
    });

    document.getElementById("discovery-summary-regenerate-btn")?.addEventListener("click", () => {
      if (activeDetail) {
        triggerWholeVideoSummary(activeDetail.video.video_id, { forceReprocess: true });
      }
    });

    document.getElementById("discovery-now-playing-back")?.addEventListener("click", () => {
      goBackFromPlayer();
    });

    document.getElementById("discovery-topics-more")?.addEventListener("click", () => {
      topicsExpanded = !topicsExpanded;
      renderTopicCards(shownTopics, shownTopicsHaveTimes);
    });

    document
      .getElementById("discovery-timestamps-see-topics")
      ?.addEventListener("click", () => {
        scrollToTopicCards();
      });

    document.getElementById("discovery-player-bookmark-btn")?.addEventListener("click", () => {
      if (activeDetail) toggleBookmark(activeDetail.video);
    });

    document.getElementById("discovery-bookmarks-toggle")?.addEventListener("click", () => {
      setDiscoverTab("saved");
    });
  }

  async function init() {
    bindEvents();

    // The hero's wave and its off-screen pause, from js/hero.js, exactly as
    // My videos builds its own.
    if (typeof PodLensHero !== "undefined") {
      PodLensHero.buildWave(document.getElementById("discovery-wave"));
      PodLensHero.watch(document.getElementById("discovery-hero"));
      PodLensHero.noRingOnClick(".nav-tab-btn, .disc-tabs button");
    }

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

    const params = new URLSearchParams(window.location.search);

    // ?tab= is how the other page's header reaches Trending and Saved, which
    // live here. Saved needs an account, so a signed-out deep link to it
    // falls back to the feed rather than opening an empty panel.
    //
    // Before the lists are awaited, not after: the Saved tab takes the hero
    // off the page, and doing that once the feed has landed would mean the
    // reader watches the layout rearrange. The counts it shows are corrected
    // by renderBookmarksUI as soon as the bookmarks arrive.
    const wanted = params.get("tab");
    if (wanted === "trending" || (wanted === "saved" && userState.authenticated)) {
      setDiscoverTab(wanted);
    }

    await Promise.all([loadFeed(), loadBookmarks()]);

    // Coming back from signing in: ?video=<id> reopens the episode the reader
    // was on. Anything that is not a bare 11-character id is ignored, and the
    // parameter is dropped from the address bar either way. Reopening the
    // episode starts nothing; the reader presses the button.
    const returnTo = safeVideoId(params.get("video") || params.get("v"));
    if (params.has("video") || params.has("v") || params.has("signin") || params.has("tab")) {
      window.history.replaceState({}, "", window.location.pathname);
    }
    if (returnTo) await openVideoPlayer(returnTo);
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
    // Used only by the behaviour test in tests/test_discovery_api.py, which
    // drives the building-state polling in node with a fake clock. Nothing in
    // the page reads this.
    _testing: {
      loadFeed,
      setDiscoverTab,
      stopBuildPolling,
      watchGridColumns,
      setInterests: (list) => {
        activeInterests = Array.isArray(list) ? list.slice() : [];
      },
      // The column beside the player: its states are driven only by what the
      // page already knows, so the test sets those facts and reads back what
      // the column shows.
      renderTimestamps,
      renderTopics,
      renderSummaryOffer,
      renderSummaryResult,
      renderSummaryLoading,
      scrollToTopicCards,
      chaptersState: () => {
        const list = document.getElementById("discovery-timestamps-list");
        const empty = document.getElementById("discovery-timestamps-empty");
        const countPill = document.getElementById("discovery-timestamps-count");
        const source = document.getElementById("discovery-timestamps-source");
        const seeTopics = document.getElementById("discovery-timestamps-see-topics");
        const label = (btn) =>
          (btn.children || []).map((c) => c.textContent || "").join(" ").trim();
        return {
          descriptionCount: list ? list.children.length : 0,
          listed: list ? (list.children || []).map(label) : [],
          countShown: countPill ? countPill.hidden === false : false,
          sourceShown: source ? source.hidden === false : false,
          seeTopicsShown: seeTopics ? seeTopics.hidden === false : false,
          note: empty && empty.hidden === false ? empty.textContent || "" : "",
        };
      },
      state: () => {
        const loading = document.getElementById("discovery-loading-grid");
        const grid = document.getElementById("discovery-video-grid");
        return {
          timerPending: buildPollTimer !== null,
          waitStartedAt: buildWaitStartedAt,
          requestId: feedRequestId,
          videoCount: currentVideos.length,
          feedTitle: currentFeedTitle,
          feedMeta: currentFeedMeta,
          loadingHidden: loading ? loading.hidden !== false : true,
          loadedInterestsKey,
          cardCount: grid ? grid.childNodes.length : 0,
          columns: gridColumnCount(),
        };
      },
      reset: (opts = {}) => {
        buildPollTimer = null;
        buildWaitStartedAt = null;
        feedRequestId = 0;
        feedEverRequested = false;
        currentVideos = [];
        activeQuery = null;
        activeTab = "foryou";
        activeInterests = opts.interests || [];
        availableInterests = null;
        topics = opts.topics || [];
        userState.authenticated = true;
        loadedInterestsKey = null;
        gridColumnsDrawn = 0;
        gridExpanded = false;
        gridVisibleCount = 8;
        chapterTimestamps = [];
        shownTopics = [];
        shownTopicsHaveTimes = false;
        summaryPhase = "none";
        topicsPhase = "none";
      },
    },
  };
})();
