// Handles the searchable/filterable comments page
const PodLensComments = (() => {
  let analysisId = null;
  let currentPage = 1;
  const pageSize = 24;
  let totalItems = 0;
  let debounceTimer = null;
  let currentFilter = "all"; // 'all' | 'positive' | 'neutral' | 'negative' | 'spam' | 'clean'

  // The card, the four-line clamp, the "See more" and the hover contract all
  // come from the Overview's own builder, so this page cannot drift from it.
  const node = (...args) => PodLensDashboard.node(...args);
  const clear = (el) => PodLensDashboard.clear(el);

  /**
   * The filters, in the order the design shows them.
   *
   * `sentiment` and `spam` are the API's own query values; the endpoint accepts
   * positive, negative and neutral, which is why Neutral is here at all.
   */
  const FILTERS = [
    { key: "all", label: "All", dot: "var(--accent)" },
    { key: "positive", label: "Positive", sentiment: "positive", dot: "var(--chart-pos)" },
    { key: "neutral", label: "Neutral", sentiment: "neutral", dot: "var(--chart-neu)" },
    { key: "negative", label: "Negative", sentiment: "negative", dot: "var(--chart-neg)" },
    { key: "spam", label: "Spam", spam: "spam", dot: "var(--yellow-strong)" },
    { key: "clean", label: "Not spam", spam: "not_spam", dot: "var(--idea-3, var(--chart-pos))" },
    { key: "other_language", label: "Other language", spam: "other_language", dot: "var(--chart-neu)" },
  ];

  // Counts are only ever shown for numbers this browser already holds: the
  // summary the Overview was rendered from, plus the totals the comment
  // requests themselves came back with. Nothing here costs a request.
  let counts = {};

  /** Seven soft fills for the initial, chosen from the author's own handle. */
  const AVATAR_TINTS = ["#A9C8FF", "#FFD45C", "#8FE0B5", "#FF9B78", "#D9C6FF", "#9FDFF0", "#FFC2D1"];

  function avatarTint(name) {
    let sum = 0;
    for (let i = 0; i < name.length; i += 1) sum = (sum + name.charCodeAt(i)) % 997;
    return AVATAR_TINTS[sum % AVATAR_TINTS.length];
  }

  function handleOf(comment) {
    const raw = comment.author_display_name
      ? String(comment.author_display_name).trim().replace(/^@+/, "")
      : "";
    return raw || "user";
  }

  /**
   * One label per card: spam first, because a comment the spam filter removed
   * was never scored for sentiment at all.
   */
  function labelNode(comment) {
    if (comment.is_spam === true) return node("span", "terminal-badge badge-spam", "Spam");
    if (comment.is_other_language === true) {
      return node("span", "terminal-badge badge-neutral", "Other language");
    }
    if (comment.sentiment_label) {
      const label = String(comment.sentiment_label).toLowerCase();
      return PodLensDashboard.sentimentBadgeNode(label, label.charAt(0).toUpperCase() + label.slice(1));
    }
    return node("span", "terminal-badge badge-neutral", "Not scored");
  }

  function formatConfidence(value) {
    return `${Math.round(value * 100)}%`;
  }

  /**
   * The "Scores" line: the two numbers the models actually stored, under plain
   * names. Both are the model's own confidence in the answer it gave -- the
   * softmax probability of the label it picked -- so neither is invented here
   * and a comment with no stored score shows none.
   */
  function scoresLine(comment) {
    const line = node("div", "comment-scores");
    line.hidden = true;

    const rows = [];
    if (typeof comment.sentiment_confidence === "number") {
      rows.push(["How sure the sentiment model is", formatConfidence(comment.sentiment_confidence)]);
    }
    if (typeof comment.spam_confidence === "number") {
      rows.push(["How sure the spam check is", formatConfidence(comment.spam_confidence)]);
    }

    if (!rows.length) {
      line.appendChild(node("p", "comment-scores-empty", "No model scores were stored for this comment."));
      return line;
    }

    rows.forEach(([name, value]) => {
      const row = node("p", "comment-scores-row");
      row.appendChild(node("span", "comment-scores-name", name));
      row.appendChild(node("span", "comment-scores-value", value));
      line.appendChild(row);
    });
    return line;
  }

  function activeFilter() {
    return FILTERS.find((f) => f.key === currentFilter) || FILTERS[0];
  }

  function searchValue() {
    const input = document.getElementById("comment-search");
    return input ? input.value.trim() : "";
  }

  async function load() {
    if (!analysisId) return;

    const filter = activeFilter();
    const searchVal = searchValue();

    setState("loading", "Loading comments…");

    try {
      const data = await PodLensApi.getComments(analysisId, {
        spam: filter.spam || null,
        sentiment: filter.sentiment || null,
        search: searchVal,
        page: currentPage,
        pageSize,
      });

      totalItems = data.total;
      // An unsearched total for this filter is the real size of that slice, so
      // the pill can carry it from here on without asking the server again.
      if (!searchVal) counts[filter.key] = data.total;
      renderPills();
      renderCards(data.items);
      renderPagination();
    } catch (err) {
      // Same shape as the empty state, so a failure does not look like a
      // different page. The server's sentence is printed unchanged.
      setState("error", `Failed to load comments: ${err.message}`);
      renderPagination();
    }
  }

  /** The grid's loading / empty / error state, all drawn the same way. */
  function setState(kind, message, withReset) {
    const grid = document.getElementById("comments-grid");
    if (!grid || !kind) return;

    clear(grid);
    const box = node("div", `comments-state comments-state-${kind}`);
    box.appendChild(node("p", "comments-state-text", message));
    if (kind === "loading") box.setAttribute("aria-busy", "true");
    // A failure is announced; loading and "nothing matched" are polite, so a
    // screen reader is not interrupted on every keystroke in the search box.
    box.setAttribute("role", kind === "error" ? "alert" : "status");

    if (withReset) {
      const reset = node("button", "cyber-btn-analyze comments-state-reset", "Show all comments");
      reset.type = "button";
      reset.addEventListener("click", () => {
        const input = document.getElementById("comment-search");
        if (input) input.value = "";
        currentFilter = "all";
        currentPage = 1;
        load();
      });
      box.appendChild(reset);
    }

    grid.appendChild(box);
  }

  function renderCards(items) {
    const grid = document.getElementById("comments-grid");
    if (!grid) return;
    clear(grid);

    if (!items || !items.length) {
      const searching = !!searchValue() || currentFilter !== "all";
      setState(
        "empty",
        searching
          ? "No comment matches this filter and search."
          : "This analysis has no comments to show.",
        searching
      );
      return;
    }

    items.forEach((comment) => {
      const handle = handleOf(comment);

      const who = node("div", "comment-who");
      const avatar = node("span", "comment-avatar", handle.charAt(0).toUpperCase());
      avatar.setAttribute("aria-hidden", "true");
      avatar.style.setProperty("--avatar-tint", avatarTint(handle));
      who.appendChild(avatar);

      const whoText = node("div", "comment-who-text");
      const author = node("strong", "important-author", `@${handle}`);
      // A property, not an attribute in a template: an author name is
      // untrusted and this is the one place it could become markup.
      author.title = `@${handle}`;
      whoText.appendChild(author);
      const likes = Number(comment.like_count) || 0;
      whoText.appendChild(
        node("small", "comment-likes", likes === 1 ? "1 like" : `${likes} likes`)
      );
      who.appendChild(whoText);

      const scores = scoresLine(comment);
      const scoresBtn = node("button", "comment-scores-btn", "Scores");
      scoresBtn.type = "button";
      scoresBtn.setAttribute("aria-expanded", "false");
      scoresBtn.addEventListener("click", () => {
        const open = scores.hidden;
        scores.hidden = !open;
        scoresBtn.setAttribute("aria-expanded", open ? "true" : "false");
      });

      const card = PodLensDashboard.commentCard({
        text: comment.original_text,
        head: [who, labelNode(comment)],
        footer: [scoresBtn],
      });
      // Appended after the footer so the opened line sits under the two
      // controls rather than pushing them down the card.
      card.appendChild(scores);
      // Arabic and Urdu have to read right to left; the browser decides from
      // the comment's own first strong character.
      const quote = card.querySelector(".important-quote");
      if (quote) quote.setAttribute("dir", "auto");
      grid.appendChild(card);
    });

    // Measured after layout: the clamp decides which cards get a "See more".
    PodLensDashboard.revealClampedQuotes();
  }

  function renderPills() {
    const container = document.getElementById("filter-pills-container");
    if (!container) return;
    clear(container);

    FILTERS.forEach((filter) => {
      const pill = node("button", "filter-pill");
      pill.type = "button";
      pill.dataset.filter = filter.key;
      pill.style.setProperty("--pill-dot", filter.dot);
      if (filter.key === currentFilter) pill.classList.add("active");
      pill.setAttribute("aria-pressed", filter.key === currentFilter ? "true" : "false");
      pill.appendChild(node("span", "filter-pill-label", filter.label));
      const count = counts[filter.key];
      if (typeof count === "number") {
        pill.appendChild(node("b", "filter-pill-count", String(count)));
      }
      pill.addEventListener("click", () => {
        if (currentFilter === filter.key) return;
        currentFilter = filter.key;
        currentPage = 1;
        load();
      });
      container.appendChild(pill);
    });
  }

  function totalPages() {
    return Math.max(1, Math.ceil(totalItems / pageSize));
  }

  function goToPage(page) {
    currentPage = page;
    load();
    scrollToList();
  }

  /** Changing page puts the first card back under the two header bars. */
  function scrollToList() {
    const grid = document.getElementById("comments-grid");
    if (!grid) return;
    const reduced =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    grid.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
  }

  /** 1 … 4 5 6 … 12 — always the first, the last and the page either side. */
  function pageWindow(total, page) {
    const wanted = new Set([1, total, page, page - 1, page + 1]);
    const pages = [...wanted].filter((p) => p >= 1 && p <= total).sort((a, b) => a - b);
    const out = [];
    pages.forEach((p, i) => {
      if (i > 0 && p - pages[i - 1] > 1) out.push("gap");
      out.push(p);
    });
    return out;
  }

  function renderPagination() {
    const total = totalPages();
    const numbers = document.getElementById("page-numbers");
    if (numbers) {
      clear(numbers);
      pageWindow(total, currentPage).forEach((entry) => {
        if (entry === "gap") {
          const gap = node("span", "page-gap", "…");
          gap.setAttribute("aria-hidden", "true");
          numbers.appendChild(gap);
          return;
        }
        const btn = node("button", "page-btn", String(entry));
        btn.type = "button";
        if (entry === currentPage) {
          btn.setAttribute("aria-current", "page");
        } else {
          btn.addEventListener("click", () => goToPage(entry));
        }
        numbers.appendChild(btn);
      });
    }

    const prevBtn = document.getElementById("prev-page-btn");
    if (prevBtn) prevBtn.disabled = currentPage <= 1;

    const nextBtn = document.getElementById("next-page-btn");
    if (nextBtn) nextBtn.disabled = currentPage >= total;

    const indicator = document.getElementById("page-indicator");
    if (indicator) {
      if (!totalItems) {
        indicator.textContent = "";
      } else {
        const first = (currentPage - 1) * pageSize + 1;
        const last = Math.min(totalItems, currentPage * pageSize);
        indicator.textContent = `Comments ${first} to ${last} of ${totalItems}`;
      }
    }
  }

  /**
   * The counts the Overview was already given. Nothing is derived that the
   * summary does not state -- "Not spam" included: the server counts that slice
   * through the very filter this pill opens, so the number and the list agree.
   */
  function seedCounts(summary) {
    counts = {};
    if (!summary) return;
    if (typeof summary.total_comments_collected === "number") {
      counts.all = summary.total_comments_collected;
    }
    if (typeof summary.spam_count === "number") counts.spam = summary.spam_count;
    if (typeof summary.other_language_count === "number") {
      counts.other_language = summary.other_language_count;
    }
    if (typeof summary.not_spam_count === "number") counts.clean = summary.not_spam_count;
    const s = summary.sentiment;
    if (s) {
      if (typeof s.positive === "number") counts.positive = s.positive;
      if (typeof s.neutral === "number") counts.neutral = s.neutral;
      if (typeof s.negative === "number") counts.negative = s.negative;
    }
  }

  function init(id, summary) {
    analysisId = id;
    currentPage = 1;
    currentFilter = "all";
    totalItems = 0;
    seedCounts(summary);
    renderPills();

    const searchInput = document.getElementById("comment-search");
    if (searchInput) {
      searchInput.value = "";
      searchInput.oninput = () => {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => {
          currentPage = 1;
          load();
        }, 300);
      };
    }

    const prevBtn = document.getElementById("prev-page-btn");
    if (prevBtn) {
      prevBtn.onclick = () => {
        if (currentPage > 1) goToPage(currentPage - 1);
      };
    }

    const nextBtn = document.getElementById("next-page-btn");
    if (nextBtn) {
      nextBtn.onclick = () => {
        if (currentPage < totalPages()) goToPage(currentPage + 1);
      };
    }

    load();
  }

  return { init, load };
})();
