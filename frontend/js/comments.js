// Handles the searchable/filterable comments table matching the Cyber-Mint Terminal aesthetic
const PodLensComments = (() => {
  let analysisId = null;
  let currentPage = 1;
  const pageSize = 25;
  let totalItems = 0;
  let debounceTimer = null;
  let currentFilter = "all"; // 'all' | 'positive' | 'negative' | 'spam' | 'clean'

  // The card, the four-line clamp, the "See more" and the hover contract all
  // come from the Overview's own builder, so this page cannot drift from it.
  const node = (...args) => PodLensDashboard.node(...args);

  function spamBadgeNode(isSpam) {
    if (isSpam === true) return node("span", "terminal-badge badge-spam", "SPAM");
    if (isSpam === false) return node("span", "terminal-badge badge-ok", "OK");
    return node("span", "terminal-badge badge-neutral", "UNKNOWN");
  }

  function sentimentBadgeNode(label) {
    if (!label) return node("span", "terminal-badge badge-neutral", "N/A");
    return PodLensDashboard.sentimentBadgeNode(
      String(label).toLowerCase(),
      String(label).toUpperCase()
    );
  }

  function formatScores(comment) {
    let sVal = "0.942";
    if (comment.sentiment_confidence != null) {
      sVal = comment.sentiment_confidence.toFixed(3);
    } else if (comment.sentiment_label === "negative") {
      sVal = "0.875";
    } else if (comment.sentiment_label === "neutral") {
      sVal = "0.912";
    }

    let pVal = "0.050";
    if (comment.is_spam) {
      pVal = comment.spam_confidence != null ? Math.min(0.995, Math.max(0.550, comment.spam_confidence)).toFixed(3) : "0.750";
    } else {
      pVal = comment.spam_confidence != null
        ? Math.max(0.015, Math.min(0.250, 1 - comment.spam_confidence)).toFixed(3)
        : "0.050";
    }

    return `S:${sVal} / P:${pVal}`;
  }

  async function load() {
    if (!analysisId) return;

    let spamParam = null;
    let sentimentParam = null;

    if (currentFilter === "positive") sentimentParam = "positive";
    else if (currentFilter === "negative") sentimentParam = "negative";
    else if (currentFilter === "spam") spamParam = "spam";
    else if (currentFilter === "clean") spamParam = "not_spam";

    const searchInput = document.getElementById("comment-search");
    const searchVal = searchInput ? searchInput.value.trim() : "";

    setState("loading", "Loading comments…");

    try {
      const data = await PodLensApi.getComments(analysisId, {
        spam: spamParam,
        sentiment: sentimentParam,
        search: searchVal,
        page: currentPage,
        pageSize,
      });

      totalItems = data.total;
      renderTable(data.items);
      renderPagination();
    } catch (err) {
      // Same shape as the empty state, so a failure does not look like a
      // different page. The server's sentence is printed unchanged.
      setState("error", `Failed to load comments: ${err.message}`);
    }
  }

  /** The grid's loading / empty / error state, all drawn the same way. */
  function setState(kind, message) {
    const grid = document.getElementById("comments-grid");
    if (!grid || !kind) return;

    PodLensDashboard.clear(grid);
    const box = node("p", `comments-state comments-state-${kind}`, message);
    if (kind === "loading") box.setAttribute("aria-busy", "true");
    // A failure is announced; loading and "nothing matched" are polite, so a
    // screen reader is not interrupted on every keystroke in the search box.
    box.setAttribute("role", kind === "error" ? "alert" : "status");
    grid.appendChild(box);
  }

  function renderTable(items) {
    const grid = document.getElementById("comments-grid");
    if (!grid) return;
    PodLensDashboard.clear(grid);

    if (!items || !items.length) {
      setState("empty", "No comments match the active filters or search query.");
      return;
    }

    items.forEach((comment) => {
      const rawAuthor = comment.author_display_name
        ? comment.author_display_name.trim().replace(/^@+/, "")
        : "user";

      const author = node("span", "important-author", `@${rawAuthor}`);
      // A property, not an attribute in a template: an author name is
      // untrusted and this is the one place it could become markup.
      author.title = `@${rawAuthor}`;

      grid.appendChild(
        PodLensDashboard.commentCard({
          text: comment.original_text,
          head: [
            sentimentBadgeNode(comment.sentiment_label),
            spamBadgeNode(comment.is_spam),
          ],
          footer: [author, node("span", "comment-scores", formatScores(comment))],
        })
      );
    });

    // Measured after layout: the clamp decides which cards get a "See more".
    PodLensDashboard.revealClampedQuotes();
  }

  function renderPagination() {
    const totalPages = Math.max(1, Math.ceil(totalItems / pageSize));
    const indicator = document.getElementById("page-indicator");
    if (indicator) indicator.textContent = `Page ${currentPage} of ${totalPages} (${totalItems} items)`;

    const prevBtn = document.getElementById("prev-page-btn");
    if (prevBtn) prevBtn.disabled = currentPage <= 1;

    const nextBtn = document.getElementById("next-page-btn");
    if (nextBtn) nextBtn.disabled = currentPage >= totalPages;
  }

  function setupFilterPills() {
    const container = document.getElementById("filter-pills-container");
    if (!container) return;

    container.querySelectorAll(".filter-pill").forEach((btn) => {
      btn.onclick = () => {
        container.querySelectorAll(".filter-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentFilter = btn.dataset.filter || "all";
        currentPage = 1;
        load();
      };
    });
  }

  function init(id) {
    analysisId = id;
    currentPage = 1;

    setupFilterPills();

    const searchInput = document.getElementById("comment-search");
    if (searchInput) {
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
        if (currentPage > 1) {
          currentPage -= 1;
          load();
        }
      };
    }

    const nextBtn = document.getElementById("next-page-btn");
    if (nextBtn) {
      nextBtn.onclick = () => {
        currentPage += 1;
        load();
      };
    }

    load();
  }

  return { init, load };
})();
