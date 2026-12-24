// Renders the dashboard view with Obsidian & Cyber-Mint Terminal aesthetics
const PodLensDashboard = (() => {
  function sentimentBadgeClass(label) {
    if (label === "positive") return "badge-positive";
    if (label === "negative") return "badge-negative";
    if (label === "neutral") return "badge-neutral";
    return "badge-neutral";
  }

  function renderStatCards(data, processingTime) {
    const totalCollected = data.total_comments_collected || 0;
    const spamCount = data.spam_count || 0;
    const spamPct = data.spam_percentage != null ? data.spam_percentage.toFixed(1) : "0.0";
    const totalAnalyzed = data.total_comments_analyzed || 0;

    const elTotal = document.getElementById("stat-total-comments");
    if (elTotal) elTotal.textContent = totalCollected;

    const elTitleSub = document.getElementById("stat-video-sub");
    if (elTitleSub) {
      elTitleSub.textContent = data.video && data.video.title ? data.video.title : "Target Podcast";
    }

    const elSpam = document.getElementById("stat-spam-count");
    if (elSpam) elSpam.textContent = spamCount;

    const elSpamSub = document.getElementById("stat-spam-sub");
    if (elSpamSub) elSpamSub.textContent = `${spamPct}% of comments`;

    // Calculate Average Sentiment Score (0 = negative, 1 = positive)
    const sentiment = data.sentiment || { positive: 0, negative: 0, neutral: 0, total_analyzed: 0 };
    const pos = sentiment.positive || 0;
    const neu = sentiment.neutral || 0;
    const neg = sentiment.negative || 0;
    const sTotal = sentiment.total_analyzed || totalAnalyzed || (pos + neu + neg);

    let avgScore = "0.000";
    if (sTotal > 0) {
      // Positive weighted 1.0, neutral weighted 0.5, negative weighted 0.0
      avgScore = ((pos * 1.0 + neu * 0.5) / sTotal).toFixed(3);
    }
    const elAvgSentiment = document.getElementById("stat-avg-sentiment");
    if (elAvgSentiment) elAvgSentiment.textContent = avgScore;

    // Processing Time
    const elProcTime = document.getElementById("stat-processing-time");
    if (elProcTime) {
      elProcTime.textContent = processingTime ? `${processingTime}s` : "-";
    }
  }

  function renderSentimentBars(sentiment) {
    const pos = sentiment.positive || 0;
    const neg = sentiment.negative || 0;
    const neu = sentiment.neutral || 0;
    const total = sentiment.total_analyzed || (pos + neg + neu) || 1;

    const posPct = ((pos / total) * 100).toFixed(1);
    const negPct = ((neg / total) * 100).toFixed(1);
    const neuPct = ((neu / total) * 100).toFixed(1);

    const posFill = document.getElementById("bar-pos-fill");
    if (posFill) posFill.style.width = `${posPct}%`;
    const posStat = document.getElementById("bar-pos-stat");
    if (posStat) posStat.textContent = `${pos} (${posPct}%)`;

    const negFill = document.getElementById("bar-neg-fill");
    if (negFill) negFill.style.width = `${negPct}%`;
    const negStat = document.getElementById("bar-neg-stat");
    if (negStat) negStat.textContent = `${neg} (${negPct}%)`;

    const neuFill = document.getElementById("bar-neu-fill");
    if (neuFill) neuFill.style.width = `${neuPct}%`;
    const neuStat = document.getElementById("bar-neu-stat");
    if (neuStat) neuStat.textContent = `${neu} (${neuPct}%)`;
  }

  function renderSpamBreakdown(data) {
    const spamPct = data.spam_percentage != null ? data.spam_percentage.toFixed(1) : "0.0";
    const spamCount = data.spam_count || 0;
    const totalCollected = data.total_comments_collected || 0;
    const cleanCount = Math.max(0, totalCollected - spamCount);
    const cleanPct = totalCollected > 0 ? (((cleanCount) / totalCollected) * 100).toFixed(1) : "100.0";

    const radarPct = document.getElementById("spam-radar-pct");
    if (radarPct) radarPct.textContent = `${spamPct}%`;

    // Feed the donut ring the same percentage as the centre label, so the chart
    // and the number can never disagree. The ring itself is drawn by the
    // conic-gradient in css/styles.css off this one custom property.
    const radarCircle = radarPct ? radarPct.closest(".spam-radar-circle") : null;
    if (radarCircle) {
      const ringPct = Math.min(100, Math.max(0, parseFloat(spamPct) || 0));
      radarCircle.style.setProperty("--spam-pct", String(ringPct));
    }

    const spamFill = document.getElementById("spam-fill-bar");
    if (spamFill) spamFill.style.width = `${Math.min(100, Math.max(0, spamPct))}%`;

    const spamNum = document.getElementById("spam-stat-num");
    if (spamNum) spamNum.textContent = spamCount;

    const cleanFill = document.getElementById("clean-fill-bar");
    if (cleanFill) cleanFill.style.width = `${Math.min(100, Math.max(0, cleanPct))}%`;

    const cleanNum = document.getElementById("clean-stat-num");
    if (cleanNum) cleanNum.textContent = cleanCount;

    // Total Comments = spam + clean = everything collected, so the three numbers
    // above it add up. The sentiment-analysed count is the clean comments only
    // and gets its own row rather than being labelled as the total.
    const totalNum = document.getElementById("total-stat-num");
    if (totalNum) totalNum.textContent = totalCollected;

    const analyzed = data.total_comments_analyzed || 0;
    const analyzedPct = totalCollected > 0 ? (analyzed / totalCollected) * 100 : 0;
    const analyzedFill = document.getElementById("analyzed-fill-bar");
    if (analyzedFill) {
      analyzedFill.style.width = `${Math.min(100, Math.max(0, analyzedPct)).toFixed(1)}%`;
    }

    const analyzedNum = document.getElementById("analyzed-stat-num");
    if (analyzedNum) analyzedNum.textContent = analyzed;
  }

  function renderInsights(insights) {
    const summaryEl = document.getElementById("audience-summary");
    const themesEl = document.getElementById("discussion-themes");
    const topicsEl = document.getElementById("future-topics-list");

    if (summaryEl) {
      if (insights && insights.status === "available" && insights.audience_summary) {
        summaryEl.textContent = insights.audience_summary;
      } else {
        const reason = (insights && insights.error) || "Audience reaction summary is unavailable for this podcast.";
        summaryEl.textContent = reason;
      }
    }

    if (themesEl) {
      themesEl.innerHTML = "";
      if (insights && insights.discussion_themes && insights.discussion_themes.length) {
        insights.discussion_themes.forEach((theme) => {
          const pill = document.createElement("span");
          pill.className = "theme-pill";
          pill.textContent = `# ${theme}`;
          themesEl.appendChild(pill);
        });
      }
    }

    if (topicsEl) {
      topicsEl.innerHTML = "";
      const topics = insights && insights.future_topics ? insights.future_topics.slice(0, 5) : [];
      if (topics.length) {
        topics.forEach((topic, idx) => {
          const item = document.createElement("div");
          item.className = "topic-item";
          item.innerHTML = `
            <span class="topic-idx">0${idx + 1}</span>
            <span class="topic-title">${escapeHtml(topic)}</span>
          `;
          topicsEl.appendChild(item);
        });
      } else {
        topicsEl.innerHTML = '<div class="text-dim" style="padding: 0.5rem 0;">No topic suggestions available.</div>';
      }
    }
  }

  // Six is a full scan without scrolling the page; the rest are behind the
  // "Show all" button. Only the first render decides the collapsed count -- the
  // list itself is never truncated, so nothing is lost.
  const IMPORTANT_COMMENTS_COLLAPSED = 6;

  let importantComments = [];
  let importantExpanded = false;

  function importantCommentCard(c) {
    const card = document.createElement("div");
    card.className = "important-card";

    // The quote is no longer wrapped in typed-in quotation marks. Comment text
    // from YouTube very often already opens and closes with its own, which gave
    // every other card a doubled "" at each end.
    const quote = document.createElement("p");
    quote.className = "important-quote";
    quote.textContent = c.original_text == null ? "" : String(c.original_text);
    card.appendChild(quote);

    const footer = document.createElement("div");
    footer.className = "important-footer";

    const rawAuthor = c.author_display_name
      ? c.author_display_name.trim().replace(/^@+/, "")
      : "audience_member";

    const author = document.createElement("span");
    author.className = "important-author";
    author.textContent = `@${rawAuthor}`;
    footer.appendChild(author);

    // "1 likes" read as a bug every time. The count itself is untouched.
    const likes = Number(c.like_count) || 0;
    const likeEl = document.createElement("span");
    likeEl.textContent = `${likes.toLocaleString()} ${likes === 1 ? "like" : "likes"}`;
    footer.appendChild(likeEl);

    if (c.sentiment_label) {
      const badge = document.createElement("span");
      badge.className = `terminal-badge ${sentimentBadgeClass(c.sentiment_label)}`;
      badge.textContent = c.sentiment_label;
      footer.appendChild(badge);
    }

    card.appendChild(footer);
    return card;
  }

  function paintImportantComments() {
    const gridEl = document.getElementById("important-comments-grid");
    const toggleEl = document.getElementById("important-comments-toggle");
    if (!gridEl) return;

    gridEl.innerHTML = "";

    if (!importantComments.length) {
      const empty = document.createElement("p");
      empty.className = "text-dim";
      empty.style.gridColumn = "1 / -1";
      empty.textContent = "No high-importance comments detected.";
      gridEl.appendChild(empty);
      if (toggleEl) toggleEl.hidden = true;
      return;
    }

    const shown = importantExpanded
      ? importantComments
      : importantComments.slice(0, IMPORTANT_COMMENTS_COLLAPSED);
    shown.forEach((c) => gridEl.appendChild(importantCommentCard(c)));

    if (!toggleEl) return;
    const hiddenCount = importantComments.length - IMPORTANT_COMMENTS_COLLAPSED;
    if (hiddenCount <= 0) {
      toggleEl.hidden = true;
      return;
    }
    toggleEl.hidden = false;
    toggleEl.setAttribute("aria-expanded", importantExpanded ? "true" : "false");
    // The count is the real remainder, never a round number.
    toggleEl.textContent = importantExpanded
      ? "Show fewer comments"
      : `Show all ${importantComments.length} comments`;
  }

  function renderImportantComments(comments) {
    importantComments = Array.isArray(comments) ? comments : [];
    importantExpanded = false;
    paintImportantComments();
  }

  function toggleImportantComments() {
    importantExpanded = !importantExpanded;
    paintImportantComments();
  }

  /**
   * The run's limitations, as one short line plus the notes behind a disclosure.
   *
   * The element keeps its id and is now a <details>; the "⚠" that used to be
   * typed into the string is gone, because the summary already carries one
   * warning glyph from the stylesheet.
   */
  function renderWarnings(warnings) {
    const el = document.getElementById("dashboard-warnings");
    if (!el) return;

    const labelEl = document.getElementById("dashboard-warnings-label");
    const detailEl = document.getElementById("dashboard-warnings-detail");
    const list = warnings && warnings.length ? warnings : [];

    if (!list.length) {
      if (labelEl) labelEl.textContent = "";
      if (detailEl) detailEl.textContent = "";
      el.open = false;
      el.hidden = true;
      return;
    }

    // Counting what the server sent, not inventing a severity for it.
    if (labelEl) {
      labelEl.textContent =
        list.length === 1
          ? "This analysis has 1 note"
          : `This analysis has ${list.length} notes`;
    }
    if (detailEl) detailEl.textContent = list.join(" ");
    el.open = false;
    el.hidden = false;
  }

  function render(data, processingTime) {
    // 1. Video Meta Header
    const titleEl = document.getElementById("video-title");
    if (titleEl) {
      titleEl.textContent = data.video && data.video.title ? data.video.title : "(Title Unavailable)";
    }

    // The episode banner shows the same three facts as before, but as separate
    // chips rather than one bullet-joined string, so each reads as its own fact
    // on the solid banner. Still textContent per chip: nothing is interpolated
    // into markup.
    const metaEl = document.getElementById("video-meta");
    if (metaEl) {
      while (metaEl.firstChild) metaEl.removeChild(metaEl.firstChild);

      const addChip = (text, extraClass) => {
        const chip = document.createElement("span");
        chip.className = extraClass ? `banner-chip ${extraClass}` : "banner-chip";
        chip.textContent = text;
        metaEl.appendChild(chip);
      };

      const video = data.video || {};
      if (video.channel_title) addChip(video.channel_title, "banner-chip-channel");
      if (typeof video.view_count === "number") {
        addChip(`${video.view_count.toLocaleString()} views`);
      }
      const commentCount = data.total_comments_collected;
      if (typeof commentCount === "number") {
        addChip(`${commentCount.toLocaleString()} comments`);
      }
    }

    // 2. Render KPIs & Breakdowns
    renderStatCards(data, processingTime);
    renderSentimentBars(data.sentiment || {});
    renderSpamBreakdown(data);
    renderInsights(data.insights);
    renderImportantComments(data.important_comments);
    renderWarnings(data.warnings);
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str == null ? "" : String(str);
    return div.innerHTML;
  }

  // The "Show all" button is wired here rather than in app.js: the collapsed
  // list is this module's state, and the button lives inside the card it builds.
  document.addEventListener("DOMContentLoaded", () => {
    const toggleEl = document.getElementById("important-comments-toggle");
    if (toggleEl) toggleEl.addEventListener("click", toggleImportantComments);
  });

  return { render, escapeHtml, sentimentBadgeClass, toggleImportantComments };
})();
