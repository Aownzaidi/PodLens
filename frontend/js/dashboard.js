// Renders the Overview page.
//
// Every number and every quote on this page comes from the dashboard payload.
// Nothing is estimated, rounded up for effect, or invented: where a figure is
// not available the UI says so rather than showing a zero that reads like a
// measurement.
//
// SECURITY: comment text, author names, channel names, topic labels and the
// LLM summary are all untrusted. Everything here reaches the DOM through
// textContent; escapeHtml stays exported because app.js, comments.js and
// report.js still use it for their own template strings.
const PodLensDashboard = (() => {
  function sentimentBadgeClass(label) {
    if (label === "positive") return "badge-positive";
    if (label === "negative") return "badge-negative";
    if (label === "neutral") return "badge-neutral";
    return "badge-neutral";
  }

  function node(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = text;
    return el;
  }

  function clear(el) {
    while (el && el.firstChild) el.removeChild(el.firstChild);
  }

  function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text == null ? "" : String(text);
  }

  function plural(count, one, many) {
    return `${count.toLocaleString()} ${count === 1 ? one : many}`;
  }

  /** The three sentiment counts and their total, from the payload alone. */
  function sentimentCounts(data) {
    const s = data.sentiment || {};
    const positive = Number(s.positive) || 0;
    const neutral = Number(s.neutral) || 0;
    const negative = Number(s.negative) || 0;
    const total =
      Number(s.total_analyzed) ||
      Number(data.total_comments_analyzed) ||
      positive + neutral + negative;
    return { positive, neutral, negative, total };
  }

  // ---------------------------------------------------------------------
  // 1. The hero headline
  //
  // Chosen by fixed rules from the real sentiment counts -- never by an LLM,
  // never by picking whichever adjective sounds best. The rules, in order:
  //
  //   no scored comments        -> state that, no claim at all
  //   fewer than MIN_CONFIDENT  -> an explicitly early, hedged reading
  //   positive >= 60%           -> it landed
  //   negative >= 40%           -> they pushed back
  //   neutral  >= 60%           -> they stayed measured
  //   |positive - negative| <10% -> they are split
  //   positive > negative       -> warm, with reservations
  //   otherwise                 -> more criticism than praise
  //
  // The supporting line under the headline always states the actual
  // percentages and the sample size, so the wording can never be the only
  // thing a reader has to go on.
  // ---------------------------------------------------------------------

  // Below this many scored comments the split is not a finding, so the
  // headline hedges explicitly instead of asserting a mood.
  const MIN_CONFIDENT = 20;

  function chooseHeadline(counts) {
    const { positive, neutral, negative, total } = counts;

    if (total === 0) {
      return {
        lead: "No comments were",
        mark: "scored",
        tail: "for this episode",
        cautious: true,
      };
    }

    const pos = positive / total;
    const neg = negative / total;
    const neu = neutral / total;

    if (total < MIN_CONFIDENT) {
      // Too few to characterise, so the headline reports the sample rather
      // than the mood, and the sub-line gives the split for what it is worth.
      return {
        lead: "An",
        mark: "early",
        tail: "read on a small audience",
        cautious: true,
      };
    }

    if (pos >= 0.6) {
      return { lead: "This episode", mark: "landed", tail: "" };
    }
    if (neg >= 0.4) {
      return { lead: "Listeners", mark: "pushed back", tail: "on this one" };
    }
    if (neu >= 0.6) {
      return { lead: "Listeners stayed", mark: "measured", tail: "" };
    }
    if (Math.abs(pos - neg) < 0.1) {
      return { lead: "Your audience is", mark: "split", tail: "on this one", cautious: true };
    }
    if (positive > negative) {
      return { lead: "Mostly", mark: "warm", tail: "with real reservations", cautious: true };
    }
    return { lead: "More", mark: "criticism", tail: "than praise" };
  }

  function pct(part, whole) {
    if (!whole) return "0%";
    return `${Math.round((part / whole) * 100)}%`;
  }

  function renderHero(data) {
    const counts = sentimentCounts(data);
    const video = data.video || {};

    // Channel.
    const channelEl = document.getElementById("hero-channel");
    if (channelEl) {
      if (video.channel_title) {
        channelEl.textContent = video.channel_title;
        channelEl.hidden = false;
      } else {
        channelEl.textContent = "";
        channelEl.hidden = true;
      }
    }

    // Headline, with exactly one highlighted word. Built as nodes, not markup:
    // the parts are our own strings, but the element is shared with untrusted
    // content elsewhere on the page and must not become an HTML sink.
    const headlineEl = document.getElementById("hero-headline");
    if (headlineEl) {
      const choice = chooseHeadline(counts);
      clear(headlineEl);
      if (choice.lead) headlineEl.appendChild(document.createTextNode(`${choice.lead} `));
      headlineEl.appendChild(node("span", "hero-mark", choice.mark));
      if (choice.tail) headlineEl.appendChild(document.createTextNode(` ${choice.tail}`));
    }

    // The supporting line: the real split, always.
    const subEl = document.getElementById("hero-sub");
    if (subEl) {
      if (counts.total === 0) {
        subEl.textContent =
          "No comment was given a sentiment label, so there is nothing to summarise yet.";
      } else {
        const caveat =
          counts.total < MIN_CONFIDENT
            ? ` That is a small sample, so treat the split as provisional.`
            : "";
        subEl.textContent =
          `${pct(counts.positive, counts.total)} positive, ` +
          `${pct(counts.neutral, counts.total)} neutral and ` +
          `${pct(counts.negative, counts.total)} negative ` +
          `across ${plural(counts.total, "scored comment", "scored comments")}.` +
          caveat;
      }
    }

    renderHeroBubble(data);
  }

  /** The floating bubble: one real comment, the highest-importance one. */
  function renderHeroBubble(data) {
    const bubble = document.getElementById("hero-bubble");
    if (!bubble) return;

    const list = Array.isArray(data.important_comments) ? data.important_comments : [];
    const top = list.find((c) => c && c.original_text);
    if (!top) {
      bubble.hidden = true;
      return;
    }

    setText("hero-bubble-quote", String(top.original_text));
    setText("hero-bubble-author", `@${authorHandle(top)}`);

    const likes = Number(top.like_count) || 0;
    const meta = [plural(likes, "like", "likes")];
    if (top.sentiment_label) meta.push(String(top.sentiment_label));
    setText("hero-bubble-meta", meta.join(" \u00b7 "));

    bubble.hidden = false;
  }

  function authorHandle(comment) {
    return comment.author_display_name
      ? comment.author_display_name.trim().replace(/^@+/, "")
      : "audience_member";
  }

  // ---------------------------------------------------------------------
  // 2. Tile one: the sentiment donut
  // ---------------------------------------------------------------------

  function renderSentimentTile(data) {
    const { positive, neutral, negative, total } = sentimentCounts(data);

    // The ring. Two angles divide the circle into three arcs, written as custom
    // properties so the fill is a CSS transition rather than a hand-rolled
    // animation loop. Both are derived from the same counts as the legend, so
    // the picture and the numbers cannot disagree.
    const donut = document.getElementById("sentiment-donut");
    if (donut) {
      const posDeg = total ? (positive / total) * 360 : 0;
      const neuDeg = total ? ((positive + neutral) / total) * 360 : 0;
      donut.style.setProperty("--pos-deg", `${posDeg.toFixed(2)}deg`);
      donut.style.setProperty("--neu-deg", `${neuDeg.toFixed(2)}deg`);
    }

    setText("stat-avg-sentiment", pct(positive, total));

    const legend = document.getElementById("sentiment-legend");
    if (legend) {
      clear(legend);
      [
        ["positive", "Positive", positive],
        ["neutral", "Neutral", neutral],
        ["negative", "Negative", negative],
      ].forEach(([key, label, count]) => {
        const li = document.createElement("li");
        const dot = node("span", "donut-dot");
        dot.dataset.sentiment = key;
        dot.setAttribute("aria-hidden", "true");
        li.appendChild(dot);
        li.appendChild(node("span", null, label));
        li.appendChild(
          node("span", "donut-legend-value", `${count.toLocaleString()} (${pct(count, total)})`)
        );
        legend.appendChild(li);
      });
    }

    // The ring's text alternative. Colour is not the only carrier: the legend
    // beside it already names and counts every slice, and this repeats the
    // whole thing as one sentence for a screen reader.
    setText(
      "sentiment-donut-alt",
      total === 0
        ? "No comments were given a sentiment label."
        : `Sentiment of ${plural(total, "scored comment", "scored comments")}: ` +
            `${positive.toLocaleString()} positive (${pct(positive, total)}), ` +
            `${neutral.toLocaleString()} neutral (${pct(neutral, total)}), ` +
            `${negative.toLocaleString()} negative (${pct(negative, total)}).`
    );

    setText(
      "sentiment-tile-note",
      total === 0
        ? "Nothing scored yet."
        : `Out of ${plural(total, "comment", "comments")} we could score.`
    );
  }

  // ---------------------------------------------------------------------
  // 3. Tile two: what the spam filter removed
  // ---------------------------------------------------------------------

  // One dot per comment, up to this many. Past it the dots stand for a fixed
  // number of comments each and the caption says so -- a 5,000-comment episode
  // must not paint 5,000 nodes.
  const MAX_DOTS = 180;

  function renderSpamTile(data) {
    const collected = Number(data.total_comments_collected) || 0;
    const spam = Number(data.spam_count) || 0;
    const clean = Math.max(0, collected - spam);

    setText("stat-total-comments", collected.toLocaleString());
    setText("stat-spam-count", spam.toLocaleString());

    const field = document.getElementById("spam-dot-field");
    if (field) {
      clear(field);

      // How many comments one dot stands for. Always a whole number, so the
      // dot counts below are exact multiples rather than a rounded picture.
      const perDot = collected > MAX_DOTS ? Math.ceil(collected / MAX_DOTS) : 1;
      const spamDots = Math.round(spam / perDot);
      const totalDots = Math.round(collected / perDot);

      for (let i = 0; i < totalDots; i += 1) {
        const dot = document.createElement("li");
        dot.dataset.kind = i < spamDots ? "spam" : "clean";
        field.appendChild(dot);
      }

      setText(
        "spam-tile-note",
        collected === 0
          ? "No comments were collected."
          : perDot === 1
            ? "One dot is one comment."
            : `One dot is about ${plural(perDot, "comment", "comments")}.`
      );
    }

    setText(
      "spam-dot-alt",
      collected === 0
        ? "No comments were collected, so nothing was filtered."
        : `${spam.toLocaleString()} of ${plural(collected, "comment", "comments")} ` +
            `were spam or bot comments (${pct(spam, collected)}); ` +
            `${clean.toLocaleString()} were kept for analysis.`
    );
  }

  // ---------------------------------------------------------------------
  // 4. Tile three: topics, and the ink tile: what they want next
  // ---------------------------------------------------------------------

  function renderTopicsTile(insights) {
    const pills = document.getElementById("discussion-themes");
    const themes =
      insights && Array.isArray(insights.discussion_themes) ? insights.discussion_themes : [];

    if (pills) {
      clear(pills);
      themes.forEach((theme) => {
        const li = document.createElement("li");
        // Untrusted: an LLM-written label derived from comment text.
        li.appendChild(node("span", "topic-pill", String(theme)));
        pills.appendChild(li);
      });
      if (!themes.length) {
        const li = document.createElement("li");
        li.appendChild(node("span", "tile-note", "No recurring themes were identified."));
        pills.appendChild(li);
      }
    }

    setText(
      "topics-tile-note",
      themes.length
        ? `${plural(themes.length, "theme", "themes")} came up repeatedly.`
        : ""
    );
  }

  let futureTopics = [];
  let futureTopicsExpanded = false;

  function renderNextTopicsTile(insights) {
    const tile = document.getElementById("next-topics-tile");
    if (!tile) return;

    futureTopics =
      insights && Array.isArray(insights.future_topics)
        ? insights.future_topics.filter((t) => t)
        : [];
    futureTopicsExpanded = false;

    if (!futureTopics.length) {
      // Nothing real to show, so the tile is absent rather than empty.
      tile.hidden = true;
      return;
    }

    tile.hidden = false;
    setText("next-topic-first", String(futureTopics[0]));
    setText(
      "next-topics-note",
      futureTopics.length === 1
        ? "One topic the comments asked for."
        : `${futureTopics.length} topics the comments asked for.`
    );
    paintFutureTopics();
  }

  function paintFutureTopics() {
    const list = document.getElementById("future-topics-list");
    const toggle = document.getElementById("next-topics-toggle");
    const rest = futureTopics.slice(1);

    if (list) {
      clear(list);
      rest.forEach((topic) => {
        list.appendChild(node("li", null, String(topic)));
      });
      list.hidden = !futureTopicsExpanded || !rest.length;
    }

    if (!toggle) return;
    if (!rest.length) {
      toggle.hidden = true;
      return;
    }
    toggle.hidden = false;
    toggle.setAttribute("aria-expanded", futureTopicsExpanded ? "true" : "false");
    // The real remainder, never a round number.
    toggle.textContent = futureTopicsExpanded
      ? "Hide the rest"
      : `Show ${rest.length} more`;
  }

  function toggleFutureTopics() {
    futureTopicsExpanded = !futureTopicsExpanded;
    paintFutureTopics();
  }

  // ---------------------------------------------------------------------
  // 5. Audience summary and top comments
  // ---------------------------------------------------------------------

  function renderSummary(insights) {
    const summaryEl = document.getElementById("audience-summary");
    if (!summaryEl) return;

    if (insights && insights.status === "available" && insights.audience_summary) {
      summaryEl.textContent = insights.audience_summary;
    } else {
      summaryEl.textContent =
        (insights && insights.error) ||
        "An audience summary is not available for this episode.";
    }
  }

  // Six is a full scan without scrolling the page; the rest are behind the
  // "Show all" button. Only the first render decides the collapsed count -- the
  // list itself is never truncated, so nothing is lost.
  const IMPORTANT_COMMENTS_COLLAPSED = 6;

  let importantComments = [];
  let importantExpanded = false;

  function importantCommentCard(c) {
    const card = node("div", "important-card");

    // The quote is not wrapped in typed-in quotation marks: comment text from
    // YouTube very often already opens and closes with its own, which gave
    // every other card a doubled "" at each end.
    const quote = node("p", "important-quote", c.original_text == null ? "" : String(c.original_text));
    card.appendChild(quote);

    const footer = node("div", "important-footer");
    footer.appendChild(node("span", "important-author", `@${authorHandle(c)}`));

    // "1 likes" read as a bug every time. The count itself is untouched.
    const likes = Number(c.like_count) || 0;
    footer.appendChild(node("span", null, plural(likes, "like", "likes")));

    if (c.sentiment_label) {
      const badge = node(
        "span",
        `terminal-badge ${sentimentBadgeClass(c.sentiment_label)}`,
        String(c.sentiment_label)
      );
      footer.appendChild(badge);
    }

    card.appendChild(footer);
    return card;
  }

  function paintImportantComments() {
    const gridEl = document.getElementById("important-comments-grid");
    const toggleEl = document.getElementById("important-comments-toggle");
    if (!gridEl) return;

    clear(gridEl);

    if (!importantComments.length) {
      const empty = node("p", "text-dim", "No high-importance comments detected.");
      empty.style.gridColumn = "1 / -1";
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

  // ---------------------------------------------------------------------
  // 6. About this analysis
  // ---------------------------------------------------------------------

  /**
   * The small print, in plain words.
   *
   * Only the duration measured for THIS analysis is ever shown. A dashboard
   * opened from My videos is rendered without one, so this prints a dash rather
   * than another episode's number.
   */
  function renderAbout(data, processingTime) {
    setText("stat-processing-time", processingTime ? `${processingTime} seconds` : "Not recorded");

    const collected = Number(data.total_comments_collected) || 0;
    const analyzed = Number(data.total_comments_analyzed) || 0;
    const parts = [];

    if (collected) {
      parts.push(
        `We collected ${plural(collected, "comment", "comments")} and read ` +
          `${analyzed.toLocaleString()} of them; the rest were filtered out as spam.`
      );
    }
    // Said in plain words rather than as a status code: the Timeline page is
    // where the detail lives.
    parts.push(
      "Comments are matched to moments of the episode on the Timeline page. " +
        "If that has not been run, the Overview still shows everything except " +
        "the per-moment view."
    );
    setText("about-sync-note", parts.join(" "));
  }

  /**
   * The run's limitations, as one short line plus the notes behind a
   * disclosure. Counts what the server sent; never invents a severity for it.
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

  // ---------------------------------------------------------------------
  // Entry point
  // ---------------------------------------------------------------------

  function render(data, processingTime) {
    const insights = data.insights;

    renderWarnings(data.warnings);
    renderHero(data);
    renderSentimentTile(data);
    renderSpamTile(data);
    renderTopicsTile(insights);
    renderNextTopicsTile(insights);
    renderSummary(insights);
    renderImportantComments(data.important_comments);
    renderAbout(data, processingTime);

    // The wave is the one thing on this page that needs a second request, so it
    // is asked for only after everything above is on screen. requestAnimationFrame
    // rather than a timeout: it runs after the browser has painted this frame.
    const videoId = data.video ? data.video.video_id : null;
    if (videoId && typeof PodLensWave !== "undefined") {
      const start = () => PodLensWave.load(videoId, data.sentiment);
      if (typeof window.requestAnimationFrame === "function") {
        window.requestAnimationFrame(() => window.requestAnimationFrame(start));
      } else {
        start();
      }
    }
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str == null ? "" : String(str);
    return div.innerHTML;
  }

  // Wired here rather than in app.js: both collapsed lists are this module's
  // state, and both buttons live inside the sections it builds.
  document.addEventListener("DOMContentLoaded", () => {
    const toggleEl = document.getElementById("important-comments-toggle");
    if (toggleEl) toggleEl.addEventListener("click", toggleImportantComments);

    const topicsToggle = document.getElementById("next-topics-toggle");
    if (topicsToggle) topicsToggle.addEventListener("click", toggleFutureTopics);
  });

  return {
    render,
    escapeHtml,
    sentimentBadgeClass,
    toggleImportantComments,
    toggleFutureTopics,
    // Exported for the headline-rule checks, which run under node.
    chooseHeadline,
  };
})();
