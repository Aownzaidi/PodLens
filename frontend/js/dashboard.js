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
  //   positive >= 60%           -> they loved it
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
      return { lead: "Listeners", mark: "loved", tail: "this episode" };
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

    renderHeroPlayer(video);
    renderHeroBubble(data);
  }

  /**
   * The episode itself, beside what its audience said.
   *
   * Built once per video id: re-running the dashboard render must not tear
   * out an iframe the reader is part-way through watching and start it over.
   * No autoplay -- this page is opened to read the analysis, and a podcast
   * that starts talking on arrival is a page the reader closes.
   */
  let playerVideoId = null;

  function renderHeroPlayer(video) {
    const mount = document.getElementById("hero-player");
    if (!mount) return;

    const videoId = video && video.video_id ? String(video.video_id) : "";
    // The id reaches an iframe src, so it is checked against YouTube's own
    // shape rather than trusted and encoded: anything else is not rendered.
    if (!/^[A-Za-z0-9_-]{11}$/.test(videoId)) {
      playerVideoId = null;
      clear(mount);
      mount.hidden = true;
      return;
    }

    mount.hidden = false;
    if (playerVideoId === videoId) return;
    playerVideoId = videoId;

    clear(mount);
    const frame = document.createElement("iframe");
    frame.className = "hero-player-frame";
    frame.src = `https://www.youtube-nocookie.com/embed/${videoId}?rel=0`;
    frame.title = video.title ? `${video.title} on YouTube` : "This episode on YouTube";
    frame.loading = "lazy";
    frame.allow = "accelerometer; clipboard-write; encrypted-media; picture-in-picture";
    frame.allowFullscreen = true;
    frame.setAttribute("referrerpolicy", "strict-origin-when-cross-origin");
    mount.appendChild(frame);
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
    makeHeroBubbleJumpToTopComments(bubble);
  }

  // The bubble is a shortcut to the section it was taken from. It is a figure,
  // not a button -- a button may not contain a blockquote -- so the role and
  // the key handling are added here, once, and the quote itself stays a quote.
  let heroJumpBound = false;

  function makeHeroBubbleJumpToTopComments(bubble) {
    if (heroJumpBound) return;
    heroJumpBound = true;

    bubble.setAttribute("role", "button");
    bubble.setAttribute("tabindex", "0");
    bubble.setAttribute("aria-label", "Read this and the other top comments");

    const jump = () => {
      const target = document.getElementById("important-comments-grid");
      if (!target) return;
      // The stylesheet gives the grid a scroll-margin-top clear of the two
      // sticky bars, so the heading is not left underneath them.
      target.scrollIntoView({
        behavior:
          typeof PodLensMotion !== "undefined" && PodLensMotion.prefersReducedMotion()
            ? "auto"
            : "smooth",
        block: "start",
      });
    };

    bubble.addEventListener("click", jump);
    bubble.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        jump();
      } else if (event.key === " " || event.key === "Spacebar") {
        // Space scrolls the page by default; the activation happens on keyup,
        // the way a real button behaves.
        event.preventDefault();
      }
    });
    bubble.addEventListener("keyup", (event) => {
      if (event.key === " " || event.key === "Spacebar") {
        event.preventDefault();
        jump();
      }
    });
  }

  function authorHandle(comment) {
    return comment.author_display_name
      ? comment.author_display_name.trim().replace(/^@+/, "")
      : "audience_member";
  }

  // ---------------------------------------------------------------------
  // 2. Tile one: the sentiment donut
  // ---------------------------------------------------------------------

  // The ring's three arcs, in degrees, plus the counts behind them. Written by
  // renderSentimentTile and read by the hover/tap/focus readout below, so the
  // highlight can never describe a slice the ring is not drawing.
  let donutSlices = [];
  // The resting centre text, restored the moment a slice is released.
  let donutRest = { value: "0%", label: "positive" };

  /** Paint the thicker arc and write that slice's own figures into the hole. */
  function showDonutSlice(slice) {
    const donut = document.getElementById("sentiment-donut");
    const focus = document.getElementById("sentiment-donut-focus");
    if (!donut || !focus) return;

    if (!slice) {
      donut.removeAttribute("data-active");
      setText("stat-avg-sentiment", donutRest.value);
      setText("donut-centre-label", donutRest.label);
      setText("donut-centre-count", "");
      return;
    }

    focus.style.setProperty("--focus-from", `${slice.from.toFixed(2)}deg`);
    focus.style.setProperty("--focus-to", `${slice.to.toFixed(2)}deg`);
    donut.setAttribute("data-active", slice.key);
    setText("stat-avg-sentiment", slice.share);
    setText("donut-centre-label", slice.label);
    setText("donut-centre-count", slice.countText);
  }

  // Bound once. Pointing at a slice of the ring does exactly what pointing at
  // its legend row does -- the ring is not a second, weaker control.
  //
  // The ring is a conic gradient, not three shaped elements, so the slice is
  // worked out from the pointer's angle about the centre using the SAME two
  // angles the gradient is drawn from. Keyboard users reach every slice
  // through the legend buttons, which are real buttons in the tab order.
  let donutPointerBound = false;

  function sliceAtPointer(donut, event) {
    const rect = donut.getBoundingClientRect();
    if (!rect.width) return null;

    const radius = rect.width / 2;
    const dx = event.clientX - (rect.left + radius);
    const dy = event.clientY - (rect.top + radius);
    const distance = Math.sqrt(dx * dx + dy * dy);

    // Only the ring band itself, so the hole in the middle is not a slice.
    if (distance > radius || distance < radius * 0.5) return null;

    // Clockwise from twelve o'clock, which is where a conic gradient starts.
    let deg = (Math.atan2(dx, -dy) * 180) / Math.PI;
    if (deg < 0) deg += 360;

    return donutSlices.find((s) => s.to > s.from && deg >= s.from && deg < s.to) || null;
  }

  function bindDonutPointer(donut) {
    if (!donut || donutPointerBound || typeof donut.addEventListener !== "function") return;
    donutPointerBound = true;

    const pick = (event) => showDonutSlice(sliceAtPointer(donut, event));
    donut.addEventListener("pointermove", pick);
    donut.addEventListener("pointerdown", pick);
    donut.addEventListener("pointerleave", () => showDonutSlice(null));

    // Touch leaves no "pointer left" event, so a tap anywhere else is what
    // releases the slice. Without this a tapped slice would stay picked.
    document.addEventListener("pointerdown", (event) => {
      if (donut.contains && donut.contains(event.target)) return;
      const legend = document.getElementById("sentiment-legend");
      if (legend && legend.contains && legend.contains(event.target)) return;
      showDonutSlice(null);
    });
  }

  function renderSentimentTile(data) {
    const { positive, neutral, negative, total } = sentimentCounts(data);

    // The ring. Two angles divide the circle into three arcs, written as custom
    // properties so the fill is a CSS transition rather than a hand-rolled
    // animation loop. Both are derived from the same counts as the legend, so
    // the picture and the numbers cannot disagree.
    const posDeg = total ? (positive / total) * 360 : 0;
    const neuDeg = total ? ((positive + neutral) / total) * 360 : 0;
    const donut = document.getElementById("sentiment-donut");
    if (donut) {
      donut.style.setProperty("--pos-deg", `${posDeg.toFixed(2)}deg`);
      donut.style.setProperty("--neu-deg", `${neuDeg.toFixed(2)}deg`);
      donut.removeAttribute("data-active");
    }

    donutRest = { value: pct(positive, total), label: "positive" };
    setText("stat-avg-sentiment", donutRest.value);
    setText("donut-centre-label", donutRest.label);
    setText("donut-centre-count", "");

    donutSlices = [
      { key: "positive", label: "Positive", count: positive, from: 0, to: posDeg },
      { key: "neutral", label: "Neutral", count: neutral, from: posDeg, to: neuDeg },
      { key: "negative", label: "Negative", count: negative, from: neuDeg, to: 360 },
    ].map((s) => ({
      ...s,
      share: pct(s.count, total),
      countText: plural(s.count, "comment", "comments"),
    }));

    const legend = document.getElementById("sentiment-legend");
    if (legend) {
      clear(legend);
      donutSlices.forEach((slice) => {
        const li = document.createElement("li");
        // A real button: hover, tap and Tab all reach the same readout, so the
        // slice detail is never behind a pointer-only interaction.
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "donut-legend-item";
        btn.dataset.sentiment = slice.key;

        const dot = node("span", "donut-dot");
        dot.dataset.sentiment = slice.key;
        dot.setAttribute("aria-hidden", "true");
        btn.appendChild(dot);
        btn.appendChild(node("span", "donut-legend-name", slice.label));
        btn.appendChild(
          node(
            "span",
            "donut-legend-value",
            `${slice.count.toLocaleString()} (${slice.share})`
          )
        );

        const show = () => showDonutSlice(slice);
        const hide = () => showDonutSlice(null);
        btn.addEventListener("mouseenter", show);
        btn.addEventListener("mouseleave", hide);
        btn.addEventListener("focus", show);
        btn.addEventListener("blur", hide);
        // Touch: a tap focuses the button, which is what shows the slice; the
        // click handler only keeps a second tap from being a no-op.
        btn.addEventListener("click", show);

        li.appendChild(btn);
        legend.appendChild(li);
      });
    }

    bindDonutPointer(donut);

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
  // must not paint 5,000 nodes. 250 covers a full 200-comment run one dot per
  // comment, which is the cap the Analyze slider offers.
  const MAX_DOTS = 250;

  function renderSpamTile(data) {
    const collected = Number(data.total_comments_collected) || 0;
    const spam = Number(data.spam_count) || 0;
    // Other-language comments are not spam, but they were not analysed either,
    // so counting them as "kept for analysis" would overstate it.
    const otherLanguage = Number(data.other_language_count) || 0;
    const clean = Math.max(0, collected - spam - otherLanguage);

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
            `${clean.toLocaleString()} were kept for analysis` +
            (otherLanguage
              ? `, and ${otherLanguage.toLocaleString()} were in another language.`
              : ".")
    );
  }

  // ---------------------------------------------------------------------
  // 4. Tile three: topics, and the ink tile: what they want next
  // ---------------------------------------------------------------------

  // Six pills fit the tile beside the donut and the dot field, and six is how
  // many themes most episodes have -- at four, the tile hid two and showed a
  // "Show 2 more" button for the sake of it. The rest are one click away; the
  // list itself is never truncated, so nothing is lost.
  const TOPICS_COLLAPSED = 6;

  let discussionThemes = [];
  let themesExpanded = false;

  function renderTopicsTile(insights) {
    discussionThemes =
      insights && Array.isArray(insights.discussion_themes)
        ? insights.discussion_themes.filter((t) => t)
        : [];
    themesExpanded = false;
    paintTopics();

    setText(
      "topics-tile-note",
      discussionThemes.length
        ? `${plural(discussionThemes.length, "theme", "themes")} came up repeatedly.`
        : ""
    );
  }

  function paintTopics() {
    const pills = document.getElementById("discussion-themes");
    const toggle = document.getElementById("topics-toggle");

    if (pills) {
      clear(pills);
      if (!discussionThemes.length) {
        const li = document.createElement("li");
        li.appendChild(node("span", "tile-note", "No recurring themes were identified."));
        pills.appendChild(li);
      } else {
        const shown = themesExpanded
          ? discussionThemes
          : discussionThemes.slice(0, TOPICS_COLLAPSED);
        shown.forEach((theme) => {
          const li = document.createElement("li");
          // Untrusted: an LLM-written label derived from comment text.
          li.appendChild(node("span", "topic-pill", String(theme)));
          pills.appendChild(li);
        });
      }
    }

    if (!toggle) return;
    const hiddenCount = discussionThemes.length - TOPICS_COLLAPSED;
    if (hiddenCount <= 0) {
      toggle.hidden = true;
      return;
    }
    toggle.hidden = false;
    toggle.setAttribute("aria-expanded", themesExpanded ? "true" : "false");
    // The real remainder, never a round number.
    toggle.textContent = themesExpanded ? "Show fewer" : `Show ${hiddenCount} more`;
  }

  function toggleTopics() {
    themesExpanded = !themesExpanded;
    paintTopics();
  }

  let futureTopics = [];

  function renderNextTopicsTile(insights) {
    const tile = document.getElementById("next-topics-tile");
    if (!tile) return;

    futureTopics =
      insights && Array.isArray(insights.future_topics)
        ? insights.future_topics.filter((t) => t)
        : [];

    if (!futureTopics.length) {
      // Nothing real to show, so the tile is absent rather than empty.
      tile.hidden = true;
      return;
    }

    tile.hidden = false;
    setText(
      "next-topics-note",
      futureTopics.length === 1
        ? "One topic the comments asked for."
        : `${futureTopics.length} topics the comments asked for.`
    );
    paintFutureTopics();
  }

  // Five card colours, cycled. The colour is decoration only -- the "Idea n"
  // label underneath carries the ordering.
  const IDEA_COLOURS = 5;

  /** Every suggested topic, numbered. Nothing hidden, so there is no button. */
  function paintFutureTopics() {
    const list = document.getElementById("future-topics-list");
    if (!list) return;
    clear(list);
    futureTopics.forEach((topic, index) => {
      const li = node("li", "idea-card");
      li.dataset.tone = String((index % IDEA_COLOURS) + 1);

      // Untrusted: an LLM-written topic derived from comment text.
      li.appendChild(node("p", "idea-text", String(topic)));

      const foot = node("div", "idea-foot");
      foot.appendChild(node("span", "idea-label", `Idea ${index + 1}`));
      // Decorative: the label beside it already names the card.
      const mic = node("span", "idea-mic");
      mic.setAttribute("aria-hidden", "true");
      foot.appendChild(mic);
      li.appendChild(foot);

      list.appendChild(li);
    });
  }

  // ---------------------------------------------------------------------
  // 5. Audience summary and top comments
  // ---------------------------------------------------------------------

  // At most this many bubbles: past four the section stops reading as a short
  // exchange and starts reading as a wall of blue and white.
  const SUMMARY_BUBBLES_MAX = 4;

  /**
   * Split the summary at sentence ends only.
   *
   * Not a word of the server's text is rewritten, trimmed of content, reordered
   * or added to: the string is cut after `.`, `!` or `?` and the pieces are
   * grouped back together with a single space, so concatenating the bubbles
   * gives the summary back. A summary of one sentence stays one bubble rather
   * than being broken somewhere it does not end.
   */
  function splitIntoBubbles(text) {
    const sentences = String(text)
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.trim())
      .filter(Boolean);

    if (sentences.length <= 1) return sentences.length ? sentences : [String(text)];
    if (sentences.length <= SUMMARY_BUBBLES_MAX) return sentences;

    // More than four sentences: spread them over four bubbles, the earlier
    // bubbles taking the extra one each when it does not divide evenly.
    const groups = [];
    const per = Math.floor(sentences.length / SUMMARY_BUBBLES_MAX);
    let extra = sentences.length % SUMMARY_BUBBLES_MAX;
    let at = 0;
    for (let i = 0; i < SUMMARY_BUBBLES_MAX; i += 1) {
      const take = per + (extra > 0 ? 1 : 0);
      if (extra > 0) extra -= 1;
      groups.push(sentences.slice(at, at + take).join(" "));
      at += take;
    }
    return groups.filter(Boolean);
  }

  function renderSummary(insights) {
    const summaryEl = document.getElementById("audience-summary");
    if (!summaryEl) return;

    clear(summaryEl);

    const available =
      insights && insights.status === "available" && insights.audience_summary;

    summaryEl.classList.remove("is-single");

    if (!available) {
      // No summary: the reason, as plain text. A chat layout for a single
      // apology would dress up an absence as a conversation.
      summaryEl.textContent =
        (insights && insights.error) ||
        "An audience summary is not available for this episode.";
      return;
    }

    // Untrusted LLM text; every bubble is filled with textContent.
    const parts = splitIntoBubbles(insights.audience_summary);

    // One sentence is not a conversation: a single left bubble leaves the whole
    // right half of the band empty. It is drawn as one full-width pull quote
    // instead. Two or more keep the alternating chat layout.
    summaryEl.classList.toggle("is-single", parts.length === 1);

    parts.forEach((part, index) => {
      const bubble = node("p", "audience-bubble", part);
      bubble.dataset.side = index % 2 === 0 ? "left" : "right";
      summaryEl.appendChild(bubble);
    });
  }

  // Six is a full scan without scrolling the page; the rest are behind the
  // "Show all" button. Only the first render decides the collapsed count -- the
  // list itself is never truncated, so nothing is lost.
  const IMPORTANT_COMMENTS_COLLAPSED = 6;

  let importantComments = [];
  let importantExpanded = false;

  // Cards awaiting a clamp measurement. Filled while the cards are built and
  // drained once, after the browser has laid them out: scrollHeight is
  // meaningless before that.
  let clampQueue = [];

  function revealClampedQuotes() {
    const pending = clampQueue;
    clampQueue = [];
    if (!pending.length) return;
    const measure = () => {
      pending.forEach(({ quote, more, slot }) => {
        // A one-pixel slack: sub-pixel line heights make an unclamped quote
        // measure a fraction taller than its own box.
        const cut = quote.scrollHeight - quote.clientHeight > 1;
        if (cut) {
          if (more.parentNode !== slot) slot.appendChild(more);
        } else if (more.parentNode === slot) {
          slot.removeChild(more);
        }
      });
    };
    if (typeof window.requestAnimationFrame === "function") {
      window.requestAnimationFrame(measure);
    } else {
      measure();
    }
  }

  /**
   * The one comment card used by Overview, the Comments page and the matched
   * comments on Timeline.
   *
   * Every page needs the same object -- a quote clamped to four lines, a
   * "See more" that appears only when the clamp actually cut something, and a
   * footer row -- and differs only in what sits above the quote and in the
   * footer. Those are passed in as nodes, so the three pages share this code
   * instead of each keeping a copy of the clamp measurement and the hover
   * contract that goes with it.
   *
   * `text` reaches the DOM through textContent; every caller passes untrusted
   * comment text.
   */
  function commentCard({ text, head, footer, extras } = {}) {
    const card = node("div", "important-card");

    if (head && head.length) {
      const headRow = node("div", "important-head");
      head.forEach((el) => el && headRow.appendChild(el));
      card.appendChild(headRow);
    }

    // The quote is not wrapped in typed-in quotation marks: comment text from
    // YouTube very often already opens and closes with its own, which gave
    // every other card a doubled "" at each end.
    const quote = node("p", "important-quote", text == null ? "" : String(text));
    card.appendChild(quote);

    // Long comments are clamped to four lines so one 900-word rant cannot set
    // the height of the whole row. The button is added only once the clamp has
    // actually cut something off -- measured on the real element, never guessed
    // from a character count, because wrapping depends on the column width and
    // the font that loaded.
    //
    // Opening a card grows the card itself: the grid aligns its items to the
    // top, so the cards beside it keep their height and only the rows below
    // this one move down.
    // The slot is always in the card and always the height of one button, so a
    // card whose quote fits is exactly as tall as one whose quote was cut. The
    // button is moved INTO the slot rather than hidden inside it: the global
    // `[hidden] { display: none !important }` rule beats any per-element
    // display, so an empty slot is the only way to hold the space reliably.
    const moreSlot = node("div", "important-more-slot");

    const more = node("button", "important-more", "See more");
    more.type = "button";
    more.setAttribute("aria-expanded", "false");
    more.addEventListener("click", () => {
      const expanded = card.classList.toggle("is-expanded");
      more.setAttribute("aria-expanded", expanded ? "true" : "false");
      more.textContent = expanded ? "See less" : "See more";
    });
    card.appendChild(moreSlot);
    clampQueue.push({ quote, more, slot: moreSlot });

    (extras || []).forEach((el) => el && card.appendChild(el));

    const footerRow = node("div", "important-footer");
    (footer || []).forEach((el) => el && footerRow.appendChild(el));
    card.appendChild(footerRow);
    return card;
  }

  /**
   * The sentiment pill every page draws the same way.
   *
   * `display` overrides the visible text without changing which colour the
   * label picks: the Overview writes "positive", the Comments page and the
   * Timeline write "POSITIVE", and both are the same badge underneath.
   */
  function sentimentBadgeNode(label, display) {
    const text = display != null ? String(display) : label ? String(label) : "";
    if (!text) return null;
    return node("span", `terminal-badge ${sentimentBadgeClass(label)}`, text);
  }

  function importantCommentCard(c) {
    const likes = Number(c.like_count) || 0;
    return commentCard({
      text: c.original_text,
      footer: [
        node("span", "important-author", `@${authorHandle(c)}`),
        // "1 likes" read as a bug every time. The count itself is untouched.
        node("span", null, plural(likes, "like", "likes")),
        c.sentiment_label ? sentimentBadgeNode(c.sentiment_label) : null,
      ],
    });
  }

  function paintImportantComments() {
    const gridEl = document.getElementById("important-comments-grid");
    const toggleEl = document.getElementById("important-comments-toggle");
    if (!gridEl) return;

    clear(gridEl);

    clampQueue = [];

    if (!importantComments.length) {
      gridEl.appendChild(node("p", "text-dim", "No high-importance comments detected."));
      if (toggleEl) toggleEl.hidden = true;
      return;
    }

    const shown = importantExpanded
      ? importantComments
      : importantComments.slice(0, IMPORTANT_COMMENTS_COLLAPSED);
    shown.forEach((c) => gridEl.appendChild(importantCommentCard(c)));
    revealClampedQuotes();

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

    const topicsToggle = document.getElementById("topics-toggle");
    if (topicsToggle) topicsToggle.addEventListener("click", toggleTopics);
  });

  return {
    render,
    escapeHtml,
    sentimentBadgeClass,
    // Shared with comments.js and matches.js, so all three pages draw the one
    // comment card rather than three that drift apart.
    commentCard,
    sentimentBadgeNode,
    revealClampedQuotes,
    node,
    clear,
    toggleImportantComments,
    toggleTopics,
    // Exported for the headline-rule checks, which run under node.
    chooseHeadline,
  };
})();
