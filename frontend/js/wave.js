// The "podcast wave" on the Overview hero.
//
// One rounded bar per sentiment-timeline bucket: height from the bucket's real
// comment count, colour from its leading sentiment, and the busiest bucket of
// the episode in yellow. Clicking a bar opens the Timeline page, where the full
// chart lives.
//
// WHAT THIS IS NOT
//   It is not a second timeline implementation. It reads exactly the same
//   PodLensApi.getSentimentTimeline response js/timeline.js renders, at the
//   server's own default bucketing, and that read is cached by api.js -- so
//   opening Timeline afterwards costs no extra request, and this costs none if
//   Timeline was opened first.
//
// WHEN IT LOADS
//   After the Overview has painted. dashboard.js renders everything it already
//   has from the dashboard payload, then calls load() on the next frame, so the
//   timeline request never sits in front of first render.
//
// TWO MODES, NEVER CONFLATED (the same rule as js/timeline.js)
//   "timestamp"          bucket_start/bucket_end are SECONDS -> m:ss.
//   "estimated_relative" they are FRACTIONS of the transcript (0.0-1.0),
//                        derived from position in the text and not from any
//                        clock -> "x% in". No seconds appear anywhere in this
//                        mode: not in the readout, not in a bar's label.
//
// SECURITY: every value here is a number from the API, and all of it reaches
// the DOM through textContent. This module uses no HTML sink.
const PodLensWave = (() => {
  "use strict";

  const MODE_TIMESTAMP = "timestamp";

  // At most this many bars. Beyond it the bars are thinner than the gaps
  // between them and the shape stops being readable, so neighbouring buckets
  // are merged and their real counts added together.
  const MAX_BARS = 60;

  // A bucket with one comment must still be visible, so the shortest bar is a
  // percentage of the track rather than proportionally invisible.
  const MIN_BAR_PERCENT = 6;

  let videoId = null;
  let loaded = false;
  let inFlight = false;

  // --- Formatting ---------------------------------------------------------

  /** Seconds as m:ss. Only ever called in timestamp mode. */
  function formatMinutesSeconds(seconds) {
    const total = Math.max(0, Math.round(Number(seconds) || 0));
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
  }

  /** A 0-1 transcript fraction as a percentage. Never seconds. */
  function formatProgressPercent(fraction) {
    const pct = Math.round((Number(fraction) || 0) * 1000) / 10;
    return `${Number.isInteger(pct) ? pct : pct.toFixed(1)}%`;
  }

  /**
   * Where in the episode a bar sits, in the units of the given mode.
   *
   * Without real timestamps this says "x% in" and never a minute count: the
   * bounds are positions in the transcript text, so presenting them as a clock
   * would be an invention.
   */
  function positionLabel(bar, mode) {
    if (mode === MODE_TIMESTAMP) {
      return `${formatMinutesSeconds(bar.start)}-${formatMinutesSeconds(bar.end)}`;
    }
    return `${formatProgressPercent(bar.start)} in`;
  }

  function plural(count, one, many) {
    return `${count} ${count === 1 ? one : many}`;
  }

  // --- Bucketing ----------------------------------------------------------

  /**
   * Merge neighbouring buckets down to at most MAX_BARS bars.
   *
   * Counts are summed, never averaged or resampled: a merged bar's n is exactly
   * the number of comments in the buckets it covers, and its sentiment counts
   * are the sums of theirs. Bounds span from the first bucket's start to the
   * last one's end, so no stretch of the episode is dropped or double-counted.
   */
  function condense(buckets) {
    const groupSize = Math.max(1, Math.ceil(buckets.length / MAX_BARS));
    const bars = [];

    for (let i = 0; i < buckets.length; i += groupSize) {
      const group = buckets.slice(i, i + groupSize);
      const bar = {
        start: Number(group[0].bucket_start) || 0,
        end: Number(group[group.length - 1].bucket_end) || 0,
        n: 0,
        positive: 0,
        neutral: 0,
        negative: 0,
        // The index of the first bucket in the group, which is what the
        // Timeline page would scroll to.
        bucketIndex: group[0].bucket_index,
        merged: group.length,
      };
      group.forEach((bucket) => {
        const counts = bucket.counts || {};
        bar.n += Number(bucket.n_comments) || 0;
        bar.positive += Number(counts.positive) || 0;
        bar.neutral += Number(counts.neutral) || 0;
        bar.negative += Number(counts.negative) || 0;
      });
      bars.push(bar);
    }
    return { bars, groupSize };
  }

  /**
   * The sentiment a bar is painted with: whichever of the three has the most
   * comments in it. A tie goes to the calmer reading -- neutral over either
   * pole, and positive over negative -- rather than to whichever happens to be
   * compared first.
   */
  function leadingSentiment(bar) {
    if (bar.n === 0) return "none";
    const { positive, neutral, negative } = bar;
    const top = Math.max(positive, neutral, negative);
    if (top === 0) return "none";
    if (neutral === top) return "neutral";
    if (positive === top && positive >= negative) return "positive";
    if (negative === top) return "negative";
    return "neutral";
  }

  const SENTIMENT_WORD = {
    positive: "mostly positive",
    neutral: "mostly neutral",
    negative: "mostly negative",
    none: "no sentiment labels",
  };

  // --- DOM helpers --------------------------------------------------------

  function node(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = text;
    return el;
  }

  function clear(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function setReadout(text) {
    const readout = document.getElementById("wave-readout");
    if (readout) readout.textContent = text || "";
  }

  function setNote(text) {
    const note = document.getElementById("wave-note");
    if (note) note.textContent = text || "";
  }

  // --- Rendering ----------------------------------------------------------

  /**
   * The wave itself.
   *
   * Each bar is a real <button>, so it is in the tab order, operable with Enter
   * and Space, and announced with its own label -- no tabIndex, no key handling
   * and no ARIA of our own is needed for any of that. Hover and focus both
   * write the same sentence into the readout, which is how a touch device and a
   * screen reader get what a tooltip would otherwise keep from them.
   */
  function renderBars(body, timeline) {
    const mode = timeline.timeline_mode;
    const { bars, groupSize } = condense(timeline.buckets);

    const maxCount = bars.reduce((max, bar) => Math.max(max, bar.n), 0);
    // "The busiest moment" is only meaningful if anything was said at all.
    const peakIndex = maxCount > 0 ? bars.findIndex((bar) => bar.n === maxCount) : -1;

    const list = node("ul", "wave-bars");
    // A list of 60 buttons is noise to read through item by item; the readout
    // and the summary note carry the same information in prose.
    list.setAttribute("aria-label", "Comment volume through the episode");

    bars.forEach((bar, index) => {
      const item = node("li", "wave-bar-item");
      const button = node("button", "wave-bar");
      button.type = "button";

      const sentiment = leadingSentiment(bar);
      const isPeak = index === peakIndex;
      button.dataset.sentiment = sentiment;
      if (isPeak) button.dataset.peak = "true";

      const height =
        maxCount > 0
          ? MIN_BAR_PERCENT + (bar.n / maxCount) * (100 - MIN_BAR_PERCENT)
          : MIN_BAR_PERCENT;
      button.style.setProperty("--bar-height", `${height.toFixed(2)}%`);
      button.style.setProperty("--bar-index", String(index));

      // Every fact the colour carries is also in the label, in words.
      const where = positionLabel(bar, mode);
      const what =
        bar.n === 0
          ? "no comments"
          : `${plural(bar.n, "comment", "comments")}, ${SENTIMENT_WORD[sentiment]}`;
      const sentence = isPeak
        ? `${where}: ${what}. Busiest moment of the episode.`
        : `${where}: ${what}.`;

      button.setAttribute("aria-label", `${sentence} Open the timeline.`);
      // The native tooltip, for a mouse user who hovers and waits.
      button.title = sentence;

      const show = () => setReadout(sentence);
      button.addEventListener("mouseenter", show);
      button.addEventListener("focus", show);
      button.addEventListener("mouseleave", () => setReadout(""));
      button.addEventListener("blur", () => setReadout(""));
      button.addEventListener("click", openTimeline);

      item.appendChild(button);
      list.appendChild(item);
    });

    clear(body);
    body.appendChild(list);

    // Where along the episode the bars sit. Without it the shape has no
    // horizontal scale at all, and a reader cannot tell a spike at 3 minutes
    // from one at 50.
    body.appendChild(buildAxis(bars, mode));

    body.appendChild(buildLegend(peakIndex >= 0));

    // The one finding the chart is there to deliver, said in words. Both
    // numbers are the peak bar's own: its position and its real comment count,
    // never a rounded or representative figure.
    if (peakIndex < 0) {
      setNote("No comments were placed on a moment of this episode.");
    } else {
      const peak = bars[peakIndex];
      let note = `Busiest moment: ${startLabel(peak, mode)}, ${plural(
        peak.n,
        "comment",
        "comments"
      )}`;
      if (mode !== MODE_TIMESTAMP) {
        // Said plainly rather than hidden in a caption: these positions are not
        // times, and a reader must not take them for times.
        note += " (progress through the transcript, not real time)";
      }
      setNote(note);
    }
  }

  /**
   * A bar's start alone, in the units of the mode.
   *
   * The readout still names the whole range a bar covers; the note and the axis
   * name only where it begins, because "52:00-52:30, 12 comments" reads as a
   * duration rather than a moment.
   */
  function startLabel(bar, mode) {
    if (mode === MODE_TIMESTAMP) return formatMinutesSeconds(bar.start);
    return `${formatProgressPercent(bar.start)} in`;
  }

  // How many ticks the axis carries: start, three points between, and the end.
  const AXIS_TICKS = 5;

  /**
   * The time scale under the bars.
   *
   * Every tick is read off a real bar's own bounds -- the first tick is the
   * first bar's start and the last is the final bar's end -- so the labels
   * cannot drift away from the bars they sit under. aria-hidden: the bars
   * themselves already carry their position in their labels, and the note above
   * states the one that matters, so reading five bare timestamps adds nothing.
   */
  function buildAxis(bars, mode) {
    const axis = node("ul", "wave-axis");
    axis.setAttribute("aria-hidden", "true");

    const last = bars[bars.length - 1];
    for (let tick = 0; tick < AXIS_TICKS; tick += 1) {
      const atEnd = tick === AXIS_TICKS - 1;
      const index = Math.round((tick / (AXIS_TICKS - 1)) * (bars.length - 1));
      const point = atEnd ? { start: last.end } : { start: bars[index].start };
      axis.appendChild(node("li", null, startLabel(point, mode)));
    }
    return axis;
  }

  function buildLegend(hasPeak) {
    const legend = node("ul", "wave-legend");
    const entries = [
      ["positive", "Positive"],
      ["neutral", "Neutral"],
      ["negative", "Negative"],
    ];
    if (hasPeak) entries.push(["peak", "Busiest"]);

    entries.forEach(([key, label]) => {
      const item = document.createElement("li");
      const swatch = node("span", "wave-swatch");
      swatch.dataset.sentiment = key;
      swatch.setAttribute("aria-hidden", "true");
      item.appendChild(swatch);
      item.appendChild(node("span", null, label));
      legend.appendChild(item);
    });
    return legend;
  }

  function openTimeline() {
    if (typeof PodLensApp !== "undefined") PodLensApp.navigateTo("view-alignment");
  }

  /**
   * No wave is possible: there is no transcript, or its comments have never
   * been aligned to it.
   *
   * Rather than an empty chart, this shows the one thing that IS known without
   * any alignment -- the overall sentiment split, as a single bar -- and the
   * action that would produce the wave.
   */
  function renderFallback(body, sentiment, reason) {
    clear(body);

    const pos = Number(sentiment && sentiment.positive) || 0;
    const neu = Number(sentiment && sentiment.neutral) || 0;
    const neg = Number(sentiment && sentiment.negative) || 0;
    const total = pos + neu + neg;

    if (total > 0) {
      const bar = node("div", "wave-fallback-bar");
      bar.setAttribute("role", "img");
      bar.setAttribute(
        "aria-label",
        `Overall sentiment: ${pos} positive, ${neu} neutral, ${neg} negative ` +
          `out of ${total} scored comments.`
      );
      [
        ["positive", pos],
        ["neutral", neu],
        ["negative", neg],
      ].forEach(([key, count]) => {
        if (count <= 0) return;
        const seg = node("div", "wave-fallback-seg");
        seg.dataset.sentiment = key;
        seg.style.width = `${((count / total) * 100).toFixed(2)}%`;
        seg.title = `${plural(count, "comment", "comments")} ${key}`;
        bar.appendChild(seg);
      });
      body.appendChild(bar);
      body.appendChild(buildLegend(false));
    }

    body.appendChild(
      node(
        "p",
        "wave-fallback-text",
        reason ||
          "This episode's comments have not been matched to moments yet, so there is no per-moment view."
      )
    );

    const action = node("button", "hero-action", "Align comments");
    action.type = "button";
    action.addEventListener("click", openTimeline);
    body.appendChild(action);

    setNote("");
    setReadout("");
  }

  // --- Entry points -------------------------------------------------------

  /**
   * Load and draw the wave for one episode.
   *
   * `sentiment` is the dashboard's own sentiment block, used only for the
   * fallback bar; it is never mixed into the wave itself, which is built from
   * the timeline response alone.
   */
  async function load(nextVideoId, sentiment) {
    const body = document.getElementById("wave-body");
    if (!body || !nextVideoId) return;

    if (nextVideoId !== videoId) {
      videoId = nextVideoId;
      loaded = false;
    }
    // One episode is drawn once. navigateTo re-enters the Overview every time
    // the tab is chosen, and refetching on each visit would be pointless: the
    // timeline of a finished run does not change.
    if (loaded || inFlight) return;

    inFlight = true;
    try {
      const timeline = await PodLensApi.getSentimentTimeline(nextVideoId, {
        // Same as the Timeline page: the frontend never shows an unverified
        // timeline, which is what lets one currentness status describe both.
        verifyCurrentness: true,
      });

      // The episode was switched while this was in flight.
      if (videoId !== nextVideoId) return;

      if (!timeline || !timeline.timeline_available || !(timeline.buckets || []).length) {
        const reason =
          (timeline && (timeline.reasons || [])[0]) ||
          "This episode's comments have not been matched to moments yet, so there is no per-moment view.";
        // The reason codes are the Timeline page's own vocabulary; the strip
        // there translates them. Here the plain sentence is enough, so a raw
        // code is never shown.
        renderFallback(
          body,
          sentiment,
          reason.indexOf(" ") === -1 ? null : reason
        );
        loaded = true;
        return;
      }

      renderBars(body, timeline);
      loaded = true;
    } catch (err) {
      if (videoId !== nextVideoId) return;
      // A failed read must not leave the loading shimmer running forever, and
      // must not claim the episode has no aligned comments either.
      clear(body);
      body.appendChild(
        node(
          "p",
          "wave-fallback-text",
          `The per-moment view could not be loaded: ${err.message}`
        )
      );
      const retry = node("button", "hero-action", "Try again");
      retry.type = "button";
      retry.addEventListener("click", () => {
        loaded = false;
        load(nextVideoId, sentiment);
      });
      body.appendChild(retry);
      setNote("");
    } finally {
      inFlight = false;
    }
  }

  /** Drop the drawn wave; called when the open episode changes. */
  function reset() {
    videoId = null;
    loaded = false;
    setNote("");
    setReadout("");
  }

  return {
    load,
    reset,
    // Exported for the formatting checks, which run these under node.
    condense,
    leadingSentiment,
    positionLabel,
    startLabel,
    formatMinutesSeconds,
    formatProgressPercent,
  };
})();
