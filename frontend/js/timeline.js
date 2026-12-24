// Audience sentiment timeline chart for the Module A alignment view
// (Frontend Stage F4). Hand-rolled SVG -- no chart library, nothing installed.
//
// SECURITY: bucket counts, warnings and parameter values all come from the API
// and are untrusted. Every piece of text is written with textContent, and SVG
// elements are built with createElementNS. This module must never use innerHTML;
// a contract test fails if an HTML sink appears here.
//
// TWO MODES, NEVER CONFLATED
//   "timestamp"          bucket_start/bucket_end are SECONDS. Axis: "Time (minutes)",
//                        ticks as m:ss.
//   "estimated_relative" bucket_start/bucket_end are FRACTIONS of the transcript
//                        (0.0-1.0), derived from position in the text, not from
//                        any clock. Axis: "Episode progress (%)", and no seconds
//                        appear anywhere -- not on the axis, not in a tooltip,
//                        not in the table. Bars are hatched so the difference is
//                        visible at a glance, not only readable in the caption.
const PodLensTimeline = (() => {
  const SVG_NS = "http://www.w3.org/2000/svg";

  const MODE_TIMESTAMP = "timestamp";
  const MODE_ESTIMATED = "estimated_relative";

  // Fixed stack order, bottom to top, matching the legend. Never reordered, so a
  // reader can compare two charts by shape alone.
  const SERIES = [
    { key: "positive", label: "Positive", className: "tl-bar-positive" },
    { key: "neutral", label: "Neutral", className: "tl-bar-neutral" },
    { key: "negative", label: "Negative", className: "tl-bar-negative" },
    // counts.positive + neutral + negative == n_scored, and + unlabeled ==
    // n_comments. Unlabeled is stacked on top so the bar height always equals
    // n_comments; it joins the legend only when some bucket actually has one.
    { key: "unlabeled", label: "No sentiment label", className: "tl-bar-unlabeled" },
  ];

  const BUCKET_SECONDS_CHOICES = [30, 60, 120, 300];
  const BUCKET_COUNT_CHOICES = [10, 20, 40];
  const MIN_SAMPLE_CHOICES = [1, 3, 5];

  // Server defaults, so a first load reproduces the Stage 4 reference data.
  const DEFAULTS = { bucketSeconds: 60, bucketCount: 20, minSample: 3 };

  // The chart is the page's main attraction, so it is drawn tall: 260 made a
  // 20-bucket episode a strip. Every coordinate below is derived from these,
  // so the taller plot needs no other change.
  const PLOT = { width: 960, height: 360, left: 52, right: 18, top: 30, bottom: 52 };

  // --- State --------------------------------------------------------------
  let videoId = null;
  let timeline = null;
  let lastOverview = null;
  let selectedBucketIndex = null;
  let selectedSegmentIds = [];
  let selectedRangeLabel = null;
  let showTable = false;
  let loading = false;
  let controls = {
    bucketSeconds: DEFAULTS.bucketSeconds,
    bucketCount: DEFAULTS.bucketCount,
    minSample: DEFAULTS.minSample,
  };

  // --- Pure formatting ----------------------------------------------------

  /** Seconds as m:ss. Only ever called in timestamp mode. */
  function formatMinutesSeconds(seconds) {
    const total = Math.max(0, Math.round(Number(seconds) || 0));
    const minutes = Math.floor(total / 60);
    const rest = total % 60;
    return `${minutes}:${String(rest).padStart(2, "0")}`;
  }

  /** A 0-1 transcript fraction as a percentage. Never seconds.
   *
   *  Rounded to one decimal before the integer test: bucket bounds arrive as
   *  floating-point thirds and the like, so 0.7000000000000001 must read "70%",
   *  not "70.0%" or "70.00000000000001%".
   */
  function formatProgressPercent(fraction) {
    const pct = Math.round((Number(fraction) || 0) * 1000) / 10;
    return `${Number.isInteger(pct) ? pct : pct.toFixed(1)}%`;
  }

  /** Axis tick text for a bucket's start, in the units of the given mode. */
  function formatBucketStart(bucket, mode) {
    return mode === MODE_TIMESTAMP
      ? formatMinutesSeconds(bucket.bucket_start)
      : formatProgressPercent(bucket.bucket_start);
  }

  /** Human range for a bucket, in the units of the given mode. */
  function formatBucketRange(bucket, mode) {
    if (mode === MODE_TIMESTAMP) {
      return `${formatMinutesSeconds(bucket.bucket_start)}–${formatMinutesSeconds(
        bucket.bucket_end
      )}`;
    }
    return `${formatProgressPercent(bucket.bucket_start)}–${formatProgressPercent(
      bucket.bucket_end
    )} of the episode`;
  }

  /** Signed net sentiment, -1..+1, with an explicit sign and a minus glyph. */
  function formatNetSentiment(value) {
    if (value === null || value === undefined) return "";
    const n = Number(value);
    if (!Number.isFinite(n)) return "";
    if (n > 0) return `+${n.toFixed(2)}`;
    if (n < 0) return `−${Math.abs(n).toFixed(2)}`;
    return "0.00";
  }

  /** Tooltip / table text for one bucket. Raw counts always; percentages only
   *  when the bucket is not low-sample. */
  function describeBucket(bucket, mode, minSample) {
    const c = bucket.counts || {};
    const m = bucket.metrics || {};
    const lines = [
      formatBucketRange(bucket, mode),
      `${bucket.n_comments} comment${bucket.n_comments === 1 ? "" : "s"}`,
      `positive ${c.positive || 0} · neutral ${c.neutral || 0} · negative ${c.negative || 0}`,
    ];
    if (c.unlabeled) lines.push(`no sentiment label: ${c.unlabeled}`);
    if (m.low_sample) {
      lines.push(`Percentages hidden: fewer than ${minSample} comments`);
    } else {
      lines.push(
        `positive ${Number(m.percent_positive).toFixed(1)}% · ` +
          `neutral ${Number(m.percent_neutral).toFixed(1)}% · ` +
          `negative ${Number(m.percent_negative).toFixed(1)}%`
      );
      lines.push(`net sentiment ${formatNetSentiment(m.net_sentiment)}`);
    }
    if (bucket.reply_count) lines.push(`replies: ${bucket.reply_count}`);
    if (bucket.like_sum) lines.push(`likes: ${bucket.like_sum}`);
    return lines.join("\n");
  }

  // --- DOM / SVG helpers --------------------------------------------------

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined && text !== null) element.textContent = String(text);
    return element;
  }

  function svgNode(tag, attributes) {
    const element = document.createElementNS(SVG_NS, tag);
    Object.entries(attributes || {}).forEach(([name, value]) => {
      if (value !== null && value !== undefined) element.setAttribute(name, String(value));
    });
    return element;
  }

  function svgText(x, y, className, text, extra) {
    const element = svgNode("text", Object.assign({ x: x, y: y, class: className }, extra || {}));
    element.textContent = String(text);
    return element;
  }

  function clear(container) {
    while (container.firstChild) container.removeChild(container.firstChild);
  }

  // --- Chart --------------------------------------------------------------

  function hatchPattern() {
    // Estimated mode only: a diagonal hatch over every bar, so "this is not real
    // time" is visible without reading the caption.
    const defs = svgNode("defs");
    const pattern = svgNode("pattern", {
      id: "tl-hatch",
      width: 8,
      height: 8,
      patternUnits: "userSpaceOnUse",
      patternTransform: "rotate(45)",
    });
    pattern.appendChild(
      svgNode("line", { x1: 0, y1: 0, x2: 0, y2: 6, class: "tl-hatch-line" })
    );
    defs.appendChild(pattern);
    return defs;
  }

  /** The one line under the chart that every bucket writes into. */
  function setChartReadout(text) {
    const el = document.getElementById("tl-readout");
    if (el) el.textContent = text || "";
  }

  function buildChart(data) {
    const mode = data.timeline_mode;
    const buckets = data.buckets || [];
    const maxCount = Math.max(1, ...buckets.map((b) => Number(b.n_comments) || 0));
    const plotWidth = PLOT.width - PLOT.left - PLOT.right;
    const plotHeight = PLOT.height - PLOT.top - PLOT.bottom;
    const slot = plotWidth / buckets.length;
    const barWidth = Math.max(2, slot * 0.72);

    const svg = svgNode("svg", {
      class: "tl-svg",
      viewBox: `0 0 ${PLOT.width} ${PLOT.height}`,
      preserveAspectRatio: "xMidYMid meet",
      role: "img",
      "aria-label":
        `Stacked bar chart of audience sentiment across ${buckets.length} buckets, ` +
        (mode === MODE_TIMESTAMP
          ? "by time in minutes."
          : "by estimated episode progress in percent."),
    });
    const defs = mode !== MODE_TIMESTAMP ? hatchPattern() : svgNode("defs");
    svg.appendChild(defs);

    // Y gridlines and labels (comment counts).
    const ticks = yTicks(maxCount);
    ticks.forEach((value) => {
      const y = PLOT.top + plotHeight - (value / maxCount) * plotHeight;
      svg.appendChild(
        svgNode("line", {
          x1: PLOT.left,
          y1: y,
          x2: PLOT.width - PLOT.right,
          y2: y,
          class: "tl-grid",
        })
      );
      svg.appendChild(
        svgText(PLOT.left - 8, y + 4, "tl-axis-label tl-axis-y", value, { "text-anchor": "end" })
      );
    });

    // Bars.
    buckets.forEach((bucket, index) => {
      const x = PLOT.left + index * slot + (slot - barWidth) / 2;
      const lowSample = !!(bucket.metrics && bucket.metrics.low_sample);
      const group = svgNode("g", {
        class:
          "tl-bucket" +
          (lowSample ? " tl-low-sample" : "") +
          (selectedBucketIndex === bucket.bucket_index ? " tl-selected" : ""),
        tabindex: "0",
        role: "button",
        "aria-label": describeBucket(bucket, mode, data.min_sample).replace(/\n/g, ". "),
      });

      // Hover, tap and keyboard focus all write the same sentence into the one
      // readout under the chart, so the bucket's time and counts are reachable
      // without a tooltip a touch device or a screen reader cannot open.
      const summary = describeBucket(bucket, mode, data.min_sample).replace(/\n/g, " · ");
      const showThis = () => setChartReadout(summary);
      group.addEventListener("mouseenter", showThis);
      group.addEventListener("focus", showThis);
      group.addEventListener("mouseleave", () => setChartReadout(""));
      group.addEventListener("blur", () => setChartReadout(""));
      group.addEventListener("pointerdown", showThis);

      // A full-slot transparent hit area, so narrow/empty bars stay clickable.
      group.appendChild(
        svgNode("rect", {
          x: PLOT.left + index * slot + 2,
          y: PLOT.top,
          width: Math.max(4, slot - 4),
          height: plotHeight,
          rx: 6,
          class: "tl-hit",
        })
      );

      let cursor = PLOT.top + plotHeight;
      const barGroup = svgNode("g", { class: "tl-bar-stack" });
      SERIES.forEach((series) => {
        const count = Number((bucket.counts || {})[series.key] || 0);
        if (count <= 0) return;
        const height = (count / maxCount) * plotHeight;
        cursor -= height;
        barGroup.appendChild(
          svgNode("rect", {
            x: x,
            y: cursor,
            width: barWidth,
            height: height,
            class: `tl-bar ${series.className}`,
          })
        );
        if (mode !== MODE_TIMESTAMP) {
          barGroup.appendChild(
            svgNode("rect", {
              x: x,
              y: cursor,
              width: barWidth,
              height: height,
              class: "tl-bar-hatch",
              fill: "url(#tl-hatch)",
            })
          );
        }
      });

      const totalBarHeight = PLOT.top + plotHeight - cursor;
      if (totalBarHeight > 0) {
        const clipId = `tl-bar-clip-${index}`;
        const clipPath = svgNode("clipPath", { id: clipId });
        clipPath.appendChild(
          svgNode("rect", {
            x: x,
            y: cursor,
            width: barWidth,
            height: totalBarHeight + 4,
            rx: 4,
            ry: 4,
          })
        );
        defs.appendChild(clipPath);
        barGroup.setAttribute("clip-path", `url(#${clipId})`);
      }
      group.appendChild(barGroup);

      // Low-sample marker: an outline plus a dot above the bar, so the state is
      // not conveyed by opacity alone.
      if (lowSample && bucket.n_comments > 0) {
        group.appendChild(
          svgNode("rect", {
            x: x,
            y: cursor,
            width: barWidth,
            height: PLOT.top + plotHeight - cursor,
            rx: 4,
            class: "tl-low-outline",
          })
        );
        group.appendChild(
          svgText(x + barWidth / 2, cursor - 5, "tl-low-marker", "·", {
            "text-anchor": "middle",
          })
        );
      } else if (bucket.metrics && bucket.metrics.net_sentiment !== null && bucket.n_comments > 0) {
        // Net sentiment above unmasked bars only.
        const netVal = Number(bucket.metrics.net_sentiment);
        const netTone = netVal > 0.05 ? " tl-net-pos" : netVal < -0.05 ? " tl-net-neg" : " tl-net-neu";
        group.appendChild(
          svgText(
            x + barWidth / 2,
            cursor - 7,
            "tl-net-label" + netTone,
            formatNetSentiment(bucket.metrics.net_sentiment),
            { "text-anchor": "middle" }
          )
        );
      }

      // Native SVG tooltip: no custom overlay to position or dismiss.
      const title = svgNode("title");
      title.textContent = describeBucket(bucket, mode, data.min_sample);
      group.appendChild(title);

      const select = () => selectBucket(bucket);
      group.addEventListener("click", select);
      group.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          select();
        }
      });
      svg.appendChild(group);
    });

    // X axis line, ticks and title.
    const baseline = PLOT.top + plotHeight;
    svg.appendChild(
      svgNode("line", {
        x1: PLOT.left,
        y1: baseline,
        x2: PLOT.width - PLOT.right,
        y2: baseline,
        class: "tl-axis",
      })
    );
    const every = Math.max(1, Math.ceil(buckets.length / 12));
    buckets.forEach((bucket, index) => {
      if (index % every !== 0) return;
      svg.appendChild(
        svgText(
          PLOT.left + index * slot + slot / 2,
          baseline + 16,
          "tl-axis-label",
          formatBucketStart(bucket, mode),
          { "text-anchor": "middle" }
        )
      );
    });
    svg.appendChild(
      svgText(
        PLOT.left + plotWidth / 2,
        PLOT.height - 6,
        "tl-axis-title",
        mode === MODE_TIMESTAMP ? "Time (minutes)" : "Episode progress (%)",
        { "text-anchor": "middle" }
      )
    );
    svg.appendChild(
      svgText(12, PLOT.top - 10, "tl-axis-title", "Comments", { "text-anchor": "start" })
    );
    return svg;
  }

  function yTicks(maxCount) {
    const step = Math.max(1, Math.ceil(maxCount / 4));
    const out = [];
    for (let value = 0; value <= maxCount; value += step) out.push(value);
    if (out[out.length - 1] !== maxCount) out.push(maxCount);
    return out;
  }

  function buildLegend(data) {
    const legend = node("div", "tl-legend");
    const anyUnlabeled = (data.buckets || []).some((b) => (b.counts || {}).unlabeled > 0);
    SERIES.forEach((series) => {
      if (series.key === "unlabeled" && !anyUnlabeled) return;
      const item = node("span", "tl-legend-item");
      item.appendChild(node("span", `tl-swatch ${series.className}`));
      item.appendChild(node("span", "tl-legend-label", series.label));
      legend.appendChild(item);
    });
    const low = node("span", "tl-legend-item");
    low.appendChild(node("span", "tl-swatch tl-swatch-low"));
    low.appendChild(
      node("span", "tl-legend-label", `Fewer than ${data.min_sample} comments (percentages hidden)`)
    );
    legend.appendChild(low);
    return legend;
  }

  // --- Table view ---------------------------------------------------------

  function buildTable(data) {
    const mode = data.timeline_mode;
    const wrap = node("div", "tl-table-wrap");
    const table = node("table", "terminal-table tl-table");

    const caption = node(
      "caption",
      "tl-table-caption",
      mode === MODE_TIMESTAMP
        ? "Audience sentiment by time in the episode"
        : "Audience sentiment by estimated episode progress (not real time)"
    );
    table.appendChild(caption);

    const headings = [
      mode === MODE_TIMESTAMP ? "Time" : "Episode progress",
      "Comments",
      "Positive",
      "Neutral",
      "Negative",
      "Net sentiment",
    ];
    const thead = node("thead");
    const headRow = node("tr");
    headings.forEach((text) => {
      const th = node("th", null, text);
      th.setAttribute("scope", "col");
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = node("tbody");
    (data.buckets || []).forEach((bucket) => {
      const counts = bucket.counts || {};
      const metrics = bucket.metrics || {};
      const row = node("tr", metrics.low_sample ? "tl-row-low" : null);
      const th = node("th", null, formatBucketRange(bucket, mode));
      th.setAttribute("scope", "row");
      row.appendChild(th);
      row.appendChild(node("td", null, bucket.n_comments));
      row.appendChild(node("td", null, counts.positive || 0));
      row.appendChild(node("td", null, counts.neutral || 0));
      row.appendChild(node("td", null, counts.negative || 0));
      row.appendChild(
        node(
          "td",
          null,
          metrics.low_sample
            ? `hidden (fewer than ${data.min_sample})`
            : formatNetSentiment(metrics.net_sentiment)
        )
      );
      tbody.appendChild(row);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    return wrap;
  }

  // --- Controls -----------------------------------------------------------

  function buildControls(data, onChange) {
    const row = node("div", "tl-controls");
    const mode = data.timeline_mode;

    // Only the control that applies to the current mode is offered. The server
    // would accept the other one and echo it under parameters.ignored, but
    // offering a knob that does nothing is worse than not offering it.
    if (mode === MODE_TIMESTAMP) {
      row.appendChild(
        buildSelect("Bucket width", "tl-bucket-seconds", BUCKET_SECONDS_CHOICES, controls.bucketSeconds, (value) => {
          controls.bucketSeconds = value;
          onChange();
        }, (value) => `${value} s`)
      );
    } else {
      row.appendChild(
        buildSelect("Buckets", "tl-bucket-count", BUCKET_COUNT_CHOICES, controls.bucketCount, (value) => {
          controls.bucketCount = value;
          onChange();
        })
      );
    }
    row.appendChild(
      buildSelect("Min sample", "tl-min-sample", MIN_SAMPLE_CHOICES, controls.minSample, (value) => {
        controls.minSample = value;
        onChange();
      })
    );

    const toggle = node(
      "button",
      "cyber-btn-secondary tl-table-toggle",
      showTable ? "Show as chart" : "Show as table"
    );
    toggle.type = "button";
    toggle.id = "timeline-table-toggle";
    toggle.setAttribute("aria-pressed", showTable ? "true" : "false");
    toggle.addEventListener("click", () => {
      showTable = !showTable;
      draw();
    });
    row.appendChild(toggle);
    return row;
  }

  function buildSelect(label, id, choices, current, onPick, formatChoice) {
    const wrap = node("label", "tl-control");
    wrap.appendChild(node("span", "tl-control-label", label));
    const select = document.createElement("select");
    select.className = "tl-select";
    select.id = id;
    choices.forEach((value) => {
      const option = document.createElement("option");
      option.value = String(value);
      option.textContent = formatChoice ? formatChoice(value) : String(value);
      if (value === current) option.selected = true;
      select.appendChild(option);
    });
    select.addEventListener("change", () => onPick(Number(select.value)));
    wrap.appendChild(select);
    return wrap;
  }

  // --- Selection ----------------------------------------------------------

  function selectBucket(bucket) {
    const already = selectedBucketIndex === bucket.bucket_index;
    selectedBucketIndex = already ? null : bucket.bucket_index;
    selectedSegmentIds = already ? [] : (bucket.segment_ids || []).slice();
    selectedRangeLabel = already
      ? null
      : formatBucketRange(bucket, timeline ? timeline.timeline_mode : null);
    draw();
    notifySelection();
  }

  /** Clear the selection from outside, e.g. the F5 "clear filter" control. */
  function clearSelection() {
    if (selectedBucketIndex === null) return;
    selectedBucketIndex = null;
    selectedSegmentIds = [];
    selectedRangeLabel = null;
    draw();
    notifySelection();
  }

  function notifySelection() {
    // F5 filters the transcript spine to the selected bucket's segments.
    if (typeof PodLensMatches !== "undefined") {
      PodLensMatches.onTimelineSelectionChanged();
    }
  }

  /** F5 reads this to filter matched comments to the clicked bucket. */
  function getSelection() {
    return {
      videoId: videoId,
      bucketIndex: selectedBucketIndex,
      segmentIds: selectedSegmentIds.slice(),
      rangeLabel: selectedRangeLabel,
    };
  }

  // --- Rendering ----------------------------------------------------------

  function draw() {
    const container = document.getElementById("alignment-timeline");
    if (!container) return;
    clear(container);

    if (loading) {
      container.appendChild(node("div", "tl-panel", "Loading the sentiment timeline…"));
      return;
    }
    if (!timeline) return;

    // Everything this module has to say that is a setting rather than a
    // finding. Cleared first, so a redraw replaces it instead of stacking.
    const technical = document.getElementById("tl-technical");
    if (technical) clear(technical);

    const panel = node("div", "tl-panel");
    const head = node("div", "tl-head");
    head.appendChild(node("span", "tl-title", "Audience sentiment timeline"));
    panel.appendChild(head);

    // The raw mode name is machinery; the estimated-mode caption below says
    // the same thing in words where it changes how the chart is read.
    if (technical) {
      technical.appendChild(
        node(
          "p",
          "technical-line",
          timeline.timeline_mode === MODE_TIMESTAMP
            ? "Timeline mode: timestamp"
            : "Timeline mode: estimated_relative"
        )
      );
    }

    // The timeline is always requested with verify_currentness=true, so its
    // status should match the overview's. Only a difference is worth words.
    if (timeline._currentnessNote) {
      panel.appendChild(node("p", "tl-currentness-note", timeline._currentnessNote));
    }

    if (!timeline.timeline_available) {
      const empty = node("div", "tl-empty");
      empty.appendChild(
        node(
          "p",
          "tl-empty-title",
          "No sentiment timeline for this podcast yet."
        )
      );
      empty.appendChild(
        node(
          "p",
          "tl-empty-desc",
          "A timeline is built from a completed comment alignment run. Align the comments first."
        )
      );
      (timeline.reasons || []).forEach((reason) => {
        empty.appendChild(node("p", "tl-empty-reason", PodLensCurrentness.reasonText(String(reason))));
      });
      panel.appendChild(empty);
      container.appendChild(panel);
      return; // no chart element at all
    }

    panel.appendChild(buildControls(timeline, reload));

    if (timeline.timeline_mode !== MODE_TIMESTAMP) {
      panel.appendChild(
        node(
          "p",
          "tl-estimated-caption",
          "Estimated from transcript position, not real time"
        )
      );
    }

    panel.appendChild(showTable ? buildTable(timeline) : buildChart(timeline));

    if (!showTable) {
      // Written by whichever bucket is hovered, tapped or focused. Empty at
      // rest, so the placeholder in the stylesheet shows instead.
      const readout = node("p", "tl-readout");
      readout.id = "tl-readout";
      readout.setAttribute("role", "status");
      readout.dataset.placeholder = "Point at a bar to see that moment.";
      panel.appendChild(readout);
    }

    panel.appendChild(buildLegend(timeline));

    // parameters.warnings: widened, clamped or ignored knobs.
    const chips = (timeline.parameters && timeline.parameters.warnings) || [];
    if (chips.length) {
      const wrap = node("div", "tl-chips");
      chips.forEach((text) => wrap.appendChild(node("span", "tl-chip", String(text))));
      panel.appendChild(wrap);
    }

    const applied = (timeline.parameters && timeline.parameters.applied) || {};
    const appliedText = Object.entries(applied)
      .map(([key, value]) => `${key}=${value}`)
      .join(" · ");
    // Threshold and window settings belong with the other machinery, not
    // between the chart and the moments people actually read.
    if (appliedText && technical) {
      technical.appendChild(node("p", "technical-line", `Applied: ${appliedText}`));
    }

    if (selectedBucketIndex !== null) {
      const bucket = (timeline.buckets || []).find(
        (b) => b.bucket_index === selectedBucketIndex
      );
      if (bucket) {
        panel.appendChild(
          node(
            "p",
            "tl-selection",
            `Selected ${formatBucketRange(bucket, timeline.timeline_mode)} — ` +
              `${bucket.n_comments} comment(s), ${(bucket.segment_ids || []).length} transcript ` +
              `segment(s). Click again to clear.`
          )
        );
      }
    }

    container.appendChild(panel);
  }

  // --- Loading ------------------------------------------------------------

  async function load(nextVideoId, overview) {
    if (nextVideoId !== videoId) reset();
    videoId = nextVideoId;
    if (!videoId) {
      draw();
      return;
    }
    loading = true;
    draw();
    try {
      const request = {
        // Always verified: the frontend never shows an unverified timeline, which
        // is why the strip can report one status from the overview alone.
        verifyCurrentness: true,
        includeSegments: false,
        minSample: controls.minSample,
      };
      // Send only the bucket parameter that applies to the mode. The server
      // accepts the other one and echoes it under parameters.ignored with a
      // warning -- which would put an amber chip on every single chart, drowning
      // the chips that matter (a widened bucket width, a clamped bucket count).
      // The mode is not known until the first response, so the first request
      // sends neither and lets the server apply its own defaults; those match
      // the control defaults above.
      const knownMode = timeline ? timeline.timeline_mode : null;
      if (knownMode === MODE_TIMESTAMP) request.bucketSeconds = controls.bucketSeconds;
      else if (knownMode === MODE_ESTIMATED) request.bucketCount = controls.bucketCount;

      const reuse = takePrefetched(videoId, request);
      let data;
      if (reuse) {
        const settled = await reuse;
        if (settled.error) throw settled.error;
        data = settled.value;
      } else {
        data = await PodLensApi.getSentimentTimeline(videoId, request);
      }
      if (nextVideoId !== videoId) return;

      // A speculative prefetch is answered for whatever the latest clean run was
      // at that moment. If an alignment finished in between, the timeline would
      // describe a different run than the status strip above it, so refetch once
      // -- the same guard the matched comments apply. Only a prefetch can
      // disagree; a direct read is already pinned to the current run.
      if (reuse && overview && overview.run_id != null) {
        const servedRunId = data && data.run ? data.run.run_id : null;
        if (servedRunId != null && Number(servedRunId) !== Number(overview.run_id)) {
          // refresh: the prefetched (wrong-run) answer is already in the read
          // cache under this exact path, so the retry must bypass and replace it.
          data = await PodLensApi.getSentimentTimeline(videoId, {
            ...request,
            refresh: true,
          });
          if (nextVideoId !== videoId) return;
        }
      }
      data._currentnessNote = currentnessNote(data, overview);
      timeline = data;
    } catch (err) {
      if (nextVideoId !== videoId) return;
      timeline = null;
      loading = false;
      const container = document.getElementById("alignment-timeline");
      if (container) {
        clear(container);
        container.appendChild(
          node("div", "tl-panel tl-error", `Could not load the sentiment timeline: ${err.message}`)
        );
      }
      return;
    }
    loading = false;
    draw();
  }

  // Speculative first fetch, started before the overview resolves so the
  // timeline request does not queue behind it. Only valid for a first load of a
  // video, where the request parameters are exactly the defaults below.
  let prefetched = null; // { videoId, promise }

  function prefetch(nextVideoId) {
    if (!nextVideoId) return;
    if (prefetched && prefetched.videoId === nextVideoId) return;
    if (nextVideoId === videoId && timeline) return; // already loaded; nothing to gain
    const prefetchRequest = {
      verifyCurrentness: true,
      includeSegments: false,
      minSample: controls.minSample,
    };
    prefetched = {
      videoId: nextVideoId,
      // Wrapped so an early rejection can never surface unhandled; load() below
      // re-throws it so the existing error rendering still runs.
      promise: PodLensApi.getSentimentTimeline(nextVideoId, prefetchRequest).then(
        (value) => ({ value }),
        (error) => ({ error })
      ),
    };
  }

  /**
   * Forget a speculative read that has not been consumed yet. Registered with
   * PodLensApi.clearCache(): a prefetch started before the cache was dropped is
   * just as stale as the entries that were dropped with it. The promise is
   * already settled into { value } / { error }, so abandoning it is safe.
   */
  function dropPrefetch() {
    prefetched = null;
  }

  if (typeof PodLensApi !== "undefined" && PodLensApi.onCacheCleared) {
    PodLensApi.onCacheCleared(dropPrefetch);
  }

  /** Show the placeholder immediately, before the overview resolves. */
  function showLoading(forVideoId) {
    if (forVideoId && videoId && forVideoId !== videoId) return;
    if (timeline) return; // already rendered
    loading = true;
    draw();
  }

  function takePrefetched(forVideoId, request) {
    if (!prefetched || prefetched.videoId !== forVideoId) return null;
    // Only reuse when the request we would have sent matches the speculative one.
    if (
      request.bucketSeconds !== undefined ||
      request.bucketCount !== undefined ||
      request.minSample !== controls.minSample
    ) {
      return null;
    }
    const p = prefetched.promise;
    prefetched = null;
    return p;
  }

  /** One short note, only when the two currentness statuses disagree. */
  function currentnessNote(data, overview) {
    if (!overview || !overview.currentness_status) return null;
    if (data.currentness_status === overview.currentness_status) return null;
    const meta = PodLensCurrentness.STATUS_META[data.currentness_status];
    const label = meta ? meta.label : data.currentness_status;
    return (
      `Note: the timeline reports "${label}" (${data.currentness_status}) while the ` +
      `alignment result above reports "${overview.currentness_status}". The timeline is ` +
      `built from the same run, so treat the stricter of the two as authoritative.`
    );
  }

  function reload() {
    load(videoId, lastOverview);
  }

  function refresh(nextVideoId, overview) {
    lastOverview = overview || null;
    return load(nextVideoId, lastOverview);
  }

  function reset() {
    timeline = null;
    selectedBucketIndex = null;
    selectedSegmentIds = [];
    selectedRangeLabel = null;
    showTable = false;
    loading = false;
    controls = {
      bucketSeconds: DEFAULTS.bucketSeconds,
      bucketCount: DEFAULTS.bucketCount,
      minSample: DEFAULTS.minSample,
    };
    const container = document.getElementById("alignment-timeline");
    if (container) clear(container);
  }

  return {
    refresh,
    prefetch,
    dropPrefetch,
    showLoading,
    reset,
    getSelection,
    clearSelection,
    // Pure helpers, exported for the node-based formatting checks.
    formatMinutesSeconds,
    formatProgressPercent,
    formatBucketStart,
    formatBucketRange,
    formatNetSentiment,
    describeBucket,
    yTicks,
    SERIES,
    BUCKET_SECONDS_CHOICES,
    BUCKET_COUNT_CHOICES,
    MIN_SAMPLE_CHOICES,
    DEFAULTS,
  };
})();
