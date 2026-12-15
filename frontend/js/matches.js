// Transcript spine with matched comments (Frontend Stage F5).
//
// SECURITY: transcript text, comment text, author names, evidence strings and
// topic labels are all untrusted. Every one of them is written with textContent.
// This module must never use innerHTML; a contract test fails if an HTML sink
// appears here.
//
// TRANSCRIPT VERSION: GET /transcript has no transcript_id parameter -- it always
// returns the currently selected transcript. If that is not the transcript the
// alignment run used, segment ids from the two are not comparable, so this module
// shows a warning and renders no spine rather than joining mismatched ids.
//
// PERFORMANCE: the spine is built once per (video, run) and kept. Filtering by a
// timeline bucket toggles `hidden` on the segment rows that are already in the
// DOM; it never rebuilds. The alignment poller calls refresh() on every tick, and
// refresh() re-fetches only when the video or the run id actually changed.
const PodLensMatches = (() => {
  const PAGE_LIMIT = 100; // the endpoint's maximum
  const TEXT_PREVIEW_CHARS = 180;

  // --- State --------------------------------------------------------------
  let videoId = null;
  let loadedRunId = null;
  let transcript = null; // TranscriptDetailOut
  let decisions = []; // every CommentAlignmentDecisionOut for the run
  let bySegment = new Map(); // rank-1 segment_id -> decisions
  let sentimentByCommentId = new Map();
  let tally = null;
  let versionWarning = null;
  let loading = false;
  let appliedFilter = null; // { bucketIndex, segmentIds, rangeLabel }
  const segmentNodes = new Map(); // segment_id -> row element, for cheap filtering

  // --- Pure helpers -------------------------------------------------------

  /**
   * Group decisions by the segment of their rank-1 (top) accepted match.
   *
   * A comment matched to several segments counts once, for match_rank 1 only --
   * the same rule Phase 5 uses to place a comment in a bucket, so the spine and
   * the chart never disagree about where a comment belongs. Decisions with no
   * accepted match are not grouped at all.
   */
  function groupByRank1Segment(items) {
    const map = new Map();
    (items || []).forEach((decision) => {
      const rank1 = rank1Match(decision);
      if (!rank1) return;
      const key = rank1.segment_id;
      if (!map.has(key)) map.set(key, []);
      map.get(key).push(decision);
    });
    // Strongest evidence first within a segment.
    map.forEach((list) =>
      list.sort((a, b) => Number(b.top_similarity_score || 0) - Number(a.top_similarity_score || 0))
    );
    return map;
  }

  function rank1Match(decision) {
    const matches = (decision && decision.accepted_matches) || [];
    if (!matches.length) return null;
    return matches.find((m) => Number(m.match_rank) === 1) || null;
  }

  /** Count every decision by what the reader will and will not see. */
  function tallyDecisions(items) {
    const out = { total: 0, matched: 0, unmatched: 0, excluded: 0, failed: 0, other: 0 };
    (items || []).forEach((decision) => {
      out.total += 1;
      if (rank1Match(decision)) out.matched += 1;
      else if (decision.decision_status === "unmatched") out.unmatched += 1;
      else if (decision.decision_status === "excluded") out.excluded += 1;
      else if (decision.decision_status === "failed") out.failed += 1;
      else out.other += 1;
    });
    return out;
  }

  function formatMinutesSeconds(seconds) {
    const total = Math.max(0, Math.round(Number(seconds) || 0));
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
  }

  /**
   * Timing label for one segment.
   *
   * Timestamp transcripts get real times as m:ss. Untimestamped ones get the
   * segment's ordinal position and a percentage through the transcript, and never
   * a second of any kind -- there is no clock to read them off.
   *
   * The percentage here is by SEGMENT ORDER, while the Phase 5 chart positions a
   * comment by cumulative TEXT LENGTH. On the evaluation transcripts the two give
   * similar positions (mean segment length 433-495 characters), but they are not
   * the same measure, which is why the label says "by segment order".
   */
  function segmentTimingLabel(segment, index, count, timestamped) {
    if (timestamped) {
      return `${formatMinutesSeconds(segment.start_seconds)}–${formatMinutesSeconds(
        segment.end_seconds
      )}`;
    }
    const pct = count > 0 ? Math.round(((index + 1) / count) * 100) : 0;
    return `Segment ${index + 1} of ${count} · ${pct}% through the transcript (by segment order)`;
  }

  function truncate(text, limit) {
    const value = String(text == null ? "" : text);
    return value.length <= limit ? value : `${value.slice(0, limit).trimEnd()}…`;
  }

  /** Similarity score, or an em dash when there is none.
   *
   *  The null check is explicit because Number(null) is 0, which is finite -- a
   *  timestamp-only match has no similarity_score, and showing it as "0.000"
   *  would read as "no similarity found" rather than "not measured".
   */
  function formatScore(value) {
    if (value === null || value === undefined || value === "") return "—";
    const n = Number(value);
    return Number.isFinite(n) ? n.toFixed(3) : "—";
  }

  function sentimentBadgeClass(label) {
    if (label === "positive") return "terminal-badge badge-positive";
    if (label === "negative") return "terminal-badge badge-negative";
    if (label === "neutral") return "terminal-badge badge-neutral";
    return "terminal-badge badge-neutral";
  }

  // --- DOM helpers (textContent only) -------------------------------------

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined && text !== null) element.textContent = String(text);
    return element;
  }

  function clear(container) {
    while (container.firstChild) container.removeChild(container.firstChild);
  }

  function container() {
    return document.getElementById("alignment-matches");
  }

  // --- Comment chip -------------------------------------------------------

  function buildCommentChip(decision) {
    const match = rank1Match(decision);
    const chip = node("div", "mx-comment");

    const head = node("div", "mx-comment-head");
    const sentiment = sentimentByCommentId.get(decision.comment_id);
    head.appendChild(
      node(
        "span",
        sentimentBadgeClass(sentiment),
        sentiment ? sentiment.toUpperCase() : "NO LABEL"
      )
    );
    if (decision.primary_alignment_source === "explicit_timestamp") {
      // The commenter wrote a timestamp; this placement is their own, not ours.
      const marker = node("span", "mx-timestamp-marker", "⏱ timestamped by the commenter");
      marker.title =
        "This comment contains an explicit timestamp, so it was placed by that timestamp " +
        "rather than by semantic similarity.";
      head.appendChild(marker);
    }
    head.appendChild(node("span", "mx-score", `similarity ${formatScore(decision.top_similarity_score)}`));
    if (match && match.alignment_source) {
      head.appendChild(node("span", "mx-source", match.alignment_source));
    }
    chip.appendChild(head);

    const full = String(decision.current_comment_text || "");
    const body = node("p", "mx-comment-text", truncate(full, TEXT_PREVIEW_CHARS));
    chip.appendChild(body);

    if (full.length > TEXT_PREVIEW_CHARS) {
      const more = node("button", "mx-link", "Show full comment");
      more.type = "button";
      let expanded = false;
      more.addEventListener("click", (event) => {
        event.stopPropagation();
        expanded = !expanded;
        body.textContent = expanded ? full : truncate(full, TEXT_PREVIEW_CHARS);
        more.textContent = expanded ? "Show less" : "Show full comment";
      });
      chip.appendChild(more);
    }

    const detail = node("button", "mx-link", "Why this segment?");
    detail.type = "button";
    detail.addEventListener("click", (event) => {
      event.stopPropagation();
      openDetail(decision.comment_id, chip);
    });
    chip.appendChild(detail);

    return chip;
  }

  // --- Detail panel -------------------------------------------------------

  async function openDetail(commentId, anchor) {
    const existing = anchor.querySelector ? anchor.querySelector(".mx-detail") : null;
    if (existing) {
      anchor.removeChild(existing);
      return;
    }
    const panel = node("div", "mx-detail");
    panel.appendChild(node("p", "mx-detail-loading", "Loading the full decision…"));
    anchor.appendChild(panel);

    let decision;
    try {
      const response = await PodLensApi.getCommentAlignmentMatch(videoId, commentId);
      decision = response.decision;
    } catch (err) {
      clear(panel);
      panel.appendChild(node("p", "mx-detail-error", `Could not load the decision: ${err.message}`));
      return;
    }
    clear(panel);

    const meta = node("div", "mx-detail-meta");
    [
      ["decision", decision.decision_status],
      ["spam", decision.spam_status],
      ["primary source", decision.primary_alignment_source],
      ["semantic eligible", decision.semantic_eligible ? "yes" : "no"],
      ["timestamp eligible", decision.timestamp_eligible ? "yes" : "no"],
    ].forEach(([label, value]) => {
      const cell = node("span", "mx-detail-pair");
      cell.appendChild(node("span", "mx-detail-key", label));
      cell.appendChild(node("span", "mx-detail-value", value));
      meta.appendChild(cell);
    });
    panel.appendChild(meta);

    if (decision.rejection_reason) {
      panel.appendChild(node("p", "mx-detail-note", `Rejection reason: ${decision.rejection_reason}`));
    }
    if (decision.current_text_note) {
      panel.appendChild(node("p", "mx-detail-note", decision.current_text_note));
    }

    const matches = decision.accepted_matches || [];
    panel.appendChild(
      node("div", "mx-detail-subhead", `Accepted matches (${matches.length})`)
    );
    matches.forEach((match) => {
      const row = node("div", "mx-detail-match");
      const timestamped = isTimestamped();
      const where = timestamped
        ? `${formatMinutesSeconds(match.segment_start_seconds)}–${formatMinutesSeconds(
            match.segment_end_seconds
          )}`
        : `segment index ${match.segment_index}`;
      row.appendChild(
        node(
          "div",
          "mx-detail-match-head",
          `#${match.match_rank} · ${where} · similarity ${formatScore(match.similarity_score)} · ` +
            `${match.alignment_source}`
        )
      );
      if (match.discussion_relation) {
        row.appendChild(node("div", "mx-detail-line", `relation: ${match.discussion_relation}`));
      }
      if (timestamped && match.explicit_timestamp_seconds !== null && match.explicit_timestamp_seconds !== undefined) {
        row.appendChild(
          node(
            "div",
            "mx-detail-line",
            `explicit timestamp: ${formatMinutesSeconds(match.explicit_timestamp_seconds)}` +
              (match.timestamp_resolution_type ? ` (${match.timestamp_resolution_type})` : "")
          )
        );
      }
      (match.supporting_evidence || []).forEach((evidence) => {
        row.appendChild(node("div", "mx-detail-evidence", evidence));
      });
      const topics = match.topics || [];
      if (topics.length) {
        const wrap = node("div", "mx-detail-topics");
        topics.forEach((topic) => {
          const tag = node("span", "mx-topic", topic.label || `topic ${topic.topic_index}`);
          if ((topic.keywords || []).length) tag.title = topic.keywords.join(", ");
          wrap.appendChild(tag);
        });
        row.appendChild(wrap);
      }
      (match.warnings || []).forEach((warning) => {
        row.appendChild(node("div", "mx-detail-warning", warning));
      });
      panel.appendChild(row);
    });

    (decision.warnings || []).forEach((warning) => {
      panel.appendChild(node("div", "mx-detail-warning", warning));
    });
  }

  // --- Spine --------------------------------------------------------------

  function isTimestamped() {
    return !!(transcript && transcript.transcript && transcript.transcript.timestamp_available);
  }

  function buildSpine() {
    segmentNodes.clear();
    const segments = (transcript && transcript.segments) || [];
    const timestamped = isTimestamped();
    const spine = node("div", "mx-spine");

    segments.forEach((segment, index) => {
      const matched = bySegment.get(segment.id) || [];
      const row = node("div", `mx-segment${matched.length ? "" : " mx-segment-empty"}`);
      row.id = `mx-segment-${segment.id}`;

      const head = node("div", "mx-segment-head");
      head.appendChild(
        node(
          "span",
          "mx-segment-time",
          segmentTimingLabel(segment, index, segments.length, timestamped)
        )
      );
      head.appendChild(
        node(
          "span",
          matched.length ? "mx-segment-count" : "mx-segment-count mx-segment-count-zero",
          matched.length
            ? `${matched.length} comment${matched.length === 1 ? "" : "s"}`
            : "no comments"
        )
      );
      row.appendChild(head);

      row.appendChild(
        node(
          "p",
          matched.length ? "mx-segment-text" : "mx-segment-text mx-segment-text-compact",
          matched.length ? segment.text : truncate(segment.text, 120)
        )
      );

      if (matched.length) {
        const list = node("div", "mx-comment-list");
        matched.forEach((decision) => list.appendChild(buildCommentChip(decision)));
        row.appendChild(list);
      }

      segmentNodes.set(segment.id, row);
      spine.appendChild(row);
    });
    return spine;
  }

  // --- Filtering ----------------------------------------------------------

  /**
   * Show only the selected bucket's segments by toggling `hidden` on rows that
   * are already in the DOM. No rebuild: a 206-segment spine is built once.
   */
  function applyFilter() {
    const ids = appliedFilter ? new Set(appliedFilter.segmentIds.map(Number)) : null;
    segmentNodes.forEach((row, segmentId) => {
      row.hidden = ids ? !ids.has(Number(segmentId)) : false;
    });
    const bar = document.getElementById("mx-filter-bar");
    if (!bar) return;
    clear(bar);
    if (!appliedFilter) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    const shown = appliedFilter.segmentIds.filter((id) => segmentNodes.has(Number(id))).length;
    bar.appendChild(
      node(
        "span",
        "mx-filter-text",
        `Filtered to ${appliedFilter.rangeLabel} — ${shown} of ${segmentNodes.size} segments`
      )
    );
    const clearBtn = node("button", "cyber-btn-secondary mx-filter-clear", "Clear filter");
    clearBtn.type = "button";
    clearBtn.addEventListener("click", () => {
      appliedFilter = null;
      PodLensTimeline.clearSelection();
      applyFilter();
    });
    bar.appendChild(clearBtn);
  }

  /** Called by the timeline when a bucket is selected or cleared. */
  function onTimelineSelectionChanged() {
    const selection = PodLensTimeline.getSelection();
    if (
      !selection ||
      selection.videoId !== videoId ||
      selection.bucketIndex === null ||
      !selection.segmentIds.length
    ) {
      appliedFilter = null;
    } else {
      appliedFilter = {
        bucketIndex: selection.bucketIndex,
        segmentIds: selection.segmentIds.slice(),
        rangeLabel: selection.rangeLabel || `bucket ${selection.bucketIndex}`,
      };
    }
    applyFilter();
  }

  // --- Rendering ----------------------------------------------------------

  function draw() {
    const box = container();
    if (!box) return;
    clear(box);
    segmentNodes.clear();

    if (loading) {
      box.appendChild(node("div", "mx-panel", "Loading the transcript and matched comments…"));
      return;
    }
    if (!videoId || (!transcript && !versionWarning)) return;

    const panel = node("div", "mx-panel");
    const head = node("div", "mx-head");
    head.appendChild(node("span", "mx-title", "Transcript and matched comments"));
    if (transcript && transcript.transcript) {
      head.appendChild(
        node(
          "code",
          "mx-transcript-id",
          `transcript ${transcript.transcript.id} v${transcript.transcript.version_number} · ` +
            `${transcript.transcript.segment_count} segments`
        )
      );
    }
    panel.appendChild(head);

    if (versionWarning) {
      // Not joined: segment ids from two transcripts are not comparable.
      panel.appendChild(node("p", "mx-version-warning", versionWarning));
      container().appendChild(panel);
      return;
    }

    if (tally) {
      panel.appendChild(
        node(
          "p",
          "mx-tally",
          `${tally.matched} of ${tally.total} comments are placed on the transcript below. ` +
            `Not shown: ${tally.unmatched} unmatched (no segment passed the similarity ` +
            `threshold), ${tally.excluded} excluded (spam, off-topic or no analysable text)` +
            (tally.failed ? `, ${tally.failed} failed` : "") +
            (tally.other ? `, ${tally.other} with another outcome` : "") +
            "."
        )
      );
    }

    const bar = node("div", "mx-filter-bar");
    bar.id = "mx-filter-bar";
    bar.hidden = true;
    panel.appendChild(bar);

    panel.appendChild(buildSpine());
    box.appendChild(panel);
    applyFilter();
  }

  // --- Loading ------------------------------------------------------------

  async function fetchAllDecisions(forVideoId) {
    const collected = [];
    let offset = 0;
    let total = 0;
    do {
      const page = await PodLensApi.getCommentAlignmentMatches(forVideoId, {
        limit: PAGE_LIMIT,
        offset: offset,
        sortBy: "similarity",
        sortOrder: "desc",
      });
      if (forVideoId !== videoId) return null;
      total = Number(page.total || 0);
      (page.items || []).forEach((item) => collected.push(item));
      offset += PAGE_LIMIT;
    } while (offset < total && collected.length < total);
    return collected;
  }

  /**
   * Per-comment sentiment, joined client-side.
   *
   * CommentAlignmentDecisionOut carries no sentiment, but the Phase 1-2 endpoint
   * GET /analysis/{analysis_id}/comments returns sentiment_label per comment, and
   * its `id` is the same Comment primary key as the decision's `comment_id`.
   * page_size caps at 100, so this is 2-3 requests for a ~200-comment podcast,
   * made once per video and then cached.
   */
  async function fetchSentiment(forVideoId) {
    const analysisId = PodLensApp.getActiveAnalysisId();
    const map = new Map();
    if (!analysisId) return map; // no Phase 1-2 analysis selected: badges read "NO LABEL"
    let page = 1;
    let total = 0;
    do {
      const response = await PodLensApi.getComments(analysisId, {
        page: page,
        pageSize: PAGE_LIMIT,
      });
      if (forVideoId !== videoId) return map;
      total = Number(response.total || 0);
      (response.items || []).forEach((item) => map.set(item.id, item.sentiment_label));
      page += 1;
    } while (map.size < total && page <= 50);
    return map;
  }

  /**
   * Load, but only when something actually changed.
   *
   * refresh() is called from renderCurrentness, which the alignment poller hits
   * on entering and leaving the in-flight state. Re-fetching a 206-segment
   * transcript and three pages of decisions on every call would be wasteful and
   * would wipe any open detail panel.
   */
  async function refresh(nextVideoId, overview) {
    if (nextVideoId !== videoId) reset();
    videoId = nextVideoId || null;
    if (!videoId || !overview || overview.run_id == null) {
      loadedRunId = null;
      draw();
      return;
    }
    if (loadedRunId === overview.run_id && (transcript || versionWarning)) {
      return; // same run, already built: leave the DOM alone
    }

    loading = true;
    versionWarning = null;
    draw();
    try {
      const detail = await PodLensApi.getTranscript(videoId);
      if (nextVideoId !== videoId) return;

      if (!PodLensApi.segmentsMatchRun(detail, overview.transcript_id)) {
        const selected = detail && detail.transcript ? detail.transcript.id : "unknown";
        transcript = null;
        decisions = [];
        bySegment = new Map();
        tally = null;
        versionWarning =
          `The selected transcript (id ${selected}) is not the one this alignment run used ` +
          `(id ${overview.transcript_id}). Segment ids from two transcripts are not ` +
          `comparable, so the matched comments are not shown against this text. Select the ` +
          `run's transcript, or re-align the comments against the selected one.`;
        loadedRunId = overview.run_id;
        loading = false;
        draw();
        return;
      }

      const [items, sentiment] = await Promise.all([
        fetchAllDecisions(videoId),
        fetchSentiment(videoId),
      ]);
      if (nextVideoId !== videoId || items === null) return;

      transcript = detail;
      decisions = items;
      bySegment = groupByRank1Segment(items);
      sentimentByCommentId = sentiment;
      tally = tallyDecisions(items);
      loadedRunId = overview.run_id;
    } catch (err) {
      if (nextVideoId !== videoId) return;
      loading = false;
      const box = container();
      if (box) {
        clear(box);
        box.appendChild(
          node("div", "mx-panel mx-error", `Could not load matched comments: ${err.message}`)
        );
      }
      return;
    }
    loading = false;
    draw();
  }

  function reset() {
    transcript = null;
    decisions = [];
    bySegment = new Map();
    sentimentByCommentId = new Map();
    tally = null;
    versionWarning = null;
    loading = false;
    loadedRunId = null;
    appliedFilter = null;
    segmentNodes.clear();
    const box = container();
    if (box) clear(box);
  }

  return {
    refresh,
    reset,
    onTimelineSelectionChanged,
    // Pure helpers, exported for the node-based checks.
    groupByRank1Segment,
    rank1Match,
    tallyDecisions,
    segmentTimingLabel,
    formatMinutesSeconds,
    truncate,
    formatScore,
    sentimentBadgeClass,
  };
})();
