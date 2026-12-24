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
  // The endpoint's maximum. At 500 a typical run (181-235 decisions) and a
  // typical comment set both arrive in a single request, so the paging loop below
  // usually runs exactly once. It is kept for larger totals.
  const PAGE_LIMIT = 500;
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

  /**
   * A matched comment, drawn as the Overview's comment card.
   *
   * The card itself -- the four-line clamp, the "See more" that appears only
   * when the clamp cut something, and the hover and focus states -- comes from
   * js/dashboard.js, so this page cannot drift from the other two. Only what
   * sits above the quote and in the footer is this page's own: the sentiment,
   * how strong the match was, and the way back to the evidence.
   */
  function buildCommentChip(decision) {
    const match = rank1Match(decision);
    const sentiment = sentimentByCommentId.get(decision.comment_id);

    const head = [
      PodLensDashboard.sentimentBadgeNode(
        sentiment,
        sentiment ? sentiment.toUpperCase() : "NO LABEL"
      ),
    ];

    if (decision.primary_alignment_source === "explicit_timestamp") {
      // The commenter wrote a timestamp; this placement is their own, not ours.
      const marker = node("span", "mx-timestamp-marker", "⏱ timestamped by the commenter");
      marker.title =
        "This comment contains an explicit timestamp, so it was placed by that timestamp " +
        "rather than by semantic similarity.";
      head.push(marker);
    }

    head.push(node("span", "mx-score", `similarity ${formatScore(decision.top_similarity_score)}`));
    if (match && match.alignment_source) {
      head.push(node("span", "mx-source", match.alignment_source));
    }

    const detail = node("button", "mx-link", "Why this segment?");
    detail.type = "button";

    const chip = PodLensDashboard.commentCard({
      text: decision.current_comment_text || "",
      head,
      footer: [detail],
    });
    chip.classList.add("mx-comment");

    detail.addEventListener("click", (event) => {
      event.stopPropagation();
      openDetail(decision.comment_id, chip);
    });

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
    panel.appendChild(head);

    // The transcript's id and version say nothing about what the comments
    // mean, so they live in the collapsed technical box with the rest.
    const technical = document.getElementById("mx-technical");
    if (technical) {
      clear(technical);
      if (transcript && transcript.transcript) {
        technical.appendChild(
          node(
            "p",
            "technical-line",
            `Transcript ${transcript.transcript.id} v${transcript.transcript.version_number} · ` +
              `${transcript.transcript.segment_count} segments`
          )
        );
      }
    }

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

    // The cards are in the document now, so their four-line clamp can be
    // measured and only the cards that were actually cut get a "See more".
    PodLensDashboard.revealClampedQuotes();
  }

  // --- Loading ------------------------------------------------------------

  // At most this many page requests are in flight at once. Pages after the first
  // are independent reads, but each one still costs the server a full currentness
  // pass, so they are run in bounded batches rather than all at once.
  const MAX_PARALLEL_PAGES = 3;

  /**
   * Run `tasks` (functions returning promises) with at most `limit` in flight,
   * returning results in the original task order. Rejections propagate, matching
   * the previous sequential behaviour where the first failure aborted the load.
   */
  async function runBounded(tasks, limit) {
    const results = new Array(tasks.length);
    let next = 0;
    async function worker() {
      while (true) {
        const i = next++;
        if (i >= tasks.length) return;
        results[i] = await tasks[i]();
      }
    }
    await Promise.all(
      Array.from({ length: Math.min(limit, tasks.length) }, () => worker())
    );
    return results;
  }

  /**
   * Every decision for a run.
   *
   * Returns `{ items, runId, transcriptId }` so the caller can confirm the rows
   * belong to the run the overview reports. `runId` pins the request when the
   * caller already knows which run it wants; without it the server answers for
   * the latest clean run, which is what a speculative prefetch asks for.
   *
   * `include_currentness` is off: the overview endpoint already reports the
   * status for this run, and repeating the check here costs a full comment and
   * segment reload server-side.
   */
  async function fetchAllDecisions(forVideoId, options = {}) {
    const pinnedRunId = options.runId;
    const pageOpts = (offset) => ({
      limit: PAGE_LIMIT,
      offset: offset,
      sortBy: "similarity",
      sortOrder: "desc",
      includeCurrentness: false,
      runId: pinnedRunId,
    });

    // Page 1 first: it is the only way to learn `total`. The remaining pages are
    // then fetched in bounded parallel batches and concatenated in offset order,
    // so the resulting array is identical to the old sequential walk. At
    // PAGE_LIMIT 500 there is usually no second page at all.
    const first = await PodLensApi.getCommentAlignmentMatches(forVideoId, pageOpts(0));
    if (forVideoId !== videoId) return null;

    const runId = first.run_id;
    const transcriptId = first.transcript_id;
    const total = Number(first.total || 0);
    const collected = (first.items || []).slice();
    if (collected.length >= total) return { items: collected, runId, transcriptId };

    const nextPage = (offset) =>
      // Pin every later page to the run page 1 answered for, so a run that
      // completes mid-walk cannot splice two runs' decisions together.
      PodLensApi.getCommentAlignmentMatches(forVideoId, {
        ...pageOpts(offset),
        runId: pinnedRunId == null ? runId : pinnedRunId,
      });

    // Step by the number of rows the server ACTUALLY returned, not by the limit
    // that was asked for. A server-side cap below PAGE_LIMIT (the matches
    // repository capped at 100 while the route accepted 500) would otherwise make
    // this walk jump straight past the rows it never received, dropping them
    // silently -- the run reported 197 decisions and 100 arrived.
    const step = collected.length;
    if (step <= 0) return { items: collected, runId, transcriptId };

    const offsets = [];
    for (let off = step; off < total; off += step) offsets.push(off);

    const pages = await runBounded(
      offsets.map((off) => () => nextPage(off)),
      MAX_PARALLEL_PAGES
    );
    if (forVideoId !== videoId) return null;

    pages.forEach((page) => {
      (page.items || []).forEach((item) => collected.push(item));
    });

    // Top-up: if any page came back short of `step`, the offsets above left a
    // gap. Walk the remainder from the row count actually held, and stop as soon
    // as a request makes no progress, so a disagreeing server cannot loop here.
    let guard = 0;
    while (collected.length < total && guard < 50) {
      guard += 1;
      const page = await nextPage(collected.length);
      if (forVideoId !== videoId) return null;
      const items = page.items || [];
      if (!items.length) break;
      items.forEach((item) => collected.push(item));
    }

    return { items: collected, runId, transcriptId };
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
    // Page 1 first for `total`, then the rest in bounded parallel batches. The map
    // is filled in page order, so a comment id appearing on two pages resolves to
    // the same label the sequential walk produced. The 50-page ceiling is kept.
    const first = await PodLensApi.getComments(analysisId, {
      page: 1,
      pageSize: PAGE_LIMIT,
    });
    if (forVideoId !== videoId) return map;
    const total = Number(first.total || 0);
    (first.items || []).forEach((item) => map.set(item.id, item.sentiment_label));

    // Paged by the rows actually received, for the same reason as the decisions
    // walk above: a server page_size cap below PAGE_LIMIT must not silently
    // shorten the sentiment map.
    const received = (first.items || []).length;
    const pageSize = received > 0 ? received : PAGE_LIMIT;
    const lastPage = Math.min(50, Math.ceil(total / pageSize));
    const pageNums = [];
    for (let p = 2; p <= lastPage; p += 1) pageNums.push(p);
    if (!pageNums.length) return map;

    const responses = await runBounded(
      pageNums.map((p) => () => PodLensApi.getComments(analysisId, {
        page: p,
        pageSize: pageSize,
      })),
      MAX_PARALLEL_PAGES
    );
    if (forVideoId !== videoId) return map;

    responses.forEach((response) => {
      (response.items || []).forEach((item) => map.set(item.id, item.sentiment_label));
    });
    return map;
  }

  // --- Speculative reads --------------------------------------------------
  //
  // The Timeline & alignment view starts the overview, the timeline, the
  // transcript, the matches and the comments at the same time. The matches and
  // comments reads do not need the overview at all, so they are kicked off here
  // and validated against the overview once it lands.

  const FAILED = Symbol("failed");
  // Keeps a rejection handled even when a guard returns early, so an abandoned
  // read can never surface as an unhandled promise rejection. unwrap() re-throws
  // it at the await, preserving the existing error handling.
  const hold = (p) => p.catch((err) => ({ [FAILED]: err }));
  const unwrap = (v) => {
    if (v && typeof v === "object" && FAILED in v) throw v[FAILED];
    return v;
  };

  let pending = null; // { videoId, detail, decisions, sentiment }

  function startReads(forVideoId) {
    if (pending && pending.videoId === forVideoId) {
      const reuse = pending;
      pending = null;
      return reuse;
    }
    pending = null;
    return {
      videoId: forVideoId,
      detail: hold(PodLensApi.getTranscript(forVideoId)),
      decisions: hold(fetchAllDecisions(forVideoId)),
      sentiment: hold(fetchSentiment(forVideoId)),
    };
  }

  /**
   * Forget a speculative read that has not been consumed yet.
   *
   * Registered with PodLensApi.clearCache(): once the cache is dropped because
   * the stored data may be stale, a prefetch started before that moment is just
   * as stale and must not be rendered. The promises are already `hold`-wrapped,
   * so abandoning them cannot produce an unhandled rejection.
   */
  function dropPrefetch() {
    pending = null;
  }

  /**
   * Put the loading placeholder up straight away, before the overview resolves,
   * so the section is never a blank gap while its data is on the way.
   */
  function showLoading(forVideoId) {
    if (forVideoId && forVideoId !== videoId) return;
    if (transcript || versionWarning) return; // already rendered; leave it alone
    loading = true;
    draw();
  }

  if (typeof PodLensApi !== "undefined" && PodLensApi.onCacheCleared) {
    PodLensApi.onCacheCleared(dropPrefetch);
  }

  /** Begin the reads now, without waiting for the overview. */
  function prefetch(nextVideoId) {
    if (!nextVideoId) return;
    if (pending && pending.videoId === nextVideoId) return;
    if (nextVideoId === videoId && (transcript || versionWarning)) return;
    // videoId must be set for the in-flight guards inside fetchAllDecisions /
    // fetchSentiment, which compare against it to abandon a superseded video.
    if (videoId !== nextVideoId) reset();
    videoId = nextVideoId;
    pending = startReads(nextVideoId);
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
      // The transcript, the decisions and the sentiment map are three independent
      // reads -- only the *use* of the decisions depends on the transcript, via the
      // segmentsMatchRun guard below. They are started together (or already in
      // flight from prefetch(), before the overview even resolved), so none of
      // them queues behind another. The guard still runs before anything is
      // rendered, so a run/transcript mismatch is reported exactly as before.
      const started = startReads(videoId);
      const detail = unwrap(await started.detail);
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

      let result = unwrap(await started.decisions);
      const sentiment = unwrap(await started.sentiment);
      if (nextVideoId !== videoId) return;

      // A speculative prefetch asks for "the latest clean run". Almost always
      // that is the run the overview reports, but if the two disagree -- an
      // alignment finished between the two requests -- refetch once, pinned to
      // the overview's run, so the rendered rows and the status strip always
      // describe the same run.
      if (
        result &&
        (result.runId !== overview.run_id ||
          result.transcriptId !== overview.transcript_id)
      ) {
        result = await fetchAllDecisions(videoId, { runId: overview.run_id });
        if (nextVideoId !== videoId) return;
      }
      const items = result ? result.items : null;
      if (items === null) return;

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
    prefetch,
    dropPrefetch,
    showLoading,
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
