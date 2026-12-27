// Currentness strip and comment-accounting panel for the Module A alignment view
// (Frontend Stage F3).
//
// SECURITY: reason codes, warnings and every count come from the API and are
// untrusted. This module builds DOM with createElement and textContent only. It
// must never use innerHTML; a contract test fails if an HTML sink appears here.
//
// Kept separate from alignment.js because F4's timeline panel renders the same
// strip for the timeline's own currentness status.
const PodLensCurrentness = (() => {
  // Identity never rests on colour alone: every status has its own glyph AND its
  // own word, so the six states stay distinguishable in greyscale.
  //
  // Five of these come from the alignment overview, which always runs full
  // verification (_compute_currentness_ro has no opt-out). "current_unverified"
  // cannot be produced by that endpoint at all -- only the Phase 5 timeline
  // endpoint emits it, when verify_currentness=false. The frontend always
  // requests the timeline with verify_currentness=true, so it should never be
  // seen; it is kept here defensively, and deliberately looks nothing like
  // "current_verified" so a regression can never read as "all good".
  const STATUS_META = {
    current_verified: {
      glyph: "✓",
      label: "Verified current",
      className: "currentness-ok",
      meaning:
        "Checked just now: the comments, transcript, topics and embedding model all still match this run.",
      action: null,
    },
    current_unverified: {
      glyph: "?",
      label: "Not verified",
      className: "currentness-warn",
      meaning:
        "This result looks current, but the source data was NOT re-checked, so a change made since the run would not have been noticed.",
      action: null,
    },
    stale: {
      glyph: "!",
      label: "Out of date",
      className: "currentness-stale",
      meaning:
        "The comments, transcript or configuration changed after this run. Everything below describes an older state of the data.",
      // Plain alignment, not a forced one: it reuses the decisions that are
      // still valid and only recomputes what actually changed.
      action: "align",
    },
    processing: {
      glyph: "⟳",
      label: "Running",
      className: "currentness-busy",
      meaning:
        "An alignment run is in progress. The figures below are from the previous run until it finishes.",
      action: null,
    },
    unavailable: {
      glyph: "∅",
      label: "Not aligned",
      className: "currentness-none",
      meaning: "No alignment result exists for this podcast yet.",
      action: "align",
    },
    compatibility_unverified: {
      glyph: "?",
      label: "Cannot verify",
      className: "currentness-warn",
      meaning:
        "The embedding model revision could not be confirmed without loading the model, so compatibility with this run is unproven. Re-checking cannot resolve this; it needs the model to be loaded, which happens on the next alignment run.",
      // Explicitly no action: verification cannot resolve this one.
      action: null,
    },
  };

  // Prose for every reason code the backend appends. Two families end in a run
  // status and are matched by prefix. An unrecognised code is shown verbatim
  // rather than dropped, so a new one is visible instead of silently missing.
  const REASON_LABELS = {
    active_processing_in_progress: "an alignment run is currently in progress",
    active_force_reprocess: "the run in progress is a forced full re-alignment",
    pending_attempt_present: "an earlier attempt is still recorded as pending",
    no_alignment_run: "no alignment run has been recorded for this transcript",
    embedding_revision_unverified_without_model_load:
      "the embedding model revision could not be confirmed without loading the model",
    compatibility_or_transcript_or_topic_changed:
      "the transcript, topics or alignment configuration changed after this run",
    source_comments_or_spam_changed:
      "the comments or their spam classification changed after this run",
    source_currentness_not_verified: "the source data was not re-checked for this response",
    run_had_no_eligible_comments: "no comment in this run was eligible for matching",
  };

  const REASON_PREFIXES = [
    ["latest_attempt_", (status) => `the most recent attempt ended as "${status}"`],
    ["newer_attempt_", (status) => `a newer attempt ended as "${status}"`],
  ];

  function reasonText(code) {
    if (REASON_LABELS[code]) return REASON_LABELS[code];
    for (const [prefix, build] of REASON_PREFIXES) {
      if (code.startsWith(prefix)) return build(code.slice(prefix.length));
    }
    return code;
  }

  function unknownStatusMeta(status) {
    return {
      glyph: "?",
      label: `Unrecognised status: ${status}`,
      className: "currentness-warn",
      meaning:
        "This frontend does not know this currentness status. Treat the figures below as unverified.",
      action: null,
    };
  }

  // --- DOM helpers: createElement + textContent only -----------------------

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined && text !== null) element.textContent = String(text);
    return element;
  }

  function clear(container) {
    while (container.firstChild) container.removeChild(container.firstChild);
  }

  /**
   * Render the currentness strip.
   *
   * @param container  element to fill (emptied first)
   * @param status     currentness_status string from the API
   * @param reasons    currentness_reasons array
   * @param options    { onAlign } - invoked by the action button, when one is offered
   */
  function renderStrip(container, status, reasons, options) {
    if (!container) return;
    clear(container);
    if (!status) return;

    const meta = STATUS_META[status] || unknownStatusMeta(status);
    const strip = node("div", `currentness-strip ${meta.className}`);

    strip.appendChild(node("span", "currentness-glyph", meta.glyph));

    const body = node("div", "currentness-body");
    const head = node("div", "currentness-head");
    head.appendChild(node("span", "currentness-label", meta.label));
    // The raw status is shown too: it is what the API returned and what any
    // report or bug message should quote.
    head.appendChild(node("code", "currentness-code", status));
    body.appendChild(head);
    body.appendChild(node("p", "currentness-meaning", meta.meaning));

    const list = (reasons || []).filter(Boolean);
    if (list.length) {
      const ul = node("ul", "currentness-reasons");
      list.forEach((code) => ul.appendChild(node("li", null, reasonText(String(code)))));
      body.appendChild(ul);
    }
    strip.appendChild(body);

    if (meta.action === "align" && options && typeof options.onAlign === "function") {
      const button = node("button", "cyber-btn-secondary currentness-action", "Align comments");
      button.type = "button";
      button.addEventListener("click", () => options.onAlign());
      strip.appendChild(button);
    }

    container.appendChild(strip);
  }

  // --- Accounting panel ---------------------------------------------------

  // Which identity to check. Measured on all four fixture runs (RR2bORcvzKs,
  // rKpltaOMFdc, oX7OduG1YmI, RmLj4B4xkfY at the shipped defaults), all three of
  // these held exactly:
  //
  //     matched + unmatched + excluded + failed == total      <-- checked here
  //     eligible + excluded + failed           == total
  //     matched + unmatched                    == eligible
  //
  // The first is used because it partitions every comment in the run into the
  // four outcome buckets the panel actually displays, so a double count in any
  // of them shows up. Caveat recorded honestly: failed_comments was 0 on all
  // four runs, so the placement of `failed` in this partition is consistent with
  // the data but not positively exercised by it.
  function accountingMismatch(overview) {
    const total = Number(overview.total_comments || 0);
    const parts =
      Number(overview.matched_comments || 0) +
      Number(overview.unmatched_comments || 0) +
      Number(overview.excluded_comments || 0) +
      Number(overview.failed_comments || 0);
    return parts === total ? null : { total: total, parts: parts };
  }

  const COUNT_ROWS = [
    ["Comments in run", "total_comments", "every comment the run considered"],
    ["Eligible", "eligible_comments", "passed spam and content filtering"],
    ["Matched", "matched_comments", "placed on at least one transcript segment"],
    ["Unmatched", "unmatched_comments", "eligible, but no segment passed the threshold"],
    ["Excluded", "excluded_comments", "spam, off-topic or no analysable text"],
    ["Failed", "failed_comments", "could not be processed"],
  ];

  const MATCH_ROWS = [
    ["Semantic matches", "semantic_match_count", "placed by meaning"],
    ["Timestamp matches", "timestamp_match_count", "placed by an explicit timestamp"],
    [
      "Timestamp-only matches",
      "timestamp_only_match_count",
      "placed by timestamp with no semantic support",
    ],
    ["Conflicts", "conflict_count", "semantic and timestamp evidence disagreed"],
    ["Accepted segment matches", "accepted_segment_match_count", "comment-to-segment links kept"],
    ["Reused from cache", "reused_comment_count", "decisions carried over unchanged"],
    ["Newly computed", "newly_processed_comment_count", "decisions computed in this run"],
  ];

  /**
   * Where every comment in the run ended up, as one bar and one legend.
   *
   * The four parts are the run's own counts and they partition the total, so
   * the bar is the whole set of comments and nothing is counted twice. A part
   * with no comments is left out of both the bar and the legend.
   */
  const SPLIT_PARTS = [
    ["matched_comments", "a", "matched to a moment"],
    ["unmatched_comments", "b", "not about one moment"],
    ["excluded_comments", "c", "spam, off-topic or no usable text"],
    ["failed_comments", "d", "could not be processed"],
  ];

  function splitBar(overview) {
    const wrap = node("div", "accounting-split-wrap");
    const bar = node("div", "accounting-split");
    bar.setAttribute("aria-hidden", "true");
    const legend = node("div", "accounting-split-key");
    SPLIT_PARTS.forEach(([field, cls, label]) => {
      const count = Number(overview[field] || 0);
      if (count <= 0) return;
      const slice = node("i", `accounting-slice accounting-slice-${cls}`);
      slice.style.flex = String(count);
      bar.appendChild(slice);
      const item = node("span", "accounting-key-item");
      item.appendChild(node("i", `accounting-slice accounting-slice-${cls}`));
      item.appendChild(node("span", null, `${count} ${label}`));
      legend.appendChild(item);
    });
    wrap.appendChild(bar);
    wrap.appendChild(legend);
    return wrap;
  }

  function countGrid(overview, rows) {
    const grid = node("div", "accounting-grid");
    rows.forEach(([label, field, hint]) => {
      const cell = node("div", "accounting-cell");
      cell.appendChild(node("span", "accounting-value", Number(overview[field] || 0)));
      cell.appendChild(node("span", "accounting-label", label));
      cell.appendChild(node("span", "accounting-hint", hint));
      grid.appendChild(cell);
    });
    return grid;
  }

  /**
   * Render the comment-accounting panel.
   *
   * Hidden entirely when there is no run to account for: zeros would read as
   * "nothing matched" rather than "nothing was analysed".
   */
  function renderAccounting(container, overview) {
    if (!container) return;
    clear(container);
    if (!overview || overview.run_id == null) return;

    const panel = node("div", "accounting-panel");

    const head = node("div", "accounting-head");
    head.appendChild(node("h2", "accounting-title", "Where the other comments went"));
    panel.appendChild(head);

    const total = Number(overview.total_comments || 0);
    panel.appendChild(
      node(
        "p",
        "accounting-sub",
        `Every one of the ${total} comment${total === 1 ? "" : "s"} is counted once.`
      )
    );
    panel.appendChild(splitBar(overview));

    const mismatch = accountingMismatch(overview);
    if (mismatch) {
      panel.appendChild(
        node(
          "p",
          "accounting-mismatch",
          `⚠ These counts do not add up: matched + unmatched + excluded + failed = ` +
            `${mismatch.parts}, but the run reports ${mismatch.total} comments. ` +
            `Treat the breakdown below as unreliable.`
        )
      );
    }

    // Every count the run reports, and the run's own id and status: true, but
    // machinery. One place for it, at the foot of the page.
    const technical = document.getElementById("acc-technical");
    if (technical) {
      clear(technical);
      technical.appendChild(
        node(
          "p",
          "technical-line",
          `Run ${overview.run_id} · ${overview.result_status || "—"}`
        )
      );
      technical.appendChild(countGrid(overview, COUNT_ROWS));
      technical.appendChild(node("div", "accounting-subhead", "How the matches were made"));
      technical.appendChild(countGrid(overview, MATCH_ROWS));
    }

    const flags = node("div", "accounting-flags");
    if (overview.is_degraded) {
      flags.appendChild(node("span", "terminal-badge badge-negative", "DEGRADED"));
    }
    if (overview.retry_recommended) {
      flags.appendChild(node("span", "terminal-badge badge-negative", "RETRY RECOMMENDED"));
    }
    if (technical) {
      if (overview.cache_eligible) {
        technical.appendChild(node("p", "technical-line", "Cacheable: yes"));
      }
      if (overview.semantic_status) {
        technical.appendChild(
          node("p", "technical-line", `Semantic status: ${overview.semantic_status}`)
        );
      }
    }
    if (flags.childNodes.length) panel.appendChild(flags);

    const warnings = (overview.warnings || []).filter(Boolean);
    if (warnings.length) {
      const wrap = node("div", "accounting-warnings");
      wrap.appendChild(node("div", "accounting-subhead", "Warnings from this run"));
      const ul = node("ul", null);
      warnings.forEach((text) => ul.appendChild(node("li", null, String(text))));
      wrap.appendChild(ul);
      panel.appendChild(wrap);
    }

    container.appendChild(panel);
  }

  return {
    renderStrip,
    renderAccounting,
    reasonText,
    accountingMismatch,
    STATUS_META,
    REASON_LABELS,
  };
})();
