// Module A alignment view: trigger, progress and cancellation (Frontend Stage F2).
//
// SECURITY: every value rendered here -- video titles, transcript filenames,
// server messages, warnings and error text -- is untrusted. This module writes to
// the DOM through textContent only. It must never use innerHTML; a contract test
// (tests/test_frontend_api_contract.py) fails if an HTML sink appears in this file.
//
// POLLING: exactly one interval can exist at a time. startPolling() always calls
// stopPolling() first, and stopPolling() runs on every terminal lifecycle status,
// on cancel, on error, when the active video changes, and in teardown() when the
// user leaves the view.
const PodLensAlignment = (() => {
  const POLL_INTERVAL_MS = 2500;

  // The `lifecycle_status` field is a union of FOUR vocabularies, because
  // GET /comment-alignment/status and POST /process answer from whichever source
  // knows:
  //
  //   1. the job manager's own strings for a job it is still holding --
  //      "queued" (_ActiveAlignmentJobEntry's default), "running" (set when the
  //      worker starts) and "cancellation_requested";
  //   2. the orchestrator's AlignmentLifecycleStatus once the job is terminal
  //      ("completed", "cached_reused", "partial", "failed", ...);
  //   3. the persisted CommentAlignmentRunStatus of the latest run, when no job
  //      is on record ("semantic_only_completed", "no_eligible_comments", ...);
  //   4. two synthetic values, "not_started" and "interrupted_pending".
  //
  // Group 1 is the one that matters most and is easiest to miss: it is written
  // as bare strings rather than enum members, so enumerating the enums alone
  // misses "queued", "running" and "cancellation_requested" -- which is exactly
  // how an in-flight run was first mistaken for a finished one. The contract
  // test derives the full set from the endpoint source, not from the enums.
  //
  // Only these mean a run is still going, so only these keep the poller alive.
  // "pending" is the persisted status of a run whose worker is still active; an
  // abandoned one surfaces as "interrupted_pending" instead.
  const IN_FLIGHT_STATUSES = new Set([
    "queued",
    "running",
    "cancellation_requested",
    "accepted",
    "active",
    "pending",
  ]);

  const LIFECYCLE_MESSAGES = {
    // --- job manager states (bare strings, not enum members) ---
    queued: "Alignment job queued. Waiting for a worker…",
    running: "Alignment is running…",
    cancellation_requested:
      "Cancellation requested. The run stops at its next checkpoint…",
    // --- in-process job lifecycle ---
    accepted: "Alignment request accepted. Starting…",
    active: "Alignment is running…",
    completed: "Alignment completed. Comments have been mapped to transcript segments.",
    cached_reused:
      "Already up to date — the existing alignment result was reused, with nothing recomputed.",
    partial:
      "Alignment finished partially: some comments could not be processed. See the counts below; a retry may help.",
    unavailable:
      "Alignment could not run for this podcast. See the reason below; it usually means the transcript or comment analysis is not ready.",
    failed: "Alignment failed. See the error below; the run can be retried.",
    cancelled: "Alignment was cancelled. No result was written for this attempt.",
    busy_conflict:
      "An alignment run for this podcast is already in progress — showing that run instead of starting a second one.",
    // --- persisted run status of the latest run, when no job is on record ---
    pending: "An alignment run is in progress…",
    semantic_only_completed:
      "Alignment completed using semantic matching only — this transcript carries no usable timestamps, so comments are placed by episode progress.",
    timestamp_only_completed:
      "Alignment completed using explicit timestamps only; semantic matching was unavailable for this run.",
    partial_timestamp_only:
      "Alignment completed only partially, using explicit timestamps. A retry may produce a fuller result.",
    no_eligible_comments:
      "Alignment completed, but no comment was eligible for matching: every comment was spam, off-topic or had no analysable text.",
    // --- synthetic values from the status endpoint ---
    not_started: "No alignment has been run for this podcast yet.",
    interrupted_pending:
      "A previous alignment run was interrupted and left unfinished. Start it again to replace it.",
  };

  // HTTP outcomes the trigger endpoint can return that are not errors in the
  // usual sense, and so get their own wording rather than a raw detail string.
  const HTTP_MESSAGES = {
    409: "An alignment run for this podcast is already active (this happens when a second tab or a double click sends the same request). Showing the run that is already going.",
    503: "The alignment worker is at capacity right now. Nothing was started — try again in a moment.",
  };

  const STAGE_LABELS = {
    resolving_snapshot: "Resolving the transcript snapshot",
    recovering_stale_runs: "Recovering stale runs",
    checking_cache: "Checking for a reusable result",
    preparing_embeddings: "Preparing transcript and comment embeddings",
    matching_comments: "Matching comments to segments",
    persisting_result: "Saving the result",
    completed: "Completed",
    cancelled: "Cancelled",
    failed: "Failed",
  };

  // ---- State -------------------------------------------------------------
  // viewVideoId is the video the rendered state belongs to. It is compared with
  // the app's active video on every load and on every change notification, so a
  // history click can never leave one video's progress on screen under another
  // video's title.
  let pollTimer = null;
  let pollInFlight = false;
  let pollGeneration = 0;
  let viewVideoId = null;
  let activeJobId = null;
  let transcriptId = null;
  let busy = false;

  // ---- Small DOM helpers (textContent only) ------------------------------

  function el(id) {
    return document.getElementById(id);
  }

  function setText(id, text) {
    const node = el(id);
    if (node) node.textContent = text == null ? "" : String(text);
  }

  function show(id, visible) {
    const node = el(id);
    if (node) node.hidden = !visible;
  }

  /**
   * Say what the run is doing -- but only where it is worth a reader's time.
   *
   * A run that simply finished tells the reader nothing the chart below does
   * not already show, and a standing "Alignment completed" banner pushes the
   * findings down the page. Those lines go into Technical details instead, and
   * the box at the top is left empty (and hidden, so there is no blank card).
   * Everything the reader does need -- a run in progress, cancelled, failed,
   * partial, or one that could not run at all -- still appears at the top.
   */
  function setMessage(text, quiet) {
    const slot = el("al-technical");
    if (slot) {
      while (slot.firstChild) slot.removeChild(slot.firstChild);
      if (quiet && text) {
        const line = document.createElement("p");
        line.className = "technical-line";
        line.textContent = String(text);
        slot.appendChild(line);
      }
    }
    const visible = quiet ? "" : text || "";
    setText("alignment-message", visible);
    show("alignment-message", !!visible);
  }

  // Statuses that mean "it worked, there is nothing to do": their sentence is
  // filed under Technical details rather than shown above the findings.
  const QUIET_STATUSES = new Set([
    "completed",
    "cached_reused",
    "semantic_only_completed",
    "timestamp_only_completed",
    "no_eligible_comments",
  ]);

  function setError(text) {
    setText("alignment-error", text ? `⚠ ${text}` : "");
    show("alignment-error", !!text);
  }

  function setProgress(visible, text, stage) {
    show("alignment-progress", visible);
    if (visible) {
      setText("alignment-progress-text", text || "Working…");
      setText("alignment-progress-stage", stage ? STAGE_LABELS[stage] || stage : "");
    }
  }

  function setButtons({ canRun, canCancel }) {
    const run = el("alignment-run-btn");
    const force = el("alignment-force-btn");
    const cancel = el("alignment-cancel-btn");
    if (run) run.disabled = !canRun;
    if (force) force.disabled = !canRun;
    if (cancel) cancel.hidden = !canCancel;
  }

  function isViewVisible() {
    const view = el("view-alignment");
    return !!view && !view.hidden;
  }

  // ---- Polling -----------------------------------------------------------

  function stopPolling() {
    if (pollTimer !== null) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    pollInFlight = false;
    pollGeneration += 1;
  }

  function startPolling(videoId) {
    stopPolling(); // never two intervals at once
    pollTimer = setInterval(() => pollOnce(videoId), POLL_INTERVAL_MS);
    pollOnce(videoId);
  }

  async function pollOnce(videoId) {
    // A video switch between ticks must not apply this tick's result, and do not
    // pile up concurrent status requests if the previous poll is still in flight.
    if (videoId !== viewVideoId) {
      stopPolling();
      return;
    }
    if (pollInFlight) return;
    const gen = pollGeneration;
    pollInFlight = true;
    try {
      // Poll by job_id: that asks the job manager about *this* job, rather than
      // asking the database what the latest run happens to be. Without it the
      // poller reads a persisted run status and can mistake an in-flight job for
      // a finished one. Only load() resumes without a job_id, because on entering
      // the view there is no job id to use yet.
      const status = await PodLensAlignment.fetchStatus(videoId, activeJobId);
      if (gen !== pollGeneration || videoId !== viewVideoId) {
        if (videoId !== viewVideoId) stopPolling();
        return;
      }
      pollInFlight = false;
      applyStatus(status);
    } catch (err) {
      if (gen !== pollGeneration) return;
      stopPolling();
      busy = false;
      setProgress(false);
      setError(`Could not read the alignment status: ${err.message}`);
      setButtons({ canRun: true, canCancel: false });
      // The job may still have finished and written a result, so show whatever
      // the overview reports rather than leaving stale counters on screen.
      refreshOverview(videoId);
    } finally {
      if (gen === pollGeneration) pollInFlight = false;
    }
  }

  /**
   * How much of the result came from cache, taken from the response counters.
   *
   * The lifecycle status alone does not tell you this. A plain re-align of an
   * already-current podcast reports "completed" with reused_comment_count equal
   * to the comment count and newly_processed_comment_count 0 -- every decision
   * came from cache even though the whole-run short-circuit ("cached_reused",
   * reused_cached=true) did not fire. Reporting the counters is accurate for
   * both paths; claiming one or the other from the status string is not.
   */
  function reuseSuffix(status) {
    const reused = Number(status.reused_comment_count || 0);
    const fresh = Number(status.newly_processed_comment_count || 0);
    if (reused === 0 && fresh === 0) return "";
    if (fresh === 0) return ` All ${reused} comment decisions were reused from cache.`;
    if (reused === 0) return ` ${fresh} comment decisions were computed.`;
    return ` ${fresh} comment decisions computed, ${reused} reused from cache.`;
  }

  function applyStatus(status, startedOverview) {
    const lifecycle = status.lifecycle_status;
    const wasBusy = busy;
    activeJobId = status.job_id || activeJobId;

    if (!IN_FLIGHT_STATUSES.has(lifecycle)) {
      stopPolling();
      busy = false;
      if (wasBusy) {
        // A job this view was following has just finished, so everything stored
        // for this analysis describes the previous run. Clearing here -- before
        // refreshOverview() starts the new reads -- is what makes the reload
        // below fetch the new run rather than re-serve the old one. It also
        // drops any prefetch that was started while the run was still going.
        PodLensApi.clearCache();
        startedOverview = null;
      }
      setProgress(false);
      setMessage(
        (LIFECYCLE_MESSAGES[lifecycle] || `Alignment status: ${lifecycle}`) +
          reuseSuffix(status),
        QUIET_STATUSES.has(lifecycle)
      );
      setError(status.error_message || "");
      setButtons({ canRun: true, canCancel: false });
      // Phase 4 counters and the Phase 5 timeline come from the overview and
      // timeline endpoints, which F3 and F4 render into the containers below.
      refreshOverview(viewVideoId, startedOverview);
      return;
    }

    // Refresh the strip once on entering the in-flight state, so it reads
    // "Running" rather than the previous run's status -- but not on every tick:
    // the overview runs full currentness verification (~20 ms) on each call, and
    // its answer cannot change while the run is in progress.
    if (!busy) refreshOverview(viewVideoId, startedOverview);

    busy = true;
    setError("");
    setMessage(LIFECYCLE_MESSAGES[lifecycle] || "");
    setProgress(
      true,
      status.cancel_requested ? "Cancelling…" : LIFECYCLE_MESSAGES[lifecycle] || "Working…",
      status.execution_stage
    );
    setButtons({ canRun: false, canCancel: !status.cancel_requested });
  }

  // ---- Loading -----------------------------------------------------------

  // Keeps a rejection handled even where a guard returns early, so a read this
  // view abandons can never surface as an unhandled promise rejection. unwrap()
  // re-throws it at the await, so the existing error handling is unchanged.
  const FAILED = Symbol("failed");
  const hold = (p) => p.catch((err) => ({ [FAILED]: err }));
  const unwrap = (v) => {
    if (v && typeof v === "object" && FAILED in v) throw v[FAILED];
    return v;
  };

  /**
   * Kick off the timeline, matches and comments reads and put each section's
   * loading placeholder up. Safe to call more than once: every prefetch is a
   * no-op once that data is loaded or already in flight for this video.
   */
  function startSectionReads(videoId) {
    if (typeof PodLensTimeline !== "undefined") {
      PodLensTimeline.prefetch(videoId);
      PodLensTimeline.showLoading(videoId);
    }
    if (typeof PodLensMatches !== "undefined") {
      PodLensMatches.prefetch(videoId);
      PodLensMatches.showLoading(videoId);
    }
  }

  async function refreshOverview(videoId, startedOverview) {
    // Start the reads that do not depend on the overview *before* awaiting it:
    // the timeline, the transcript, the matches and the comments. Each section
    // renders as soon as its own data arrives; the matches are validated against
    // the overview's run once it lands (and refetched once if they disagree).
    // Each prefetch is a no-op when that data is already loaded for this video.
    startSectionReads(videoId);
    try {
      // load() starts the overview at the same moment as everything else, and
      // hands the in-flight promise down here rather than having it issued a
      // second time once the status read has answered.
      const overview = startedOverview
        ? unwrap(await startedOverview)
        : await PodLensApi.getCommentAlignmentOverview(videoId);
      if (videoId !== viewVideoId) return;
      transcriptId = overview.transcript_id;
      renderCurrentness(overview);
    } catch (err) {
      if (videoId !== viewVideoId) return;
      renderCurrentness(null);
      setError(`Could not load the alignment overview: ${err.message}`);
    }
  }

  function renderCurrentness(overview) {
    const strip = el("alignment-currentness");
    const accounting = el("alignment-accounting");
    if (!overview) {
      PodLensCurrentness.renderStrip(strip, null, []);
      PodLensCurrentness.renderAccounting(accounting, null);
      PodLensTimeline.reset();
      PodLensMatches.reset();
      return;
    }
    // The overview endpoint always runs full verification, so its status is the
    // single source of truth for the strip. The action it may offer is plain
    // alignment, which reuses still-valid decisions instead of recomputing all.
    PodLensCurrentness.renderStrip(
      strip,
      overview.currentness_status,
      overview.currentness_reasons,
      { onAlign: () => trigger(false) }
    );
    PodLensCurrentness.renderAccounting(accounting, overview);
    // The timeline is always requested with verify_currentness=true, and is
    // given the overview so it can note a disagreement between the two statuses.
    PodLensTimeline.refresh(viewVideoId, overview);
    // Re-fetches only when the video or the run id changed; otherwise it leaves
    // the already-built spine (and any open detail panel) alone.
    PodLensMatches.refresh(viewVideoId, overview);
  }

  let ingestBusy = false;

  function setIngestStatus(text) {
    setText("alignment-ingest-status", text || "");
    show("alignment-ingest-status", !!text);
  }

  function setIngestControlsDisabled(disabled) {
    ["alignment-upload-transcript-btn", "alignment-upload-audio-btn", "alignment-fetch-captions-btn"].forEach(
      (id) => {
        const node = el(id);
        if (node) node.disabled = !!disabled;
      }
    );
  }

  async function refreshIngestCapabilities(videoId) {
    if (typeof PodLensApi.getTranscriptStatus !== "function") return;
    try {
      const st = await PodLensApi.getTranscriptStatus(videoId);
      if (videoId !== viewVideoId) return;
      const audioBtn = el("alignment-upload-audio-btn");
      const audioInput = el("alignment-audio-file");
      const hint = el("alignment-whisper-hint");
      if (st && st.whisper_available === false) {
        if (audioBtn) audioBtn.disabled = true;
        if (audioInput) audioInput.disabled = true;
        if (hint) {
          hint.textContent =
            "Automatic transcription is not set up on this server. Upload a transcript file instead.";
          hint.hidden = false;
        }
      } else {
        if (audioBtn) audioBtn.disabled = ingestBusy;
        if (audioInput) audioInput.disabled = false;
        if (hint) {
          hint.textContent = "";
          hint.hidden = true;
        }
      }
    } catch (_) {
      // ignore optional capability lookup error
    }
  }

  function clearViewState() {
    stopPolling();
    activeJobId = null;
    transcriptId = null;
    busy = false;
    ingestBusy = false;
    setMessage("");
    setError("");
    setIngestStatus("");
    show("alignment-transcript-panel", false);
    setProgress(false);
    setText("alignment-video-title", "");
    setText("alignment-video-id", "");
    setText("alignment-transcript-line", "");
    renderCurrentness(null);
    setText("alignment-timeline", "");
    setText("alignment-matches", "");
    setButtons({ canRun: false, canCancel: false });
  }

  /** Entered the view, or the active video changed while it was open. */
  async function load() {
    const videoId = PodLensApp.getActiveVideoId();

    if (videoId !== viewVideoId) {
      clearViewState();
      viewVideoId = videoId;
    }
    if (!videoId) return;

    setText("alignment-video-title", PodLensApp.getActiveVideoTitle() || "Selected podcast");
    setText("alignment-video-id", videoId);

    // All six reads this view needs start here, at the same moment: the
    // transcript, the alignment status, the overview, and -- via
    // startSectionReads -- the sentiment timeline, the matches and the comments.
    // None of them waits for another. The transcript was previously awaited
    // before the status, and the status before everything else, which left the
    // page loading in three serial stages.
    //
    // The transcript is requested exactly once even though this view and the
    // matches module both need it: PodLensApi.getJson shares one in-flight
    // request per cacheable path.
    const startedTranscript = hold(PodLensApi.getTranscript(videoId));
    const startedStatus = hold(PodLensApi.getCommentAlignmentStatus(videoId));
    const startedOverview = hold(PodLensApi.getCommentAlignmentOverview(videoId));
    startSectionReads(videoId);

    // Is there a transcript to align against at all?
    try {
      const detail = unwrap(await startedTranscript);
      if (videoId !== viewVideoId) return;
      const transcript = detail.transcript || {};
      transcriptId = transcript.id;
      setText(
        "alignment-transcript-line",
        `Transcript v${transcript.version_number} · ${transcript.segment_count} segments · ` +
          `${transcript.timestamp_available ? "real timestamps" : "no timestamps (episode progress only)"}`
      );
      show("alignment-transcript-panel", false);
      show("alignment-close-ingest-btn", true);
      setButtons({ canRun: true, canCancel: false });
    } catch (err) {
      if (videoId !== viewVideoId) return;
      transcriptId = null;
      setText(
        "alignment-transcript-line",
        "No transcript available for this podcast. Upload one or fetch captions below before aligning comments."
      );
      show("alignment-transcript-panel", true);
      show("alignment-close-ingest-btn", false);
      setButtons({ canRun: false, canCancel: false });
      refreshIngestCapabilities(videoId);
      // A missing transcript is an expected state, not an error banner.
      if (err.status !== 404) setError(err.message);
      // Without a transcript there is nothing for the other five reads to
      // describe, so their results are ignored. They are `hold`-wrapped (and the
      // section prefetches settle themselves), so dropping them is safe.
      PodLensTimeline.reset();
      PodLensMatches.reset();
      return;
    }

    // Pick up a run that is already in flight (e.g. started in another tab), and
    // otherwise report the state of the latest persisted run.
    try {
      const status = unwrap(await startedStatus);
      if (videoId !== viewVideoId) return;
      activeJobId = status.job_id || null;
      if (IN_FLIGHT_STATUSES.has(status.lifecycle_status)) {
        // A run is going: keep the existing polling behaviour. applyStatus()
        // clears the cache and reloads every section when the poller sees it
        // finish; the overview started above is used for the one strip refresh
        // it does on entering the in-flight state.
        applyStatus(status, startedOverview);
        startPolling(videoId);
        return;
      }
      // Nothing running: render the status and use the overview already in flight.
      applyStatus(status, startedOverview);
      return;
    } catch (err) {
      if (videoId !== viewVideoId) return;
      // Not fatal: the overview below is the authoritative view of the result.
      setMessage("");
    }

    refreshOverview(videoId, startedOverview);
  }

  function teardown() {
    // Leaving the view must leave no interval behind.
    stopPolling();
    setProgress(false);
  }

  /** Called by app.js whenever the active video changes, including deletion. */
  function onActiveVideoChanged(videoId) {
    if (videoId === viewVideoId) return;
    stopPolling();
    clearViewState();
    viewVideoId = null;
    if (isViewVisible()) load();
  }

  // ---- Actions -----------------------------------------------------------

  async function trigger(forceReprocess) {
    const videoId = viewVideoId;
    if (!videoId || busy) return;

    // Align / Force re-align produce a new run, so every cached read for this
    // analysis is about to be out of date.
    PodLensApi.clearCache();

    if (forceReprocess) {
      const ok = window.confirm(
        "Force a full re-alignment? This recomputes every comment for this podcast " +
          "instead of reusing the cached result, and takes several seconds."
      );
      if (!ok) return;
    }

    busy = true;
    setError("");
    setButtons({ canRun: false, canCancel: false });
    setProgress(true, "Submitting the alignment request…", null);

    try {
      const accepted = await PodLensApi.startCommentAlignment(videoId, {
        transcriptId: transcriptId,
        forceReprocess: !!forceReprocess,
      });
      if (videoId !== viewVideoId) return;
      activeJobId = accepted.job_id;
      setMessage(
        accepted.coalesced
          ? LIFECYCLE_MESSAGES.busy_conflict
          : LIFECYCLE_MESSAGES[accepted.lifecycle_status] || accepted.message || ""
      );
      // Offer Cancel straight away, from the 202 response itself. Waiting for the
      // first poll would hide it for up to one interval -- and on this hardware a
      // warm run finishes in a few seconds, so that is most of its lifetime.
      if (IN_FLIGHT_STATUSES.has(accepted.lifecycle_status)) {
        setProgress(
          true,
          LIFECYCLE_MESSAGES[accepted.lifecycle_status] || "Working…",
          accepted.execution_stage
        );
        setButtons({ canRun: false, canCancel: true });
      }
      startPolling(videoId);
    } catch (err) {
      if (videoId !== viewVideoId) return;
      busy = false;
      setProgress(false);
      setButtons({ canRun: true, canCancel: false });

      const known = HTTP_MESSAGES[err.status];
      if (err.status === 409) {
        // A run is already active: follow it rather than reporting a failure.
        //
        // 409 carries the active job's id only inside its detail string, which is
        // not worth parsing. Instead clear the job id and let the first poll run
        // without one: while a job is active, GET /status answers from the job
        // manager and returns that job's job_id, which applyStatus then adopts
        // for every later tick. Not clearing it would make the first poll ask
        // about the *previous*, already finished job and stop immediately.
        activeJobId = null;
        setMessage(known);
        setError("");
        startPolling(videoId);
      } else if (known) {
        setMessage(known);
        setError("");
      } else {
        setMessage("");
        setError(err.message);
      }
    }
  }

  async function cancel() {
    const videoId = viewVideoId;
    if (!videoId || !activeJobId) return;
    const cancelBtn = el("alignment-cancel-btn");
    if (cancelBtn) cancelBtn.disabled = true;
    try {
      const result = await PodLensApi.cancelCommentAlignment(videoId, { jobId: activeJobId });
      if (videoId !== viewVideoId) return;
      setMessage(
        result.cancel_requested
          ? "Cancellation requested. The run stops at its next checkpoint."
          : LIFECYCLE_MESSAGES[result.lifecycle_status] || result.message || ""
      );
    } catch (err) {
      if (videoId !== viewVideoId) return;
      setError(`Could not cancel the run: ${err.message}`);
    } finally {
      if (cancelBtn) cancelBtn.disabled = false;
    }
  }

  // ---- Transcript Ingestion Actions --------------------------------------

  async function handleUploadTranscript() {
    const videoId = viewVideoId;
    const input = el("alignment-transcript-file");
    if (!videoId || !input || ingestBusy) return;
    const file = input.files && input.files[0];
    if (!file) {
      setIngestStatus("Choose a .srt, .vtt, or .txt transcript file first.");
      return;
    }
    ingestBusy = true;
    setIngestControlsDisabled(true);
    setError("");
    setIngestStatus("Uploading and segmenting transcript…");
    try {
      PodLensApi.clearCache(); // a new transcript invalidates matches/timeline
      const res = await PodLensApi.uploadTranscriptFile(videoId, file);
      if (videoId !== viewVideoId) return;
      input.value = "";
      const tr = res.transcript || {};
      setIngestStatus(`Saved transcript v${tr.version_number || 1}.`);
      // Cleared again now the upload has finished: a read that started while it
      // was in flight (a prefetch, or the poller) may have been answered from the
      // pre-upload state, and load() below must not be served from it.
      PodLensApi.clearCache();
      await load();
    } catch (err) {
      if (videoId === viewVideoId) setIngestStatus(`Upload failed: ${err.message}`);
    } finally {
      ingestBusy = false;
      setIngestControlsDisabled(false);
      if (videoId === viewVideoId) refreshIngestCapabilities(videoId);
    }
  }

  async function handleUploadAudio() {
    const videoId = viewVideoId;
    const input = el("alignment-audio-file");
    if (!videoId || !input || ingestBusy) return;
    const file = input.files && input.files[0];
    if (!file) {
      setIngestStatus("Choose an audio file (.mp3, .wav, .m4a, .mp4, .webm, .ogg) first.");
      return;
    }
    ingestBusy = true;
    setIngestControlsDisabled(true);
    setError("");
    setIngestStatus("Transcribing the audio… this may take a moment.");
    try {
      PodLensApi.clearCache(); // a new transcript invalidates matches/timeline
      const res = await PodLensApi.uploadTranscriptAudio(videoId, file);
      if (videoId !== viewVideoId) return;
      input.value = "";
      const tr = res.transcript || {};
      setIngestStatus(`Whisper transcript saved (v${tr.version_number || 1}).`);
      PodLensApi.clearCache(); // see handleUploadTranscript: clear on finish too
      await load();
    } catch (err) {
      if (videoId === viewVideoId) setIngestStatus(`Audio transcription failed: ${err.message}`);
    } finally {
      ingestBusy = false;
      setIngestControlsDisabled(false);
      if (videoId === viewVideoId) refreshIngestCapabilities(videoId);
    }
  }

  async function handleFetchCaptions() {
    const videoId = viewVideoId;
    if (!videoId || ingestBusy) return;
    ingestBusy = true;
    setIngestControlsDisabled(true);
    setError("");
    setIngestStatus("Checking YouTube captions…");
    try {
      const res = await PodLensApi.acquireTranscriptCaptions(videoId, {});
      if (videoId !== viewVideoId) return;
      if (res.outcome_status === "available") {
        setIngestStatus(res.message || "YouTube captions acquired.");
        PodLensApi.clearCache(); // see handleUploadTranscript: clear on finish too
        await load();
      } else {
        setIngestStatus(
          res.message || "Captions could not be acquired; upload a transcript or audio file."
        );
      }
    } catch (err) {
      if (videoId === viewVideoId) setIngestStatus(`Caption fetch failed: ${err.message}`);
    } finally {
      ingestBusy = false;
      setIngestControlsDisabled(false);
      if (videoId === viewVideoId) refreshIngestCapabilities(videoId);
    }
  }

  // ---- Wiring ------------------------------------------------------------

  function init() {
    const run = el("alignment-run-btn");
    const force = el("alignment-force-btn");
    const cancelBtn = el("alignment-cancel-btn");
    const refresh = el("alignment-refresh-btn");
    const manageBtn = el("alignment-manage-transcript-btn");
    const closeIngestBtn = el("alignment-close-ingest-btn");
    const uploadTrBtn = el("alignment-upload-transcript-btn");
    const uploadAudioBtn = el("alignment-upload-audio-btn");
    const fetchCapBtn = el("alignment-fetch-captions-btn");

    if (run) run.addEventListener("click", () => trigger(false));
    if (force) force.addEventListener("click", () => trigger(true));
    if (cancelBtn) cancelBtn.addEventListener("click", () => cancel());
    // Refresh is an explicit "go and look again", so it must bypass the cache.
    if (refresh) {
      refresh.addEventListener("click", () => {
        PodLensApi.clearCache();
        load();
      });
    }
    if (manageBtn) {
      manageBtn.addEventListener("click", () => {
        const panel = el("alignment-transcript-panel");
        if (panel) {
          panel.hidden = !panel.hidden;
          if (!panel.hidden && viewVideoId) refreshIngestCapabilities(viewVideoId);
        }
      });
    }
    if (closeIngestBtn) {
      closeIngestBtn.addEventListener("click", () => show("alignment-transcript-panel", false));
    }
    if (uploadTrBtn) uploadTrBtn.addEventListener("click", () => handleUploadTranscript());
    if (uploadAudioBtn) uploadAudioBtn.addEventListener("click", () => handleUploadAudio());
    if (fetchCapBtn) {
      fetchCapBtn.addEventListener("click", () => {
        PodLensApi.clearCache(); // captions add a transcript version
        handleFetchCaptions();
      });
    }
  }

  return {
    init,
    load,
    teardown,
    onActiveVideoChanged,
    // Indirection so pollOnce can be exercised without a live interval.
    fetchStatus: (videoId, jobId) =>
      PodLensApi.getCommentAlignmentStatus(videoId, jobId ? { jobId } : {}),
  };
})();
