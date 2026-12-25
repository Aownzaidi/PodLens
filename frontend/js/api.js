// Thin wrapper around the PodLens REST API. All frontend-backend
// communication goes through this module; no direct database access.
const PodLensApi = (() => {
  const BASE = "/api";

  async function handleResponse(response) {
    if (!response.ok) {
      // Session gone (expired cookie, server restarted without SECRET_KEY, signed
      // out in another tab). Every /api/* call funnels through here, so this one
      // place covers the whole surface. PodLensAuth guards against several
      // concurrent failures each starting their own navigation.
      if (response.status === 401 && typeof PodLensAuth !== "undefined") {
        PodLensAuth.redirectToLogin();
      }
      let detail = `Request failed with status ${response.status}`;
      try {
        const body = await response.json();
        if (body && body.detail) {
          if (typeof body.detail === "string") {
            detail = body.detail;
          } else if (Array.isArray(body.detail)) {
            detail = body.detail
              .map((item) => {
                if (typeof item === "string") return item;
                if (item && item.msg) {
                  return item.msg.replace(/^Value error,\s*/i, "");
                }
                return JSON.stringify(item);
              })
              .join("\n");
          } else if (typeof body.detail === "object") {
            detail = body.detail.msg || JSON.stringify(body.detail);
          }
        }
      } catch (_) {
        // ignore JSON parse failure, keep generic message
      }
      const error = new Error(detail);
      // Callers that must distinguish 409 (a run is already active) from 503 (at
      // capacity) need the code, which the detail string alone does not carry.
      error.status = response.status;
      throw error;
    }
    return response.json();
  }

  async function startAnalysis(url) {
    const response = await fetch(`${BASE}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    return handleResponse(response);
  }

  async function getStatus(analysisId) {
    const response = await fetch(`${BASE}/analysis/${analysisId}/status`);
    return handleResponse(response);
  }

  async function getDashboard(analysisId) {
    const response = await fetch(`${BASE}/analysis/${analysisId}/dashboard`);
    return handleResponse(response);
  }

  async function getComments(analysisId, { spam, sentiment, search, page, pageSize }) {
    const params = new URLSearchParams();
    if (spam) params.set("spam", spam);
    if (sentiment) params.set("sentiment", sentiment);
    if (search) params.set("search", search);
    params.set("page", page || 1);
    params.set("page_size", pageSize || 25);

    const response = await fetch(`${BASE}/analysis/${analysisId}/comments?${params.toString()}`);
    return handleResponse(response);
  }

  async function getReport(analysisId) {
    const response = await fetch(`${BASE}/analysis/${analysisId}/report`);
    return handleResponse(response);
  }

  async function getHistory() {
    const response = await fetch(`${BASE}/history`);
    return handleResponse(response);
  }

  async function deleteHistory(videoId) {
    const response = await fetch(`${BASE}/history/${encodeURIComponent(videoId)}`, {
      method: "DELETE",
    });
    return handleResponse(response);
  }

  // -------------------------------------------------------------------------
  // Module A: transcript, comment alignment (Phase 4), sentiment timeline (Phase 5)
  //
  // Every endpoint below is keyed on video_id, not analysis_id. PodLensApp keeps
  // the active video_id alongside the active analysis_id (see app.js); callers
  // must pass that, never an analysis id.
  // -------------------------------------------------------------------------

  function vid(videoId) {
    return encodeURIComponent(videoId);
  }

  function withParams(path, params) {
    const search = new URLSearchParams();
    Object.entries(params || {}).forEach(([key, value]) => {
      // Explicit false and 0 are meaningful here (verify_currentness=false,
      // offset=0), so only null/undefined/"" are dropped.
      if (value === null || value === undefined || value === "") return;
      search.set(key, String(value));
    });
    const qs = search.toString();
    return qs ? `${path}?${qs}` : path;
  }

  // --- In-memory read cache -------------------------------------------------
  //
  // Keeps already-loaded page data for the session so switching back to a tab
  // does not refetch it. Memory only -- deliberately NOT localStorage: this
  // holds another user's data if two accounts share a browser, and it must not
  // outlive the tab or survive a sign-out.
  //
  // Only endpoints whose answer is fixed for a given analysis/run are cached.
  // The alignment status and overview endpoints are excluded on purpose: the
  // poller calls them to watch a run progress and must always see fresh data.
  const CACHEABLE = [
    /\/analysis\/\d+\/dashboard/,
    /\/analysis\/\d+\/report/,
    /\/analysis\/\d+\/comments/,
    /\/sentiment-timeline/,
    /\/comment-alignment\/matches/,
    /\/videos\/[^/]+\/transcript(\?|$)/,
  ];

  const readCache = new Map();
  // Requests for a cacheable path that have not resolved yet. Two callers asking
  // for the same path at the same moment share one request -- the Timeline view
  // starts six reads at once and both the view and the matches module need the
  // transcript, which must go over the wire only once.
  const inflight = new Map();
  // Incremented by clearCache(). A read that started before the clear must not
  // write its now-stale value into the cache afterwards.
  let generation = 0;
  // Modules holding speculative reads (prefetches) register here so clearCache()
  // can drop them; a prefetched promise is not in readCache and would otherwise
  // survive the clear and be rendered as if it were fresh.
  const cacheClearedListeners = [];

  function isCacheable(path) {
    return CACHEABLE.some((re) => re.test(path));
  }

  /** Register a callback run on every clearCache(), to drop prefetched reads. */
  function onCacheCleared(fn) {
    if (typeof fn === "function") cacheClearedListeners.push(fn);
  }

  /** Drop everything. Called on any event that can change stored results. */
  function clearCache() {
    generation += 1;
    readCache.clear();
    // An in-flight read started before the clear may already be stale, so it
    // must not be handed to a caller that asks after the clear either.
    inflight.clear();
    cacheClearedListeners.forEach((fn) => {
      try {
        fn();
      } catch (_) {
        // a listener must not stop the rest of the cache being cleared
      }
    });
  }

  async function getJson(path, options = {}) {
    const useCache = options.cache !== false && isCacheable(path);
    // options.refresh: go to the server even though a value is stored, and
    // replace the stored one. Used when the caller has found the cached answer to
    // describe the wrong run.
    if (useCache && options.refresh !== true) {
      if (readCache.has(path)) return readCache.get(path);
      if (inflight.has(path)) return inflight.get(path);
    }

    if (!useCache) return handleResponse(await fetch(path));

    const startedAt = generation;
    // Store the resolved value, not the promise: a failed request must not be
    // remembered as the answer for the rest of the session.
    const promise = (async () => {
      const value = await handleResponse(await fetch(path));
      if (startedAt === generation) readCache.set(path, value);
      return value;
    })();
    inflight.set(path, promise);
    try {
      return await promise;
    } finally {
      if (inflight.get(path) === promise) inflight.delete(path);
    }
  }

  // --- Transcript (needed to render segment text next to matched comments) ---

  async function getTranscriptStatus(videoId) {
    return getJson(`${BASE}/videos/${vid(videoId)}/transcript/status`);
  }

  /**
   * Resolved transcript plus ordered segments.
   *
   * NOTE: this endpoint has no transcript_id parameter -- it always returns the
   * currently SELECTED transcript. Callers that need the transcript a specific
   * alignment run used must compare the returned `transcript.id` with the run's
   * `transcript_id` and warn on mismatch rather than joining segment ids across
   * two different transcripts. See PodLensApi.segmentsMatchRun below.
   */
  async function getTranscript(videoId) {
    return getJson(`${BASE}/videos/${vid(videoId)}/transcript`);
  }

  async function getTranscriptVersions(videoId) {
    return getJson(`${BASE}/videos/${vid(videoId)}/transcripts`);
  }

  async function acquireTranscriptCaptions(videoId, { language, forceRefresh } = {}) {
    const body = {};
    if (language) body.language = language;
    if (forceRefresh !== undefined) body.force_refresh = !!forceRefresh;
    const response = await fetch(`${BASE}/videos/${vid(videoId)}/transcript/acquire-captions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return handleResponse(response);
  }

  async function uploadTranscriptFile(videoId, file, language) {
    const form = new FormData();
    form.append("file", file);
    if (language) form.append("language", language);
    const response = await fetch(`${BASE}/videos/${vid(videoId)}/transcript/upload`, {
      method: "POST",
      body: form,
    });
    return handleResponse(response);
  }

  async function uploadTranscriptAudio(videoId, file, language) {
    const form = new FormData();
    form.append("file", file);
    if (language) form.append("language", language);
    const response = await fetch(`${BASE}/videos/${vid(videoId)}/transcript/audio`, {
      method: "POST",
      body: form,
    });
    return handleResponse(response);
  }

  /**
   * True when a transcript detail payload belongs to the given run's transcript.
   * Returns false when either side is missing, so the caller warns instead of
   * silently joining mismatched segment ids.
   */
  function segmentsMatchRun(transcriptDetail, runTranscriptId) {
    const detailId = transcriptDetail && transcriptDetail.transcript
      ? transcriptDetail.transcript.id
      : null;
    if (detailId === null || detailId === undefined) return false;
    if (runTranscriptId === null || runTranscriptId === undefined) return false;
    return Number(detailId) === Number(runTranscriptId);
  }

  // --- Phase 4: comment alignment ---

  async function startCommentAlignment(videoId, { transcriptId, forceReprocess } = {}) {
    const body = {};
    if (transcriptId !== null && transcriptId !== undefined) body.transcript_id = transcriptId;
    if (forceReprocess !== undefined) body.force_reprocess = !!forceReprocess;

    const response = await fetch(`${BASE}/videos/${vid(videoId)}/comment-alignment/process`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return handleResponse(response);
  }

  async function getCommentAlignmentStatus(videoId, { jobId, transcriptId } = {}) {
    return getJson(
      withParams(`${BASE}/videos/${vid(videoId)}/comment-alignment/status`, {
        job_id: jobId,
        transcript_id: transcriptId,
      })
    );
  }

  async function getCommentAlignmentOverview(videoId, { transcriptId } = {}) {
    return getJson(
      withParams(`${BASE}/videos/${vid(videoId)}/comment-alignment`, {
        transcript_id: transcriptId,
      })
    );
  }

  async function getCommentAlignmentMatches(videoId, options = {}) {
    return getJson(
      withParams(`${BASE}/videos/${vid(videoId)}/comment-alignment/matches`, {
        transcript_id: options.transcriptId,
        run_id: options.runId,
        limit: options.limit,
        offset: options.offset,
        decision_status: options.decisionStatus,
        alignment_source: options.alignmentSource,
        spam_status: options.spamStatus,
        sort_by: options.sortBy,
        sort_order: options.sortOrder,
        // Omitted (server default true) unless the caller opts out because it
        // already has the status for this run from the overview endpoint.
        include_currentness:
          options.includeCurrentness === false ? "false" : undefined,
      })
    );
  }

  async function getCommentAlignmentMatch(videoId, commentId, options = {}) {
    return getJson(
      withParams(
        `${BASE}/videos/${vid(videoId)}/comment-alignment/matches/${encodeURIComponent(commentId)}`,
        { transcript_id: options.transcriptId, run_id: options.runId }
      )
    );
  }

  async function getCommentAlignmentRuns(videoId, options = {}) {
    return getJson(
      withParams(`${BASE}/videos/${vid(videoId)}/comment-alignment/runs`, {
        transcript_id: options.transcriptId,
        limit: options.limit,
        offset: options.offset,
      })
    );
  }

  async function getCommentAlignmentRun(videoId, runId, options = {}) {
    return getJson(
      withParams(
        `${BASE}/videos/${vid(videoId)}/comment-alignment/runs/${encodeURIComponent(runId)}`,
        { transcript_id: options.transcriptId }
      )
    );
  }

  async function cancelCommentAlignment(videoId, { jobId } = {}) {
    const body = {};
    if (jobId) body.job_id = jobId;
    const response = await fetch(`${BASE}/videos/${vid(videoId)}/comment-alignment/cancel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return handleResponse(response);
  }

  // --- Phase 5: sentiment timeline ---

  /**
   * Bucket parameters are mode-dependent: bucket_seconds applies in "timestamp"
   * mode and bucket_count in "estimated_relative" mode. Passing the other one is
   * not an error -- the server echoes it under parameters.ignored with a warning
   * -- so the caller does not need to know the mode in advance. Out-of-range
   * values are still rejected with 422.
   */
  async function getSentimentTimeline(videoId, options = {}) {
    return getJson(
      withParams(`${BASE}/videos/${vid(videoId)}/sentiment-timeline`, {
        transcript_id: options.transcriptId,
        bucket_seconds: options.bucketSeconds,
        bucket_count: options.bucketCount,
        min_sample: options.minSample,
        position_basis: options.positionBasis,
        verify_currentness: options.verifyCurrentness,
        include_segments: options.includeSegments,
      }),
      { refresh: options.refresh === true }
    );
  }

  return {
    startAnalysis,
    getStatus,
    getDashboard,
    getComments,
    getReport,
    getHistory,
    deleteHistory,
    // Module A
    getTranscriptStatus,
    getTranscript,
    getTranscriptVersions,
    acquireTranscriptCaptions,
    uploadTranscriptFile,
    uploadTranscriptAudio,
    segmentsMatchRun,
    startCommentAlignment,
    getCommentAlignmentStatus,
    getCommentAlignmentOverview,
    clearCache,
    onCacheCleared,
    getCommentAlignmentMatches,
    getCommentAlignmentMatch,
    getCommentAlignmentRuns,
    getCommentAlignmentRun,
    cancelCommentAlignment,
    getSentimentTimeline,
  };
})();
