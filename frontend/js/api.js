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

  async function getJson(path) {
    return handleResponse(await fetch(path));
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
      })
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
    getCommentAlignmentMatches,
    getCommentAlignmentMatch,
    getCommentAlignmentRuns,
    getCommentAlignmentRun,
    cancelCommentAlignment,
    getSentimentTimeline,
  };
})();
