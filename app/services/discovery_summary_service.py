"""Whole-video AI summarization & bounded background job coordinator for Pod Discovery.

Implements a resilient 2-path summary architecture, summary first:
  1. Transcript Available (`YouTubeCaptionService` succeeds):
     - Acquires the full YouTube transcript via `caption_service.py`, reusing a
       transcript already stored for this video rather than calling any
       transcript API again.
     - Picks excerpts spread evenly across the whole episode and makes exactly
       one LLM call, then saves the summary, so the reader sees it in seconds.
     - Only then, on a background thread, embeds the segments and extracts
       topics via `embedding_service.py` + `topic_service.py`. The page fills
       the topics in by itself when they land; a failure there leaves the
       summary standing.
  2. Transcript Unavailable (captions disabled / blocked / missing):
     - Falls back gracefully to a Groq Metadata Quick Overview using the
       video's title, channel, duration, description, and parsed description
       chapters, clearly labeled `summary_mode="metadata_fallback"`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Event, Lock, Thread, Timer
from typing import Callable, Optional
from weakref import WeakKeyDictionary

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.exceptions import (
    LLMNotConfiguredError,
    PodLensError,
)
from app.database import repository
from app.database.connection import SessionLocal
from app.models.database_models import (
    TranscriptSegment,
    TranscriptSummaryStatus,
)
from app.services.caption_service import YouTubeCaptionService
from app.services.discovery_service import (
    DescriptionTimestamp,
    DiscoveryTopicSummaryItem,
    DiscoveryVideoCard,
    DiscoveryWholeVideoSummary,
    # Display-only tidying lives with the topics it tidies; re-exported here
    # because this module is where the discovery API reaches for topic helpers.
    clean_topic_label,
    clean_topic_text,
    ensure_discovery_video_metadata,
    format_seconds_timestamp,
    get_existing_whole_video_summary,
    parse_description_timestamps,
    save_metadata_overview_cache,
)
from app.services.embedding_service import get_shared_embedding_service
from app.services.summarization_service import (
    _supports_reasoning_effort,
    estimate_token_count,
)
from app.services.transcript_preparation_service import prepare_transcript
from app.services.topic_service import (
    TopicExtractionService,
    compute_transcript_content_hash,
)
from app.services.youtube_service import YouTubeService

logger = logging.getLogger(__name__)

# How many tokens of transcript excerpt the one summary call may carry. The
# excerpts are sampled evenly from start to finish, so this is a budget for
# "coverage of the whole episode", not for its first minutes.
_DISCOVERY_EXCERPT_TOKEN_BUDGET = 3400

# What a reader is told when the summary provider's limit is reached. It names
# no vendor, no model and no raw error -- those stay in the server log.
SUMMARY_BUSY_MESSAGE = (
    "Summaries are busy right now. Please try again in a few minutes."
)

_SECRET_REDACTION_PATTERNS = (
    re.compile(r"\bgsk_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{8,}", re.IGNORECASE),
)


class DiscoveryBusyError(PodLensError):
    """Raised when the single-process discovery summary queue is at capacity."""


class SummaryProviderBusyError(PodLensError):
    """Raised when the summary provider's own rate limit is reached.

    Carries only `SUMMARY_BUSY_MESSAGE`, so the reader never sees a provider
    name, a model name or a raw error however it is rendered.
    """

    def __init__(self, message: str = SUMMARY_BUSY_MESSAGE) -> None:
        super().__init__(message)


def _is_provider_rate_limited(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    if type(exc).__name__ in ("RateLimitError", "TooManyRequests"):
        return True
    text = str(exc).lower()
    return "rate limit" in text or "rate_limit" in text or "too many requests" in text


@dataclass
class _StepTimings:
    """One timing line per pipeline step, for answering "where did the minutes go".

    Holds nothing but step names, durations and counters -- no API key, no
    transcript text, no prompt -- so it is safe to log at INFO in any
    environment.
    """

    video_id: str
    steps: list[tuple[str, float]] = field(default_factory=list)
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    started_at: float = field(default_factory=time.monotonic)

    @contextmanager
    def step(self, name: str):
        started = time.monotonic()
        try:
            yield
        finally:
            elapsed = time.monotonic() - started
            self.steps.append((name, elapsed))
            logger.info(
                "discovery_timing video=%s step=%s seconds=%.2f",
                self.video_id,
                name,
                elapsed,
            )

    def record_llm(self, *, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self.llm_calls += 1
        self.llm_input_tokens += int(input_tokens or 0)
        self.llm_output_tokens += int(output_tokens or 0)

    def log_summary_visible(self) -> None:
        """The number the reader actually feels: press -> summary on the page."""
        logger.info(
            "discovery_timing video=%s TOTAL_summary_visible seconds=%.2f",
            self.video_id,
            time.monotonic() - self.started_at,
        )

    def log_total(self) -> None:
        total = sum(seconds for _, seconds in self.steps)
        logger.info(
            "discovery_timing video=%s TOTAL seconds=%.2f llm_calls=%d "
            "llm_input_tokens=%d llm_output_tokens=%d breakdown=%s",
            self.video_id,
            total,
            self.llm_calls,
            self.llm_input_tokens,
            self.llm_output_tokens,
            "; ".join(f"{name}={seconds:.2f}s" for name, seconds in self.steps),
        )


def _sanitize_error(message: object) -> str:
    text = str(message or "").strip() or "Unexpected error generating whole-video summary."
    text = _SECRET_REDACTION_PATTERNS[0].sub("[REDACTED_KEY]", text)
    text = _SECRET_REDACTION_PATTERNS[1].sub("[REDACTED_KEY]", text)
    text = _SECRET_REDACTION_PATTERNS[2].sub(r"\1[REDACTED_TOKEN]", text)
    return text[:600]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _extract_json_object(raw_text: str) -> dict | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _call_groq_json_with_fallback(
    *,
    api_key: str,
    api_base: str | None,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: float = 45.0,
    max_completion_tokens: int = 1600,
    client_override=None,
    timings: "_StepTimings | None" = None,
) -> dict:
    """Invoke Groq/OpenAI chat completions, automatically recovering from strict JSON 400s."""
    if client_override is not None:
        client = client_override
    else:
        from openai import OpenAI

        kwargs: dict = {"api_key": api_key.strip(), "timeout": float(timeout_seconds)}
        if api_base:
            kwargs["base_url"] = api_base
        client = OpenAI(**kwargs)

    base_kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_completion_tokens": int(max_completion_tokens),
        "timeout": float(timeout_seconds),
    }
    if _supports_reasoning_effort(model):
        base_kwargs["reasoning_effort"] = "low"

    raw_content: str = ""
    resp = None
    try:
        resp = client.chat.completions.create(
            **base_kwargs,
            response_format={"type": "json_object"},
        )
        raw_content = (
            resp.choices[0].message.content if getattr(resp, "choices", None) else ""
        ) or ""
    except Exception as exc:
        if _is_provider_rate_limited(exc):
            logger.warning("Summary provider limit reached: %s", _sanitize_error(exc))
            raise SummaryProviderBusyError() from exc
        status_code = getattr(exc, "status_code", None)
        if status_code == 400 or "json_validate_failed" in str(exc).lower():
            try:
                resp = client.chat.completions.create(**base_kwargs)
            except Exception as retry_exc:
                if _is_provider_rate_limited(retry_exc):
                    logger.warning(
                        "Summary provider limit reached: %s", _sanitize_error(retry_exc)
                    )
                    raise SummaryProviderBusyError() from retry_exc
                raise
            raw_content = (
                resp.choices[0].message.content if getattr(resp, "choices", None) else ""
            ) or ""
        else:
            raise

    if timings is not None:
        usage = getattr(resp, "usage", None)
        timings.record_llm(
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )

    parsed = _extract_json_object(raw_content)
    if parsed is not None:
        return parsed

    cleaned = raw_content.strip()
    if not cleaned:
        raise PodLensError("The summary came back empty. Try again.")
    return {
        "executive_summary": cleaned.split("\n\n")[0].strip(),
        "detailed_summary": cleaned,
        "key_takeaways": [],
    }


def _select_chronological_coverage_text(
    segments: list[TranscriptSegment],
    *,
    timestamp_available: bool,
    max_tokens: int = 3400,
) -> str:
    """Sample evenly across the entire podcast timeline within `max_tokens`."""
    if not segments:
        return ""

    total = len(segments)
    bucket_count = min(total, 24)
    lines: list[str] = []
    used_tokens = 0
    seen_indices: set[int] = set()

    # Uniform passes through all buckets so start, middle, and conclusion are evenly covered
    bucket_size = max(1.0, total / float(bucket_count))
    pass_offset = 0
    while used_tokens < max_tokens and len(seen_indices) < total:
        added_this_round = False
        for b in range(bucket_count):
            start_i = int(b * bucket_size)
            end_i = min(total, int((b + 1) * bucket_size))
            idx = start_i + pass_offset
            if idx >= end_i or idx in seen_indices:
                continue
            seg = segments[idx]
            text = " ".join((seg.text or "").split())
            if not text:
                seen_indices.add(idx)
                continue
            prefix = (
                f"[{format_seconds_timestamp(int(seg.start_seconds or 0))}] "
                if timestamp_available and seg.start_seconds is not None
                else f"[seg={seg.segment_index}] "
            )
            line = f"{prefix}{text}"
            tok = estimate_token_count(line) + 2
            if used_tokens + tok > max_tokens and lines:
                return "\n".join(lines)
            lines.append(line)
            seen_indices.add(idx)
            used_tokens += tok
            added_this_round = True
        if not added_this_round:
            break
        pass_offset += 1

    return "\n".join(lines)


def _generate_transcript_summary(
    *,
    session_factory: Callable[[], Session],
    cfg: Settings,
    video_id: str,
    card: DiscoveryVideoCard,
    transcript_id: int,
    api_key: str,
    api_base: str | None,
    summary_model: str,
    force_reprocess: bool = False,
    timings: "_StepTimings | None" = None,
    notify: Callable[[str], None] | None = None,
) -> None:
    """Pick excerpts across the whole episode, make one LLM call, save the summary.

    No embeddings and no topics: those cost about 80 seconds and the reader does
    not need them to start reading. They run afterwards, on their own thread.
    """
    timings = timings or _StepTimings(video_id=video_id)

    def _notify(stage: str) -> None:
        if notify is not None:
            notify(stage)

    with session_factory() as db, timings.step("read_transcript_segments"):
        transcript = repository.get_transcript_by_id(db, transcript_id)
        if transcript is None:
            raise PodLensError("Transcript vanished before summarization.")
        segments = repository.get_transcript_segments(db, transcript_id)
        timestamp_available = bool(transcript.timestamp_available)
        content_hash = compute_transcript_content_hash(segments, timestamp_available)
        condensed_excerpt = _select_chronological_coverage_text(
            segments,
            timestamp_available=timestamp_available,
            max_tokens=_DISCOVERY_EXCERPT_TOKEN_BUDGET,
        )

    _notify("writing_summary")
    system_prompt = (
        "You summarize full-length YouTube podcasts accurately from transcript excerpts "
        "sampled chronologically from start to finish. Respond ONLY with JSON containing keys: "
        '{"executive_summary": str, "detailed_summary": str, "key_takeaways": [str, ...]}. '
        "Keep executive_summary 2-4 clear sentences covering the whole episode arc, "
        "detailed_summary 2-3 cohesive paragraphs, and 4-6 concise key_takeaways. "
        "A name of a book, report or project that contains a year (for example "
        '"AI 2040") is a title, not a date or a deadline.'
    )
    user_prompt = (
        f"Podcast Title: {card.title}\n"
        f"Channel: {card.channel_title or 'Unknown'}\n\n"
        f"Chronological Full-Episode Transcript Samples:\n{condensed_excerpt}"
    )

    with timings.step("llm_summary_call"):
        parsed = _call_groq_json_with_fallback(
            api_key=api_key,
            api_base=api_base,
            model=summary_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout_seconds=float(cfg.summary_timeout_seconds),
            max_completion_tokens=1600,
            timings=timings,
        )

    exec_sum = str(parsed.get("executive_summary") or "").strip()
    det_sum = str(parsed.get("detailed_summary") or "").strip()
    if exec_sum and det_sum and exec_sum != det_sum:
        combined_text = f"{exec_sum}\n\n{det_sum}"
    else:
        combined_text = exec_sum or det_sum
    if not combined_text:
        raise PodLensError("The summary came back empty. Try again.")

    raw_kp = parsed.get("key_takeaways") or parsed.get("key_points") or []
    key_points: list[dict] = []
    if isinstance(raw_kp, list):
        for item in raw_kp:
            pt = item.get("point") if isinstance(item, dict) else item
            if isinstance(pt, str) and pt.strip():
                key_points.append({"point": pt.strip(), "supporting_segment_indices": [], "citation_verified": False})

    with timings.step("save_summary"), session_factory() as db:
        repository.create_transcript_summary_record(
            db,
            transcript_id,
            content_hash=content_hash,
            model_name=summary_model,
            prompt_version="discovery-v1",
            status=TranscriptSummaryStatus.COMPLETED,
            summary_text=combined_text,
            key_points=key_points,
            is_force_reprocessed=force_reprocess,
        )
        db.commit()


# ---------------------------------------------------------------------------
# Topics, after the summary
# ---------------------------------------------------------------------------
#
# Topics are shared per video, exactly like the transcript and the summary, so
# one registry keyed by video id is correct: it holds a status word and nothing
# about who asked. It is per process and deliberately not persisted -- after a
# restart a video whose summary is saved but whose topics are missing simply
# runs the topics step once more.

TOPICS_PENDING = "pending"
TOPICS_READY = "ready"
TOPICS_FAILED = "failed"

# A failed topics step is tried once more by itself after this long. The step
# makes no LLM call, so a retry costs embedding time only.
TOPICS_RETRY_DELAY_SECONDS = 30.0
# After that second failure the episode is left alone until somebody opens it
# again, and then only if this much time has passed since the failure.
TOPICS_REOPEN_RETRY_AFTER_SECONDS = 300.0

_topics_lock = Lock()
_topics_status: dict[str, str] = {}
_topics_threads: dict[str, Thread] = {}
_topics_failed_at: dict[str, float] = {}
_topics_attempts: dict[str, int] = {}
_topics_timers: dict[str, Timer] = {}


def get_topics_status(video_id: str) -> str | None:
    """Return "pending"/"ready"/"failed" for this video's topics step, or None."""
    with _topics_lock:
        return _topics_status.get(video_id)


def reset_topics_jobs_for_testing() -> None:
    with _topics_lock:
        timers = list(_topics_timers.values())
        _topics_status.clear()
        _topics_threads.clear()
        _topics_failed_at.clear()
        _topics_attempts.clear()
        _topics_timers.clear()
    for t in timers:
        t.cancel()


def wait_for_topics_jobs(timeout: float = 10.0) -> None:
    """Join the topics work, including a scheduled retry. For tests only."""
    deadline = time.monotonic() + timeout
    while True:
        with _topics_lock:
            threads = list(_topics_threads.values())
            timers = [t for t in _topics_timers.values() if t.is_alive()]
        for t in threads:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
        for t in timers:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
        if not timers or time.monotonic() >= deadline:
            return


def run_topics_extraction(
    *,
    session_factory: Callable[[], Session],
    settings: Settings,
    video_id: str,
    transcript_id: int,
    force_reprocess: bool = False,
) -> None:
    """Embed the segments and extract topics. Unchanged method, unchanged results."""
    cfg = settings
    emb_svc = get_shared_embedding_service(
        model_name=cfg.embedding_model_name,
        model_revision=cfg.embedding_model_revision,
        expected_dim=cfg.embedding_dimensions,
        max_seq_length=cfg.embedding_max_seq_length,
        batch_size=cfg.embedding_batch_size,
        force_cpu=cfg.force_cpu,
        local_files_only=cfg.embedding_local_files_only,
    )
    topic_svc = TopicExtractionService(
        embedding_service=emb_svc,
        bertopic_min_segments=cfg.topic_bertopic_min_segments,
        clustering_algorithm_version=cfg.topic_clustering_algorithm_version,
        random_state=cfg.topic_random_state,
        min_cluster_size=cfg.topic_min_cluster_size,
        multi_assign_min_similarity=cfg.topic_multi_assign_min_similarity,
        multi_assign_ratio_threshold=cfg.topic_multi_assign_ratio_threshold,
        multi_assign_max_per_segment=cfg.topic_multi_assign_max_per_segment,
        outlier_recovery_min_similarity=cfg.topic_outlier_recovery_min_similarity,
        span_merge_gap_seconds=cfg.topic_span_merge_gap_seconds,
        max_keywords=cfg.topic_max_keywords,
        llm_refine_labels=False,
    )

    timings = _StepTimings(video_id=video_id)
    with session_factory() as db:
        try:
            with timings.step("embed_segments"):
                emb_svc.embed_transcript_segments(db, transcript_id)
            with timings.step("extract_topics"):
                topic_svc.extract_topics_for_transcript(
                    db,
                    transcript_id,
                    force_reprocess=force_reprocess,
                    manage_run_record=False,
                )
                db.commit()
        except Exception:
            db.rollback()
            raise


def _schedule_topics_retry(
    video_id: str,
    *,
    session_factory: Callable[[], Session],
    settings: Settings,
    transcript_id: int,
) -> None:
    """Arm the single automatic retry of a failed topics step."""

    def _retry() -> None:
        start_topics_job(
            video_id,
            session_factory=session_factory,
            settings=settings,
            transcript_id=transcript_id,
            _is_retry=True,
        )

    timer = Timer(float(TOPICS_RETRY_DELAY_SECONDS), _retry)
    timer.daemon = True
    with _topics_lock:
        _topics_timers[video_id] = timer
    timer.start()


def start_topics_job(
    video_id: str,
    *,
    session_factory: Callable[[], Session],
    settings: Settings,
    transcript_id: int,
    force_reprocess: bool = False,
    started_at: float | None = None,
    _is_retry: bool = False,
) -> bool:
    """Run the topics step for this video on a background thread.

    One job per video, never two. Returns False when this process is already
    running it, has it, or is not willing to try again yet:

    - a first failure is retried once by itself, about 30 seconds later;
    - after that second failure the episode waits until it is opened again at
      least five minutes after the failure;
    - Regenerate (`force_reprocess`) always runs it again.

    The step makes no LLM call, so neither a retry nor a reopen costs one.
    """
    with _topics_lock:
        current = _topics_status.get(video_id)
        if current == TOPICS_PENDING:
            return False
        if not force_reprocess and not _is_retry:
            if current == TOPICS_READY:
                return False
            if current == TOPICS_FAILED:
                if _topics_attempts.get(video_id, 0) < 2:
                    # The automatic retry is still on its way.
                    return False
                waited = time.monotonic() - _topics_failed_at.get(video_id, 0.0)
                if waited < TOPICS_REOPEN_RETRY_AFTER_SECONDS:
                    return False
        _topics_status[video_id] = TOPICS_PENDING
        _topics_attempts[video_id] = (
            _topics_attempts.get(video_id, 1) + 1 if _is_retry else 1
        )
        _topics_failed_at.pop(video_id, None)
    began = time.monotonic() if started_at is None else float(started_at)

    def _work() -> None:
        try:
            run_topics_extraction(
                session_factory=session_factory,
                settings=settings,
                video_id=video_id,
                transcript_id=transcript_id,
                force_reprocess=force_reprocess,
            )
            with _topics_lock:
                _topics_status[video_id] = TOPICS_READY
            logger.info(
                "discovery_timing video=%s TOTAL_topics_ready seconds=%.2f",
                video_id,
                time.monotonic() - began,
            )
        except Exception as exc:
            with _topics_lock:
                _topics_status[video_id] = TOPICS_FAILED
                _topics_failed_at[video_id] = time.monotonic()
                retry_due = _topics_attempts.get(video_id, 1) < 2
            logger.warning(
                "Topic extraction failed for discovery episode %s (the summary stands): %s",
                video_id,
                _sanitize_error(exc),
            )
            if retry_due:
                _schedule_topics_retry(
                    video_id,
                    session_factory=session_factory,
                    settings=settings,
                    transcript_id=transcript_id,
                )

    thread = Thread(target=_work, name=f"disc-topics-{video_id}", daemon=True)
    with _topics_lock:
        _topics_threads[video_id] = thread
    thread.start()
    return True


def _generate_metadata_quick_overview(
    *,
    db: Session,
    cfg: Settings,
    card: DiscoveryVideoCard,
    timestamps: list[DescriptionTimestamp],
    fallback_reason: str,
    api_key: str,
    api_base: str | None,
    summary_model: str,
    timings: "_StepTimings | None" = None,
) -> DiscoveryWholeVideoSummary:
    """Path 2 fallback: a Quick Overview from title, description & chapters (no transcript)."""
    chapters_text = "\n".join(
        f"- {ts.formatted_time}: {ts.label}" for ts in timestamps[:30]
    ) or "(No chapter timestamps in description)"
    desc_excerpt = (card.description or "(No description provided)")[:3500]
    dur_min = (
        f"{card.duration_seconds // 60} minutes"
        if card.duration_seconds is not None
        else "Unknown"
    )

    system_prompt = (
        "You generate a clear, honest Quick Overview of a podcast episode when its transcript captions "
        "are unavailable, using ONLY the provided YouTube metadata (title, channel, description, chapters). "
        "Do not invent facts or quotes that are not in the metadata. "
        'Respond ONLY with JSON: {"executive_summary": str, "detailed_summary": str, '
        '"key_takeaways": [str, ...], "topics": [{"label": str, "summary": str}]}.'
    )
    user_prompt = (
        f"Title: {card.title}\n"
        f"Channel: {card.channel_title or 'Unknown'}\n"
        f"Duration: {dur_min}\n\n"
        f"Description Chapters:\n{chapters_text}\n\n"
        f"Description:\n{desc_excerpt}"
    )

    parsed = _call_groq_json_with_fallback(
        api_key=api_key,
        api_base=api_base,
        model=summary_model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        timeout_seconds=float(cfg.summary_timeout_seconds),
        max_completion_tokens=1200,
        timings=timings,
    )

    exec_sum = str(parsed.get("executive_summary") or "").strip() or (
        f"Overview based on YouTube metadata for '{card.title}'."
    )
    det_sum = str(parsed.get("detailed_summary") or "").strip() or exec_sum
    raw_takeaways = parsed.get("key_takeaways") or []
    takeaways = [
        str(x).strip()
        for x in raw_takeaways
        if isinstance(x, str) and x.strip()
    ][:6]

    topics_out: list[DiscoveryTopicSummaryItem] = []
    raw_topics = parsed.get("topics") or []
    if isinstance(raw_topics, list):
        for idx, t in enumerate(raw_topics[:8], start=1):
            if isinstance(t, dict) and str(t.get("label") or "").strip():
                topics_out.append(
                    DiscoveryTopicSummaryItem(
                        id=idx,
                        label=str(t["label"]).strip(),
                        keywords=[],
                        summary=str(t.get("summary") or "").strip() or None,
                        segment_count=0,
                        spans=[],
                    )
                )
    if not topics_out and timestamps:
        for idx, ts in enumerate(timestamps[:8], start=1):
            topics_out.append(
                DiscoveryTopicSummaryItem(
                    id=idx,
                    label=ts.label,
                    keywords=[],
                    summary="Chapter from YouTube video description.",
                    segment_count=1,
                    spans=[{"start_seconds": float(ts.seconds), "end_seconds": float(ts.seconds), "segment_count": 1}],
                )
            )

    overview = DiscoveryWholeVideoSummary(
        video_id=card.video_id,
        transcript_id=None,
        transcript_version=0,
        transcript_source="metadata_fallback",
        timestamp_available=bool(timestamps),
        executive_summary=exec_sum,
        detailed_summary=det_sum,
        key_takeaways=takeaways,
        topics=topics_out,
        model_used=summary_model,
        generated_at=_utc_now().isoformat(),
        cached=False,
        summary_mode="metadata_fallback",
        fallback_reason=fallback_reason,
    )
    save_metadata_overview_cache(
        db, overview, ttl_seconds=cfg.discovery_video_cache_ttl_seconds
    )
    return overview


def generate_whole_video_summary(
    video_id: str,
    *,
    session_factory: Callable[[], Session] = SessionLocal,
    settings: Settings | None = None,
    force_reprocess: bool = False,
    youtube_service: YouTubeService | None = None,
    caption_service: YouTubeCaptionService | None = None,
    stage_callback: Callable[[str], None] | None = None,
    cancel_event: Event | None = None,
) -> DiscoveryWholeVideoSummary:
    """Execute 2-path summarization: transcript (Path 1) or metadata Quick Overview (Path 2).

    Path 1 returns as soon as the summary is saved and hands the topics step to
    a background thread. Every step is timed and logged under
    `discovery_timing`, so "why did this take minutes" is answered from the
    server log instead of from guesswork.
    """
    cfg = settings or get_settings()
    timings = _StepTimings(video_id=video_id)

    def _notify(stage: str) -> None:
        if stage_callback is not None:
            try:
                stage_callback(stage)
            except Exception:
                pass

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise PodLensError("Whole-video summary job was cancelled.")

    _check_cancel()
    _notify("fetching_metadata")

    with timings.step("fetch_video_metadata"), session_factory() as db:
        card, _ = ensure_discovery_video_metadata(
            db, video_id=video_id, settings=cfg, youtube_service=youtube_service
        )
        if not force_reprocess:
            existing = get_existing_whole_video_summary(db, video_id)
            if existing is not None:
                # A saved summary costs no LLM call. If its topics are missing --
                # the server was restarted mid-run, or the topics step failed --
                # only that step is run, and only once.
                if not existing.topics and existing.transcript_id is not None:
                    start_topics_job(
                        video_id,
                        session_factory=session_factory,
                        settings=cfg,
                        transcript_id=int(existing.transcript_id),
                    )
                timings.log_summary_visible()
                timings.log_total()
                return existing

    api_key, api_base, summary_model = cfg.resolved_discovery_summary_config()
    if not api_key or not api_key.strip():
        raise LLMNotConfiguredError(
            "Summaries are not configured on this server."
        )

    _check_cancel()
    _notify("acquiring_transcript")

    cap_svc = caption_service or YouTubeCaptionService(
        oauth_token_file=cfg.youtube_oauth_token_file,
        enable_transcript_api=bool(
            cfg.enable_youtube_transcript_api or cfg.discovery_use_public_captions
        ),
        transcript_api_languages=cfg.youtube_transcript_languages,
        transcript_api_timeout=cfg.youtube_transcript_timeout_seconds,
        transcriptapi_key=cfg.transcript_api_key,
        transcriptapi_base_url=cfg.transcript_api_base,
        transcriptapi_timeout=cfg.transcript_api_timeout_seconds,
        max_segment_seconds=cfg.transcript_segment_max_seconds,
        max_segment_chars=cfg.transcript_segment_max_chars,
    )

    transcript_id: int | None = None
    caption_failure_msg: str | None = None

    with timings.step("acquire_transcript"):
        # The shared preparation path: a transcript already stored for this video
        # is reused without calling any transcript API, two callers arriving
        # together cost one paid call, and a refusal is remembered.
        outcome = prepare_transcript(
            video_id,
            session_factory=session_factory,
            settings=cfg,
            caption_service=cap_svc,
            preferred_language="en",
        )
        if outcome.outcome_status == "available" and outcome.transcript is not None:
            transcript_id = outcome.transcript.id
        else:
            caption_failure_msg = outcome.message or outcome.outcome_status

    _check_cancel()

    # Path 2: no transcript -> metadata Quick Overview (never breaks)
    if transcript_id is None:
        _notify("generating_metadata_overview")
        assert api_key is not None
        timestamps = parse_description_timestamps(
            card.description, duration_seconds=card.duration_seconds
        )
        with timings.step("metadata_overview"), session_factory() as db:
            overview = _generate_metadata_quick_overview(
                db=db,
                cfg=cfg,
                card=card,
                timestamps=timestamps,
                fallback_reason=caption_failure_msg or "This episode has no transcript.",
                api_key=api_key,
                api_base=api_base,
                summary_model=summary_model,
                timings=timings,
            )
        timings.log_summary_visible()
        timings.log_total()
        return overview

    # Path 1: transcript available -> one LLM call, save, show, then topics.
    _generate_transcript_summary(
        session_factory=session_factory,
        cfg=cfg,
        video_id=video_id,
        card=card,
        transcript_id=transcript_id,
        api_key=api_key,
        api_base=api_base,
        summary_model=summary_model,
        force_reprocess=force_reprocess,
        timings=timings,
        notify=_notify,
    )
    reused = False

    # The summary is saved; from here the reader can read it. Topics follow on
    # their own thread and the page fills them in when they land.
    start_topics_job(
        video_id,
        session_factory=session_factory,
        settings=cfg,
        transcript_id=transcript_id,
        force_reprocess=force_reprocess,
        started_at=timings.started_at,
    )

    timings.log_summary_visible()
    timings.log_total()
    with session_factory() as db:
        summary = get_existing_whole_video_summary(db, video_id)
        if summary is None:
            raise PodLensError("Summary pipeline finished but no summary record was saved.")
        return DiscoveryWholeVideoSummary(
            video_id=summary.video_id,
            transcript_id=summary.transcript_id,
            transcript_version=summary.transcript_version,
            transcript_source=summary.transcript_source,
            timestamp_available=summary.timestamp_available,
            executive_summary=summary.executive_summary,
            detailed_summary=summary.detailed_summary,
            key_takeaways=summary.key_takeaways,
            topics=summary.topics,
            model_used=summary.model_used,
            generated_at=summary.generated_at,
            cached=reused,
            summary_mode="full_transcript",
            fallback_reason=None,
        )


@dataclass
class DiscoverySummaryJob:
    job_id: str
    video_id: str
    status: str  # "queued" | "running" | "completed" | "failed"
    stage: str
    created_at: datetime
    updated_at: datetime
    force_reprocess: bool = False
    cached: bool = False
    error_message: str | None = None
    result: DiscoveryWholeVideoSummary | None = None
    cancel_event: Event = field(default_factory=Event)
    task: asyncio.Task | None = None


class DiscoverySummaryJobManager:
    """Bounded single-process async coordinator for discovery whole-video summaries."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._active_by_video: dict[str, str] = {}
        self._jobs: OrderedDict[str, DiscoverySummaryJob] = OrderedDict()
        self._semaphores: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
            WeakKeyDictionary()
        )
        self._shutting_down = False

    def _get_semaphore(self, max_concurrent: int) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        sem = self._semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(max(1, int(max_concurrent)))
            self._semaphores[loop] = sem
        return sem

    def reset_for_testing(self) -> None:
        with self._lock:
            for job in self._jobs.values():
                job.cancel_event.set()
                if job.task is not None and not job.task.done():
                    job.task.cancel()
            self._jobs.clear()
            self._active_by_video.clear()
            self._shutting_down = False
        reset_topics_jobs_for_testing()

    def get_job(self, job_id: str) -> DiscoverySummaryJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def get_active_job_id(self, video_id: str) -> str | None:
        with self._lock:
            jid = self._active_by_video.get(video_id)
            if not jid:
                return None
            job = self._jobs.get(jid)
            if job and job.status in ("queued", "running"):
                return jid
            self._active_by_video.pop(video_id, None)
            return None

    def _prune_recent_locked(self, max_recent: int) -> None:
        while len(self._jobs) > max_recent:
            evict_id = None
            for k, v in self._jobs.items():
                if v.status in ("completed", "failed"):
                    evict_id = k
                    break
            if evict_id is None:
                break
            self._jobs.pop(evict_id, None)

    async def start_or_reuse_job(
        self,
        video_id: str,
        *,
        session_factory: Callable[[], Session],
        settings: Settings | None = None,
        force_reprocess: bool = False,
        worker_fn: Callable[..., DiscoveryWholeVideoSummary] | None = None,
    ) -> DiscoverySummaryJob:
        cfg = settings or get_settings()
        if self._shutting_down:
            raise DiscoveryBusyError("Server is shutting down; not accepting new summary jobs.")

        if not force_reprocess:
            with session_factory() as db:
                cached_summary = get_existing_whole_video_summary(db, video_id)
            if cached_summary is not None:
                now = _utc_now()
                job = DiscoverySummaryJob(
                    job_id=f"disc-{uuid.uuid4().hex[:12]}",
                    video_id=video_id,
                    status="completed",
                    stage="completed",
                    created_at=now,
                    updated_at=now,
                    force_reprocess=False,
                    cached=True,
                    result=cached_summary,
                )
                with self._lock:
                    self._jobs[job.job_id] = job
                    self._prune_recent_locked(cfg.discovery_job_max_recent)
                return job

        with self._lock:
            existing_id = self._active_by_video.get(video_id)
            if existing_id:
                existing_job = self._jobs.get(existing_id)
                if existing_job is not None and existing_job.status in ("queued", "running"):
                    return existing_job

            active_count = sum(
                1 for j in self._jobs.values() if j.status in ("queued", "running")
            )
            if active_count >= cfg.discovery_job_max_active:
                raise DiscoveryBusyError(
                    "Too many whole-video summary jobs are currently active. Please retry shortly."
                )

            now = _utc_now()
            job = DiscoverySummaryJob(
                job_id=f"disc-{uuid.uuid4().hex[:12]}",
                video_id=video_id,
                status="queued",
                stage="queued",
                created_at=now,
                updated_at=now,
                force_reprocess=bool(force_reprocess),
            )
            self._jobs[job.job_id] = job
            self._active_by_video[video_id] = job.job_id
            self._prune_recent_locked(cfg.discovery_job_max_recent)

        sem = self._get_semaphore(cfg.discovery_job_max_concurrent)
        fn = worker_fn or generate_whole_video_summary

        def _on_stage(new_stage: str) -> None:
            with self._lock:
                job.stage = new_stage
                job.updated_at = _utc_now()

        async def _runner() -> None:
            try:
                async with sem:
                    if job.cancel_event.is_set():
                        raise PodLensError("Whole-video summary job was cancelled.")
                    with self._lock:
                        job.status = "running"
                        job.stage = "fetching_metadata"
                        job.updated_at = _utc_now()

                    summary = await asyncio.to_thread(
                        fn,
                        video_id,
                        session_factory=session_factory,
                        settings=cfg,
                        force_reprocess=force_reprocess,
                        stage_callback=_on_stage,
                        cancel_event=job.cancel_event,
                    )
                    with self._lock:
                        job.result = summary
                        job.cached = bool(summary.cached)
                        job.status = "completed"
                        job.stage = "completed"
                        job.updated_at = _utc_now()
            except asyncio.CancelledError:
                job.cancel_event.set()
                with self._lock:
                    job.status = "failed"
                    job.stage = "cancelled"
                    job.error_message = "Whole-video summary job was cancelled."
                    job.updated_at = _utc_now()
                raise
            except Exception as exc:
                logger.warning(
                    "Discovery summary job %s for %s failed: %s",
                    job.job_id,
                    video_id,
                    _sanitize_error(exc),
                )
                with self._lock:
                    job.status = "failed"
                    job.stage = "failed"
                    job.error_message = _sanitize_error(exc)
                    job.updated_at = _utc_now()
            finally:
                with self._lock:
                    if self._active_by_video.get(video_id) == job.job_id:
                        self._active_by_video.pop(video_id, None)

        job.task = asyncio.create_task(_runner())
        return job

    async def shutdown(self, timeout: float = 5.0) -> None:
        self._shutting_down = True
        with self._lock:
            pending_tasks = [
                j.task for j in self._jobs.values() if j.task is not None and not j.task.done()
            ]
            for j in self._jobs.values():
                j.cancel_event.set()
        if pending_tasks:
            done, still_pending = await asyncio.wait(pending_tasks, timeout=max(0.5, float(timeout)))
            for t in still_pending:
                t.cancel()
            if still_pending:
                await asyncio.gather(*still_pending, return_exceptions=True)
        self._shutting_down = False


_GLOBAL_DISCOVERY_JOB_MANAGER = DiscoverySummaryJobManager()


def get_discovery_job_manager() -> DiscoverySummaryJobManager:
    return _GLOBAL_DISCOVERY_JOB_MANAGER


async def shutdown_discovery_summary_jobs(timeout: float = 5.0) -> None:
    await _GLOBAL_DISCOVERY_JOB_MANAGER.shutdown(timeout=timeout)
