"""Token-aware Map-Reduce podcast transcript summarization using Groq LLM.

Stage 5 of Module A, Phase 3:
- Reuses Groq OpenAI-compatible client pattern (`openai/gpt-oss-120b`).
- Enforces 60-second sliding-window TPM pacing (`summary_tpm_budget`) + retries.
- Uses tiktoken when locally available, with conservative offline char-ratio fallback.
- Incorporates extracted PodcastTopic context when available (optional).
- Preserves authentic timestamps (never invents timestamps on untimed transcripts).
- Persists chunk checkpoints (`chunk_summaries_json`) so interrupted runs resume
  cleanly without repeating completed chunks, while preserving summary history.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock
from typing import Callable

from sqlalchemy.orm import Session, sessionmaker

from app.core.exceptions import LLMRequestError, PodLensError
from app.database import repository
from app.models.database_models import (
    PodcastTopic,
    TranscriptSegment,
    TranscriptSummary,
    TranscriptSummaryStatus,
)
from app.services.topic_service import (
    build_topic_discussion_spans,
    compute_transcript_content_hash,
)

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"\s+")
_PROMPT_OVERHEAD_TOKENS = 380
_PROVENANCE_VALIDATION_VERSION = "strict_map_v2"
_VALID_REASONING_EFFORTS = frozenset({"low", "medium", "high"})


class SummarizationCancelledError(PodLensError):
    """Raised when summarization is cancelled via cooperative cancel_event."""


def _normalize_reasoning_effort(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if not cleaned:
        return None
    if cleaned not in _VALID_REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort must be 'low', 'medium', 'high', or None; got {value!r}."
        )
    return cleaned


def _supports_reasoning_effort(model_name: str) -> bool:
    low = (model_name or "").strip().lower()
    return any(
        tag in low for tag in ("gpt-oss", "o1", "o3", "o4", "deepseek-r1", "qwq", "qwen3")
    )


def _is_json_truncation_400(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) != 400:
        return False
    msg = str(exc)
    low = msg.lower()
    if "json_validate_failed" not in low:
        return False
    return (
        "max completion tokens reached" in low
        or "'failed_generation': ''" in msg
        or '"failed_generation": ""' in low
    )

_TIKTOKEN_LOCK = Lock()
_TIKTOKEN_ENCODER = None
_TIKTOKEN_UNAVAILABLE = False


_CL100K_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"


def _has_local_tiktoken_cache() -> bool:
    cache_key = hashlib.sha1(_CL100K_URL.encode()).hexdigest()
    candidates = [
        os.environ.get("TIKTOKEN_CACHE_DIR"),
        os.environ.get("DATA_GYM_CACHE_DIR"),
        os.path.join(tempfile.gettempdir(), "data-gym-cache"),
    ]
    return any(bool(d and (Path(d) / cache_key).is_file()) for d in candidates)


def _get_tiktoken_encoder():
    global _TIKTOKEN_ENCODER, _TIKTOKEN_UNAVAILABLE
    with _TIKTOKEN_LOCK:
        if _TIKTOKEN_ENCODER is not None:
            return _TIKTOKEN_ENCODER
        if _TIKTOKEN_UNAVAILABLE:
            return None
        try:
            if os.environ.get("PYTEST_CURRENT_TEST") and not _has_local_tiktoken_cache():
                _TIKTOKEN_UNAVAILABLE = True
                return None
            if not _has_local_tiktoken_cache():
                import requests

                # Fast reachability probe avoids tiktoken's multi-minute uncached retry stall
                requests.head(_CL100K_URL, timeout=2.0)

            import tiktoken

            _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
            return _TIKTOKEN_ENCODER
        except Exception as exc:
            _TIKTOKEN_UNAVAILABLE = True
            logger.debug("tiktoken unavailable offline (%s); using heuristic estimator.", exc)
            return None


def estimate_token_count(text: str) -> int:
    """Estimate token count cleanly offline/online without network failures."""
    if not text:
        return 0
    enc = _get_tiktoken_encoder()
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:
            pass
    # Conservative ~3.0 chars/token fallback (heuristic estimate; actual provider usage
    # reconciles SlidingWindowTPMPacer, not a strict upper bound for dense symbol/CJK input)
    return max(1, math.ceil(len(text) / 3.0) + 4)


def format_timestamp_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _format_segment_line(seg: TranscriptSegment, *, timestamp_available: bool) -> str:
    clean_text = _WHITESPACE_RE.sub(" ", seg.text or "").strip()
    if (
        timestamp_available
        and seg.start_seconds is not None
        and seg.end_seconds is not None
    ):
        ts = f"{format_timestamp_mmss(seg.start_seconds)}-{format_timestamp_mmss(seg.end_seconds)}"
        return f"[seg={seg.segment_index} | {ts}] {clean_text}"
    return f"[seg={seg.segment_index}] {clean_text}"


def _split_long_segment_sentences(
    seg: TranscriptSegment,
    *,
    timestamp_available: bool,
    max_tokens: int,
) -> list[str]:
    """Split an oversized single segment along sentence boundaries when needed."""
    clean_text = _WHITESPACE_RE.sub(" ", seg.text or "").strip()
    prefix = (
        f"[seg={seg.segment_index} | {format_timestamp_mmss(seg.start_seconds)}-{format_timestamp_mmss(seg.end_seconds)}] "
        if timestamp_available and seg.start_seconds is not None and seg.end_seconds is not None
        else f"[seg={seg.segment_index}] "
    )
    prefix_tokens = estimate_token_count(prefix)
    body_budget = max(40, max_tokens - prefix_tokens)

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean_text) if s.strip()]
    if not sentences:
        sentences = [clean_text]

    parts: list[str] = []
    buf: list[str] = []
    for sent in sentences:
        if estimate_token_count(sent) > body_budget:
            if buf:
                parts.append(prefix + " ".join(buf))
                buf = []
            # Fallback word/character split when a single sentence exceeds budget
            words = sent.split()
            w_buf: list[str] = []
            for w in words:
                if estimate_token_count(w) > body_budget:
                    if w_buf:
                        parts.append(prefix + " ".join(w_buf))
                        w_buf = []
                    # Unbroken mega-token split cleanly by character windows
                    step = max(16, int(body_budget * 2))
                    for pos in range(0, len(w), step):
                        parts.append(prefix + w[pos : pos + step])
                    continue
                candidate = " ".join(w_buf + [w])
                if w_buf and estimate_token_count(candidate) > body_budget:
                    parts.append(prefix + " ".join(w_buf))
                    w_buf = [w]
                else:
                    w_buf.append(w)
            if w_buf:
                parts.append(prefix + " ".join(w_buf))
            continue

        candidate = " ".join(buf + [sent])
        if buf and estimate_token_count(candidate) > body_budget:
            parts.append(prefix + " ".join(buf))
            buf = [sent]
        else:
            buf.append(sent)
    if buf:
        parts.append(prefix + " ".join(buf))
    return parts


@dataclass(frozen=True)
class TranscriptChunk:
    chunk_index: int
    segment_indices: list[int]
    prompt_text: str
    estimated_tokens: int


def build_transcript_chunks(
    segments: list[TranscriptSegment],
    *,
    timestamp_available: bool,
    max_input_tokens: int,
) -> list[TranscriptChunk]:
    """Pack segments into token-bounded chunks, avoiding sentence splits whenever possible."""
    content_budget = max(120, int(max_input_tokens) - _PROMPT_OVERHEAD_TOKENS)
    chunks: list[TranscriptChunk] = []

    cur_lines: list[str] = []
    cur_indices: list[int] = []
    cur_tokens = 0

    def _flush() -> None:
        nonlocal cur_lines, cur_indices, cur_tokens
        if not cur_lines:
            return
        text_block = "\n".join(cur_lines)
        chunks.append(
            TranscriptChunk(
                chunk_index=len(chunks),
                segment_indices=sorted(set(cur_indices)),
                prompt_text=text_block,
                estimated_tokens=estimate_token_count(text_block),
            )
        )
        cur_lines = []
        cur_indices = []
        cur_tokens = 0

    for seg in segments:
        clean = _WHITESPACE_RE.sub(" ", seg.text or "").strip()
        if not clean:
            continue
        line = _format_segment_line(seg, timestamp_available=timestamp_available)
        line_tokens = estimate_token_count(line)

        if line_tokens > content_budget:
            _flush()
            for sub_line in _split_long_segment_sentences(
                seg, timestamp_available=timestamp_available, max_tokens=content_budget
            ):
                chunks.append(
                    TranscriptChunk(
                        chunk_index=len(chunks),
                        segment_indices=[int(seg.segment_index)],
                        prompt_text=sub_line,
                        estimated_tokens=estimate_token_count(sub_line),
                    )
                )
            continue

        if cur_lines and (cur_tokens + line_tokens + 2) > content_budget:
            _flush()

        cur_lines.append(line)
        cur_indices.append(int(seg.segment_index))
        cur_tokens += line_tokens + 2

    _flush()
    return chunks


class SlidingWindowTPMPacer:
    """Enforces a 60-second rolling token budget to avoid Groq 8,000 TPM bursts."""

    def __init__(
        self,
        tpm_budget: int = 6800,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._budget = max(500, int(tpm_budget))
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._window: deque[tuple[float, int]] = deque()
        self._lock = Lock()

    def _prune(self, now: float) -> int:
        while self._window and (now - self._window[0][0]) >= 60.0:
            self._window.popleft()
        return sum(tok for _, tok in self._window)

    def acquire(
        self,
        requested_tokens: int,
        *,
        cancel_event: Event | None = None,
    ) -> None:
        tokens = max(1, int(requested_tokens))
        if tokens > self._budget:
            raise LLMRequestError(
                f"Single summarization request requires ~{tokens} tokens, exceeding "
                f"configured TPM budget ({self._budget}). Reduce chunk or output token limits."
            )
        with self._lock:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise SummarizationCancelledError("Summarization cancelled while waiting on TPM budget.")
                now = self._clock()
                used = self._prune(now)
                if used + tokens <= self._budget or not self._window:
                    self._window.append((now, tokens))
                    return
                oldest_ts = self._window[0][0]
                wait_seconds = max(0.05, 60.05 - (now - oldest_ts))
                if cancel_event is not None and self._sleep is time.sleep:
                    if cancel_event.wait(timeout=wait_seconds):
                        raise SummarizationCancelledError("Summarization cancelled during TPM pacing wait.")
                else:
                    self._sleep(wait_seconds)

    def record_actual_adjustment(self, estimated: int, actual: int) -> None:
        diff = int(actual) - int(estimated)
        if diff <= 0:
            return
        with self._lock:
            self._window.append((self._clock(), diff))


@dataclass(frozen=True)
class SummarizationResult:
    transcript_id: int
    summary_id: int | None
    summary_version: int | None
    status: str  # "completed" | "failed" | "unavailable"
    summary_text: str | None = None
    key_points: list[dict] = field(default_factory=list)
    token_usage: dict = field(default_factory=dict)
    chunks_total: int = 0
    chunks_completed: int = 0
    reused_cached: bool = False
    resumed_from_checkpoint: bool = False
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None


def _build_topic_context_block(
    db: Session,
    topics: list[PodcastTopic],
    *,
    timestamp_available: bool,
    span_merge_gap_seconds: float,
    max_tokens: int = 600,
) -> str:
    if not topics:
        return ""
    lines: list[str] = []
    for t in topics[:20]:
        try:
            kws = [str(k) for k in json.loads(t.keywords_json or "[]")][:5]
        except json.JSONDecodeError:
            kws = []
        kw_str = ", ".join(kws) if kws else "none"
        ts_info = ""
        if timestamp_available:
            linked_segs = repository.get_segments_for_topic(db, t.id)
            _, _, spans = build_topic_discussion_spans(
                linked_segs,
                timestamp_available=True,
                merge_gap_seconds=span_merge_gap_seconds,
            )
            if spans:
                span_strs = [
                    f"{format_timestamp_mmss(sp['start_seconds'])}-{format_timestamp_mmss(sp['end_seconds'])}"
                    for sp in spans[:4]
                ]
                ts_info = f" [spans: {', '.join(span_strs)}]"
        candidate_line = f"- {t.label} (keywords: {kw_str}){ts_info}"
        projected = "\n".join(lines + [candidate_line])
        if lines and estimate_token_count(projected) > max_tokens:
            break
        if not lines and estimate_token_count(candidate_line) > max_tokens:
            max_chars = max(60, int(max_tokens * 2.5))
            lines.append(candidate_line[:max_chars].rstrip() + "...")
            break
        lines.append(candidate_line)
    return "\n".join(lines)


class TranscriptSummarizationService:
    """Generates and persists token-aware Map-Reduce summaries grounded in transcript segments."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "openai/gpt-oss-120b",
        api_base: str | None = "https://api.groq.com/openai/v1",
        prompt_version: str = "v2",
        short_transcript_max_tokens: int = 3200,
        chunk_max_input_tokens: int = 3000,
        chunk_max_output_tokens: int = 900,
        reduce_max_output_tokens: int = 1400,
        reasoning_effort: str | None = "low",
        tpm_budget: int = 6800,
        timeout_seconds: float = 45.0,
        max_retries: int = 3,
        span_merge_gap_seconds: float = 90.0,
        client_override=None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._model = (model or "openai/gpt-oss-120b").strip()
        self._api_base = api_base
        self._prompt_version = prompt_version
        self._short_max_tokens = max(500, int(short_transcript_max_tokens))
        self._chunk_max_input_tokens = max(500, int(chunk_max_input_tokens))
        self._chunk_max_output_tokens = max(128, int(chunk_max_output_tokens))
        self._reduce_max_output_tokens = max(200, int(reduce_max_output_tokens))
        self._reasoning_effort = _normalize_reasoning_effort(reasoning_effort)
        self._effective_reasoning_effort = (
            self._reasoning_effort if _supports_reasoning_effort(self._model) else None
        )
        self._tpm_budget = max(500, int(tpm_budget))
        self._timeout_seconds = float(timeout_seconds)
        self._max_retries = max(0, int(max_retries))
        self._span_merge_gap_seconds = float(span_merge_gap_seconds)
        self._client_override = client_override
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._client = None
        self._pacer = SlidingWindowTPMPacer(
            self._tpm_budget, clock_fn=self._clock, sleep_fn=self._sleep
        )

    def _effective_chunk_input_tokens(self) -> int:
        """Reserve room for output completion budget inside TPM limit when budget is tight."""
        reserved_out = max(self._chunk_max_output_tokens, self._reduce_max_output_tokens)
        tpm_headroom = self._tpm_budget - reserved_out - 32
        if tpm_headroom >= 500:
            return min(self._chunk_max_input_tokens, tpm_headroom)
        return self._chunk_max_input_tokens

    def is_configured(self) -> bool:
        return self._client_override is not None or bool(
            self._api_key and self._api_key.strip()
        )

    def _get_client(self):
        if self._client_override is not None:
            return self._client_override
        if not self._api_key or not self._api_key.strip():
            raise LLMRequestError("Groq LLM API key is not configured for summarization.")
        if self._client is None:
            from openai import OpenAI

            kwargs = {"api_key": self._api_key.strip(), "timeout": self._timeout_seconds}
            if self._api_base:
                kwargs["base_url"] = self._api_base
            self._client = OpenAI(**kwargs)
        return self._client

    def _call_json_llm(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_completion_tokens: int,
        pacer: SlidingWindowTPMPacer,
        cancel_event: Event | None = None,
    ) -> tuple[dict, int, int]:
        client = self._get_client()
        est_input = estimate_token_count(system_prompt) + estimate_token_count(user_prompt) + 32
        cur_max_completion = int(max_completion_tokens)
        est_total = est_input + cur_max_completion
        last_exc: Exception | None = None
        json_trunc_retried = False

        for attempt in range(self._max_retries + 2):
            if cancel_event is not None and cancel_event.is_set():
                raise SummarizationCancelledError("Summarization cancelled before LLM request.")
            pacer.acquire(est_total, cancel_event=cancel_event)
            try:
                create_kwargs = {
                    "model": self._model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2,
                    "max_completion_tokens": cur_max_completion,
                    "timeout": self._timeout_seconds,
                }
                if self._effective_reasoning_effort is not None:
                    create_kwargs["reasoning_effort"] = self._effective_reasoning_effort
                resp = client.chat.completions.create(**create_kwargs)
                content = resp.choices[0].message.content if getattr(resp, "choices", None) else None
                if not content or not str(content).strip():
                    raise ValueError("LLM returned an empty response body.")
                parsed = json.loads(content)
                if not isinstance(parsed, dict):
                    raise ValueError("LLM JSON root must be an object.")

                usage = getattr(resp, "usage", None)
                in_toks = int(getattr(usage, "prompt_tokens", None) or est_input)
                out_toks = int(
                    getattr(usage, "completion_tokens", None)
                    or estimate_token_count(content)
                )
                pacer.record_actual_adjustment(est_total, in_toks + out_toks)
                return parsed, in_toks, out_toks
            except SummarizationCancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                status_code = getattr(exc, "status_code", None)
                exc_name = type(exc).__name__

                if status_code == 400 and _is_json_truncation_400(exc) and not json_trunc_retried:
                    headroom_cap = self._tpm_budget - est_input - 32
                    expanded = min(max(cur_max_completion * 2, 1200), headroom_cap)
                    if expanded > cur_max_completion:
                        json_trunc_retried = True
                        logger.warning(
                            "Groq JSON output reached max_completion_tokens=%d before closing JSON; "
                            "retrying once with expanded max_completion_tokens=%d.",
                            cur_max_completion,
                            expanded,
                        )
                        cur_max_completion = expanded
                        est_total = est_input + cur_max_completion
                        continue

                if status_code in (400, 401, 403) or "AuthenticationError" in exc_name:
                    raise LLMRequestError(f"Groq summarization rejected ({exc_name}): {exc}") from exc

                is_rate_limit = status_code == 429 or "RateLimitError" in exc_name
                is_transient = (
                    is_rate_limit
                    or isinstance(exc, (json.JSONDecodeError, ValueError))
                    or "Timeout" in exc_name
                    or "Connection" in exc_name
                    or (status_code is not None and status_code >= 500)
                )
                if is_transient and attempt < self._max_retries:
                    retry_after = None
                    resp_obj = getattr(exc, "response", None)
                    headers = getattr(resp_obj, "headers", None) if resp_obj is not None else None
                    if headers and headers.get("retry-after"):
                        try:
                            retry_after = float(headers["retry-after"])
                        except (TypeError, ValueError):
                            retry_after = None
                    raw_delay = retry_after if retry_after is not None else (1.0 * (2**attempt))
                    if not math.isfinite(raw_delay):
                        raw_delay = 1.0 * (2**attempt)
                    delay = min(60.0, max(0.05, raw_delay))
                    logger.warning(
                        "Summarization transient error (%s), retry %d/%d in %.2fs",
                        exc_name,
                        attempt + 1,
                        self._max_retries,
                        delay,
                    )
                    if cancel_event is not None and self._sleep is time.sleep:
                        if cancel_event.wait(timeout=delay):
                            raise SummarizationCancelledError("Summarization cancelled during retry backoff.")
                    else:
                        self._sleep(delay)
                    continue

                if is_rate_limit:
                    raise LLMRequestError(
                        f"Groq rate limit exceeded during summarization: {exc}"
                    ) from exc
                if "Timeout" in exc_name:
                    raise LLMRequestError(
                        f"Groq summarization request timed out: {exc}"
                    ) from exc
                if isinstance(exc, (json.JSONDecodeError, ValueError)):
                    raise LLMRequestError(
                        f"Groq summarization returned malformed JSON: {exc}"
                    ) from exc
                raise LLMRequestError(f"Groq summarization failed ({exc_name}): {exc}") from exc

        raise LLMRequestError(f"Groq summarization failed after retries: {last_exc}")

    @staticmethod
    def _validate_and_enrich_key_points(
        raw_points,
        *,
        allowed_segment_indices: set[int],
        segments_by_index: dict[int, TranscriptSegment],
        timestamp_available: bool,
        span_merge_gap_seconds: float = 90.0,
    ) -> list[dict]:
        """Validate cited segment IDs structurally (does not imply semantic fact verification)."""
        if not isinstance(raw_points, list):
            return []
        validated: list[dict] = []
        for entry in raw_points[:10]:
            if isinstance(entry, str):
                text_pt = _WHITESPACE_RE.sub(" ", entry).strip()
                if text_pt:
                    validated.append(
                        {
                            "point": text_pt,
                            "supporting_segment_indices": [],
                            "citation_verified": False,
                            "start_seconds": None,
                            "end_seconds": None,
                            "discussion_spans": [],
                        }
                    )
                continue
            if not isinstance(entry, dict):
                continue
            text_pt = _WHITESPACE_RE.sub(" ", str(entry.get("point") or "")).strip()
            if not text_pt:
                continue
            raw_idxs = entry.get("supporting_segment_indices") or []
            clean_idxs: list[int] = []
            if isinstance(raw_idxs, list):
                for idx in raw_idxs:
                    if not isinstance(idx, int) or isinstance(idx, bool):
                        continue
                    if idx in allowed_segment_indices and idx not in clean_idxs:
                        clean_idxs.append(idx)

            start_s: float | None = None
            end_s: float | None = None
            spans: list[dict] = []
            if timestamp_available and clean_idxs:
                timed_segs = [
                    segments_by_index[i]
                    for i in clean_idxs
                    if (
                        segments_by_index[i].start_seconds is not None
                        and segments_by_index[i].end_seconds is not None
                        and math.isfinite(float(segments_by_index[i].start_seconds))
                        and math.isfinite(float(segments_by_index[i].end_seconds))
                        and 0.0 <= float(segments_by_index[i].start_seconds) <= float(segments_by_index[i].end_seconds)
                    )
                ]
                if timed_segs:
                    start_s, end_s, spans = build_topic_discussion_spans(
                        timed_segs,
                        timestamp_available=True,
                        merge_gap_seconds=span_merge_gap_seconds,
                    )

            validated.append(
                {
                    "point": text_pt,
                    "supporting_segment_indices": clean_idxs,
                    "citation_verified": bool(clean_idxs),
                    "start_seconds": start_s,
                    "end_seconds": end_s,
                    "discussion_spans": spans,
                }
            )
        return validated

    @staticmethod
    def _result_from_row(
        row: TranscriptSummary,
        *,
        reused_cached: bool,
        resumed_from_checkpoint: bool = False,
        warnings: list[str] | None = None,
    ) -> SummarizationResult:
        try:
            kps = json.loads(row.key_points_json or "[]")
        except json.JSONDecodeError:
            kps = []
        try:
            usage = json.loads(row.token_usage_json or "{}")
        except json.JSONDecodeError:
            usage = {}
        try:
            chunks = json.loads(row.chunk_summaries_json or "[]")
        except json.JSONDecodeError:
            chunks = []
        return SummarizationResult(
            transcript_id=row.transcript_id,
            summary_id=row.id,
            summary_version=row.summary_version,
            status=row.status.value,
            summary_text=row.summary_text,
            key_points=kps,
            token_usage=usage,
            chunks_total=int(usage.get("chunks_total", len(chunks))),
            chunks_completed=len(chunks),
            reused_cached=reused_cached,
            resumed_from_checkpoint=resumed_from_checkpoint,
            warnings=list(warnings or []),
            error_message=row.error_message,
        )

    @staticmethod
    def _compute_chunks_layout_hash(chunks: list[TranscriptChunk]) -> str:
        payload = [
            [
                c.chunk_index,
                c.segment_indices,
                hashlib.sha256(c.prompt_text.encode("utf-8")).hexdigest()[:16],
            ]
            for c in chunks
        ]
        return hashlib.sha256(
            json.dumps(payload, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _compute_input_signature(
        self,
        *,
        include_topics: bool,
        topic_context: str,
        chunks_layout_hash: str,
    ) -> str:
        """Hash only output-affecting parameters (excludes runtime-only timeout/retries/non-shrinking tpm_budget)."""
        payload = {
            "provenance_version": _PROVENANCE_VALIDATION_VERSION,
            "include_topics": bool(include_topics),
            "topic_context_hash": hashlib.sha256(topic_context.encode("utf-8")).hexdigest(),
            "span_merge_gap_seconds": self._span_merge_gap_seconds,
            "short_max_tokens": self._short_max_tokens,
            "chunk_max_input_tokens": self._chunk_max_input_tokens,
            "effective_chunk_input_tokens": self._effective_chunk_input_tokens(),
            "chunk_max_output_tokens": self._chunk_max_output_tokens,
            "reduce_max_output_tokens": self._reduce_max_output_tokens,
            "reasoning_effort": self._effective_reasoning_effort,
            "chunks_layout_hash": chunks_layout_hash,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _parse_compatible_checkpoints(
        raw_json: str | None,
        chunks: list[TranscriptChunk],
    ) -> dict[int, dict] | None:
        if not raw_json:
            return None
        try:
            items = json.loads(raw_json)
        except json.JSONDecodeError:
            return None
        if not isinstance(items, list) or not items:
            return None

        expected_by_idx = {c.chunk_index: c.segment_indices for c in chunks}
        parsed_map: dict[int, dict] = {}
        for ch in items:
            if not isinstance(ch, dict):
                return None
            idx = ch.get("chunk_index")
            if not isinstance(idx, int) or isinstance(idx, bool) or idx not in expected_by_idx:
                return None
            seg_idxs = ch.get("segment_indices")
            if seg_idxs != expected_by_idx[idx]:
                return None
            summary_val = ch.get("chunk_summary")
            if not isinstance(summary_val, str) or not summary_val.strip():
                return None
            kps = ch.get("key_points")
            if not isinstance(kps, list):
                return None
            allowed_set = set(expected_by_idx[idx])
            for kp in kps:
                if not isinstance(kp, dict):
                    return None
                pt = kp.get("point")
                if not isinstance(pt, str) or not pt.strip():
                    return None
                sup = kp.get("supporting_segment_indices")
                if not isinstance(sup, list):
                    return None
                for ref in sup:
                    if not isinstance(ref, int) or isinstance(ref, bool) or ref not in allowed_set:
                        return None
                if kp.get("citation_verified") is not bool(sup):
                    return None
            parsed_map[idx] = ch
        return parsed_map

    def prepare_summary_context(
        self,
        db: Session,
        transcript_id: int,
        *,
        include_topics: bool = True,
    ) -> dict:
        """Compute canonical content_hash, chunks, layout hash, and input_signature once."""
        transcript = repository.get_transcript_by_id(db, transcript_id)
        if transcript is None:
            raise ValueError(f"Transcript '{transcript_id}' does not exist.")

        segments = repository.get_transcript_segments(db, transcript_id)
        content_hash = compute_transcript_content_hash(
            segments, transcript.timestamp_available
        )
        eff_input_tokens = self._effective_chunk_input_tokens()
        topics = (
            repository.get_topics_for_transcript(db, transcript_id)
            if include_topics
            else []
        )
        topic_budget = min(
            600, max(120, (eff_input_tokens - _PROMPT_OVERHEAD_TOKENS) // 3)
        )
        topic_context = _build_topic_context_block(
            db,
            topics,
            timestamp_available=transcript.timestamp_available,
            span_merge_gap_seconds=self._span_merge_gap_seconds,
            max_tokens=topic_budget,
        )
        chunks = build_transcript_chunks(
            segments,
            timestamp_available=transcript.timestamp_available,
            max_input_tokens=eff_input_tokens,
        )
        chunks_layout_hash = self._compute_chunks_layout_hash(chunks)
        input_signature = self._compute_input_signature(
            include_topics=include_topics,
            topic_context=topic_context,
            chunks_layout_hash=chunks_layout_hash,
        )
        return {
            "transcript": transcript,
            "segments": segments,
            "content_hash": content_hash,
            "effective_input_tokens": eff_input_tokens,
            "topic_context": topic_context,
            "chunks": chunks,
            "chunks_layout_hash": chunks_layout_hash,
            "input_signature": input_signature,
        }

    def find_cached_summary(
        self,
        db: Session,
        transcript_id: int,
        *,
        include_topics: bool = True,
        expected_content_hash: str | None = None,
    ) -> TranscriptSummary | None:
        """Single source of truth for completed summary cache compatibility matching."""
        ctx = self.prepare_summary_context(db, transcript_id, include_topics=include_topics)
        content_hash = expected_content_hash or ctx["content_hash"]
        input_signature = ctx["input_signature"]
        for cand in repository.list_transcript_summaries(db, transcript_id):
            if (
                cand.status == TranscriptSummaryStatus.COMPLETED
                and cand.content_hash == content_hash
                and cand.model_name == self._model
                and cand.prompt_version == self._prompt_version
            ):
                try:
                    cand_usage = json.loads(cand.token_usage_json or "{}")
                except json.JSONDecodeError:
                    cand_usage = {}
                if cand_usage.get("input_signature") == input_signature:
                    return cand
        return None

    def summarize_transcript(
        self,
        db: Session | None,
        transcript_id: int,
        *,
        force_reprocess: bool = False,
        include_topics: bool = True,
        fail_on_error: bool = False,
        commit_checkpoints: bool = False,
        session_factory: Callable[[], Session] | None = None,
        cancel_event: Event | None = None,
    ) -> SummarizationResult:
        """Summarize transcript_id using cached/resumable Map-Reduce with optional durable sessions.

        Transaction contract:
        - When `session_factory` is supplied (recommended for orchestrator/async use), every
          allocation and Map chunk checkpoint commits and closes in its own short-lived Session so
          SQLite write locks are never held during Groq HTTP requests or TPM sleeps.
        - Otherwise uses caller `db`: commits per checkpoint only if `commit_checkpoints=True`,
          or calls `db.flush()` when `commit_checkpoints=False` to preserve caller transaction control.
        """
        if db is None and session_factory is None:
            raise ValueError("Either an active Session 'db' or 'session_factory' must be supplied.")

        def _load_initial_context(read_db: Session) -> dict:
            ctx = self.prepare_summary_context(
                read_db, transcript_id, include_topics=include_topics
            )
            transcript = ctx["transcript"]
            segments = ctx["segments"]
            content_hash = ctx["content_hash"]
            chunks = ctx["chunks"]
            input_signature = ctx["input_signature"]
            chunks_layout_hash = ctx["chunks_layout_hash"]

            cached_row = None
            if not force_reprocess:
                cached_row = self.find_cached_summary(
                    read_db,
                    transcript_id,
                    include_topics=include_topics,
                    expected_content_hash=content_hash,
                )

            candidates_meta: list[tuple[int, str | None, dict]] = []
            if cached_row is None and not force_reprocess:
                for cand in repository.list_transcript_summaries(read_db, transcript_id):
                    if (
                        cand.status
                        in (TranscriptSummaryStatus.IN_PROGRESS, TranscriptSummaryStatus.FAILED)
                        and cand.content_hash == content_hash
                        and cand.model_name == self._model
                        and cand.prompt_version == self._prompt_version
                    ):
                        try:
                            prev_u = json.loads(cand.token_usage_json or "{}")
                        except json.JSONDecodeError:
                            continue
                        candidates_meta.append((cand.id, cand.chunk_summaries_json, prev_u))

            seg_snapshots = [
                TranscriptSegment(
                    id=s.id,
                    transcript_id=s.transcript_id,
                    segment_index=s.segment_index,
                    start_seconds=s.start_seconds,
                    end_seconds=s.end_seconds,
                    text=s.text,
                )
                for s in segments
            ]
            cached_result = (
                self._result_from_row(cached_row, reused_cached=True)
                if cached_row is not None
                else None
            )
            return {
                "timestamp_available": bool(transcript.timestamp_available),
                "segments": seg_snapshots,
                "content_hash": content_hash,
                "effective_input_tokens": ctx["effective_input_tokens"],
                "topic_context": ctx["topic_context"],
                "chunks": chunks,
                "chunks_layout_hash": chunks_layout_hash,
                "input_signature": input_signature,
                "cached_result": cached_result,
                "candidates_meta": candidates_meta,
            }

        if session_factory is not None:
            r_db = session_factory()
            try:
                init_ctx = _load_initial_context(r_db)
            finally:
                r_db.close()
        else:
            assert db is not None
            init_ctx = _load_initial_context(db)

        if init_ctx["cached_result"] is not None:
            return init_ctx["cached_result"]

        segments: list[TranscriptSegment] = init_ctx["segments"]
        timestamp_available: bool = init_ctx["timestamp_available"]
        content_hash: str = init_ctx["content_hash"]
        eff_input_tokens: int = init_ctx["effective_input_tokens"]
        topic_context: str = init_ctx["topic_context"]
        chunks: list[TranscriptChunk] = init_ctx["chunks"]
        chunks_layout_hash: str = init_ctx["chunks_layout_hash"]
        input_signature: str = init_ctx["input_signature"]

        def _persist_unavailable(msg: str) -> SummarizationResult:
            if session_factory is not None:
                w_db = session_factory()
                try:
                    row = repository.create_transcript_summary_record(
                        w_db,
                        transcript_id,
                        content_hash=content_hash,
                        model_name=self._model,
                        prompt_version=self._prompt_version,
                        status=TranscriptSummaryStatus.UNAVAILABLE,
                        error_message=msg,
                        is_force_reprocessed=force_reprocess,
                    )
                    w_db.commit()
                    return self._result_from_row(row, reused_cached=False, warnings=[msg])
                finally:
                    w_db.close()
            assert db is not None
            row = repository.create_transcript_summary_record(
                db,
                transcript_id,
                content_hash=content_hash,
                model_name=self._model,
                prompt_version=self._prompt_version,
                status=TranscriptSummaryStatus.UNAVAILABLE,
                error_message=msg,
                is_force_reprocessed=force_reprocess,
            )
            if commit_checkpoints:
                db.commit()
            else:
                db.flush()
            return self._result_from_row(row, reused_cached=False, warnings=[msg])

        word_count = sum(len((s.text or "").split()) for s in segments)
        if not segments or word_count < 10:
            return _persist_unavailable(
                f"Transcript has insufficient content ({word_count} words) for summarization."
            )

        if not self.is_configured():
            return _persist_unavailable(
                "Groq LLM API key is not configured; transcript summarization unavailable."
            )

        segments_by_index = {int(s.segment_index): s for s in segments}
        allowed_all = set(segments_by_index.keys())
        formatted_full = "\n".join(
            _format_segment_line(s, timestamp_available=timestamp_available)
            for s in segments
            if (s.text or "").strip()
        )
        full_tokens = estimate_token_count(formatted_full) + estimate_token_count(topic_context)
        is_short_fast_path = (
            full_tokens + _PROMPT_OVERHEAD_TOKENS
            <= min(self._short_max_tokens, eff_input_tokens)
            and len(chunks) <= 1
        )

        # Find compatible resumable checkpoint or allocate new record
        resumed = False
        completed_chunks_map: dict[int, dict] = {}
        total_in_tokens = 0
        total_out_tokens = 0
        matched_summary_id: int | None = None

        for cand_id, raw_ckpts, prev_usage in init_ctx["candidates_meta"]:
            if prev_usage.get("input_signature") != input_signature:
                continue
            if prev_usage.get("chunks_layout_hash") != chunks_layout_hash:
                continue
            parsed_ckpt = self._parse_compatible_checkpoints(raw_ckpts, chunks)
            if parsed_ckpt is None and raw_ckpts:
                continue
            matched_summary_id = cand_id
            if parsed_ckpt:
                completed_chunks_map = parsed_ckpt
                resumed = True
                total_in_tokens = int(prev_usage.get("input_tokens", 0))
                total_out_tokens = int(prev_usage.get("output_tokens", 0))
            break

        local_summary_row: TranscriptSummary | None = None

        def _open_or_create_summary() -> int:
            nonlocal local_summary_row
            if session_factory is not None:
                w_db = session_factory()
                try:
                    if matched_summary_id is not None:
                        row = w_db.get(TranscriptSummary, matched_summary_id)
                        assert row is not None
                        repository.update_transcript_summary_progress(
                            w_db,
                            row,
                            status=TranscriptSummaryStatus.IN_PROGRESS,
                            error_message=None,
                        )
                    else:
                        row = repository.create_transcript_summary_record(
                            w_db,
                            transcript_id,
                            content_hash=content_hash,
                            model_name=self._model,
                            prompt_version=self._prompt_version,
                            status=TranscriptSummaryStatus.IN_PROGRESS,
                            token_usage={
                                "chunks_total": len(chunks),
                                "input_tokens": 0,
                                "output_tokens": 0,
                                "input_signature": input_signature,
                                "chunks_layout_hash": chunks_layout_hash,
                            },
                            is_force_reprocessed=force_reprocess,
                        )
                    w_db.commit()
                    return int(row.id)
                finally:
                    w_db.close()

            assert db is not None
            if matched_summary_id is not None:
                row = db.get(TranscriptSummary, matched_summary_id)
                assert row is not None
                repository.update_transcript_summary_progress(
                    db,
                    row,
                    status=TranscriptSummaryStatus.IN_PROGRESS,
                    error_message=None,
                )
            else:
                row = repository.create_transcript_summary_record(
                    db,
                    transcript_id,
                    content_hash=content_hash,
                    model_name=self._model,
                    prompt_version=self._prompt_version,
                    status=TranscriptSummaryStatus.IN_PROGRESS,
                    token_usage={
                        "chunks_total": len(chunks),
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "input_signature": input_signature,
                        "chunks_layout_hash": chunks_layout_hash,
                    },
                    is_force_reprocessed=force_reprocess,
                )
            local_summary_row = row
            if commit_checkpoints:
                db.commit()
            else:
                db.flush()
            return int(row.id)

        def _save_progress(
            s_id: int,
            *,
            status: TranscriptSummaryStatus,
            summary_text: str | None = None,
            key_points: list[dict] | None = None,
            chunk_summaries: list[dict] | None = None,
            token_usage: dict | None = None,
            error_message: str | None = None,
            build_result: bool = False,
            warnings_out: list[str] | None = None,
        ) -> SummarizationResult | None:
            if session_factory is not None:
                w_db = session_factory()
                try:
                    row = w_db.get(TranscriptSummary, s_id)
                    assert row is not None
                    repository.update_transcript_summary_progress(
                        w_db,
                        row,
                        status=status,
                        summary_text=summary_text,
                        key_points=key_points,
                        chunk_summaries=chunk_summaries,
                        token_usage=token_usage,
                        error_message=error_message,
                    )
                    w_db.commit()
                    if build_result:
                        return self._result_from_row(
                            row,
                            reused_cached=False,
                            resumed_from_checkpoint=resumed,
                            warnings=warnings_out,
                        )
                    return None
                finally:
                    w_db.close()

            assert db is not None
            row = local_summary_row or db.get(TranscriptSummary, s_id)
            assert row is not None
            repository.update_transcript_summary_progress(
                db,
                row,
                status=status,
                summary_text=summary_text,
                key_points=key_points,
                chunk_summaries=chunk_summaries,
                token_usage=token_usage,
                error_message=error_message,
            )
            if commit_checkpoints:
                db.commit()
            else:
                db.flush()
            if build_result:
                return self._result_from_row(
                    row,
                    reused_cached=False,
                    resumed_from_checkpoint=resumed,
                    warnings=warnings_out,
                )
            return None

        summary_id = _open_or_create_summary()

        pacer = self._pacer
        ts_instruction = (
            "Cite ONLY exact supporting segment indices provided in [seg=N ...]; reference timestamps only if shown."
            if timestamp_available
            else "Transcript timestamps are unavailable. Cite ONLY [seg=N] indices and DO NOT invent any timestamps."
        )

        try:
            if cancel_event is not None and cancel_event.is_set():
                raise SummarizationCancelledError("Summarization cancelled before LLM calls.")

            if is_short_fast_path:
                sys_prompt = (
                    "You summarize podcast transcripts based ONLY on the provided transcript content. "
                    "Never use outside knowledge or audience comments. Return strict JSON."
                )
                topic_section = (
                    f"\nDetected Episode Topics:\n{topic_context}\n"
                    if topic_context
                    else ""
                )
                sorted_all = sorted(allowed_all)
                sample_idx = sorted_all[0] if sorted_all else 0
                allowed_str = ", ".join(str(i) for i in sorted_all)
                usr_prompt = (
                    f"{ts_instruction}\n"
                    f"Available segment indices: [{allowed_str}]. Do not invent indices outside this list.\n"
                    "Return JSON: "
                    f'{{"summary": "Coherent 1-2 paragraph summary", "key_points": [{{"point": "...", "supporting_segment_indices": [{sample_idx}]}}]}}\n'
                    f"{topic_section}\nTranscript Segments:\n{formatted_full}"
                )
                parsed, in_t, out_t = self._call_json_llm(
                    system_prompt=sys_prompt,
                    user_prompt=usr_prompt,
                    max_completion_tokens=self._reduce_max_output_tokens,
                    pacer=pacer,
                    cancel_event=cancel_event,
                )
                total_in_tokens += in_t
                total_out_tokens += out_t
                summary_text = _WHITESPACE_RE.sub(
                    " ", str(parsed.get("summary") or "")
                ).strip()
                if not summary_text:
                    raise LLMRequestError("Groq returned an empty 'summary' field.")
                key_points = self._validate_and_enrich_key_points(
                    parsed.get("key_points"),
                    allowed_segment_indices=allowed_all,
                    segments_by_index=segments_by_index,
                    timestamp_available=timestamp_available,
                    span_merge_gap_seconds=self._span_merge_gap_seconds,
                )
                usage = {
                    "input_tokens": total_in_tokens,
                    "output_tokens": total_out_tokens,
                    "total_tokens": total_in_tokens + total_out_tokens,
                    "chunks_total": 1,
                    "mode": "direct",
                    "input_signature": input_signature,
                    "chunks_layout_hash": chunks_layout_hash,
                }
                result = _save_progress(
                    summary_id,
                    status=TranscriptSummaryStatus.COMPLETED,
                    summary_text=summary_text,
                    key_points=key_points,
                    token_usage=usage,
                    error_message=None,
                    build_result=True,
                )
                assert result is not None
                return result

            # Long-transcript Map step with durable per-chunk SQLite checkpointing
            map_system = (
                "You summarize one chunk of a podcast transcript strictly from the provided text. "
                "Cite ONLY global segment indices present in that chunk. Do not invent facts or timestamps. Return strict JSON."
            )
            for chunk in chunks:
                if chunk.chunk_index in completed_chunks_map:
                    continue
                if cancel_event is not None and cancel_event.is_set():
                    raise SummarizationCancelledError(
                        f"Summarization cancelled before Map chunk {chunk.chunk_index}."
                    )
                chunk_allowed = set(chunk.segment_indices)
                allowed_list_str = ", ".join(str(i) for i in chunk.segment_indices)
                sample_seg = chunk.segment_indices[0]
                map_user = (
                    f"{ts_instruction}\n"
                    f"Summarize Chunk {chunk.chunk_index + 1} of {len(chunks)}.\n"
                    f"Available global segment indices for this chunk ONLY: [{allowed_list_str}]. "
                    f"Never use 0-based local chunk offsets or cite indices outside [{allowed_list_str}].\n"
                    f'Return JSON: {{"chunk_summary": "2-3 sentence summary", '
                    f'"key_points": [{{"point": "...", "supporting_segment_indices": [{sample_seg}]}}]}}\n\n'
                    f"Chunk Segments:\n{chunk.prompt_text}"
                )
                parsed_chunk, in_t, out_t = self._call_json_llm(
                    system_prompt=map_system,
                    user_prompt=map_user,
                    max_completion_tokens=self._chunk_max_output_tokens,
                    pacer=pacer,
                    cancel_event=cancel_event,
                )
                total_in_tokens += in_t
                total_out_tokens += out_t

                chunk_sum = _WHITESPACE_RE.sub(
                    " ", str(parsed_chunk.get("chunk_summary") or "")
                ).strip()
                if not chunk_sum:
                    raise LLMRequestError(
                        f"Groq returned empty 'chunk_summary' for chunk {chunk.chunk_index}."
                    )
                chunk_kps = self._validate_and_enrich_key_points(
                    parsed_chunk.get("key_points"),
                    allowed_segment_indices=chunk_allowed,
                    segments_by_index=segments_by_index,
                    timestamp_available=timestamp_available,
                    span_merge_gap_seconds=self._span_merge_gap_seconds,
                )
                completed_chunks_map[chunk.chunk_index] = {
                    "chunk_index": chunk.chunk_index,
                    "segment_indices": chunk.segment_indices,
                    "chunk_summary": chunk_sum,
                    "key_points": chunk_kps,
                }
                ordered_chunks = [
                    completed_chunks_map[i] for i in sorted(completed_chunks_map.keys())
                ]
                _save_progress(
                    summary_id,
                    status=TranscriptSummaryStatus.IN_PROGRESS,
                    chunk_summaries=ordered_chunks,
                    token_usage={
                        "input_tokens": total_in_tokens,
                        "output_tokens": total_out_tokens,
                        "total_tokens": total_in_tokens + total_out_tokens,
                        "chunks_total": len(chunks),
                        "chunks_completed": len(ordered_chunks),
                        "mode": "map_reduce",
                        "input_signature": input_signature,
                        "chunks_layout_hash": chunks_layout_hash,
                    },
                )

            if cancel_event is not None and cancel_event.is_set():
                raise SummarizationCancelledError("Summarization cancelled before Reduce step.")

            # Reduce step (preserves strict segment provenance across levels)
            ordered_chunks = [completed_chunks_map[i] for i in sorted(completed_chunks_map.keys())]
            final_parsed, red_in, red_out, final_eligible_segs = self._run_hierarchical_reduce(
                ordered_chunks=ordered_chunks,
                topic_context=topic_context,
                ts_instruction=ts_instruction,
                pacer=pacer,
                eff_input_tokens=eff_input_tokens,
                cancel_event=cancel_event,
            )
            total_in_tokens += red_in
            total_out_tokens += red_out

            final_summary = _WHITESPACE_RE.sub(
                " ", str(final_parsed.get("summary") or "")
            ).strip()
            if not final_summary:
                raise LLMRequestError("Groq Reduce step returned an empty 'summary'.")

            final_key_points = self._validate_and_enrich_key_points(
                final_parsed.get("key_points"),
                allowed_segment_indices=final_eligible_segs,
                segments_by_index=segments_by_index,
                timestamp_available=timestamp_available,
                span_merge_gap_seconds=self._span_merge_gap_seconds,
            )
            if not final_key_points:
                for ch in ordered_chunks:
                    for kp in ch.get("key_points", []):
                        if len(final_key_points) < 8:
                            final_key_points.append(kp)

            usage = {
                "input_tokens": total_in_tokens,
                "output_tokens": total_out_tokens,
                "total_tokens": total_in_tokens + total_out_tokens,
                "chunks_total": len(chunks),
                "chunks_completed": len(ordered_chunks),
                "mode": "map_reduce",
                "input_signature": input_signature,
                "chunks_layout_hash": chunks_layout_hash,
            }
            result = _save_progress(
                summary_id,
                status=TranscriptSummaryStatus.COMPLETED,
                summary_text=final_summary,
                key_points=final_key_points,
                chunk_summaries=ordered_chunks,
                token_usage=usage,
                error_message=None,
                build_result=True,
            )
            assert result is not None
            return result

        except BaseException as exc:
            ordered_chunks = [
                completed_chunks_map[i] for i in sorted(completed_chunks_map.keys())
            ]
            err_msg = str(exc)
            logger.warning("Transcript summarization failed for %s: %s", transcript_id, err_msg)
            res_fail = _save_progress(
                summary_id,
                status=TranscriptSummaryStatus.FAILED,
                chunk_summaries=ordered_chunks or None,
                token_usage={
                    "input_tokens": total_in_tokens,
                    "output_tokens": total_out_tokens,
                    "total_tokens": total_in_tokens + total_out_tokens,
                    "chunks_total": len(chunks),
                    "chunks_completed": len(ordered_chunks),
                    "mode": "map_reduce",
                    "input_signature": input_signature,
                    "chunks_layout_hash": chunks_layout_hash,
                },
                error_message=err_msg,
                build_result=True,
                warnings_out=[err_msg],
            )
            if isinstance(exc, (SummarizationCancelledError, KeyboardInterrupt)):
                raise
            if fail_on_error or not isinstance(exc, Exception):
                raise
            assert res_fail is not None
            return res_fail

    def _run_hierarchical_reduce(
        self,
        *,
        ordered_chunks: list[dict],
        topic_context: str,
        ts_instruction: str,
        pacer: SlidingWindowTPMPacer,
        eff_input_tokens: int | None = None,
        cancel_event: Event | None = None,
    ) -> tuple[dict, int, int, set[int]]:
        """Combine chunk summaries into one coherent summary, preserving segment provenance."""
        reduce_sys = (
            "You synthesize chunk summaries of a podcast episode into one cohesive, accurate episode "
            "summary grounded strictly in the provided chunk notes. Preserve exact segment indices "
            "from the notes; return [] when unsure. Return strict JSON."
        )
        topic_section = (
            f"\nDetected Episode Topics:\n{topic_context}\n" if topic_context else ""
        )
        topic_tokens = estimate_token_count(topic_section) if topic_section else 0
        input_limit = eff_input_tokens or self._effective_chunk_input_tokens()
        sub_budget = max(200, input_limit - _PROMPT_OVERHEAD_TOKENS)
        final_budget = max(
            200, input_limit - _PROMPT_OVERHEAD_TOKENS - topic_tokens
        )
        max_reduce_levels = 5

        def _format_notes(notes: list[dict]) -> str:
            parts: list[str] = []
            for item in notes:
                pts = "; ".join(
                    f"{kp.get('point')} (segs={kp.get('supporting_segment_indices')})"
                    for kp in item.get("key_points", [])[:4]
                )
                parts.append(
                    f"[Chunk {item['chunk_index'] + 1} | segs={item.get('segment_indices')}]\n"
                    f"Summary: {item.get('chunk_summary')}\nPoints: {pts or 'none'}"
                )
            return "\n\n".join(parts)

        def _reduce_note_batch(notes_batch: list[dict], out_idx: int) -> dict:
            nonlocal total_in, total_out
            if cancel_event is not None and cancel_event.is_set():
                raise SummarizationCancelledError("Summarization cancelled during intermediate Reduce.")
            merged_segs = sorted(
                {s for b in notes_batch for s in b.get("segment_indices", [])}
            )
            allowed_set = set(merged_segs)
            sample_idx = merged_segs[0] if merged_segs else 0
            allowed_batch_str = ", ".join(str(i) for i in merged_segs)
            sub_prompt = (
                f"{ts_instruction}\nCombine these consecutive section notes cleanly.\n"
                f"Available segment indices in this batch ONLY: [{allowed_batch_str}]. "
                "Do not cite indices outside this batch.\n"
                f'Return JSON: {{"chunk_summary": "...", "key_points": [{{"point": "...", "supporting_segment_indices": [{sample_idx}]}}]}}\n\n'
                f"{_format_notes(notes_batch)}"
            )
            sub_parsed, i_t, o_t = self._call_json_llm(
                system_prompt=reduce_sys,
                user_prompt=sub_prompt,
                max_completion_tokens=self._chunk_max_output_tokens,
                pacer=pacer,
                cancel_event=cancel_event,
            )
            total_in += i_t
            total_out += o_t
            clean_sub_kps: list[dict] = []
            raw_kps = sub_parsed.get("key_points")
            if isinstance(raw_kps, list):
                for kp in raw_kps:
                    if not isinstance(kp, dict):
                        continue
                    pt = str(kp.get("point") or "").strip()
                    if not pt:
                        continue
                    raw_idxs = kp.get("supporting_segment_indices")
                    idxs = (
                        sorted(
                            {
                                idx
                                for idx in raw_idxs
                                if isinstance(idx, int)
                                and not isinstance(idx, bool)
                                and idx in allowed_set
                            }
                        )
                        if isinstance(raw_idxs, list)
                        else []
                    )
                    clean_sub_kps.append(
                        {
                            "point": pt,
                            "supporting_segment_indices": idxs,
                            "citation_verified": bool(idxs),
                        }
                    )
            return {
                "chunk_index": out_idx,
                "segment_indices": merged_segs,
                "chunk_summary": str(sub_parsed.get("chunk_summary") or "").strip()
                or " ".join(b.get("chunk_summary", "") for b in notes_batch),
                "key_points": clean_sub_kps,
            }

        cur_notes = list(ordered_chunks)
        total_in = 0
        total_out = 0
        reduce_level = 0
        prev_tokens = estimate_token_count(_format_notes(cur_notes))

        while len(cur_notes) > 1 and prev_tokens > final_budget:
            if reduce_level >= max_reduce_levels:
                raise LLMRequestError(
                    f"Hierarchical reduction exceeded maximum {max_reduce_levels} levels "
                    f"without fitting within {final_budget} tokens."
                )
            step_budget = min(sub_budget, final_budget) if reduce_level > 0 else sub_budget
            grouped: list[dict] = []
            batch: list[dict] = []
            for note in cur_notes:
                candidate = _format_notes(batch + [note])
                if batch and estimate_token_count(candidate) > step_budget:
                    grouped.append(_reduce_note_batch(batch, len(grouped)))
                    batch = [note]
                else:
                    batch.append(note)
            if batch:
                if (
                    len(batch) == 1
                    and grouped
                    and len(grouped) + 1 < len(cur_notes)
                    and estimate_token_count(_format_notes(batch)) <= step_budget // 2
                ):
                    grouped.append({**batch[0], "chunk_index": len(grouped)})
                else:
                    grouped.append(_reduce_note_batch(batch, len(grouped)))

            new_tokens = estimate_token_count(_format_notes(grouped))
            if new_tokens >= prev_tokens and new_tokens > final_budget:
                raise LLMRequestError(
                    "Hierarchical reduction failed to compress intermediate summaries within token budget."
                )
            cur_notes = grouped
            prev_tokens = new_tokens
            reduce_level += 1

        final_notes_text = _format_notes(cur_notes)
        final_notes_tokens = estimate_token_count(final_notes_text)
        if final_notes_tokens > final_budget:
            raise LLMRequestError(
                f"Reduced section notes ({final_notes_tokens} estimated tokens) exceed "
                f"final reduce token budget ({final_budget})."
            )

        eligible_list = sorted(
            {s for note in cur_notes for s in note.get("segment_indices", [])}
        )
        eligible_str = ", ".join(str(i) for i in eligible_list)
        sample_final = eligible_list[0] if eligible_list else 0
        final_prompt = (
            f"{ts_instruction}\n"
            "Synthesize the full podcast episode summary and 5-8 key points grounded ONLY in these notes.\n"
            f"Available segment indices in these notes ONLY: [{eligible_str}]. "
            "Cite ONLY indices justified by the matching section note; use [] if no verified index applies.\n"
            f'Return JSON: {{"summary": "Coherent 1-2 paragraph episode summary", '
            f'"key_points": [{{"point": "...", "supporting_segment_indices": [{sample_final}]}}]}}\n'
            f"{topic_section}\nSection Notes:\n{final_notes_text}"
        )
        parsed, f_in, f_out = self._call_json_llm(
            system_prompt=reduce_sys,
            user_prompt=final_prompt,
            max_completion_tokens=self._reduce_max_output_tokens,
            pacer=pacer,
            cancel_event=cancel_event,
        )
        return parsed, total_in + f_in, total_out + f_out, set(eligible_list)
