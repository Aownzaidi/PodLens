"""Transcript parsing, normalization, segmentation, versioning, and workflow orchestration."""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.exceptions import (
    InvalidTranscriptFormatError,
    InvalidTranscriptSelectionError,
)
from app.database import repository
from app.models.database_models import (
    Transcript,
    TranscriptSelectionMode,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
)

logger = logging.getLogger(__name__)

SUPPORTED_TRANSCRIPT_EXTENSIONS = {".txt", ".srt", ".vtt"}
COMMENT_ONLY_CONFIRMATION_PROMPT = (
    "No transcript was provided. Would you like to continue with audience comment analysis only?"
)

_EXT_TO_SOURCE_TYPE = {
    ".txt": TranscriptSourceType.UPLOADED_TXT,
    ".srt": TranscriptSourceType.UPLOADED_SRT,
    ".vtt": TranscriptSourceType.UPLOADED_VTT,
}

_SRT_TIMESTAMP_RE = re.compile(
    r"^\s*(\d{1,3}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*(\d{1,3}:\d{2}:\d{2}[,.]\d{1,3})(?:\s+.*)?$"
)
_VTT_TIMESTAMP_RE = re.compile(
    r"^\s*((?:\d{1,3}:)?\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*((?:\d{1,3}:)?\d{2}:\d{2}[,.]\d{1,3})(?:\s+.*)?$"
)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MULTISPACE_RE = re.compile(r"\s+")
_YOUTUBE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


@dataclass(frozen=True)
class ParsedCue:
    start_seconds: float | None
    end_seconds: float | None
    text: str


@dataclass(frozen=True)
class ParsedTranscript:
    source_type: TranscriptSourceType
    raw_content: str
    timestamp_available: bool
    segments: list[dict]
    language: str | None = None


def normalize_language(language: str | None) -> str | None:
    if not language:
        return None
    cleaned = language.strip()
    if not cleaned:
        return None
    return cleaned[:32]


def _parse_timestamp_seconds(ts: str) -> float:
    cleaned = ts.strip().replace(",", ".")
    parts = cleaned.split(":")
    if len(parts) == 2:
        hours = 0
        minutes_str, secs_str = parts
    elif len(parts) == 3:
        hours_str, minutes_str, secs_str = parts
        hours = int(hours_str)
    else:
        raise InvalidTranscriptFormatError(f"Malformed timestamp '{ts}'.")

    minutes = int(minutes_str)
    seconds = float(secs_str)
    if hours < 0 or minutes < 0 or minutes >= 60 or seconds < 0 or seconds >= 60.0:
        raise InvalidTranscriptFormatError(f"Timestamp out of range: '{ts}'.")

    total = hours * 3600.0 + minutes * 60.0 + seconds
    return round(total, 3)


def _clean_cue_text(text: str) -> str:
    without_tags = _TAG_STRIP_RE.sub("", text)
    return _MULTISPACE_RE.sub(" ", without_tags).strip()


def validate_and_decode_transcript_bytes(
    raw_bytes: bytes,
    filename: str,
    max_bytes: int = 10 * 1024 * 1024,
) -> tuple[str, str]:
    """Validate transcript file extension, size, non-binary content, and UTF-8/CP1252 encoding.

    Returns (extension, decoded_text).
    """
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_TRANSCRIPT_EXTENSIONS:
        raise InvalidTranscriptFormatError(
            f"Unsupported transcript file extension '{ext or '(none)'}'. "
            "Supported formats are: .txt, .srt, .vtt."
        )

    if not raw_bytes:
        raise InvalidTranscriptFormatError("Transcript file is empty.")

    if len(raw_bytes) > max_bytes:
        raise InvalidTranscriptFormatError(
            f"Transcript file size ({len(raw_bytes)} bytes) exceeds limit ({max_bytes} bytes)."
        )

    if b"\x00" in raw_bytes:
        raise InvalidTranscriptFormatError(
            "Transcript file appears to be binary or corrupted (contains NUL bytes)."
        )

    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            decoded = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise InvalidTranscriptFormatError(
            "Could not decode transcript file as UTF-8 or Windows-1252 text."
        )

    # Reject binary/control garbage disguised with a text extension
    sample = decoded[:4096]
    control_chars = sum(
        1 for ch in sample if ord(ch) < 32 and ch not in ("\n", "\r", "\t")
    )
    if sample and (control_chars / len(sample)) > 0.02:
        raise InvalidTranscriptFormatError(
            "Transcript file contains unreadable binary/control characters."
        )

    if not decoded.strip():
        raise InvalidTranscriptFormatError("Transcript file contains no readable text.")

    return ext, decoded


def parse_srt(raw_text: str) -> list[ParsedCue]:
    """Parse an SRT subtitle file into timestamped cues without inventing times."""
    normalized = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise InvalidTranscriptFormatError("SRT transcript is empty.")

    blocks = re.split(r"\n\s*\n", normalized)
    cues: list[ParsedCue] = []

    for block_num, block in enumerate(blocks, start=1):
        lines = [line.rstrip() for line in block.split("\n") if line.strip() != ""]
        if not lines:
            continue

        idx = 0
        if re.fullmatch(r"\d+", lines[0].strip()):
            idx = 1
        if idx >= len(lines):
            raise InvalidTranscriptFormatError(
                f"Malformed SRT block #{block_num}: missing timestamp line."
            )

        ts_match = _SRT_TIMESTAMP_RE.match(lines[idx])
        if not ts_match:
            raise InvalidTranscriptFormatError(
                f"Malformed SRT block #{block_num}: invalid timestamp '{lines[idx]}'."
            )

        start_s = _parse_timestamp_seconds(ts_match.group(1))
        end_s = _parse_timestamp_seconds(ts_match.group(2))
        if end_s < start_s:
            raise InvalidTranscriptFormatError(
                f"Malformed SRT block #{block_num}: end time ({end_s}s) precedes start time ({start_s}s)."
            )

        body_lines = lines[idx + 1 :]
        body_text = _clean_cue_text(" ".join(body_lines))
        if body_text:
            cues.append(ParsedCue(start_seconds=start_s, end_seconds=end_s, text=body_text))

    if not cues:
        raise InvalidTranscriptFormatError("SRT file contained no usable subtitle text.")

    return cues


def parse_vtt(raw_text: str) -> list[ParsedCue]:
    """Parse a WebVTT subtitle file, handling headers, NOTE/STYLE blocks, cue IDs & settings."""
    normalized = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise InvalidTranscriptFormatError("VTT transcript is empty.")

    blocks = re.split(r"\n\s*\n", normalized)
    header_block = blocks[0].strip()
    if not header_block.startswith("WEBVTT"):
        raise InvalidTranscriptFormatError(
            "Invalid VTT file: missing required 'WEBVTT' header."
        )

    cues: list[ParsedCue] = []
    for block_num, block in enumerate(blocks[1:], start=1):
        lines = [line.rstrip() for line in block.split("\n") if line.strip() != ""]
        if not lines:
            continue

        first_stripped = lines[0].strip()
        if (
            first_stripped.startswith("NOTE")
            or first_stripped.startswith("STYLE")
            or first_stripped.startswith("REGION")
        ):
            continue

        idx = 0
        ts_match = _VTT_TIMESTAMP_RE.match(lines[0])
        if not ts_match:
            # Optional cue identifier on line 0, timestamp on line 1
            if len(lines) < 2:
                raise InvalidTranscriptFormatError(
                    f"Malformed VTT block #{block_num}: missing timestamp line."
                )
            ts_match = _VTT_TIMESTAMP_RE.match(lines[1])
            if not ts_match:
                raise InvalidTranscriptFormatError(
                    f"Malformed VTT block #{block_num}: invalid timestamp '{lines[1]}'."
                )
            idx = 1

        start_s = _parse_timestamp_seconds(ts_match.group(1))
        end_s = _parse_timestamp_seconds(ts_match.group(2))
        if end_s < start_s:
            raise InvalidTranscriptFormatError(
                f"Malformed VTT block #{block_num}: end time ({end_s}s) precedes start time ({start_s}s)."
            )

        body_lines = lines[idx + 1 :]
        body_text = _clean_cue_text(" ".join(body_lines))
        if body_text:
            cues.append(ParsedCue(start_seconds=start_s, end_seconds=end_s, text=body_text))

    if not cues:
        raise InvalidTranscriptFormatError("VTT file contained no usable subtitle cues.")

    return cues


def _validate_cue_timestamps(start_seconds: float, end_seconds: float) -> tuple[float, float]:
    """Validate explicit cue timestamps without silently clamping or fabricating values."""
    start_raw = float(start_seconds)
    end_raw = float(end_seconds)
    if not (math.isfinite(start_raw) and math.isfinite(end_raw)):
        raise InvalidTranscriptFormatError(
            f"Transcript cue contains non-finite timestamps ({start_seconds!r} -> {end_seconds!r})."
        )
    if start_raw < 0.0 or end_raw < 0.0:
        raise InvalidTranscriptFormatError(
            f"Transcript cue contains negative timestamps ({start_raw}s -> {end_raw}s)."
        )
    if end_raw < start_raw:
        raise InvalidTranscriptFormatError(
            f"Transcript cue end time ({end_raw}s) precedes start time ({start_raw}s)."
        )
    return round(start_raw, 3), round(end_raw, 3)


def merge_timed_cues(
    cues: list[ParsedCue],
    *,
    max_seconds: float = 45.0,
    max_chars: int = 500,
    max_gap_seconds: float = 2.5,
) -> list[dict]:
    """Merge fine-grained timed cues into meaningful segments while preserving exact timestamps.

    Strictly validates all non-empty cues (rejecting missing, negative, non-finite,
    or inverted timestamps rather than clamping or fabricating values), then
    handles out-of-order cues, overlapping subtitle intervals, rolling duplicate
    caption lines, and long pauses safely.
    """
    valid_cues: list[ParsedCue] = []
    for cue in cues:
        cleaned = _clean_cue_text(cue.text)
        if not cleaned:
            continue
        if cue.start_seconds is None or cue.end_seconds is None:
            raise InvalidTranscriptFormatError(
                "Timed cue is missing start_seconds or end_seconds; cannot fabricate timestamps."
            )
        start_s, end_s = _validate_cue_timestamps(cue.start_seconds, cue.end_seconds)
        valid_cues.append(ParsedCue(start_seconds=start_s, end_seconds=end_s, text=cleaned))

    if not valid_cues:
        return []

    # Stable chronological sort handles out-of-order cues cleanly
    ordered = sorted(valid_cues, key=lambda c: (c.start_seconds or 0.0, c.end_seconds or 0.0))

    # Deduplicate overlapping / immediately repeated caption lines (common in ASR captions)
    deduped_cues: list[ParsedCue] = [ordered[0]]
    for cue in ordered[1:]:
        prev = deduped_cues[-1]
        assert prev.end_seconds is not None and cue.start_seconds is not None and cue.end_seconds is not None
        if (
            cue.text.lower() == prev.text.lower()
            and cue.start_seconds <= prev.end_seconds + 1.0
        ):
            # Extend end time if identical rolling caption continues, without duplicating text
            if cue.end_seconds > prev.end_seconds:
                deduped_cues[-1] = ParsedCue(
                    start_seconds=prev.start_seconds,
                    end_seconds=cue.end_seconds,
                    text=prev.text,
                )
            continue
        deduped_cues.append(cue)

    segments: list[dict] = []
    cur_start = deduped_cues[0].start_seconds
    cur_end = deduped_cues[0].end_seconds
    cur_texts = [deduped_cues[0].text]
    cur_len = len(deduped_cues[0].text)

    for cue in deduped_cues[1:]:
        assert cur_start is not None and cur_end is not None
        assert cue.start_seconds is not None and cue.end_seconds is not None

        gap = cue.start_seconds - cur_end
        projected_duration = max(cue.end_seconds, cur_end) - cur_start
        projected_len = cur_len + 1 + len(cue.text)
        last_text = cur_texts[-1]
        at_sentence_end = bool(last_text and last_text[-1] in ".!?")

        should_split = (
            gap > max_gap_seconds
            or projected_duration > max_seconds
            or projected_len > max_chars
            or (at_sentence_end and cur_len >= max(120, max_chars // 3))
        )

        if should_split:
            segments.append(
                {
                    "segment_index": len(segments),
                    "start_seconds": round(cur_start, 3),
                    "end_seconds": round(max(cur_end, cur_start), 3),
                    "text": " ".join(cur_texts),
                }
            )
            cur_start = cue.start_seconds
            cur_end = max(cue.start_seconds, cue.end_seconds)
            cur_texts = [cue.text]
            cur_len = len(cue.text)
        else:
            cur_end = max(cur_end, cue.end_seconds)
            cur_texts.append(cue.text)
            cur_len = projected_len

    assert cur_start is not None and cur_end is not None
    segments.append(
        {
            "segment_index": len(segments),
            "start_seconds": round(cur_start, 3),
            "end_seconds": round(max(cur_end, cur_start), 3),
            "text": " ".join(cur_texts),
        }
    )
    return segments


def segment_plain_text(raw_text: str, *, max_chars: int = 500) -> list[dict]:
    """Split untimestamped TXT into meaningful paragraph/sentence segments with NULL timestamps."""
    normalized = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise InvalidTranscriptFormatError("TXT transcript is empty.")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    segments: list[dict] = []

    for para in paragraphs:
        collapsed = _MULTISPACE_RE.sub(" ", para).strip()
        if len(collapsed) <= max_chars:
            segments.append(
                {
                    "segment_index": len(segments),
                    "start_seconds": None,
                    "end_seconds": None,
                    "text": collapsed,
                }
            )
            continue

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(collapsed) if s.strip()]
        buf: list[str] = []
        buf_len = 0
        for sent in sentences:
            if len(sent) > max_chars:
                if buf:
                    segments.append(
                        {
                            "segment_index": len(segments),
                            "start_seconds": None,
                            "end_seconds": None,
                            "text": " ".join(buf),
                        }
                    )
                    buf = []
                    buf_len = 0
                # Hard word-wrap overly long unpunctuated sentence
                words = sent.split(" ")
                chunk_words: list[str] = []
                chunk_len = 0
                for w in words:
                    add_len = len(w) + (1 if chunk_words else 0)
                    if chunk_words and chunk_len + add_len > max_chars:
                        segments.append(
                            {
                                "segment_index": len(segments),
                                "start_seconds": None,
                                "end_seconds": None,
                                "text": " ".join(chunk_words),
                            }
                        )
                        chunk_words = [w]
                        chunk_len = len(w)
                    else:
                        chunk_words.append(w)
                        chunk_len += add_len
                if chunk_words:
                    segments.append(
                        {
                            "segment_index": len(segments),
                            "start_seconds": None,
                            "end_seconds": None,
                            "text": " ".join(chunk_words),
                        }
                    )
                continue

            projected = buf_len + (1 if buf else 0) + len(sent)
            if buf and projected > max_chars:
                segments.append(
                    {
                        "segment_index": len(segments),
                        "start_seconds": None,
                        "end_seconds": None,
                        "text": " ".join(buf),
                    }
                )
                buf = [sent]
                buf_len = len(sent)
            else:
                buf.append(sent)
                buf_len = projected

        if buf:
            segments.append(
                {
                    "segment_index": len(segments),
                    "start_seconds": None,
                    "end_seconds": None,
                    "text": " ".join(buf),
                }
            )

    if not segments:
        raise InvalidTranscriptFormatError("TXT transcript produced no valid segments.")

    return segments


def segment_provider_cues(
    cues: list[ParsedCue],
    raw_fallback_text: str = "",
    *,
    max_seconds: float = 45.0,
    max_chars: int = 500,
) -> tuple[list[dict], bool]:
    """Convert provider (Whisper/caption) cues into segments with explicit mixed-timestamp handling.

    Rules:
    - Any non-empty cue with negative, non-finite, or inverted (end < start)
      timestamps raises InvalidTranscriptFormatError immediately (never clamped).
    - If all non-empty cues have valid timestamps -> merges via merge_timed_cues()
      and returns (segments, True).
    - If no cues have complete timestamps -> falls back to segment_plain_text()
      with NULL timestamps and returns (segments, False).
    - If cues are mixed (some reliably timed, some missing start or end) ->
      preserves all reliable timestamps in contiguous timed runs while setting
      start_seconds=None, end_seconds=None on untimed segments (timestamp_available=True).
    """
    normalized_cues: list[ParsedCue] = []
    timed_count = 0
    untimed_count = 0

    for cue in cues:
        cleaned = _clean_cue_text(cue.text)
        if not cleaned:
            continue
        if cue.start_seconds is not None and cue.end_seconds is not None:
            start_s, end_s = _validate_cue_timestamps(cue.start_seconds, cue.end_seconds)
            normalized_cues.append(ParsedCue(start_seconds=start_s, end_seconds=end_s, text=cleaned))
            timed_count += 1
        elif cue.start_seconds is not None or cue.end_seconds is not None:
            # Validate whichever single boundary was provided (must not be negative/NaN),
            # then treat the incomplete pair as untimed rather than fabricating end=start.
            single_val = float(
                cue.start_seconds if cue.start_seconds is not None else cue.end_seconds
            )
            if not math.isfinite(single_val) or single_val < 0.0:
                raise InvalidTranscriptFormatError(
                    f"Transcript cue contains invalid partial timestamp ({single_val!r})."
                )
            normalized_cues.append(ParsedCue(start_seconds=None, end_seconds=None, text=cleaned))
            untimed_count += 1
        else:
            normalized_cues.append(ParsedCue(start_seconds=None, end_seconds=None, text=cleaned))
            untimed_count += 1

    if not normalized_cues:
        fallback = raw_fallback_text.strip()
        if not fallback:
            raise InvalidTranscriptFormatError("Transcript produced no valid cues or text.")
        return segment_plain_text(fallback, max_chars=max_chars), False

    if untimed_count == 0:
        return (
            merge_timed_cues(
                normalized_cues, max_seconds=max_seconds, max_chars=max_chars
            ),
            True,
        )

    if timed_count == 0:
        fallback = raw_fallback_text.strip() or " ".join(c.text for c in normalized_cues)
        return segment_plain_text(fallback, max_chars=max_chars), False

    # Mixed timed + untimed cues: preserve all reliably timed segments while storing
    # untimed segments cleanly with NULL timestamps (no fabricated timestamps).
    segments: list[dict] = []
    timed_run: list[ParsedCue] = []
    untimed_texts: list[str] = []

    def _flush_timed() -> None:
        nonlocal timed_run
        if not timed_run:
            return
        for seg in merge_timed_cues(
            timed_run, max_seconds=max_seconds, max_chars=max_chars
        ):
            seg["segment_index"] = len(segments)
            segments.append(seg)
        timed_run = []

    def _flush_untimed() -> None:
        nonlocal untimed_texts
        if not untimed_texts:
            return
        for seg in segment_plain_text(" ".join(untimed_texts), max_chars=max_chars):
            seg["segment_index"] = len(segments)
            segments.append(seg)
        untimed_texts = []

    for cue in normalized_cues:
        if cue.start_seconds is not None and cue.end_seconds is not None:
            _flush_untimed()
            timed_run.append(cue)
        else:
            _flush_timed()
            untimed_texts.append(cue.text)

    _flush_timed()
    _flush_untimed()
    return segments, True


def parse_transcript_bytes(
    raw_bytes: bytes,
    filename: str,
    *,
    language: str | None = None,
    max_bytes: int = 10 * 1024 * 1024,
    max_segment_seconds: float = 45.0,
    max_segment_chars: int = 500,
) -> ParsedTranscript:
    """Validate and parse TXT, SRT, or VTT bytes into a ParsedTranscript."""
    ext, decoded = validate_and_decode_transcript_bytes(
        raw_bytes, filename, max_bytes=max_bytes
    )
    source_type = _EXT_TO_SOURCE_TYPE[ext]
    norm_lang = normalize_language(language)

    if ext == ".txt":
        segments = segment_plain_text(decoded, max_chars=max_segment_chars)
        return ParsedTranscript(
            source_type=source_type,
            raw_content=decoded,
            timestamp_available=False,
            segments=segments,
            language=norm_lang,
        )

    cues = parse_srt(decoded) if ext == ".srt" else parse_vtt(decoded)
    segments = merge_timed_cues(
        cues,
        max_seconds=max_segment_seconds,
        max_chars=max_segment_chars,
    )
    return ParsedTranscript(
        source_type=source_type,
        raw_content=decoded,
        timestamp_available=True,
        segments=segments,
        language=norm_lang,
    )


def ensure_video_for_transcript(db: Session, video_id: str) -> Video:
    """Return an existing Video row or create a minimal placeholder for a valid 11-char ID."""
    if not _YOUTUBE_VIDEO_ID_RE.match(video_id or ""):
        raise InvalidTranscriptFormatError(
            f"Invalid YouTube video ID '{video_id}'. Expected an 11-character ID."
        )
    existing = repository.get_video_by_video_id(db, video_id)
    if existing is not None:
        return existing

    video = Video(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
    )
    db.add(video)
    db.flush()
    return video


def _record_failed_transcript_attempt(
    db: Session,
    video: Video,
    *,
    source_type: TranscriptSourceType,
    language: str | None,
    error_message: str,
    timestamp_available: bool = False,
) -> Transcript:
    """Record a failed transcript acquisition/upload without replacing active or manual selections."""
    return repository.create_transcript_version(
        db,
        video,
        source_type=source_type,
        raw_content="",
        language=normalize_language(language),
        timestamp_available=timestamp_available,
        status=TranscriptStatus.FAILED,
        error_message=error_message[:1000],
    )


def upload_and_save_transcript(
    db: Session,
    video_id: str,
    *,
    filename: str,
    raw_bytes: bytes,
    language: str | None = None,
    max_bytes: int = 10 * 1024 * 1024,
    max_segment_seconds: float = 45.0,
    max_segment_chars: int = 500,
) -> Transcript:
    """Validate, parse, and atomically store a new TXT/SRT/VTT transcript version."""
    video = ensure_video_for_transcript(db, video_id)
    safe_name = Path(filename or "transcript.txt").name
    ext = Path(safe_name).suffix.lower()
    inferred_source = _EXT_TO_SOURCE_TYPE.get(ext, TranscriptSourceType.UPLOADED_TXT)

    try:
        parsed = parse_transcript_bytes(
            raw_bytes,
            safe_name,
            language=language,
            max_bytes=max_bytes,
            max_segment_seconds=max_segment_seconds,
            max_segment_chars=max_segment_chars,
        )
    except InvalidTranscriptFormatError as exc:
        _record_failed_transcript_attempt(
            db,
            video,
            source_type=inferred_source,
            language=language,
            error_message=str(exc),
            timestamp_available=False,
        )
        db.commit()
        raise

    transcript, _ = repository.create_transcript_with_segments(
        db,
        video,
        source_type=parsed.source_type,
        raw_content=parsed.raw_content,
        segments=parsed.segments,
        language=parsed.language,
        timestamp_available=parsed.timestamp_available,
    )
    db.commit()
    logger.info(
        "Saved transcript version %s (id=%s, source=%s, timestamps=%s, segments=%s) for video %s",
        transcript.version_number,
        transcript.id,
        transcript.source_type.value,
        transcript.timestamp_available,
        len(parsed.segments),
        video_id,
    )
    return transcript


def save_whisper_transcript(
    db: Session,
    video_id: str,
    *,
    raw_content: str,
    segments: list[dict],
    language: str | None = None,
    timestamp_available: bool = True,
) -> Transcript:
    """Atomically store a completed Whisper transcription as a new transcript version."""
    video = ensure_video_for_transcript(db, video_id)
    transcript, _ = repository.create_transcript_with_segments(
        db,
        video,
        source_type=TranscriptSourceType.WHISPER,
        raw_content=raw_content,
        segments=segments,
        language=normalize_language(language),
        timestamp_available=timestamp_available,
    )
    db.commit()
    logger.info(
        "Saved Whisper transcript version %s (id=%s, segments=%s) for video %s",
        transcript.version_number,
        transcript.id,
        len(segments),
        video_id,
    )
    return transcript


def record_whisper_failure(
    db: Session,
    video_id: str,
    *,
    error_message: str,
    language: str | None = None,
) -> Transcript | None:
    """Record a failed Whisper transcription attempt without replacing existing valid versions."""
    video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        return None
    failed = _record_failed_transcript_attempt(
        db,
        video,
        source_type=TranscriptSourceType.WHISPER,
        language=language,
        error_message=error_message,
        timestamp_available=False,
    )
    db.commit()
    return failed


@dataclass(frozen=True)
class TranscriptAvailabilityState:
    video_id: str
    has_transcript: bool
    selection_mode: str
    selected_transcript: Transcript | None
    latest_transcript: Transcript | None
    versions_count: int
    selection_error: str | None = None


def inspect_transcript_availability(
    db: Session, video_id: str
) -> TranscriptAvailabilityState:
    """Inspect saved transcripts and Option C selection state for a video."""
    if not _YOUTUBE_VIDEO_ID_RE.match(video_id or ""):
        raise InvalidTranscriptFormatError(
            f"Invalid YouTube video ID '{video_id}'. Expected an 11-character ID."
        )

    video = repository.get_video_by_video_id(db, video_id)
    if video is None:
        return TranscriptAvailabilityState(
            video_id=video_id,
            has_transcript=False,
            selection_mode=TranscriptSelectionMode.AUTOMATIC.value,
            selected_transcript=None,
            latest_transcript=None,
            versions_count=0,
        )

    versions = repository.list_transcripts_for_video(db, video.id)
    latest = repository.get_latest_valid_transcript(db, video.id)
    pref = repository.get_transcript_preference(db, video.id)
    mode = (
        pref.selection_mode.value
        if pref is not None
        else TranscriptSelectionMode.AUTOMATIC.value
    )

    selection_error: str | None = None
    selected: Transcript | None = None
    try:
        selected = repository.resolve_selected_transcript(db, video.id)
    except InvalidTranscriptSelectionError as exc:
        selection_error = str(exc)

    return TranscriptAvailabilityState(
        video_id=video_id,
        has_transcript=selected is not None,
        selection_mode=mode,
        selected_transcript=selected,
        latest_transcript=latest,
        versions_count=len(versions),
        selection_error=selection_error,
    )
