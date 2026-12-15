"""Phase 4 Stage 7 — convert inline `[MM:SS]`/`[H:MM:SS]` bracket-timestamp text into real SRT.

The app's SRT parser (`app.services.transcript_service.parse_srt`) requires proper
numbered, blank-line-separated SRT blocks with `HH:MM:SS,mmm --> HH:MM:SS,mmm` cue
lines. Some provided transcripts instead mark each phrase's start with an inline
`[MM:SS]` tag and have no end time at all. This module re-encodes the *same* real
timestamps already present in the source into valid SRT syntax; it never invents
a start time. Each cue's end time is set to the next cue's start time (standard
caption-conversion convention); the final cue's end time is extended by a fixed,
clearly-documented default since there is no following cue to derive it from.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_BRACKET_RE = re.compile(r"\[(\d{1,3}(?::\d{2}){1,2})\]")


@dataclass(frozen=True)
class BracketCue:
    start_seconds: float
    text: str


def _parse_bracket_timestamp(raw: str) -> float:
    parts = [int(p) for p in raw.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return float(minutes * 60 + seconds)
    hours, minutes, seconds = parts
    return float(hours * 3600 + minutes * 60 + seconds)


def parse_bracket_timestamped_text(raw_text: str) -> list[BracketCue]:
    """Split text into cues at each `[MM:SS]`/`[H:MM:SS]` marker, preserving real times."""
    matches = list(_BRACKET_RE.finditer(raw_text))
    if not matches:
        return []

    cues: list[BracketCue] = []
    for i, m in enumerate(matches):
        start = _parse_bracket_timestamp(m.group(1))
        text_start = m.end()
        text_end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
        text = raw_text[text_start:text_end].strip()
        if text:
            cues.append(BracketCue(start_seconds=start, text=text))
    return cues


def _format_srt_timestamp(total_seconds: float) -> str:
    total_ms = round(total_seconds * 1000)
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    seconds, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def bracket_cues_to_srt(cues: list[BracketCue], *, final_cue_duration_seconds: float = 4.0) -> str:
    """Render parsed bracket cues as valid SRT text.

    Each cue's end time is the next cue's start time. The last cue has no
    following cue, so its end time is `start + final_cue_duration_seconds`
    (default 4s) -- this duration is a documented placeholder, not a real
    observed timestamp, and should be treated as approximate.
    """
    if not cues:
        raise ValueError("No bracket-timestamped cues found; cannot produce SRT.")

    blocks: list[str] = []
    for i, cue in enumerate(cues):
        end = cues[i + 1].start_seconds if i + 1 < len(cues) else cue.start_seconds + final_cue_duration_seconds
        if end <= cue.start_seconds:
            end = cue.start_seconds + 0.5
        blocks.append(
            f"{i + 1}\n{_format_srt_timestamp(cue.start_seconds)} --> {_format_srt_timestamp(end)}\n{cue.text}"
        )
    return "\n\n".join(blocks) + "\n"


def convert_bracket_text_to_srt(raw_text: str, *, final_cue_duration_seconds: float = 4.0) -> str:
    cues = parse_bracket_timestamped_text(raw_text)
    return bracket_cues_to_srt(cues, final_cue_duration_seconds=final_cue_duration_seconds)
