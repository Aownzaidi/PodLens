"""Authorized audio validation, FFmpeg/FFprobe inspection & chunking, and Groq Whisper transcription."""
from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from app.core.exceptions import (
    InvalidAudioFileError,
    InvalidTranscriptFormatError,
    WhisperNotConfiguredError,
    WhisperTranscriptionError,
)
from app.services.transcript_service import (
    ParsedCue,
    normalize_language,
    segment_plain_text,
    segment_provider_cues,
)

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS = {
    ".flac",
    ".mp3",
    ".mpga",
    ".mp4",
    ".m4a",
    ".mpeg",
    ".ogg",
    ".wav",
    ".webm",
}


@dataclass(frozen=True)
class WhisperTranscriptionResult:
    raw_text: str
    segments: list[dict]
    language: str | None
    timestamp_available: bool
    chunk_count: int = 1


def resolve_media_binary(configured_name: str) -> str | None:
    """Locate ffmpeg or ffprobe cleanly on PATH or standard Windows WinGet locations."""
    found = shutil.which(configured_name)
    if found:
        return found

    if os.name == "nt":
        exe_name = configured_name if configured_name.lower().endswith(".exe") else f"{configured_name}.exe"
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            winget_root = Path(local_app_data) / "Microsoft" / "WinGet"
            link_candidate = winget_root / "Links" / exe_name
            if link_candidate.is_file():
                return str(link_candidate)
            pkg_root = winget_root / "Packages"
            if pkg_root.is_dir():
                for match in pkg_root.glob(f"Gyan.FFmpeg*/**/bin/{exe_name}"):
                    if match.is_file():
                        return str(match)
    return None


def validate_audio_bytes(
    audio_bytes: bytes,
    filename: str,
    *,
    max_upload_bytes: int = 100 * 1024 * 1024,
) -> str:
    """Validate audio extension, size, and file magic bytes/container signature."""
    safe_name = Path(filename or "").name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise InvalidAudioFileError(
            f"Unsupported audio format '{ext or '(none)'}'. Supported formats: "
            f"{', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}."
        )

    if not audio_bytes:
        raise InvalidAudioFileError("Audio file is empty.")

    if len(audio_bytes) > max_upload_bytes:
        raise InvalidAudioFileError(
            f"Audio file size ({len(audio_bytes)} bytes) exceeds maximum upload limit "
            f"({max_upload_bytes} bytes)."
        )

    header = audio_bytes[:16]
    if len(header) < 4:
        raise InvalidAudioFileError("Audio file is corrupted or truncated.")

    if ext == ".wav":
        if not (header[:4] == b"RIFF" and len(header) >= 12 and header[8:12] == b"WAVE"):
            raise InvalidAudioFileError("Invalid WAV audio file: missing RIFF/WAVE header.")
    elif ext == ".flac":
        if header[:4] != b"fLaC":
            raise InvalidAudioFileError("Invalid FLAC audio file: missing fLaC header.")
    elif ext == ".ogg":
        if header[:4] != b"OggS":
            raise InvalidAudioFileError("Invalid OGG audio file: missing OggS header.")
    elif ext in (".m4a", ".mp4"):
        if len(header) < 8 or header[4:8] != b"ftyp":
            raise InvalidAudioFileError(f"Invalid {ext.upper()} audio file: missing ftyp box.")
    elif ext == ".webm":
        if header[:4] != b"\x1a\x45\xdf\xa3":
            raise InvalidAudioFileError("Invalid WEBM audio file: missing EBML header.")
    elif ext in (".mp3", ".mpga", ".mpeg"):
        has_id3 = header[:3] == b"ID3"
        has_mpeg_sync = header[0] == 0xFF and (header[1] & 0xE0) == 0xE0
        if not (has_id3 or has_mpeg_sync):
            raise InvalidAudioFileError(
                f"Invalid {ext.upper()} audio file: missing ID3 or MPEG frame sync header."
            )

    return ext


def _extract_attr_or_key(obj, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_cues_from_whisper_response(
    response, offset_seconds: float = 0.0
) -> tuple[str, list[ParsedCue], str | None, bool]:
    """Return (full_text, timed_cues, detected_language, any_missing_timestamps)."""
    full_text = str(_extract_attr_or_key(response, "text", "") or "").strip()
    detected_lang = normalize_language(_extract_attr_or_key(response, "language"))
    raw_segments = _extract_attr_or_key(response, "segments", None) or []

    cues: list[ParsedCue] = []
    any_missing_timestamps = False

    for seg in raw_segments:
        seg_text = str(_extract_attr_or_key(seg, "text", "") or "").strip()
        if not seg_text:
            continue
        start = _extract_attr_or_key(seg, "start")
        end = _extract_attr_or_key(seg, "end")
        if start is None or end is None:
            any_missing_timestamps = True
            cues.append(ParsedCue(start_seconds=None, end_seconds=None, text=seg_text))
            continue
        start_raw = float(start) + offset_seconds
        end_raw = float(end) + offset_seconds
        if (
            not (math.isfinite(start_raw) and math.isfinite(end_raw))
            or start_raw < 0.0
            or end_raw < start_raw
        ):
            raise WhisperTranscriptionError(
                f"Groq Whisper returned invalid segment timestamps ({start_raw!r}s -> {end_raw!r}s)."
            )
        cues.append(
            ParsedCue(
                start_seconds=round(start_raw, 3),
                end_seconds=round(end_raw, 3),
                text=seg_text,
            )
        )

    return full_text, cues, detected_lang, any_missing_timestamps


def _deduplicate_overlap_cues(cues: list[ParsedCue], overlap_seconds: float) -> list[ParsedCue]:
    """Remove duplicate cues introduced at chunk overlap boundaries."""
    if not cues:
        return []
    deduped: list[ParsedCue] = [cues[0]]
    for cue in cues[1:]:
        prev = deduped[-1]
        if (
            prev.start_seconds is not None
            and prev.end_seconds is not None
            and cue.start_seconds is not None
            and cue.end_seconds is not None
        ):
            same_text = cue.text.strip().lower() == prev.text.strip().lower()
            if same_text and cue.start_seconds <= prev.end_seconds + 0.5:
                continue
            if cue.start_seconds < prev.end_seconds - 0.1:
                if cue.end_seconds <= prev.end_seconds + 0.25:
                    continue
                adjusted_start = round(prev.end_seconds, 3)
                cue = ParsedCue(
                    start_seconds=adjusted_start,
                    end_seconds=max(adjusted_start, cue.end_seconds),
                    text=cue.text,
                )
        deduped.append(cue)
    return deduped


class GroqWhisperService:
    """Client wrapper for Groq Whisper transcription with validation, FFmpeg chunking & cleanup."""

    def __init__(
        self,
        api_key: str | None,
        *,
        model: str = "whisper-large-v3-turbo",
        api_base: str = "https://api.groq.com/openai/v1",
        max_single_request_bytes: int = 25 * 1024 * 1024,
        max_upload_bytes: int = 100 * 1024 * 1024,
        audio_chunk_seconds: int = 600,
        chunk_overlap_seconds: float = 2.0,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        max_segment_seconds: float = 45.0,
        max_segment_chars: int = 500,
        ffmpeg_binary: str = "ffmpeg",
        ffprobe_binary: str = "ffprobe",
        client_override=None,
        sleep_fn=time.sleep,
        subprocess_runner=subprocess.run,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._api_base = api_base
        self._max_single_request_bytes = max_single_request_bytes
        self._max_upload_bytes = max_upload_bytes
        self._audio_chunk_seconds = audio_chunk_seconds
        self._chunk_overlap_seconds = chunk_overlap_seconds
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._max_segment_seconds = max_segment_seconds
        self._max_segment_chars = max_segment_chars
        self._ffmpeg_binary = ffmpeg_binary
        self._ffprobe_binary = ffprobe_binary
        self._client_override = client_override
        self._sleep = sleep_fn
        self._run_subprocess = subprocess_runner

    def is_configured(self) -> bool:
        return self._client_override is not None or bool(self._api_key and self._api_key.strip())

    def ffmpeg_available(self) -> bool:
        return (
            resolve_media_binary(self._ffmpeg_binary) is not None
            and resolve_media_binary(self._ffprobe_binary) is not None
        )

    def _get_client(self):
        if self._client_override is not None:
            return self._client_override
        if not self._api_key or not self._api_key.strip():
            raise WhisperNotConfiguredError(
                "Groq Whisper API key is not configured. Set GROQ_API_KEY or WHISPER_API_KEY in .env."
            )
        from openai import OpenAI

        return OpenAI(
            api_key=self._api_key.strip(),
            base_url=self._api_base,
            timeout=self._timeout_seconds,
        )

    def _probe_audio_via_ffprobe(self, ffprobe_bin: str, audio_path: Path) -> float:
        """Inspect compressed audio stream & duration safely using ffprobe (no shell)."""
        cmd = [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration,format_name:stream=codec_type,codec_name",
            "-of",
            "json",
            str(audio_path),
        ]
        proc = self._run_subprocess(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise InvalidAudioFileError(
                "Corrupted or unreadable audio file (ffprobe inspection failed)."
            )
        try:
            info = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError as exc:
            raise InvalidAudioFileError("Could not parse audio stream metadata.") from exc

        streams = info.get("streams", []) or []
        has_audio_stream = any(s.get("codec_type") == "audio" for s in streams)
        if not has_audio_stream:
            raise InvalidAudioFileError("Uploaded file contains no valid audio stream.")

        fmt = info.get("format", {}) or {}
        try:
            duration = float(fmt.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        if duration <= 0.0:
            raise InvalidAudioFileError("Uploaded audio has zero or invalid duration.")
        return duration

    def _split_compressed_audio_via_ffmpeg(
        self,
        ffmpeg_bin: str,
        ffprobe_bin: str,
        audio_path: Path,
        ext: str,
        temp_dir: Path,
    ) -> list[tuple[Path, float]]:
        """Split a compressed audio file (> max_single_request_bytes) into compliant chunks."""
        total_duration = self._probe_audio_via_ffprobe(ffprobe_bin, audio_path)
        file_size = audio_path.stat().st_size
        safe_target_bytes = int(self._max_single_request_bytes * 0.80)
        est_bps = max(1.0, file_size / total_duration)
        chunk_dur = min(
            float(self._audio_chunk_seconds),
            max(15.0, safe_target_bytes / est_bps),
        )
        overlap = min(self._chunk_overlap_seconds, chunk_dur * 0.2)

        chunks: list[tuple[Path, float]] = []
        start = 0.0
        idx = 0
        while start < total_duration:
            cur_dur = min(chunk_dur, total_duration - start)
            if cur_dur <= 0.05 and idx > 0:
                break

            # Attempt lossless stream copy first, fall back to compact MP3 if oversized/incompatible
            chunk_path = temp_dir / f"chunk_{idx:04d}{ext}"
            copy_cmd = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{cur_dur:.3f}",
                "-i",
                str(audio_path),
                "-vn",
                "-c:a",
                "copy",
                str(chunk_path),
            ]
            proc = self._run_subprocess(
                copy_cmd, capture_output=True, text=True, timeout=120, check=False
            )

            need_reencode = (
                proc.returncode != 0
                or not chunk_path.is_file()
                or chunk_path.stat().st_size == 0
                or chunk_path.stat().st_size > self._max_single_request_bytes
            )
            if need_reencode:
                chunk_path = temp_dir / f"chunk_{idx:04d}.mp3"
                enc_cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{start:.3f}",
                    "-t",
                    f"{cur_dur:.3f}",
                    "-i",
                    str(audio_path),
                    "-vn",
                    "-acodec",
                    "libmp3lame",
                    "-b:a",
                    "64k",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(chunk_path),
                ]
                enc_proc = self._run_subprocess(
                    enc_cmd, capture_output=True, text=True, timeout=120, check=False
                )
                if enc_proc.returncode != 0 or not chunk_path.is_file() or chunk_path.stat().st_size == 0:
                    raise InvalidAudioFileError("FFmpeg failed to split compressed audio chunk.")

            if chunk_path.stat().st_size > self._max_single_request_bytes:
                raise InvalidAudioFileError(
                    "Generated audio chunk still exceeds Groq's per-request size limit."
                )

            chunks.append((chunk_path, round(start, 3)))
            idx += 1

            if start + cur_dur >= total_duration - 0.01:
                break
            start = max(start + 1.0, start + cur_dur - overlap)

        if not chunks:
            raise InvalidAudioFileError("FFmpeg produced no usable audio chunks.")
        return chunks

    def _transcribe_single_file(
        self,
        client,
        file_path: Path,
        *,
        language: str | None = None,
    ):
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                kwargs: dict = {
                    "model": self._model,
                    "response_format": "verbose_json",
                    "timestamp_granularities": ["segment"],
                }
                if language:
                    kwargs["language"] = language

                with open(file_path, "rb") as audio_fp:
                    kwargs["file"] = audio_fp
                    return client.audio.transcriptions.create(**kwargs)
            except Exception as exc:
                last_exc = exc
                status_code = getattr(exc, "status_code", None)
                exc_name = type(exc).__name__

                if status_code in (400, 401, 403, 413) or "AuthenticationError" in exc_name:
                    if status_code == 401 or "AuthenticationError" in exc_name:
                        raise WhisperTranscriptionError(
                            "Groq Whisper authentication failed. Check your API key."
                        ) from exc
                    if status_code == 413:
                        raise WhisperTranscriptionError(
                            "Audio chunk exceeded Groq Whisper file size limit."
                        ) from exc
                    raise WhisperTranscriptionError(
                        f"Groq Whisper rejected the audio request: {exc_name}."
                    ) from exc

                is_rate_limit = status_code == 429 or "RateLimitError" in exc_name
                is_transient = (
                    is_rate_limit
                    or "Timeout" in exc_name
                    or "Connection" in exc_name
                    or (status_code is not None and status_code >= 500)
                )
                if is_transient and attempt < self._max_retries:
                    backoff = 0.5 * (2**attempt)
                    logger.warning(
                        "Groq Whisper transient error (%s), retrying chunk %s in %.1fs",
                        exc_name,
                        file_path.name,
                        backoff,
                    )
                    self._sleep(backoff)
                    continue

                if is_rate_limit:
                    raise WhisperTranscriptionError(
                        "Groq Whisper rate limit exceeded. Please wait and try again."
                    ) from exc
                if "Timeout" in exc_name:
                    raise WhisperTranscriptionError(
                        "Groq Whisper transcription request timed out."
                    ) from exc
                raise WhisperTranscriptionError(
                    f"Groq Whisper transcription failed ({exc_name})."
                ) from exc

        raise WhisperTranscriptionError(
            f"Groq Whisper transcription failed after retries: {type(last_exc).__name__}."
        )

    def _split_wav_into_chunks(
        self, wav_path: Path, temp_dir: Path
    ) -> list[tuple[Path, float]]:
        """Split a large WAV file into <= max_single_request_bytes chunks with overlap."""
        try:
            with wave.open(str(wav_path), "rb") as wf:
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                nframes = wf.getnframes()

                if framerate <= 0 or nchannels <= 0 or sampwidth <= 0 or nframes <= 0:
                    raise InvalidAudioFileError("WAV file contains invalid audio parameters or zero frames.")

                bytes_per_frame = nchannels * sampwidth
                target_payload_bytes = max(4096, self._max_single_request_bytes - 4096)
                max_frames_per_chunk = max(1, target_payload_bytes // bytes_per_frame)
                overlap_frames = min(
                    max_frames_per_chunk // 4,
                    int(round(self._chunk_overlap_seconds * framerate)),
                )

                chunks: list[tuple[Path, float]] = []
                start_frame = 0
                idx = 0
                while start_frame < nframes:
                    end_frame = min(nframes, start_frame + max_frames_per_chunk)
                    wf.setpos(start_frame)
                    frames_data = wf.readframes(end_frame - start_frame)

                    chunk_path = temp_dir / f"chunk_{idx:04d}.wav"
                    with wave.open(str(chunk_path), "wb") as out_wf:
                        out_wf.setnchannels(nchannels)
                        out_wf.setsampwidth(sampwidth)
                        out_wf.setframerate(framerate)
                        out_wf.writeframes(frames_data)

                    offset_seconds = round(start_frame / framerate, 3)
                    chunks.append((chunk_path, offset_seconds))
                    idx += 1

                    if end_frame >= nframes:
                        break
                    start_frame = max(start_frame + 1, end_frame - overlap_frames)

                return chunks
        except wave.Error as exc:
            raise InvalidAudioFileError(f"Corrupted WAV file: {exc}") from exc

    def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        filename: str,
        *,
        language: str | None = None,
    ) -> WhisperTranscriptionResult:
        """Validate audio, manage temporary files safely, and transcribe via Groq Whisper."""
        if not self.is_configured():
            raise WhisperNotConfiguredError(
                "Groq Whisper API key is not configured. Set GROQ_API_KEY or WHISPER_API_KEY in .env."
            )

        ext = validate_audio_bytes(
            audio_bytes, filename, max_upload_bytes=self._max_upload_bytes
        )
        client = self._get_client()

        with tempfile.TemporaryDirectory(prefix="podlens_audio_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            audio_path = tmp_dir / f"upload{ext}"
            audio_path.write_bytes(audio_bytes)

            if ext == ".wav":
                try:
                    with wave.open(str(audio_path), "rb") as wf:
                        if wf.getnframes() <= 0 or wf.getframerate() <= 0:
                            raise InvalidAudioFileError("WAV audio file contains no audio frames.")
                except wave.Error as exc:
                    raise InvalidAudioFileError(f"Corrupted WAV audio file: {exc}") from exc

            ffprobe_bin = resolve_media_binary(self._ffprobe_binary)
            if ext != ".wav" and ffprobe_bin is not None:
                # Inspect compressed audio stream content when ffprobe is available
                self._probe_audio_via_ffprobe(ffprobe_bin, audio_path)

            if len(audio_bytes) <= self._max_single_request_bytes:
                chunks = [(audio_path, 0.0)]
            elif ext == ".wav":
                chunks = self._split_wav_into_chunks(audio_path, tmp_dir)
            else:
                ffmpeg_bin = resolve_media_binary(self._ffmpeg_binary)
                limit_mb = round(self._max_single_request_bytes / (1024 * 1024), 1)
                if not ffmpeg_bin or not ffprobe_bin:
                    raise InvalidAudioFileError(
                        f"Audio file exceeds Groq Whisper's {limit_mb} MB single-request limit, "
                        "and FFmpeg/FFprobe could not be found to split compressed audio. "
                        "Install FFmpeg (winget install Gyan.FFmpeg) or upload WAV / <25 MB chunks."
                    )
                chunks = self._split_compressed_audio_via_ffmpeg(
                    ffmpeg_bin, ffprobe_bin, audio_path, ext, tmp_dir
                )

            all_texts: list[str] = []
            all_cues: list[ParsedCue] = []
            detected_lang: str | None = normalize_language(language)
            any_missing_timestamps = False

            for chunk_path, offset_seconds in chunks:
                response = self._transcribe_single_file(
                    client, chunk_path, language=normalize_language(language)
                )
                chunk_text, chunk_cues, chunk_lang, missing_ts = (
                    _extract_cues_from_whisper_response(
                        response, offset_seconds=offset_seconds
                    )
                )
                if missing_ts:
                    any_missing_timestamps = True
                if chunk_text:
                    all_texts.append(chunk_text)
                if chunk_cues:
                    all_cues.extend(chunk_cues)
                if detected_lang is None and chunk_lang is not None:
                    detected_lang = chunk_lang

            combined_text = " ".join(all_texts).strip()
            if not combined_text and not all_cues:
                raise WhisperTranscriptionError(
                    "Groq Whisper returned an empty transcription."
                )

            if all_cues:
                deduped = _deduplicate_overlap_cues(
                    all_cues, self._chunk_overlap_seconds
                )
                try:
                    segments, ts_available = segment_provider_cues(
                        deduped,
                        raw_fallback_text=combined_text,
                        max_seconds=self._max_segment_seconds,
                        max_chars=self._max_segment_chars,
                    )
                except InvalidTranscriptFormatError as exc:
                    raise WhisperTranscriptionError(str(exc)) from exc
                return WhisperTranscriptionResult(
                    raw_text=combined_text or " ".join(s["text"] for s in segments),
                    segments=segments,
                    language=detected_lang,
                    timestamp_available=ts_available,
                    chunk_count=len(chunks),
                )

            # Whisper returned only top-level text without any segment boundaries -> NULL timestamps
            segments = segment_plain_text(
                combined_text, max_chars=self._max_segment_chars
            )
            return WhisperTranscriptionResult(
                raw_text=combined_text,
                segments=segments,
                language=detected_lang,
                timestamp_available=False,
                chunk_count=len(chunks),
            )
