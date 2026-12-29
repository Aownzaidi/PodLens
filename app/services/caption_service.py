"""Transcript caption acquisition service:
1. Reuse existing valid transcript from SQLite (respecting Option C selection).
2. Authorized YouTube Data API v3 captions (requires OAuth 2.0 channel access).
3. Optional free youtube-transcript-api provider where automated access is permitted.

Never uses unofficial audio downloaders, proxy rotation, or auth-bypass workarounds.
"""
from __future__ import annotations

import logging
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import requests
from sqlalchemy.orm import Session

from app.core.exceptions import InvalidTranscriptFormatError
from app.database import repository
from app.models.database_models import Transcript, TranscriptSourceType
from app.services.transcript_service import (
    COMMENT_ONLY_CONFIRMATION_PROMPT,
    ParsedCue,
    ensure_video_for_transcript,
    merge_timed_cues,
    normalize_language,
    parse_srt,
    parse_vtt,
    segment_provider_cues,
)

logger = logging.getLogger(__name__)

# YouTube blocks automated transcript requests per network, not per video, so
# once it has said no every following episode pays the same wasted round trip
# (measured at ~1.3s each) before the paid fallback is tried. One short-lived
# process-wide note of the refusal is enough to stop that; it expires on its
# own, so a block that lifts costs at most one more attempt.
_NETWORK_BLOCK_TTL_SECONDS = 600.0
_network_block_until: float = 0.0


def _remember_network_block() -> None:
    global _network_block_until
    _network_block_until = time.monotonic() + _NETWORK_BLOCK_TTL_SECONDS


def _network_is_blocked() -> bool:
    return time.monotonic() < _network_block_until


def reset_network_block_for_testing() -> None:
    global _network_block_until
    _network_block_until = 0.0

_API_SERVICE_NAME = "youtube"
_API_VERSION = "v3"
_REQUIRED_SCOPES = ["https://www.googleapis.com/auth/youtube.force-ssl"]
_DEFAULT_TRANSCRIPT_LANGUAGES = ["en", "en-US", "en-GB"]
_DEFAULT_TRANSCRIPTAPI_BASE_URL = "https://transcriptapi.com/api/v2"


@dataclass(frozen=True)
class CaptionAcquisitionOutcome:
    outcome_status: str  # "available" | "authorization_required" | "no_captions" | "english_captions_unavailable" | "permission_denied" | "blocked" | "video_unavailable" | "disabled" | "failed"
    message: str
    transcript: Transcript | None = None
    provider_used: str | None = None  # "existing_database" | "youtube_data_api_v3" | "youtube_transcript_api" | "transcriptapi_com"
    caption_kind: str | None = None   # "manual" | "auto_generated"
    captions_exist: bool | None = None
    confirmation_prompt: str | None = None


class _TimeoutSession(requests.Session):
    """Requests session enforcing a default timeout on every HTTP call."""

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        super().__init__()
        self._timeout = timeout_seconds

    def request(self, method, url, **kwargs):
        kwargs.setdefault("timeout", self._timeout)
        return super().request(method, url, **kwargs)


def _select_best_caption_track(
    items: list[dict], preferred_language: str | None = None
) -> dict | None:
    """Choose the best accessible caption track (preferring manual over ASR, matching language)."""
    if not items:
        return None

    pref = normalize_language(preferred_language)
    pref_base = pref.split("-")[0].lower() if pref else None

    def _score(item: dict) -> tuple[int, int, int]:
        snippet = item.get("snippet", {})
        lang = (snippet.get("language") or "").lower()
        lang_base = lang.split("-")[0] if lang else ""
        track_kind = (snippet.get("trackKind") or "").lower()
        status = (snippet.get("status") or "").lower()

        is_serving = 1 if status in ("serving", "") else 0
        if pref_base:
            lang_match = 2 if lang == (pref or "").lower() else (1 if lang_base == pref_base else 0)
        else:
            lang_match = 1 if lang_base == "en" else 0
        is_manual = 1 if track_kind != "asr" else 0
        return (is_serving, lang_match, is_manual)

    ranked = sorted(items, key=_score, reverse=True)
    return ranked[0]


def _decode_caption_payload(raw_data: bytes | str) -> str:
    if isinstance(raw_data, str):
        return raw_data
    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return raw_data.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_data.decode("utf-8", errors="replace")


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = int(round(max(0.0, seconds) * 1000))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _snippets_to_raw_srt(cues: list[ParsedCue]) -> str:
    lines: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        start_str = _format_srt_timestamp(cue.start_seconds or 0.0)
        end_str = _format_srt_timestamp(cue.end_seconds or 0.0)
        lines.append(f"{idx}\n{start_str} --> {end_str}\n{cue.text}\n")
    return "\n".join(lines).strip()


class YouTubeCaptionService:
    """Orchestrates DB reuse, official YouTube OAuth captions, and optional youtube-transcript-api."""

    def __init__(
        self,
        oauth_token_file: str | None = None,
        *,
        client_override=None,
        enable_transcript_api: bool = False,
        transcript_api_languages: list[str] | None = None,
        transcript_api_timeout: float = 15.0,
        transcript_api_factory=None,
        transcriptapi_key: str | None = None,
        transcriptapi_base_url: str = _DEFAULT_TRANSCRIPTAPI_BASE_URL,
        transcriptapi_timeout: float = 20.0,
        transcriptapi_session=None,
        max_segment_seconds: float = 45.0,
        max_segment_chars: int = 500,
    ) -> None:
        self._oauth_token_file = oauth_token_file
        self._client_override = client_override
        self._enable_transcript_api = enable_transcript_api
        self._transcript_api_languages = (
            list(transcript_api_languages)
            if transcript_api_languages
            else list(_DEFAULT_TRANSCRIPT_LANGUAGES)
        )
        self._transcript_api_timeout = transcript_api_timeout
        self._transcript_api_factory = transcript_api_factory
        self._transcriptapi_key = (transcriptapi_key or "").strip() or None
        self._transcriptapi_base_url = (
            transcriptapi_base_url or _DEFAULT_TRANSCRIPTAPI_BASE_URL
        ).rstrip("/")
        self._transcriptapi_timeout = transcriptapi_timeout
        self._transcriptapi_session = transcriptapi_session
        self._max_segment_seconds = max_segment_seconds
        self._max_segment_chars = max_segment_chars
        self._reuse_check = None

    def set_reuse_check(self, reuse_check) -> None:
        """Re-read the database immediately before a fetched transcript is saved.

        ``reuse_check(db, video_id)`` returns a transcript somebody else saved --
        an upload, say -- while this fetch was in flight. When it returns one the
        fetched captions are dropped instead of being saved as a newer version
        that would quietly take that upload's place as the selected transcript.
        """
        self._reuse_check = reuse_check

    def _reuse_instead_of_saving(
        self, db: Session, video_id: str
    ) -> CaptionAcquisitionOutcome | None:
        if self._reuse_check is None:
            return None
        try:
            existing = self._reuse_check(db, video_id)
        except Exception as exc:  # noqa: BLE001 - a bad check must not fail the fetch
            logger.warning(
                "Pre-save transcript re-check failed for %s (%s); saving as usual.",
                video_id,
                type(exc).__name__,
            )
            return None
        if existing is None:
            return None
        logger.info(
            "A transcript (version %s) was saved for %s while captions were being "
            "fetched; keeping it instead of saving a newer version.",
            existing.version_number,
            video_id,
        )
        return CaptionAcquisitionOutcome(
            outcome_status="available",
            message=(
                "Kept the transcript saved while captions were being fetched "
                f"(version {existing.version_number})."
            ),
            transcript=existing,
            provider_used="existing_database",
            captions_exist=True,
            confirmation_prompt=None,
        )

    def is_authorized(self) -> bool:
        if self._client_override is not None:
            return True
        if not self._oauth_token_file or not self._oauth_token_file.strip():
            return False
        return Path(self._oauth_token_file).is_file()

    def is_transcript_api_enabled(self) -> bool:
        return bool(self._enable_transcript_api)

    def _get_authorized_client(self):
        if self._client_override is not None:
            return self._client_override

        if not self._oauth_token_file or not Path(self._oauth_token_file).is_file():
            return None

        from google.oauth2.credentials import Credentials

        creds = Credentials.from_authorized_user_file(
            self._oauth_token_file, scopes=_REQUIRED_SCOPES
        )
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                from google.auth.transport.requests import Request

                creds.refresh(Request())
            else:
                return None

        return build(
            _API_SERVICE_NAME,
            _API_VERSION,
            credentials=creds,
            cache_discovery=False,
        )

    def _try_official_youtube_api(
        self,
        db: Session,
        video_id: str,
        *,
        preferred_language: str | None = None,
    ) -> CaptionAcquisitionOutcome:
        try:
            client = self._get_authorized_client()
        except Exception as exc:
            logger.warning("Failed to load YouTube OAuth credentials: %s", exc)
            return CaptionAcquisitionOutcome(
                outcome_status="authorization_required",
                message=(
                    "YouTube caption OAuth credentials are invalid or expired."
                ),
                provider_used="youtube_data_api_v3",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        if client is None:
            return CaptionAcquisitionOutcome(
                outcome_status="authorization_required",
                message=(
                    "YouTube Data API v3 caption download requires channel OAuth 2.0 authorization "
                    "(an API key alone is insufficient)."
                ),
                provider_used="youtube_data_api_v3",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        try:
            list_resp = (
                client.captions()
                .list(part="snippet", videoId=video_id)
                .execute()
            )
        except HttpError as exc:
            status_code = getattr(exc.resp, "status", None)
            if status_code in (401, 403):
                logger.info(
                    "YouTube captions.list permission denied (%s) for %s",
                    status_code,
                    video_id,
                )
                return CaptionAcquisitionOutcome(
                    outcome_status="permission_denied",
                    message="Permission denied while checking YouTube Data API v3 captions.",
                    provider_used="youtube_data_api_v3",
                    captions_exist=None,
                    confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
                )
            if status_code == 404:
                return CaptionAcquisitionOutcome(
                    outcome_status="video_unavailable",
                    message=f"Video '{video_id}' was not found on YouTube.",
                    provider_used="youtube_data_api_v3",
                    captions_exist=None,
                    confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
                )
            logger.warning("YouTube captions.list error for %s: %s", video_id, exc)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="Failed to query YouTube Data API v3 captions.",
                provider_used="youtube_data_api_v3",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        except Exception as exc:
            logger.warning("Network/unexpected error querying captions for %s: %s", video_id, exc)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="Could not reach YouTube Captions API.",
                provider_used="youtube_data_api_v3",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        items = list_resp.get("items", []) or []
        if not items:
            return CaptionAcquisitionOutcome(
                outcome_status="no_captions",
                message="No caption tracks are available for this video on YouTube.",
                provider_used="youtube_data_api_v3",
                captions_exist=False,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        selected_track = _select_best_caption_track(items, preferred_language)
        if not selected_track or not selected_track.get("id"):
            return CaptionAcquisitionOutcome(
                outcome_status="no_captions",
                message="No usable caption track was found for this video.",
                provider_used="youtube_data_api_v3",
                captions_exist=False,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        track_id = selected_track["id"]
        snippet = selected_track.get("snippet", {})
        track_lang = normalize_language(snippet.get("language"))
        track_kind = (
            "auto_generated"
            if (snippet.get("trackKind") or "").lower() == "asr"
            else "manual"
        )

        try:
            raw_payload = (
                client.captions()
                .download(id=track_id, tfmt="srt")
                .execute()
            )
        except HttpError as exc:
            status_code = getattr(exc.resp, "status", None)
            if status_code in (401, 403):
                logger.info(
                    "Captions exist for %s (track=%s), but download permission denied (%s)",
                    video_id,
                    track_id,
                    status_code,
                )
                return CaptionAcquisitionOutcome(
                    outcome_status="permission_denied",
                    message=(
                        "Captions exist on YouTube, but OAuth credentials lack "
                        "owner/editor permission to download them."
                    ),
                    provider_used="youtube_data_api_v3",
                    captions_exist=True,
                    confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
                )
            logger.warning("YouTube captions.download error for %s: %s", video_id, exc)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="YouTube caption download failed.",
                provider_used="youtube_data_api_v3",
                captions_exist=True,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        except Exception as exc:
            logger.warning("Unexpected error downloading captions for %s: %s", video_id, exc)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="Caption download failed due to a network or processing error.",
                provider_used="youtube_data_api_v3",
                captions_exist=True,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        decoded = _decode_caption_payload(raw_payload)
        try:
            if decoded.lstrip("\ufeff").lstrip().startswith("WEBVTT"):
                cues = parse_vtt(decoded)
            else:
                cues = parse_srt(decoded)
            segments = merge_timed_cues(
                cues,
                max_seconds=self._max_segment_seconds,
                max_chars=self._max_segment_chars,
            )
        except Exception as exc:
            logger.warning("Downloaded YouTube captions could not be parsed for %s: %s", video_id, exc)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="Downloaded YouTube captions were empty or malformed.",
                provider_used="youtube_data_api_v3",
                captions_exist=True,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        reused = self._reuse_instead_of_saving(db, video_id)
        if reused is not None:
            return reused

        video = ensure_video_for_transcript(db, video_id)
        transcript, _ = repository.create_transcript_with_segments(
            db,
            video,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            raw_content=decoded,
            segments=segments,
            language=track_lang,
            timestamp_available=True,
        )
        db.commit()
        return CaptionAcquisitionOutcome(
            outcome_status="available",
            message=f"Acquired authorized YouTube captions (version {transcript.version_number}).",
            transcript=transcript,
            provider_used="youtube_data_api_v3",
            caption_kind=track_kind,
            captions_exist=True,
            confirmation_prompt=None,
        )

    def _build_transcript_api_client(self):
        if self._transcript_api_factory is not None:
            return self._transcript_api_factory()
        from youtube_transcript_api import YouTubeTranscriptApi

        session = _TimeoutSession(timeout_seconds=self._transcript_api_timeout)
        return YouTubeTranscriptApi(http_client=session)

    def _try_youtube_transcript_api(
        self,
        db: Session,
        video_id: str,
        *,
        preferred_language: str | None = None,
    ) -> CaptionAcquisitionOutcome:
        if not self._enable_transcript_api:
            return CaptionAcquisitionOutcome(
                outcome_status="disabled",
                message=(
                    "Automated transcript extraction via youtube-transcript-api is disabled. "
                    "Please upload a transcript file (TXT/SRT/VTT) or authorized audio."
                ),
                provider_used="youtube_transcript_api",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        from youtube_transcript_api._errors import (
            AgeRestricted,
            FailedToCreateConsentCookie,
            InvalidVideoId,
            IpBlocked,
            NoTranscriptFound,
            PoTokenRequired,
            RequestBlocked,
            TranscriptsDisabled,
            VideoUnavailable,
            VideoUnplayable,
            YouTubeDataUnparsable,
            YouTubeRequestFailed,
        )

        languages = list(self._transcript_api_languages)
        pref = normalize_language(preferred_language)
        if pref and pref not in languages:
            languages = [pref] + languages

        try:
            ytt_api = self._build_transcript_api_client()
            transcript_list = ytt_api.list(video_id)

            caption_kind = "manual"
            try:
                track = transcript_list.find_manually_created_transcript(languages)
            except NoTranscriptFound:
                caption_kind = "auto_generated"
                track = transcript_list.find_generated_transcript(languages)

            fetched = track.fetch()
        except TranscriptsDisabled:
            return CaptionAcquisitionOutcome(
                outcome_status="no_captions",
                message="Transcripts/captions are disabled for this video on YouTube.",
                provider_used="youtube_transcript_api",
                captions_exist=False,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        except NoTranscriptFound:
            return CaptionAcquisitionOutcome(
                outcome_status="english_captions_unavailable",
                message=(
                    f"No manual or auto-generated English captions were found (checked: {', '.join(languages)}). "
                    "Please upload a transcript file or authorized audio."
                ),
                provider_used="youtube_transcript_api",
                captions_exist=True,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        except (VideoUnavailable, VideoUnplayable, AgeRestricted, InvalidVideoId) as exc:
            logger.info("Video unavailable for youtube-transcript-api (%s): %s", video_id, type(exc).__name__)
            return CaptionAcquisitionOutcome(
                outcome_status="video_unavailable",
                message="This YouTube video is unavailable, age-restricted, or unplayable.",
                provider_used="youtube_transcript_api",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        except (IpBlocked, RequestBlocked, PoTokenRequired, FailedToCreateConsentCookie) as exc:
            # The block is on this machine's network, not on this video, so the
            # next episode would pay the same wasted round trip. Remember it for
            # a few minutes and skip the source instead of asking again; the
            # window is short so a block that lifts is noticed on its own.
            _remember_network_block()
            logger.warning(
                "YouTube blocked automated transcript request for %s (%s); "
                "skipping that source for the next %ds",
                video_id,
                type(exc).__name__,
                int(_NETWORK_BLOCK_TTL_SECONDS),
            )
            return CaptionAcquisitionOutcome(
                outcome_status="blocked",
                message=(
                    "YouTube restricted automated transcript access from this IP/network. "
                    "Use one of the upload alternatives (authorized audio or TXT/SRT/VTT)."
                ),
                provider_used="youtube_transcript_api",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        except (requests.Timeout, TimeoutError) as exc:
            logger.warning("youtube-transcript-api timeout for %s: %s", video_id, exc)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="Timed out while fetching transcript from YouTube.",
                provider_used="youtube_transcript_api",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        except (requests.RequestException, YouTubeRequestFailed, YouTubeDataUnparsable) as exc:
            logger.warning("youtube-transcript-api network/response error for %s: %s", video_id, exc)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="Failed to retrieve transcript due to a network or provider error.",
                provider_used="youtube_transcript_api",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        except Exception as exc:
            logger.warning("Unexpected youtube-transcript-api error for %s: %s", video_id, type(exc).__name__)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="Unexpected error while retrieving YouTube transcript.",
                provider_used="youtube_transcript_api",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        return self._persist_snippets(
            db,
            video_id,
            fetched,
            provider_used="youtube_transcript_api",
            caption_kind=caption_kind,
            language_code=getattr(track, "language_code", None),
            success_label=f"Acquired {caption_kind.replace('_', '-')} captions via youtube-transcript-api",
        )

    def _persist_snippets(
        self,
        db: Session,
        video_id: str,
        snippets,
        *,
        provider_used: str,
        caption_kind: str,
        language_code: str | None,
        success_label: str,
    ) -> CaptionAcquisitionOutcome:
        """Validate snippet timestamps, segment cues, and persist transcript to DB."""
        cues: list[ParsedCue] = []
        raw_lines: list[str] = []
        for snippet in snippets:
            if isinstance(snippet, dict):
                text = snippet.get("text", "")
                start = snippet.get("start")
                duration = snippet.get("duration")
            else:
                text = getattr(snippet, "text", "")
                start = getattr(snippet, "start", None)
                duration = getattr(snippet, "duration", None)

            cleaned_text = str(text or "").strip()
            if not cleaned_text:
                continue
            raw_lines.append(cleaned_text)
            if start is None or duration is None:
                cues.append(ParsedCue(start_seconds=None, end_seconds=None, text=cleaned_text))
                continue

            start_val = float(start)
            dur_val = float(duration)
            if (
                not math.isfinite(start_val)
                or not math.isfinite(dur_val)
                or start_val < 0.0
                or dur_val < 0.0
            ):
                return CaptionAcquisitionOutcome(
                    outcome_status="failed",
                    message=(
                        "Provider returned invalid or negative caption timestamps; "
                        "refusing to fabricate timestamps."
                    ),
                    provider_used=provider_used,
                    captions_exist=None,
                    confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
                )

            start_s = round(start_val, 3)
            end_s = round(start_s + dur_val, 3)
            cues.append(ParsedCue(start_seconds=start_s, end_seconds=end_s, text=cleaned_text))

        if not cues:
            return CaptionAcquisitionOutcome(
                outcome_status="no_captions",
                message="Retrieved transcript contained no usable caption lines.",
                provider_used=provider_used,
                captions_exist=False,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        try:
            segments, ts_available = segment_provider_cues(
                cues,
                raw_fallback_text="\n".join(raw_lines),
                max_seconds=self._max_segment_seconds,
                max_chars=self._max_segment_chars,
            )
        except InvalidTranscriptFormatError as exc:
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message=str(exc),
                provider_used=provider_used,
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        if ts_available and all(
            c.start_seconds is not None and c.end_seconds is not None for c in cues
        ):
            raw_content = _snippets_to_raw_srt(cues)
        else:
            raw_content = "\n".join(raw_lines)
        track_lang = normalize_language(language_code)

        reused = self._reuse_instead_of_saving(db, video_id)
        if reused is not None:
            return reused

        video = ensure_video_for_transcript(db, video_id)
        transcript, _ = repository.create_transcript_with_segments(
            db,
            video,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            raw_content=raw_content,
            segments=segments,
            language=track_lang,
            timestamp_available=ts_available,
        )
        db.commit()

        return CaptionAcquisitionOutcome(
            outcome_status="available",
            message=f"{success_label} (version {transcript.version_number}).",
            transcript=transcript,
            provider_used=provider_used,
            caption_kind=caption_kind,
            captions_exist=True,
            confirmation_prompt=None,
        )

    def _try_transcript_api_com(
        self,
        db: Session,
        video_id: str,
        *,
        preferred_language: str | None = None,
    ) -> CaptionAcquisitionOutcome:
        """Fallback transcript retrieval via TranscriptAPI.com v2 REST endpoint."""
        if not self._transcriptapi_key:
            return CaptionAcquisitionOutcome(
                outcome_status="authorization_required",
                message="TranscriptAPI.com API key is not configured.",
                provider_used="transcriptapi_com",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        session = self._transcriptapi_session or _TimeoutSession(self._transcriptapi_timeout)
        url = f"{self._transcriptapi_base_url}/youtube/transcript"
        params = {
            "video_url": video_id,
            "format": "json",
            "include_timestamp": "true",
        }
        headers = {"Authorization": f"Bearer {self._transcriptapi_key}"}

        try:
            resp = session.get(
                url,
                params=params,
                headers=headers,
                timeout=self._transcriptapi_timeout,
            )
        except (requests.Timeout, TimeoutError):
            logger.warning("TranscriptAPI.com request timed out for %s", video_id)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="Timed out while fetching transcript from TranscriptAPI.com.",
                provider_used="transcriptapi_com",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        except requests.RequestException as exc:
            logger.warning("TranscriptAPI.com network error for %s: %s", video_id, type(exc).__name__)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="Failed to reach TranscriptAPI.com due to a network error.",
                provider_used="transcriptapi_com",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        status_code = getattr(resp, "status_code", 0)
        if status_code in (401, 403):
            return CaptionAcquisitionOutcome(
                outcome_status="authorization_required",
                message="TranscriptAPI.com rejected the configured API key.",
                provider_used="transcriptapi_com",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        if status_code in (402, 429):
            return CaptionAcquisitionOutcome(
                outcome_status="blocked",
                message="TranscriptAPI.com credit or rate limit reached. Try again later or upload a transcript.",
                provider_used="transcriptapi_com",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        if status_code == 404:
            return CaptionAcquisitionOutcome(
                outcome_status="no_captions",
                message="TranscriptAPI.com found no transcript or captions for this video.",
                provider_used="transcriptapi_com",
                captions_exist=False,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )
        if status_code >= 400:
            logger.warning("TranscriptAPI.com returned HTTP %s for %s", status_code, video_id)
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message=f"TranscriptAPI.com returned HTTP {status_code}.",
                provider_used="transcriptapi_com",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        try:
            payload = resp.json()
        except ValueError:
            return CaptionAcquisitionOutcome(
                outcome_status="failed",
                message="TranscriptAPI.com returned an invalid JSON response.",
                provider_used="transcriptapi_com",
                captions_exist=None,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        snippets = payload.get("transcript") if isinstance(payload, dict) else None
        if not isinstance(snippets, list) or not snippets:
            return CaptionAcquisitionOutcome(
                outcome_status="no_captions",
                message="TranscriptAPI.com returned no usable transcript segments.",
                provider_used="transcriptapi_com",
                captions_exist=False,
                confirmation_prompt=COMMENT_ONLY_CONFIRMATION_PROMPT,
            )

        lang = (
            payload.get("language")
            or preferred_language
            or "en"
        )
        return self._persist_snippets(
            db,
            video_id,
            snippets,
            provider_used="transcriptapi_com",
            caption_kind="auto_generated",
            language_code=lang,
            success_label="Acquired transcript via TranscriptAPI.com fallback",
        )

    def acquire_captions(
        self,
        db: Session,
        video_id: str,
        *,
        preferred_language: str | None = None,
        force_refresh: bool = False,
    ) -> CaptionAcquisitionOutcome:
        """Execute prioritized transcript acquisition:
        1. Reuse existing selected transcript in DB (unless force_refresh=True).
        2. Attempt official OAuth YouTube Data API v3 captions if authorized.
        3. Fall back to free youtube-transcript-api where enabled & permitted.
        4. Fall back to TranscriptAPI.com if configured when earlier steps fail.
        """
        # Skipped entirely on a force refresh: the result was discarded there
        # anyway, and not reading leaves no transaction open -- and so no
        # connection checked out -- while the providers below are on the network.
        if not force_refresh:
            existing_video = repository.get_video_by_video_id(db, video_id)
            if existing_video is not None:
                # Propagates InvalidTranscriptSelectionError if manual selection is invalid/missing
                resolved = repository.resolve_selected_transcript(db, existing_video.id)
                if resolved is not None:
                    return CaptionAcquisitionOutcome(
                        outcome_status="available",
                        message=f"Reused existing selected transcript (version {resolved.version_number}).",
                        transcript=resolved,
                        provider_used="existing_database",
                        captions_exist=True,
                        confirmation_prompt=None,
                    )

        # Each source is timed on its own line, so a source that is quietly
        # blocked and burns twenty seconds before failing is visible in the log
        # rather than hidden inside one "transcript" total. Names and durations
        # only -- no key, no caption text.
        @contextmanager
        def _timed_source(name: str):
            started = time.monotonic()
            try:
                yield
            finally:
                logger.info(
                    "discovery_timing video=%s step=transcript_source:%s seconds=%.2f",
                    video_id,
                    name,
                    time.monotonic() - started,
                )

        # Step 2: Official YouTube Data API v3 (OAuth-gated)
        with _timed_source("official_youtube_api"):
            official_outcome = self._try_official_youtube_api(
                db, video_id, preferred_language=preferred_language
            )
        if official_outcome.outcome_status == "available":
            return official_outcome

        # If official API confirmed captions do not exist on this video, don't waste another call
        if official_outcome.outcome_status == "no_captions":
            return official_outcome

        # Step 3: Optional youtube-transcript-api provider
        ytt_outcome: CaptionAcquisitionOutcome | None = None
        if self._enable_transcript_api and not _network_is_blocked():
            with _timed_source("youtube_transcript_api"):
                ytt_outcome = self._try_youtube_transcript_api(
                    db, video_id, preferred_language=preferred_language
                )
            if ytt_outcome.outcome_status == "available":
                return ytt_outcome

        # Step 4: TranscriptAPI.com fallback if configured
        if self._transcriptapi_key:
            with _timed_source("transcript_api_com"):
                ta_outcome = self._try_transcript_api_com(
                    db, video_id, preferred_language=preferred_language
                )
            if ta_outcome.outcome_status == "available":
                return ta_outcome
            return ta_outcome

        return ytt_outcome if ytt_outcome is not None else official_outcome
