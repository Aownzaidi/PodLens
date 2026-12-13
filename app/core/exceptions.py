"""Domain-specific exceptions used across PodLens services.

Each exception maps to a specific, user-facing error condition so the API
layer can translate it into an appropriate HTTP status code and message
without leaking internal details.
"""
from __future__ import annotations


class PodLensError(Exception):
    """Base class for all PodLens domain errors."""


class InvalidYouTubeUrlError(PodLensError):
    """Raised when a submitted URL is not a valid/supported YouTube video URL."""


class YouTubeApiNotConfiguredError(PodLensError):
    """Raised when the YouTube Data API key is missing."""


class YouTubeApiError(PodLensError):
    """Raised when the YouTube Data API returns an error (quota, network, etc.)."""


class VideoNotFoundError(PodLensError):
    """Raised when the requested video does not exist or is unavailable."""


class CommentsDisabledError(PodLensError):
    """Raised when the video has comments disabled."""


class ModelNotAvailableError(PodLensError):
    """Raised when a required ML model's artifacts are missing or invalid."""


class ModelInferenceError(PodLensError):
    """Raised when inference fails on an otherwise loaded model."""


class LLMNotConfiguredError(PodLensError):
    """Raised when no LLM API key/provider is configured."""


class LLMRequestError(PodLensError):
    """Raised when the LLM API call fails (timeout, rate limit, bad response)."""


class AnalysisNotFoundError(PodLensError):
    """Raised when a requested analysis id does not exist."""


class NotAPodcastError(PodLensError):
    """Raised when the submitted video is classified as non-podcast content."""


class InvalidTranscriptSelectionError(PodLensError, ValueError):
    """Raised when a manual transcript selection is missing, invalid, or unavailable."""


class TranscriptUnavailableError(PodLensError):
    """Raised when no transcript is available for a requested video or operation."""


class TranscriptAuthorizationError(PodLensError):
    """Raised when caption retrieval lacks required YouTube OAuth authorization."""


class InvalidTranscriptFormatError(PodLensError, ValueError):
    """Raised when an uploaded TXT, SRT, or VTT transcript fails validation or parsing."""


class InvalidAudioFileError(PodLensError, ValueError):
    """Raised when an uploaded audio file is empty, unsupported, oversized, or corrupted."""


class WhisperNotConfiguredError(PodLensError):
    """Raised when Groq Whisper transcription is requested without a configured API key."""


class WhisperTranscriptionError(PodLensError):
    """Raised when Groq Whisper transcription fails (rate limit, timeout, API error)."""


class AlignmentPersistenceError(PodLensError):
    """Base error for Phase 4 Stage 4 alignment persistence, caching, and reconstruction."""


class StaleAlignmentSnapshotError(AlignmentPersistenceError):
    """Raised when source video/transcript/comment/topic state changed before atomic commit."""


class HistoricalAlignmentIncompleteError(AlignmentPersistenceError):
    """Raised when stored historical alignment runs or decisions are missing deleted child rows."""


class CorruptedAlignmentPersistenceError(AlignmentPersistenceError):
    """Raised when persisted alignment JSON or invariants are malformed or unsupported."""


class ConcurrentAlignmentError(PodLensError):
    """Raised when comment alignment is already active for the same database/transcript."""


class AlignmentCancelledError(PodLensError):
    """Raised when an active comment alignment orchestration run is cooperatively cancelled."""


class AlignmentBusyError(AlignmentPersistenceError):
    """Raised when SQLite write lock acquisition fails due to concurrent write contention."""
