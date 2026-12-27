"""YouTube Data API v3 integration: video metadata + comment collection."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from app.core.exceptions import (
    CommentsDisabledError,
    VideoNotFoundError,
    YouTubeApiError,
    YouTubeApiNotConfiguredError,
)

logger = logging.getLogger(__name__)

_API_SERVICE_NAME = "youtube"
_API_VERSION = "v3"


@dataclass
class VideoMetadata:
    video_id: str
    title: str | None
    channel_title: str | None
    channel_id: str | None
    description: str | None
    published_at: datetime | None
    thumbnail_url: str | None
    view_count: int | None
    like_count: int | None
    comment_count: int | None
    comments_disabled: bool = False
    # Podcast classification helpers (None when not fetched)
    category_id: str | None = None
    duration_seconds: int | None = None
    default_language: str | None = None
    default_audio_language: str | None = None
    tags: list[str] = field(default_factory=list)
    live_broadcast_content: str | None = None


@dataclass
class CollectedComment:
    youtube_comment_id: str
    text: str
    author_display_name: str | None
    author_channel_id: str | None
    like_count: int
    published_at: datetime | None
    updated_at: datetime | None
    is_reply: bool = False
    parent_youtube_comment_id: str | None = None


@dataclass
class CollectionResult:
    metadata: VideoMetadata
    comments: list[CollectedComment] = field(default_factory=list)
    truncated: bool = False  # True if more comments existed than the configured limit


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


class YouTubeService:
    def __init__(self, api_key: str | None, max_comments: int = 200):
        self._api_key = api_key
        self._max_comments = max_comments
        self._client = None

    def _get_client(self):
        if not self._api_key:
            raise YouTubeApiNotConfiguredError(
                "YOUTUBE_API_KEY is not configured. Set it in your .env file to "
                "enable video/comment collection."
            )
        if self._client is None:
            self._client = build(
                _API_SERVICE_NAME, _API_VERSION, developerKey=self._api_key, cache_discovery=False
            )
        return self._client

    def fetch_video_metadata(self, video_id: str) -> VideoMetadata:
        client = self._get_client()
        try:
            response = (
                client.videos()
                .list(part="snippet,statistics,status,contentDetails", id=video_id)
                .execute()
            )
        except HttpError as exc:
            raise YouTubeApiError(self._describe_http_error(exc)) from exc

        items = response.get("items", [])
        if not items:
            raise VideoNotFoundError(
                f"Video '{video_id}' was not found, is private, or has been removed."
            )

        return _metadata_from_video_item(items[0], fallback_video_id=video_id)

    def list_caption_tracks(
        self, video_id: str, timeout_seconds: float | None = None
    ) -> list[dict[str, str | None]]:
        """List a video's caption tracks via ``captions.list`` (part="snippet").

        Costs 50 quota units per call (YouTube Data API v3 quota table), so call
        it sparingly. Lists only -- no caption body is downloaded, which would
        cost a further 200 units and require channel OAuth.

        Each entry is ``{"language": <BCP-47 code>, "track_kind": <"asr"|"standard"|...>}``.
        Raises ``YouTubeApiError`` on any API failure, including quota exhaustion.
        """
        client = self._get_client()
        request = client.captions().list(part="snippet", videoId=video_id)
        try:
            if timeout_seconds is not None:
                import httplib2

                response = request.execute(http=httplib2.Http(timeout=timeout_seconds))
            else:
                response = request.execute()
        except HttpError as exc:
            raise YouTubeApiError(self._describe_http_error(exc)) from exc

        tracks: list[dict[str, str | None]] = []
        for item in response.get("items", []) or []:
            snippet = item.get("snippet", {}) or {}
            tracks.append(
                {
                    "language": snippet.get("language"),
                    "track_kind": snippet.get("trackKind"),
                }
            )
        return tracks

    def fetch_videos_batch(self, video_ids: list[str] | tuple[str, ...]) -> list[VideoMetadata]:
        """Fetch full VideoMetadata (including description & duration) for up to 50 IDs per API call (1 unit)."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw_id in video_ids:
            vid = str(raw_id or "").strip()
            if vid and vid not in seen:
                seen.add(vid)
                cleaned.append(vid)
        if not cleaned:
            return []

        client = self._get_client()
        by_id: dict[str, VideoMetadata] = {}
        try:
            for offset in range(0, len(cleaned), 50):
                batch_ids = cleaned[offset : offset + 50]
                response = (
                    client.videos()
                    .list(
                        part="snippet,statistics,status,contentDetails",
                        id=",".join(batch_ids),
                    )
                    .execute()
                )
                for item in response.get("items", []) or []:
                    meta = _metadata_from_video_item(item)
                    if meta.video_id:
                        by_id[meta.video_id] = meta
        except HttpError as exc:
            raise YouTubeApiError(self._describe_http_error(exc)) from exc

        return [by_id[vid] for vid in cleaned if vid in by_id]

    def fetch_channel_uploads(self, channel_id: str, max_results: int = 10) -> list[str]:
        """Fetch recent video IDs from a channel's uploads playlist (1 quota unit per call)."""
        cid = (channel_id or "").strip()
        if not cid:
            return []
        client = self._get_client()
        clamped = max(1, min(50, int(max_results)))
        if cid.startswith("UC") and len(cid) > 2:
            uploads_playlist_id = "UU" + cid[2:]
        else:
            try:
                ch_resp = (
                    client.channels()
                    .list(part="contentDetails", id=cid)
                    .execute()
                )
            except HttpError as exc:
                raise YouTubeApiError(self._describe_http_error(exc)) from exc
            ch_items = ch_resp.get("items", []) or []
            if not ch_items:
                return []
            uploads_playlist_id = (
                (ch_items[0].get("contentDetails") or {})
                .get("relatedPlaylists", {})
                .get("uploads")
            )
            if not uploads_playlist_id:
                return []

        try:
            pl_resp = (
                client.playlistItems()
                .list(
                    part="contentDetails",
                    playlistId=uploads_playlist_id,
                    maxResults=clamped,
                )
                .execute()
            )
        except HttpError as exc:
            raise YouTubeApiError(self._describe_http_error(exc)) from exc

        ids: list[str] = []
        for item in pl_resp.get("items", []) or []:
            vid = ((item.get("contentDetails") or {}).get("videoId") or "").strip()
            if vid:
                ids.append(vid)
        return ids

    def fetch_playlist_video_ids(
        self, playlist_id: str, max_results: int = 25
    ) -> list[str]:
        """Video IDs from one playlist (1 quota unit per page of up to 50)."""
        pid = (playlist_id or "").strip()
        if not pid:
            return []
        client = self._get_client()
        wanted = max(1, min(200, int(max_results)))
        ids: list[str] = []
        page_token: str | None = None
        while len(ids) < wanted:
            try:
                resp = (
                    client.playlistItems()
                    .list(
                        part="contentDetails",
                        playlistId=pid,
                        maxResults=min(50, wanted - len(ids)),
                        pageToken=page_token,
                    )
                    .execute()
                )
            except HttpError as exc:
                raise YouTubeApiError(self._describe_http_error(exc)) from exc
            for item in resp.get("items", []) or []:
                vid = ((item.get("contentDetails") or {}).get("videoId") or "").strip()
                if vid and vid not in ids:
                    ids.append(vid)
            page_token = resp.get("nextPageToken")
            if not page_token:
                break
        return ids[:wanted]

    def list_channel_playlists(self, channel_id: str) -> list[dict]:
        """A channel's public playlists with YouTube's own podcast flag.

        One quota unit per page. ``podcast_status`` is YouTube's
        ``status.podcastStatus``, which is "enabled" on a playlist the creator
        publishes as a podcast.
        """
        cid = (channel_id or "").strip()
        if not cid:
            return []
        client = self._get_client()
        out: list[dict] = []
        page_token: str | None = None
        while True:
            try:
                resp = (
                    client.playlists()
                    .list(
                        part="snippet,status",
                        channelId=cid,
                        maxResults=50,
                        pageToken=page_token,
                    )
                    .execute()
                )
            except HttpError as exc:
                raise YouTubeApiError(self._describe_http_error(exc)) from exc
            for item in resp.get("items", []) or []:
                out.append(
                    {
                        "playlist_id": item.get("id"),
                        "title": (item.get("snippet") or {}).get("title"),
                        "podcast_status": (item.get("status") or {}).get("podcastStatus"),
                    }
                )
            page_token = resp.get("nextPageToken")
            if not page_token or len(out) >= 200:
                break
        return out

    def fetch_channel_description(self, channel_id: str) -> str | None:
        """A channel's own description text (1 quota unit)."""
        cid = (channel_id or "").strip()
        if not cid:
            return None
        client = self._get_client()
        try:
            resp = client.channels().list(part="snippet", id=cid).execute()
        except HttpError as exc:
            raise YouTubeApiError(self._describe_http_error(exc)) from exc
        items = resp.get("items", []) or []
        if not items:
            return None
        return (items[0].get("snippet") or {}).get("description")

    def search_videos(
        self,
        query: str,
        max_results: int = 12,
        *,
        video_duration: str = "long",
        order: str = "relevance",
        relevance_language: str | None = "en",
    ) -> list[str]:
        """Execute YouTube search.list (100 quota units). Callers must cache results."""
        q = (query or "").strip()
        if not q:
            return []
        client = self._get_client()
        clamped = max(1, min(50, int(max_results)))
        kwargs = {
            "part": "snippet",
            "q": q,
            "type": "video",
            "maxResults": clamped,
            "order": order,
        }
        if video_duration and video_duration != "any":
            kwargs["videoDuration"] = video_duration
        if relevance_language:
            kwargs["relevanceLanguage"] = relevance_language
        try:
            response = client.search().list(**kwargs).execute()
        except HttpError as exc:
            raise YouTubeApiError(self._describe_http_error(exc)) from exc

        ids: list[str] = []
        seen: set[str] = set()
        for item in response.get("items", []) or []:
            vid = ((item.get("id") or {}).get("videoId") or "").strip()
            if vid and vid not in seen:
                seen.add(vid)
                ids.append(vid)
        return ids

    def fetch_comments(
        self, video_id: str, order: str = "time"
    ) -> tuple[list[CollectedComment], bool]:
        """Fetch top-level comments and their replies, up to the configured limit.

        Returns (comments, truncated) where truncated indicates more comments
        were available than the configured max_comments_per_video limit.
        """
        client = self._get_client()
        collected: list[CollectedComment] = []
        truncated = False
        page_token: str | None = None

        try:
            while True:
                remaining = self._max_comments - len(collected)
                if remaining <= 0:
                    truncated = True
                    break

                response = (
                    client.commentThreads()
                    .list(
                        part="snippet,replies",
                        videoId=video_id,
                        maxResults=min(100, max(1, remaining)),
                        pageToken=page_token,
                        textFormat="plainText",
                        order=order,
                    )
                    .execute()
                )

                for thread in response.get("items", []):
                    top_snippet = thread["snippet"]["topLevelComment"]["snippet"]
                    top_id = thread["snippet"]["topLevelComment"]["id"]
                    collected.append(_comment_from_snippet(top_id, top_snippet))

                    if len(collected) >= self._max_comments:
                        truncated = True
                        break

                    reply_items = thread.get("replies", {}).get("comments", [])
                    for reply in reply_items:
                        if len(collected) >= self._max_comments:
                            truncated = True
                            break
                        reply_snippet = reply["snippet"]
                        collected.append(
                            _comment_from_snippet(
                                reply["id"],
                                reply_snippet,
                                is_reply=True,
                                parent_id=top_id,
                            )
                        )

                if truncated:
                    break

                page_token = response.get("nextPageToken")
                if not page_token:
                    break

        except HttpError as exc:
            if exc.resp.status == 403 and "commentsDisabled" in str(exc):
                raise CommentsDisabledError(
                    f"Comments are disabled for video '{video_id}'."
                ) from exc
            raise YouTubeApiError(self._describe_http_error(exc)) from exc

        return collected, truncated

    def collect(self, video_id: str, order: str = "time") -> CollectionResult:
        metadata = self.fetch_video_metadata(video_id)
        if metadata.comments_disabled:
            raise CommentsDisabledError(
                f"Comments are disabled for video '{video_id}'."
            )

        comments, truncated = self.fetch_comments(video_id, order=order)
        return CollectionResult(metadata=metadata, comments=comments, truncated=truncated)

    @staticmethod
    def _describe_http_error(exc: HttpError) -> str:
        """A short, user-safe description of a Google client error.

        Never interpolates ``exc`` itself. ``str(HttpError)`` contains the full
        request URL, and for the YouTube Data API that URL ends in
        ``?key=<YOUTUBE_API_KEY>`` -- this string is shown to the user by
        ``/api/analyze`` and saved in ``analysis_results.error_message``, so the
        raw error text can never be part of it.
        """
        status = getattr(exc.resp, "status", "unknown")
        reason = ""
        try:
            reason = exc.error_details[0].get("reason", "") if exc.error_details else ""
        except Exception:
            pass

        if status == 403 and ("quotaExceeded" in str(exc) or reason == "quotaExceeded"):
            return "YouTube API quota exceeded. Please try again later."
        if status == 404:
            return "The requested YouTube resource was not found."
        return (
            "YouTube could not complete this request right now "
            f"(error {status}). Please try again later."
        )


def _safe_int(value) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_duration(iso_duration: str | None) -> int | None:
    """Parse an ISO 8601 duration string (e.g. PT1H2M30S) into total seconds."""
    if not iso_duration:
        return None
    import re as _re
    pattern = _re.compile(
        r"P(?:(?P<days>\d+)D)?T?(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?"
    )
    m = pattern.match(iso_duration)
    if not m:
        return None
    days = int(m.group("days") or 0)
    hours = int(m.group("hours") or 0)
    minutes = int(m.group("minutes") or 0)
    seconds = int(m.group("seconds") or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _metadata_from_video_item(
    item: dict, *, fallback_video_id: str = ""
) -> VideoMetadata:
    video_id = str(item.get("id") or fallback_video_id or "").strip()
    snippet = item.get("snippet", {}) or {}
    statistics = item.get("statistics", {}) or {}
    content_details = item.get("contentDetails", {}) or {}
    thumbnails = snippet.get("thumbnails", {}) or {}
    best_thumb = (
        thumbnails.get("high")
        or thumbnails.get("medium")
        or thumbnails.get("default")
        or {}
    )
    comments_disabled = "commentCount" not in statistics
    return VideoMetadata(
        video_id=video_id,
        title=snippet.get("title"),
        channel_title=snippet.get("channelTitle"),
        channel_id=snippet.get("channelId"),
        description=snippet.get("description"),
        published_at=_parse_dt(snippet.get("publishedAt")),
        thumbnail_url=best_thumb.get("url"),
        view_count=_safe_int(statistics.get("viewCount")),
        like_count=_safe_int(statistics.get("likeCount")),
        comment_count=_safe_int(statistics.get("commentCount")),
        comments_disabled=comments_disabled,
        category_id=snippet.get("categoryId"),
        duration_seconds=_parse_duration(content_details.get("duration")),
        default_language=snippet.get("defaultLanguage"),
        default_audio_language=snippet.get("defaultAudioLanguage"),
        tags=[str(t) for t in (snippet.get("tags") or []) if isinstance(t, str)],
        live_broadcast_content=snippet.get("liveBroadcastContent"),
    )


def _comment_from_snippet(
    comment_id: str, snippet: dict, is_reply: bool = False, parent_id: str | None = None
) -> CollectedComment:
    return CollectedComment(
        youtube_comment_id=comment_id,
        text=snippet.get("textOriginal") or snippet.get("textDisplay") or "",
        author_display_name=snippet.get("authorDisplayName"),
        author_channel_id=(snippet.get("authorChannelId") or {}).get("value"),
        like_count=_safe_int(snippet.get("likeCount")) or 0,
        published_at=_parse_dt(snippet.get("publishedAt")),
        updated_at=_parse_dt(snippet.get("updatedAt")),
        is_reply=is_reply,
        parent_youtube_comment_id=parent_id,
    )
