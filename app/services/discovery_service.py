"""Quota-safe YouTube Podcast Discovery service.

Displays live YouTube podcast videos directly without maintaining a static
catalog table:
  - Feed generation uses 0-unit YouTube channel RSS feeds (with 1-unit
    playlistItems.list fallback) plus a single batched 1-unit videos.list call.
  - Explicit user searches (never triggered per keystroke or on page load) are
    cached in SQLite (`youtube_search_cache`) with configurable TTL so repeated
    queries and shared interest feeds consume 0 additional YouTube quota units.
  - Chapter timestamps are extracted directly from `VideoMetadata.description`.
"""
from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable, Sequence

import requests
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.exceptions import (
    PodLensError,
    VideoNotFoundError,
    YouTubeApiError,
    YouTubeApiNotConfiguredError,
)
from app.database import repository
from app.models.database_models import (
    PodcastTopic,
    Transcript,
    TranscriptSummary,
    TranscriptSummaryStatus,
    UserBookmark,
    UserInterest,
    Video,
    YouTubeSearchCache,
)
from app.services.podcast_classifier import (
    PodcastClassifierLLM,
    _rule_based_classify,
    classify_podcast,
    is_podcast_video,
)
from app.services.topic_service import build_topic_discussion_spans
from app.services.youtube_service import VideoMetadata, YouTubeService

logger = logging.getLogger(__name__)

_ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
    "media": "http://search.yahoo.com/mrss/",
}

_MAX_INTERESTS_PER_USER = 10

# Feed cold path: the per-channel RSS reads run concurrently, so the feed waits
# roughly one channel's latency instead of the sum of all of them. The timeout is
# deliberately shorter than _fetch_channel_rss_entries' 5 s default -- with the
# reads overlapped, the slowest channel sets the floor for the whole feed, and a
# channel that does not answer in time falls through to the existing playlistItems
# fallback rather than holding the page.
_FEED_RSS_TIMEOUT_SECONDS = 3.0
_FEED_RSS_MAX_WORKERS = 8

_MIN_STRICT_PODCAST_SECONDS = 900  # 15 minutes absolute minimum (with strong podcast signals)
_MIN_GENERAL_PODCAST_SECONDS = 1200  # 20 minutes minimum for unbranded search hits
_TAG_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,39}$")

# Additional non-podcast exclusions for Discovery (exam coaching, lectures, conferences, clips, vlogs, etc.)
_DISCOVERY_NON_PODCAST_RE = re.compile(
    r"\b("
    r"conference|itc\s+conference|keynote|summit|symposium|colloquium|tedx?|ted[- ]?ed|"
    r"panel\s+discussion|conference\s+panel|live\s+panel|webinar|workshop|seminar|"
    r"upsc|ssc\b|ias\b|pcs\b|neet|jee\b|gk\b|static\s*gk|exam\s*prep|test\s*preparation|"
    r"railway\s*exams|prelims|mains\b|classroom|lecture\b|lectures|syllabus|coaching|"
    r"crash\s*course|full\s*course|tutorial|walkthrough|one\s*shot|diy\b|"
    r"clips?\b|highlights?\b|teaser|trailer|shorts|#shorts|"
    r"music\s*video|lyric\s*video|audiobook|full\s*movie|short\s*film|"
    r"daily\s*vlog|travel\s*vlog|unboxing|catapult|prank|skit|parody|"
    r"news\s*bulletin|breaking\s*news|stock\s*chart\s*analysis"
    r")\b",
    re.IGNORECASE,
)
_NON_ENGLISH_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0600-\u06FF\u0750-\u077F\u0900-\u097F\u0980-\u09FF"
    r"\u0A00-\u0A7F\u0B80-\u0D7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\uFB50-\uFDFF\uFE70-\uFEFF]"
)
_NON_ENGLISH_LABEL_RE = re.compile(
    r"(?:\b(?:in\s+hindi|in\s+urdu|hindi\s+podcast|urdu\s+podcast|punjabi\s+podcast|"
    r"hindi/urdu|urdu/hindi|hinglish|urdu\s+mein|hindi\s+mein|hindi\s+version|urdu\s+version)\b|"
    r"[\[\(|]\s*(?:hindi|urdu|punjabi|tamil|telugu|marathi|bengali|arabic|spanish|french)\s*[\]\)|]?)",
    re.IGNORECASE,
)
_ROMAN_HINDI_URDU_TOKENS = frozenset(
    {
        "kya",
        "kaise",
        "kyun",
        "kyu",
        "kyuki",
        "kyunki",
        "nahi",
        "nahin",
        "hain",
        "bahut",
        "zyada",
        "zindagi",
        "duniya",
        "samajh",
        "karenge",
        "karne",
        "waala",
        "waali",
        "wale",
        "yaar",
        "dosto",
        "shuru",
        "khatam",
        "kahani",
        "baatcheet",
        "baat",
        "jhooth",
        "pyaar",
        "safar",
        "kuch",
        "sabse",
        "apne",
        "apna",
        "apni",
        "hamare",
        "hamara",
        "aapke",
        "tumhare",
        "iske",
        "uske",
        "jisme",
        "batao",
        "suno",
        "dekho",
        "samjho",
        "matlab",
        "guftagu",
        "mukalma",
        "saath",
        "liye",
    }
)
_WORD_RE = re.compile(r"[a-z]+")

_DISCOVERY_PODCAST_SIGNAL_RE = re.compile(
    r"\b("
    r"podcast|podcasts|vodcast|videocast|full\s*episode|"
    r"joe\s*rogan|lex\s*fridman|huberman\s*lab|diary\s*of\s*a\s*ceo|"
    r"dwarkesh|all-?in\s*podcast|darknet\s*diaries|knowledge\s*project|"
    r"peter\s*attia|the\s*drive|interview\s*with|conversation\s*with|"
    r"ep\.?\s*\d+|episode\s*\d+|#\d{2,4}"
    r")\b",
    re.IGNORECASE,
)

# Matches timestamps such as 0:00, 00:00, 1:23:45 (optionally wrapped in [] or ())
_TS_TOKEN = r"(?:\d{1,2}:)?\d{1,2}:\d{2}"
_LINE_START_TS_RE = re.compile(
    rf"^\s*(?:[-*•]\s*|\d+[.)]\s*)?[\[\(]?({_TS_TOKEN})[\]\)]?(?:\s*[-–—:|•]\s*|\s+)(.+?)\s*$"
)
_LINE_END_TS_RE = re.compile(
    rf"^\s*(.+?)(?:\s*[-–—:|•]\s*|\s+)[\[\(]?({_TS_TOKEN})[\]\)]?\s*$"
)


@dataclass(frozen=True)
class DiscoveryTopic:
    id: str
    label: str
    description: str
    keywords: tuple[str, ...]
    channels: tuple[tuple[str, str], ...]


DISCOVERY_TOPICS: tuple[DiscoveryTopic, ...] = (
    DiscoveryTopic(
        id="ai-tech",
        label="AI & Tech",
        description="Long-form podcasts on artificial intelligence, software, and frontier tech.",
        keywords=("ai", "artificial intelligence", "machine learning", "software", "tech", "llm"),
        channels=(
            ("UCSHZKyawb77ixDdsGog4iWA", "Lex Fridman Podcast"),
            ("UCXl4i9dYBrFOabk0xGmbkRA", "Dwarkesh Podcast"),
        ),
    ),
    DiscoveryTopic(
        id="business",
        label="Business & Startups",
        description="Founder interviews, venture strategy, product building, and leadership podcasts.",
        keywords=("startup", "founder", "business", "company", "venture", "ceo"),
        channels=(
            ("UCGq-a57w-aPwyi3pW7XLiHw", "The Diary Of A CEO"),
            ("UCcefcZRL2oaA_uBNeo5UOWg", "Y Combinator"),
        ),
    ),
    DiscoveryTopic(
        id="health",
        label="Health & Neuroscience",
        description="Long-form neuroscience, longevity, sleep, and medical podcasts.",
        keywords=("neuroscience", "brain", "sleep", "health", "longevity", "biology"),
        channels=(
            ("UC2D2CMWXMOVWx7giW1n3LIg", "Huberman Lab"),
            ("UC8kGsMa0LygSX9nkBcBH1Sg", "Peter Attia MD"),
        ),
    ),
    DiscoveryTopic(
        id="science",
        label="Science & Philosophy",
        description="Physics, cognition, biology, and scientific podcast conversations.",
        keywords=("science", "physics", "quantum", "space", "research", "universe"),
        channels=(
            ("UCSHZKyawb77ixDdsGog4iWA", "Lex Fridman Podcast"),
            ("UC2D2CMWXMOVWx7giW1n3LIg", "Huberman Lab"),
        ),
    ),
    DiscoveryTopic(
        id="history",
        label="History & Society",
        description="In-depth conversations on history, culture, geopolitics, and society.",
        keywords=("history", "empire", "civilization", "culture", "geopolitics", "society"),
        channels=(
            ("UCXl4i9dYBrFOabk0xGmbkRA", "Dwarkesh Podcast"),
            ("UCSHZKyawb77ixDdsGog4iWA", "Lex Fridman Podcast"),
        ),
    ),
    DiscoveryTopic(
        id="psychology",
        label="Psychology & Mindset",
        description="Human behavior, mental models, decision-making, and philosophy podcasts.",
        keywords=("psychology", "mindset", "philosophy", "behavior", "decision"),
        channels=(
            ("UCGq-a57w-aPwyi3pW7XLiHw", "The Diary Of A CEO"),
            ("UConVfxXodg78Tzh5nNu85Ew", "The Knowledge Project"),
        ),
    ),
    DiscoveryTopic(
        id="cybersecurity",
        label="Cybersecurity & Systems",
        description="Deep technical podcasts on systems, security, and computer science.",
        keywords=("security", "cybersecurity", "hack", "privacy", "network", "systems"),
        channels=(
            ("UCSHZKyawb77ixDdsGog4iWA", "Lex Fridman Podcast"),
            ("UCcefcZRL2oaA_uBNeo5UOWg", "Y Combinator"),
        ),
    ),
    DiscoveryTopic(
        id="finance",
        label="Economics & Markets",
        description="Macroeconomics, venture markets, and technology business podcasts.",
        keywords=("economics", "market", "finance", "macro", "inflation", "invest"),
        channels=(
            ("UCRvqjQPSeaWn-uEx-w0XOIg", "All-In Podcast"),
            ("UConVfxXodg78Tzh5nNu85Ew", "The Knowledge Project"),
        ),
    ),
)

DISCOVERY_TOPICS_BY_ID: dict[str, DiscoveryTopic] = {t.id: t for t in DISCOVERY_TOPICS}


@dataclass(frozen=True)
class DescriptionTimestamp:
    seconds: int
    formatted_time: str
    label: str


@dataclass(frozen=True)
class DiscoveryVideoCard:
    video_id: str
    title: str
    channel_title: str | None
    channel_id: str | None
    description: str | None
    published_at: str | None
    thumbnail_url: str | None
    view_count: int | None
    like_count: int | None
    comment_count: int | None
    duration_seconds: int | None
    timestamp_count: int
    has_description_timestamps: bool
    has_cached_summary: bool = False
    matched_interests: list[str] = field(default_factory=list)
    youtube_url: str = ""


@dataclass(frozen=True)
class DiscoveryFeedResult:
    videos: list[DiscoveryVideoCard]
    active_interests: list[str]
    from_cache: bool
    quota_fallback_used: bool
    notice: str | None = None


@dataclass(frozen=True)
class DiscoverySearchResult:
    query: str
    videos: list[DiscoveryVideoCard]
    from_cache: bool
    quota_fallback_used: bool
    notice: str | None = None


@dataclass(frozen=True)
class DiscoveryTopicSummaryItem:
    id: int
    label: str
    keywords: list[str]
    summary: str | None
    segment_count: int
    spans: list[dict]


@dataclass(frozen=True)
class DiscoveryWholeVideoSummary:
    video_id: str
    transcript_id: int | None
    transcript_version: int
    transcript_source: str
    timestamp_available: bool
    executive_summary: str
    detailed_summary: str
    key_takeaways: list[str]
    topics: list[DiscoveryTopicSummaryItem]
    model_used: str | None
    generated_at: str | None
    cached: bool = True
    summary_mode: str = "full_transcript"  # "full_transcript" | "metadata_fallback"
    fallback_reason: str | None = None


@dataclass(frozen=True)
class DiscoveryVideoDetailResult:
    video: DiscoveryVideoCard
    embed_url: str
    timestamps: list[DescriptionTimestamp]
    summary_status: str  # "available" | "processing" | "not_started"
    summary: DiscoveryWholeVideoSummary | None = None
    active_job_id: str | None = None
    from_cache: bool = False


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_seconds_timestamp(seconds: int) -> str:
    sec = max(0, int(seconds))
    hours, rem = divmod(sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _parse_ts_token_to_seconds(token: str) -> int | None:
    parts = token.strip().split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return None

    if len(nums) == 2:
        minutes, secs = nums
        if minutes < 0 or secs < 0 or secs >= 60 or minutes >= 24 * 60:
            return None
        return minutes * 60 + secs
    if len(nums) == 3:
        hours, minutes, secs = nums
        if hours < 0 or hours >= 24 or minutes < 0 or minutes >= 60 or secs < 0 or secs >= 60:
            return None
        return hours * 3600 + minutes * 60 + secs
    return None


def _clean_chapter_label(raw_label: str) -> str:
    cleaned = raw_label.strip()
    cleaned = cleaned.strip("-–—:|•").strip()
    return re.sub(r"\s+", " ", cleaned)


def parse_description_timestamps(
    description: str | None,
    *,
    duration_seconds: int | None = None,
) -> list[DescriptionTimestamp]:
    """Extract chapter/topic timestamps present in `VideoMetadata.description`.

    Returns ordered `DescriptionTimestamp` items without inventing timestamps
    when the description contains none.
    """
    if not description or not description.strip():
        return []

    max_allowed = int(duration_seconds) if duration_seconds and duration_seconds > 0 else None
    seen_seconds: set[int] = set()
    parsed: list[DescriptionTimestamp] = []

    for line in description.splitlines():
        raw = line.strip()
        if not raw:
            continue

        ts_token: str | None = None
        label_raw: str | None = None

        m_start = _LINE_START_TS_RE.match(raw)
        if m_start:
            ts_token, label_raw = m_start.group(1), m_start.group(2)
        else:
            m_end = _LINE_END_TS_RE.match(raw)
            if m_end:
                label_raw, ts_token = m_end.group(1), m_end.group(2)

        if not ts_token or not label_raw:
            continue

        seconds = _parse_ts_token_to_seconds(ts_token)
        if seconds is None:
            continue
        if max_allowed is not None and seconds > max_allowed:
            continue

        label = _clean_chapter_label(label_raw)
        if not label or _parse_ts_token_to_seconds(label) is not None:
            continue
        if seconds in seen_seconds:
            continue

        seen_seconds.add(seconds)
        parsed.append(
            DescriptionTimestamp(
                seconds=seconds,
                formatted_time=format_seconds_timestamp(seconds),
                label=label[:160],
            )
        )

    parsed.sort(key=lambda item: item.seconds)
    return parsed


def _video_metadata_to_card_dict(
    meta: VideoMetadata,
    *,
    matched_interests: Sequence[str] = (),
    has_cached_summary: bool = False,
) -> dict:
    timestamps = parse_description_timestamps(
        meta.description, duration_seconds=meta.duration_seconds
    )
    published_str = (
        meta.published_at.isoformat() if isinstance(meta.published_at, datetime) else None
    )
    return {
        "video_id": meta.video_id,
        "title": meta.title or f"YouTube Video ({meta.video_id})",
        "channel_title": meta.channel_title,
        "channel_id": meta.channel_id,
        "description": meta.description,
        "published_at": published_str,
        "thumbnail_url": meta.thumbnail_url
        or f"https://i.ytimg.com/vi/{meta.video_id}/hqdefault.jpg",
        "view_count": meta.view_count,
        "like_count": meta.like_count,
        "comment_count": meta.comment_count,
        "duration_seconds": meta.duration_seconds,
        "timestamp_count": len(timestamps),
        "has_description_timestamps": bool(timestamps),
        "has_cached_summary": bool(has_cached_summary),
        "matched_interests": list(matched_interests),
        "youtube_url": f"https://www.youtube.com/watch?v={meta.video_id}",
    }


def _card_from_dict(
    raw: dict,
    *,
    has_cached_summary: bool | None = None,
    matched_interests: Sequence[str] | None = None,
) -> DiscoveryVideoCard:
    vid = str(raw.get("video_id") or "").strip()
    desc = raw.get("description")
    dur = raw.get("duration_seconds")
    ts_count = raw.get("timestamp_count")
    if ts_count is None:
        ts_count = len(parse_description_timestamps(desc, duration_seconds=dur))
    return DiscoveryVideoCard(
        video_id=vid,
        title=raw.get("title") or f"YouTube Video ({vid})",
        channel_title=raw.get("channel_title"),
        channel_id=raw.get("channel_id"),
        description=desc,
        published_at=raw.get("published_at"),
        thumbnail_url=raw.get("thumbnail_url")
        or f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
        view_count=raw.get("view_count"),
        like_count=raw.get("like_count"),
        comment_count=raw.get("comment_count"),
        duration_seconds=dur,
        timestamp_count=int(ts_count),
        has_description_timestamps=bool(ts_count > 0),
        has_cached_summary=(
            bool(has_cached_summary)
            if has_cached_summary is not None
            else bool(raw.get("has_cached_summary", False))
        ),
        matched_interests=(
            list(matched_interests)
            if matched_interests is not None
            else list(raw.get("matched_interests") or ())
        ),
        youtube_url=raw.get("youtube_url") or f"https://www.youtube.com/watch?v={vid}",
    )


def _read_cache_payload(db: Session, cache_key: str) -> object | None:
    row = db.execute(
        select(YouTubeSearchCache).where(YouTubeSearchCache.cache_key == cache_key)
    ).scalar_one_or_none()
    if row is None:
        return None
    expires = _as_utc(row.expires_at)
    if expires is None or expires <= _utcnow():
        return None
    try:
        return json.loads(row.results_json)
    except json.JSONDecodeError:
        return None


def _write_cache_payload(
    db: Session,
    *,
    cache_key: str,
    cache_kind: str,
    payload: object,
    ttl_seconds: int,
) -> None:
    now = _utcnow()
    expires = now + timedelta(seconds=max(60, int(ttl_seconds)))
    serialized = json.dumps(payload, ensure_ascii=False)

    existing = db.execute(
        select(YouTubeSearchCache).where(YouTubeSearchCache.cache_key == cache_key)
    ).scalar_one_or_none()
    if existing is not None:
        existing.cache_kind = cache_kind
        existing.results_json = serialized
        existing.fetched_at = now
        existing.expires_at = expires
        db.commit()
        return

    entry = YouTubeSearchCache(
        cache_key=cache_key,
        cache_kind=cache_kind,
        results_json=serialized,
        fetched_at=now,
        expires_at=expires,
    )
    try:
        with db.begin_nested():
            db.add(entry)
            db.flush()
    except IntegrityError:
        existing = db.execute(
            select(YouTubeSearchCache).where(YouTubeSearchCache.cache_key == cache_key)
        ).scalar_one_or_none()
        if existing is not None:
            existing.cache_kind = cache_kind
            existing.results_json = serialized
            existing.fetched_at = now
            existing.expires_at = expires
    db.commit()


def _fetch_channel_rss_entries(
    channel_id: str,
    channel_name: str,
    *,
    max_items: int = 4,
    timeout_seconds: float = 5.0,
) -> list[VideoMetadata]:
    """Fetch recent uploads from YouTube's public Atom RSS feed (0 API quota units)."""
    url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    resp = requests.get(url, timeout=timeout_seconds)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)

    items: list[VideoMetadata] = []
    for entry in root.findall("atom:entry", _ATOM_NS)[:max_items]:
        vid_el = entry.find("yt:videoId", _ATOM_NS)
        if vid_el is None or not (vid_el.text or "").strip():
            continue
        vid = vid_el.text.strip()
        title_el = entry.find("atom:title", _ATOM_NS)
        pub_el = entry.find("atom:published", _ATOM_NS)
        media_group = entry.find("media:group", _ATOM_NS)
        desc = None
        thumb_url = f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
        if media_group is not None:
            desc_el = media_group.find("media:description", _ATOM_NS)
            if desc_el is not None and desc_el.text:
                desc = desc_el.text
            thumb_el = media_group.find("media:thumbnail", _ATOM_NS)
            if thumb_el is not None and thumb_el.attrib.get("url"):
                thumb_url = thumb_el.attrib["url"]

        published_dt: datetime | None = None
        if pub_el is not None and pub_el.text:
            try:
                published_dt = datetime.fromisoformat(pub_el.text.replace("Z", "+00:00"))
            except ValueError:
                published_dt = None

        items.append(
            VideoMetadata(
                video_id=vid,
                title=(title_el.text or "").strip() if title_el is not None else None,
                channel_title=channel_name,
                channel_id=channel_id,
                description=desc,
                published_at=published_dt,
                thumbnail_url=thumb_url,
                view_count=None,
                like_count=None,
                comment_count=None,
                comments_disabled=False,
                category_id=None,
                duration_seconds=None,
            )
        )
    return items


def normalize_interest_tags(tags: Iterable[str]) -> list[str]:
    """Validate and deduplicate interest tags while preserving submission order."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        slug = re.sub(r"[^a-z0-9-]+", "-", str(raw or "").strip().lower()).strip("-")
        if not slug or not _TAG_SLUG_RE.match(slug) or slug in seen:
            continue
        seen.add(slug)
        cleaned.append(slug)
        if len(cleaned) >= _MAX_INTERESTS_PER_USER:
            break
    return cleaned


def _existing_cached_summary_video_ids(db: Session, video_ids: Sequence[str]) -> set[str]:
    if not video_ids:
        return set()
    rows = db.execute(
        select(Video.video_id)
        .join(Transcript, Transcript.video_id == Video.id)
        .join(TranscriptSummary, TranscriptSummary.transcript_id == Transcript.id)
        .where(
            Video.video_id.in_(list(video_ids)),
            TranscriptSummary.status == TranscriptSummaryStatus.COMPLETED,
        )
        .distinct()
    ).scalars().all()
    return set(rows)


def _match_interests_for_card(
    title: str | None,
    description: str | None,
    interests: Sequence[str],
    fallback_tags: Sequence[str] = (),
) -> list[str]:
    haystack = f"{title or ''} {description or ''}".lower()
    matched: list[str] = list(fallback_tags)
    seen = set(matched)
    for tag in interests:
        if tag in seen:
            continue
        topic = DISCOVERY_TOPICS_BY_ID.get(tag)
        terms = topic.keywords if topic else (tag.replace("-", " "),)
        if any(term in haystack for term in terms):
            seen.add(tag)
            matched.append(tag)
    return matched


def _score_video_relevance(
    card_dict: dict,
    interests: Sequence[str],
    channel_interest_map: dict[str, list[str]],
) -> tuple[int, str]:
    cid = card_dict.get("channel_id") or ""
    matched = _match_interests_for_card(
        card_dict.get("title"),
        card_dict.get("description"),
        interests,
        fallback_tags=[t for t in channel_interest_map.get(cid, ()) if t in interests],
    )
    score = len(matched) * 10
    if card_dict.get("has_description_timestamps"):
        score += 2
    pub = str(card_dict.get("published_at") or "")
    return (score, pub)


def _channels_for_interests(interests: Sequence[str]) -> tuple[list[tuple[str, str]], dict[str, list[str]]]:
    selected_channels: list[tuple[str, str]] = []
    seen_channel_ids: set[str] = set()
    channel_interest_map: dict[str, list[str]] = {}

    if interests:
        for tag in interests:
            topic = DISCOVERY_TOPICS_BY_ID.get(tag)
            if not topic:
                continue
            for cid, cname in topic.channels:
                channel_interest_map.setdefault(cid, []).append(tag)
                if cid not in seen_channel_ids:
                    seen_channel_ids.add(cid)
                    selected_channels.append((cid, cname))

    if not selected_channels:
        # Balanced default mix across distinct topics
        for topic in DISCOVERY_TOPICS:
            for cid, cname in topic.channels[:1]:
                channel_interest_map.setdefault(cid, []).append(topic.id)
                if cid not in seen_channel_ids:
                    seen_channel_ids.add(cid)
                    selected_channels.append((cid, cname))
    return selected_channels[:8], channel_interest_map


def _build_classifier_llm(settings: Settings) -> PodcastClassifierLLM | None:
    if settings.classifier_configured:
        return PodcastClassifierLLM(
            api_key=settings.classifier_api_key,
            model=settings.classifier_model,
            api_base=settings.classifier_api_base,
        )
    api_key, api_base, model = settings.resolved_discovery_summary_config()
    if api_key:
        return PodcastClassifierLLM(api_key=api_key, model=model, api_base=api_base)
    return None


def _has_conversational_podcast_signals(meta: VideoMetadata) -> bool:
    title = (meta.title or "").strip()
    channel = (meta.channel_title or "").strip()
    desc = (meta.description or "").strip()
    combined = f"{title} {channel}"
    if _DISCOVERY_PODCAST_SIGNAL_RE.search(combined):
        return True
    if "|" in title and meta.duration_seconds is not None and meta.duration_seconds >= _MIN_GENERAL_PODCAST_SECONDS:
        return True
    if (
        meta.duration_seconds is not None
        and meta.duration_seconds >= _MIN_GENERAL_PODCAST_SECONDS
        and len(parse_description_timestamps(desc, duration_seconds=meta.duration_seconds)) >= 3
    ):
        return True
    return False


def _is_english_lang_code(code: str | None) -> bool:
    if not code or not str(code).strip():
        return True
    norm = str(code).strip().lower().replace("_", "-")
    return norm == "en" or norm.startswith("en-")


def is_english_podcast_metadata(meta: VideoMetadata) -> bool:
    """Strictly reject non-English (e.g., Hindi, Urdu, regional) podcasts."""
    if meta.default_audio_language and not _is_english_lang_code(meta.default_audio_language):
        return False
    if meta.default_language and not _is_english_lang_code(meta.default_language):
        return False

    title = (meta.title or "").strip()
    channel = (meta.channel_title or "").strip()
    desc_head = (meta.description or "")[:600]

    if _NON_ENGLISH_SCRIPT_RE.search(f"{title} {channel} {desc_head}"):
        return False
    if _NON_ENGLISH_LABEL_RE.search(f"{title} {channel} {desc_head}"):
        return False

    title_words = set(_WORD_RE.findall(title.lower()))
    if len(title_words & _ROMAN_HINDI_URDU_TOKENS) >= 2:
        return False

    combined_words = set(_WORD_RE.findall(f"{title} {desc_head}".lower()))
    if len(combined_words & _ROMAN_HINDI_URDU_TOKENS) >= 3:
        return False

    return True


def is_strict_podcast_metadata(
    meta: VideoMetadata,
    *,
    known_podcast_channel: bool = False,
    classifier_llm: PodcastClassifierLLM | None = None,
) -> bool:
    """Strictly verify a YouTube video is an English-language podcast episode."""
    if not is_english_podcast_metadata(meta):
        return False

    if _DISCOVERY_NON_PODCAST_RE.search(f"{meta.title or ''} {meta.channel_title or ''}"):
        return False

    decision = is_podcast_video(
        meta,
        classifier_llm=classifier_llm,
        known_podcast_channel=known_podcast_channel,
        min_duration_seconds=_MIN_STRICT_PODCAST_SECONDS,
        min_unbranded_duration_seconds=_MIN_GENERAL_PODCAST_SECONDS,
    )
    return bool(decision.allowed)


def _cached_card_passes_podcast_gate(card_dict: dict) -> bool:
    """Fast local re-check so legacy cached non-podcasts cannot leak through."""
    meta = VideoMetadata(
        video_id=str(card_dict.get("video_id") or ""),
        title=card_dict.get("title"),
        channel_title=card_dict.get("channel_title"),
        channel_id=card_dict.get("channel_id"),
        description=card_dict.get("description"),
        published_at=None,
        thumbnail_url=card_dict.get("thumbnail_url"),
        view_count=card_dict.get("view_count"),
        like_count=card_dict.get("like_count"),
        comment_count=card_dict.get("comment_count"),
        duration_seconds=card_dict.get("duration_seconds"),
    )
    if not is_english_podcast_metadata(meta):
        return False
    if _DISCOVERY_NON_PODCAST_RE.search(f"{meta.title or ''} {meta.channel_title or ''}"):
        return False
    if _rule_based_classify(meta).label == "NOT_PODCAST":
        return False
    dur = meta.duration_seconds
    if dur is not None and dur < _MIN_STRICT_PODCAST_SECONDS:
        return False
    return True


def _build_youtube_service(settings: Settings) -> YouTubeService | None:
    if not settings.youtube_configured:
        return None
    return YouTubeService(
        api_key=settings.youtube_api_key,
        max_comments=settings.max_comments_per_video,
    )


def get_discovery_feed(
    db: Session,
    *,
    interests: Sequence[str] | None = None,
    settings: Settings | None = None,
    youtube_service: YouTubeService | None = None,
    rss_fetcher: Callable[[str, str], list[VideoMetadata]] | None = None,
    classifier_llm: PodcastClassifierLLM | None = None,
) -> DiscoveryFeedResult:
    """Return a quota-safe YouTube podcast discovery feed tailored to `interests`.

    Never invokes YouTube `search.list`. Uses cached feeds when warm, and on
    cache miss uses 0-unit channel RSS (falling back to 1-unit playlistItems) +
    a single 1-unit `videos.list` batch lookup. Strictly filters to podcasts only.
    """
    cfg = settings or get_settings()
    norm_interests = normalize_interest_tags(interests or ())
    limit = max(1, min(30, int(cfg.discovery_max_feed_results)))
    interest_key = ",".join(sorted(norm_interests)) if norm_interests else "featured"
    cache_key = f"feed:v4:{interest_key}:{limit}"

    cached_payload = _read_cache_payload(db, cache_key)
    if isinstance(cached_payload, dict) and isinstance(cached_payload.get("videos"), list):
        filtered_items = [
            item for item in cached_payload["videos"]
            if item.get("video_id") and _cached_card_passes_podcast_gate(item)
        ]
        vids = [item["video_id"] for item in filtered_items]
        summarized_ids = _existing_cached_summary_video_ids(db, vids)
        cards = [
            _card_from_dict(
                item,
                has_cached_summary=(item.get("video_id") in summarized_ids),
            )
            for item in filtered_items[:limit]
        ]
        return DiscoveryFeedResult(
            videos=cards,
            active_interests=norm_interests,
            from_cache=True,
            quota_fallback_used=bool(cached_payload.get("quota_fallback_used", False)),
            notice=cached_payload.get("notice"),
        )

    channels, channel_interest_map = _channels_for_interests(norm_interests)
    yt = youtube_service or _build_youtube_service(cfg)
    fetch_rss = rss_fetcher or (
        lambda cid, cname: _fetch_channel_rss_entries(
            cid, cname, max_items=4, timeout_seconds=_FEED_RSS_TIMEOUT_SECONDS
        )
    )

    rss_by_id: dict[str, VideoMetadata] = {}
    ordered_ids: list[str] = []
    quota_fallback_used = False
    notice: str | None = None

    # The channel RSS reads are independent 0-quota HTTP GETs that touch no DB
    # session, so they run concurrently instead of one-after-another. Results are
    # collected by channel index, so the feed's channel order is unchanged, and a
    # channel that raises contributes an empty list exactly as the sequential
    # version did -- one bad channel still cannot fail the feed.
    rss_results: list[list[VideoMetadata]] = [[] for _ in channels]
    if channels and (cfg.discovery_use_rss_feeds or rss_fetcher is not None):
        def _safe_fetch(idx_channel: tuple[int, tuple[str, str]]) -> tuple[int, list[VideoMetadata]]:
            idx, (cid, cname) = idx_channel
            try:
                return idx, list(fetch_rss(cid, cname) or [])
            except Exception as exc:  # noqa: BLE001 - one channel must not fail the feed
                logger.debug("RSS fetch failed for channel %s (%s): %s", cid, cname, exc)
                return idx, []

        with ThreadPoolExecutor(
            max_workers=min(_FEED_RSS_MAX_WORKERS, len(channels)),
            thread_name_prefix="discovery-rss",
        ) as pool:
            for idx, entries in pool.map(_safe_fetch, list(enumerate(channels))):
                rss_results[idx] = entries

    for channel_index, (cid, cname) in enumerate(channels):
        entries: list[VideoMetadata] = rss_results[channel_index]

        if not entries and yt is not None:
            try:
                playlist_ids = yt.fetch_channel_uploads(cid, max_results=4)
                entries = [
                    VideoMetadata(
                        video_id=vid,
                        title=None,
                        channel_title=cname,
                        channel_id=cid,
                        description=None,
                        published_at=None,
                        thumbnail_url=None,
                        view_count=None,
                        like_count=None,
                        comment_count=None,
                    )
                    for vid in playlist_ids
                ]
            except (YouTubeApiError, YouTubeApiNotConfiguredError) as exc:
                logger.warning("Playlist upload fallback failed for %s: %s", cid, exc)
                quota_fallback_used = True
                notice = "Showing cached/RSS feed items because YouTube API quota or access is limited."

        for meta in entries:
            if meta.video_id and meta.video_id not in rss_by_id:
                rss_by_id[meta.video_id] = meta
                ordered_ids.append(meta.video_id)

    # Enrich with full snippet.description + contentDetails.duration + stats in ONE 1-unit batch call.
    enriched_by_id: dict[str, VideoMetadata] = {}
    if yt is not None and ordered_ids:
        try:
            for meta in yt.fetch_videos_batch(ordered_ids[:45]):
                enriched_by_id[meta.video_id] = meta
        except (YouTubeApiError, YouTubeApiNotConfiguredError) as exc:
            logger.warning("Batch videos.list enrichment fell back to RSS metadata: %s", exc)
            quota_fallback_used = True
            notice = "Live YouTube stats/chapters limited; displaying RSS metadata."
    elif yt is None and ordered_ids:
        notice = "Configure YOUTUBE_API_KEY in .env for full episode durations and engagement metrics."

    card_dicts: list[dict] = []
    known_channel_ids = {cid for cid, _ in channels}
    for vid in ordered_ids:
        meta = enriched_by_id.get(vid) or rss_by_id.get(vid)
        if meta is None:
            continue
        is_known_channel = (meta.channel_id or "") in known_channel_ids
        if not is_strict_podcast_metadata(
            meta,
            known_podcast_channel=is_known_channel,
            classifier_llm=classifier_llm,
        ):
            continue

        cid = meta.channel_id or ""
        matched = _match_interests_for_card(
            meta.title,
            meta.description,
            norm_interests,
            fallback_tags=channel_interest_map.get(cid, ()),
        )
        d = _video_metadata_to_card_dict(meta, matched_interests=matched)
        card_dicts.append(d)
        _write_cache_payload(
            db,
            cache_key=f"video:v4:{vid}",
            cache_kind="video",
            payload=d,
            ttl_seconds=cfg.discovery_video_cache_ttl_seconds,
        )

    card_dicts.sort(
        key=lambda d: _score_video_relevance(d, norm_interests, channel_interest_map),
        reverse=True,
    )
    selected_dicts = card_dicts[:limit]

    if selected_dicts:
        _write_cache_payload(
            db,
            cache_key=cache_key,
            cache_kind="feed",
            payload={
                "videos": selected_dicts,
                "quota_fallback_used": quota_fallback_used,
                "notice": notice,
            },
            ttl_seconds=cfg.discovery_feed_cache_ttl_seconds,
        )

    summarized_ids = _existing_cached_summary_video_ids(
        db, [d["video_id"] for d in selected_dicts]
    )
    cards = [
        _card_from_dict(
            d,
            has_cached_summary=(d["video_id"] in summarized_ids),
        )
        for d in selected_dicts
    ]
    return DiscoveryFeedResult(
        videos=cards,
        active_interests=norm_interests,
        from_cache=False,
        quota_fallback_used=quota_fallback_used,
        notice=notice,
    )


def _search_local_cached_fallback(db: Session, query: str, limit: int) -> list[dict]:
    """Search previously cached videos & stored DB videos with 0 YouTube quota cost."""
    terms = [t for t in re.split(r"\s+", query.strip().lower()) if len(t) >= 2]
    if not terms:
        return []

    seen_ids: set[str] = set()
    matches: list[tuple[int, dict]] = []

    cache_rows = db.execute(
        select(YouTubeSearchCache)
        .where(
            YouTubeSearchCache.cache_kind == "video",
            YouTubeSearchCache.cache_key.like("video:v4:%")
            | YouTubeSearchCache.cache_key.like("video:v3:%"),
        )
        .order_by(YouTubeSearchCache.fetched_at.desc())
        .limit(250)
    ).scalars().all()
    for row in cache_rows:
        try:
            d = json.loads(row.results_json)
        except json.JSONDecodeError:
            continue
        vid = str(d.get("video_id") or "")
        if not vid or vid in seen_ids:
            continue
        if not _cached_card_passes_podcast_gate(d):
            continue
        haystack = f"{d.get('title') or ''} {d.get('channel_title') or ''} {d.get('description') or ''}".lower()
        hits = sum(1 for term in terms if term in haystack)
        if hits > 0:
            seen_ids.add(vid)
            matches.append((hits, d))

    video_rows = db.execute(
        select(Video).order_by(Video.collected_at.desc()).limit(150)
    ).scalars().all()
    for v in video_rows:
        if v.video_id in seen_ids:
            continue
        v_meta = VideoMetadata(
            video_id=v.video_id,
            title=v.title,
            channel_title=v.channel_title,
            channel_id=v.channel_id,
            description=v.description,
            published_at=v.published_at,
            thumbnail_url=v.thumbnail_url,
            view_count=v.view_count,
            like_count=v.like_count,
            comment_count=v.comment_count,
            duration_seconds=None,
        )
        if not is_strict_podcast_metadata(v_meta):
            continue
        haystack = f"{v.title or ''} {v.channel_title or ''} {v.description or ''}".lower()
        hits = sum(1 for term in terms if term in haystack)
        if hits > 0:
            seen_ids.add(v.video_id)
            ts = parse_description_timestamps(v.description)
            matches.append(
                (
                    hits,
                    {
                        "video_id": v.video_id,
                        "title": v.title or f"YouTube Video ({v.video_id})",
                        "channel_title": v.channel_title,
                        "channel_id": v.channel_id,
                        "description": v.description,
                        "published_at": v.published_at.isoformat() if v.published_at else None,
                        "thumbnail_url": v.thumbnail_url
                        or f"https://i.ytimg.com/vi/{v.video_id}/hqdefault.jpg",
                        "view_count": v.view_count,
                        "like_count": v.like_count,
                        "comment_count": v.comment_count,
                        "duration_seconds": None,
                        "timestamp_count": len(ts),
                        "has_description_timestamps": bool(ts),
                        "matched_interests": [],
                        "youtube_url": v.url or f"https://www.youtube.com/watch?v={v.video_id}",
                    },
                )
            )

    matches.sort(key=lambda pair: pair[0], reverse=True)
    return [pair[1] for pair in matches[:limit]]


def _build_podcast_search_query(cleaned_query: str) -> str:
    lowered = cleaned_query.lower()
    tokens = [cleaned_query]
    if "english" not in lowered:
        tokens.append("english")
    if not any(tok in lowered for tok in ("podcast", "vodcast", "episode", "interview")):
        tokens.append("podcast")
    return " ".join(tokens)


def search_discovery_videos(
    db: Session,
    *,
    query: str,
    interests: Sequence[str] | None = None,
    settings: Settings | None = None,
    youtube_service: YouTubeService | None = None,
    classifier_llm: PodcastClassifierLLM | None = None,
) -> DiscoverySearchResult:
    """Execute an explicit user English podcast-only search with strict SQLite TTL caching."""
    cfg = settings or get_settings()
    cleaned_query = " ".join(str(query or "").strip().split())
    if len(cleaned_query) < 2:
        raise PodLensError("Search query must be at least 2 characters long.")
    if len(cleaned_query) > 120:
        cleaned_query = cleaned_query[:120]

    limit = max(1, min(25, int(cfg.discovery_max_search_results)))
    norm_query = cleaned_query.lower()
    cache_key = f"search:v4:{norm_query}:{limit}"
    norm_interests = normalize_interest_tags(interests or ())

    cached_payload = _read_cache_payload(db, cache_key)
    if isinstance(cached_payload, dict) and isinstance(cached_payload.get("videos"), list):
        filtered_items = [
            item for item in cached_payload["videos"]
            if item.get("video_id") and _cached_card_passes_podcast_gate(item)
        ]
        vids = [item["video_id"] for item in filtered_items]
        summarized_ids = _existing_cached_summary_video_ids(db, vids)
        cards = [
            _card_from_dict(
                item,
                has_cached_summary=(item.get("video_id") in summarized_ids),
                matched_interests=_match_interests_for_card(
                    item.get("title"), item.get("description"), norm_interests
                ),
            )
            for item in filtered_items[:limit]
        ]
        return DiscoverySearchResult(
            query=cleaned_query,
            videos=cards,
            from_cache=True,
            quota_fallback_used=False,
            notice="Served from PodLens podcast search cache (0 YouTube quota units used).",
        )

    yt = youtube_service or _build_youtube_service(cfg)
    active_classifier = classifier_llm or _build_classifier_llm(cfg)
    known_channels = {cid for topic in DISCOVERY_TOPICS for cid, _ in topic.channels}
    quota_fallback_used = False
    notice: str | None = None
    card_dicts: list[dict] = []

    if yt is not None:
        try:
            # Fetch slightly wider candidate pool (>20 min long videos tagged for podcasts),
            # then strictly filter out lectures, coaching, vlogs, and non-podcast content.
            yt_query = _build_podcast_search_query(cleaned_query)
            fetch_count = min(25, max(limit * 2, 16))
            video_ids = yt.search_videos(
                yt_query,
                max_results=fetch_count,
                video_duration="long",
                relevance_language="en",
            )
            if video_ids:
                metas = yt.fetch_videos_batch(video_ids)
                for meta in metas:
                    if not is_strict_podcast_metadata(
                        meta,
                        known_podcast_channel=(meta.channel_id or "") in known_channels,
                        classifier_llm=active_classifier,
                    ):
                        continue
                    matched = _match_interests_for_card(
                        meta.title, meta.description, norm_interests
                    )
                    d = _video_metadata_to_card_dict(meta, matched_interests=matched)
                    card_dicts.append(d)
                    _write_cache_payload(
                        db,
                        cache_key=f"video:v4:{meta.video_id}",
                        cache_kind="video",
                        payload=d,
                        ttl_seconds=cfg.discovery_video_cache_ttl_seconds,
                    )
                    if len(card_dicts) >= limit:
                        break
        except (YouTubeApiError, YouTubeApiNotConfiguredError) as exc:
            logger.warning("YouTube search.list failed, falling back to local cache: %s", exc)
            quota_fallback_used = True
            notice = (
                "Live YouTube search is currently unavailable or over quota; "
                "showing matching cached podcast episodes."
            )
            card_dicts = _search_local_cached_fallback(db, cleaned_query, limit)
    else:
        quota_fallback_used = True
        notice = (
            "YOUTUBE_API_KEY is not configured; showing matching cached podcast episodes."
        )
        card_dicts = _search_local_cached_fallback(db, cleaned_query, limit)

    if card_dicts and not quota_fallback_used:
        _write_cache_payload(
            db,
            cache_key=cache_key,
            cache_kind="search",
            payload={"videos": card_dicts},
            ttl_seconds=cfg.discovery_search_cache_ttl_seconds,
        )

    summarized_ids = _existing_cached_summary_video_ids(
        db, [d["video_id"] for d in card_dicts]
    )
    cards = [
        _card_from_dict(d, has_cached_summary=(d["video_id"] in summarized_ids))
        for d in card_dicts
    ]
    return DiscoverySearchResult(
        query=cleaned_query,
        videos=cards,
        from_cache=False,
        quota_fallback_used=quota_fallback_used,
        notice=notice,
    )


def save_metadata_overview_cache(
    db: Session,
    summary: DiscoveryWholeVideoSummary,
    *,
    ttl_seconds: int = 86400,
) -> None:
    """Persist a Path 2 metadata-based Quick Overview in SQLite cache."""
    payload = {
        "video_id": summary.video_id,
        "transcript_id": None,
        "transcript_version": 0,
        "transcript_source": "metadata_fallback",
        "timestamp_available": summary.timestamp_available,
        "executive_summary": summary.executive_summary,
        "detailed_summary": summary.detailed_summary,
        "key_takeaways": list(summary.key_takeaways),
        "topics": [asdict(t) for t in summary.topics],
        "model_used": summary.model_used,
        "generated_at": summary.generated_at,
        "summary_mode": "metadata_fallback",
        "fallback_reason": summary.fallback_reason,
    }
    _write_cache_payload(
        db,
        cache_key=f"overview:v1:{summary.video_id}",
        cache_kind="overview",
        payload=payload,
        ttl_seconds=ttl_seconds,
    )


# ---------------------------------------------------------------------------
# Topic card text, for display only
# ---------------------------------------------------------------------------
#
# These tidy what a topic card *shows*. They never touch what was extracted or
# what is stored, and they never add a word that was not already there: every
# rule below only drops text or changes the case of "AI".

_AI_WORD_RE = re.compile(r"\bai\b", re.IGNORECASE)
# "Plan Plan", "Great Filter great filter": the same words said twice in a row.
_REPEATED_PHRASE_RE = re.compile(
    r"\b(?P<phrase>[\w'’-]+(?:\s+[\w'’-]+){0,3})(?:\s+(?P=phrase))+\b", re.IGNORECASE
)
_LABEL_SPLIT_RE = re.compile(r"\s*[&|/,]\s*|\s+[-–—]\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_SENTENCE_START_RE = re.compile(r'^["“\'(\[]?[A-Z0-9]')
_SENTENCE_END_RE = re.compile(r'[.!?]["”\')\]]?$')
# A sentence that was cut mid-word or mid-thought: "things to s...", "Can you- "
_TRUNCATION_RE = re.compile(r"\.\.\.|…|[-–—]\s*$|\w[-–—]\s")

_TOPIC_TEXT_MAX_SENTENCES = 2
_TOPIC_TEXT_TARGET_CHARS = 200
# One sentence may run a little past the target rather than be thrown away;
# cutting it short would either invent an ending or leave a fragment.
_TOPIC_TEXT_HARD_CHARS = 260


def _word_contains(outer: str, inner: str) -> bool:
    """True when `inner` appears inside `outer` as whole words."""
    if not inner:
        return False
    return (
        re.search(rf"\b{re.escape(inner.casefold())}\b", outer.casefold()) is not None
    )


def clean_topic_label(label: str | None) -> str:
    """Tidy a topic title for display: "AI" in capitals, no part repeated.

    "2027 & Ai 2027" -> "AI 2027": the bare "2027" says nothing the other part
    does not already say, so it goes.
    """
    text = " ".join((label or "").split())
    if not text:
        return ""
    text = _AI_WORD_RE.sub("AI", text)
    # "Plan Plan" -> "Plan": the second copy adds nothing.
    text = _REPEATED_PHRASE_RE.sub(lambda m: m.group("phrase"), text)

    parts = [p.strip() for p in _LABEL_SPLIT_RE.split(text) if p and p.strip()]
    if len(parts) < 2:
        return text

    unique: list[str] = []
    seen: set[str] = set()
    for part in parts:
        key = part.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(part)
    kept = [
        part
        for part in unique
        if not any(
            other is not part and len(other) > len(part) and _word_contains(other, part)
            for other in unique
        )
    ]
    if not kept:
        kept = unique[:1]
    if len(kept) == len(parts):
        return text  # nothing was dropped: keep the original punctuation
    return " & ".join(kept)


def clean_topic_text(text: str | None) -> str | None:
    """Keep at most two whole sentences of a topic excerpt, or nothing.

    Returns None when no complete sentence survives, so the card shows just its
    title and its jump buttons rather than half a sentence.
    """
    raw = " ".join((text or "").split())
    if not raw:
        return None

    complete = [
        s
        for s in (piece.strip() for piece in _SENTENCE_SPLIT_RE.split(raw))
        if s
        and _SENTENCE_START_RE.match(s)
        and _SENTENCE_END_RE.search(s)
        and not _TRUNCATION_RE.search(s)
    ]
    if not complete:
        return None

    chosen: list[str] = []
    for sentence in complete[:_TOPIC_TEXT_MAX_SENTENCES]:
        candidate = " ".join(chosen + [sentence])
        if chosen and len(candidate) > _TOPIC_TEXT_TARGET_CHARS:
            break
        chosen.append(sentence)
    if not chosen:
        return None
    joined = " ".join(chosen)
    if len(joined) > _TOPIC_TEXT_HARD_CHARS:
        return None if len(chosen[0]) > _TOPIC_TEXT_HARD_CHARS else chosen[0]
    return joined


_QUOTE_MIN_WORDS = 8
_QUOTE_MAX_WORDS = 30


def _whole_sentences(text: str | None) -> list[str]:
    """Split into sentences and keep only the ones that are whole."""
    raw = " ".join((text or "").split())
    if not raw:
        return []
    return [
        s
        for s in (piece.strip() for piece in _SENTENCE_SPLIT_RE.split(raw))
        if s
        and _SENTENCE_START_RE.match(s)
        and _SENTENCE_END_RE.search(s)
        and not _TRUNCATION_RE.search(s)
    ]


def _best_sentence(texts: Iterable[str | None], keywords: Sequence[str]) -> str | None:
    """The first sentence of a usable length, a keyword-bearing one preferred."""
    plain: list[str] = []
    for text in texts:
        for sentence in _whole_sentences(text):
            words = sentence.split()
            if _QUOTE_MIN_WORDS <= len(words) <= _QUOTE_MAX_WORDS:
                if any(kw and _word_contains(sentence, kw) for kw in keywords):
                    return sentence
                plain.append(sentence)
    return plain[0] if plain else None


def select_topic_quote(
    text: str | None,
    *,
    keywords: Sequence[str] = (),
    fallback_texts: Iterable[str | None] = (),
) -> str | None:
    """Pick one sentence the card can show, word for word, or nothing at all.

    Looks in the topic's own stored text first, then in the transcript segments
    that topic is linked to. Nothing is reworded, shortened or invented: a card
    with no quotable sentence shows its keywords instead.
    """
    chosen = _best_sentence([text], keywords)
    if chosen is not None:
        return chosen
    return _best_sentence(fallback_texts, keywords)


def get_existing_whole_video_summary(
    db: Session,
    video_id: str,
) -> DiscoveryWholeVideoSummary | None:
    """Return existing Path 1 transcript summary (or Path 2 cached overview) if stored."""
    video = repository.get_video_by_video_id(db, video_id)
    if video is not None:
        transcript = repository.resolve_selected_transcript(db, video.id)
        if transcript is not None:
            summary_row = db.execute(
                select(TranscriptSummary)
                .where(
                    TranscriptSummary.transcript_id == transcript.id,
                    TranscriptSummary.status == TranscriptSummaryStatus.COMPLETED,
                )
                .order_by(TranscriptSummary.summary_version.desc(), TranscriptSummary.id.desc())
            ).scalars().first()
            if summary_row is not None and (summary_row.summary_text or "").strip():
                full_summary = summary_row.summary_text.strip()
                paragraphs = [p.strip() for p in re.split(r"\n\s*\n", full_summary) if p.strip()]
                executive = paragraphs[0] if paragraphs else full_summary

                try:
                    raw_points = json.loads(summary_row.key_points_json or "[]")
                except json.JSONDecodeError:
                    raw_points = []
                takeaways: list[str] = []
                for pt in raw_points:
                    if isinstance(pt, dict) and pt.get("point"):
                        takeaways.append(str(pt["point"]))
                    elif isinstance(pt, str) and pt.strip():
                        takeaways.append(pt.strip())

                topic_rows = repository.get_topics_for_transcript(db, transcript.id)
                # One query for every topic's segments, not one per topic: they
                # carry both the jump points and the quote of last resort.
                segments_by_topic = repository.get_segments_for_topics(
                    db, [t.id for t in topic_rows]
                )
                topics_out: list[DiscoveryTopicSummaryItem] = []
                for t in topic_rows:
                    try:
                        kw = json.loads(t.keywords_json or "[]")
                    except json.JSONDecodeError:
                        kw = []
                    keywords = [str(k) for k in kw]
                    linked_segs = segments_by_topic.get(t.id, [])
                    _, _, spans_raw = build_topic_discussion_spans(
                        linked_segs,
                        timestamp_available=bool(transcript.timestamp_available),
                        merge_gap_seconds=90.0,
                    )
                    spans = [
                        {
                            "start_seconds": sp.get("start_seconds"),
                            "end_seconds": sp.get("end_seconds"),
                            "segment_count": len(sp.get("segment_indices") or ()),
                        }
                        for sp in spans_raw
                    ]
                    topics_out.append(
                        DiscoveryTopicSummaryItem(
                            id=t.id,
                            label=t.label,
                            keywords=keywords,
                            summary=select_topic_quote(
                                t.representative_excerpt,
                                keywords=keywords,
                                fallback_texts=[seg.text for seg in linked_segs],
                            ),
                            segment_count=len(linked_segs),
                            spans=spans,
                        )
                    )

                return DiscoveryWholeVideoSummary(
                    video_id=video_id,
                    transcript_id=transcript.id,
                    transcript_version=transcript.version_number,
                    transcript_source=transcript.source_type.value,
                    timestamp_available=bool(transcript.timestamp_available),
                    executive_summary=executive,
                    detailed_summary=full_summary,
                    key_takeaways=takeaways,
                    topics=topics_out,
                    model_used=summary_row.model_name,
                    generated_at=summary_row.updated_at.isoformat() if summary_row.updated_at else None,
                    cached=True,
                    summary_mode="full_transcript",
                    fallback_reason=None,
                )

    cached_overview = _read_cache_payload(db, f"overview:v1:{video_id}")
    if isinstance(cached_overview, dict) and cached_overview.get("executive_summary"):
        topics_fallback = [
            DiscoveryTopicSummaryItem(
                id=int(t.get("id", idx + 1)),
                label=str(t.get("label", "")),
                keywords=list(t.get("keywords") or ()),
                summary=t.get("summary"),
                segment_count=int(t.get("segment_count", 0)),
                spans=list(t.get("spans") or ()),
            )
            for idx, t in enumerate(cached_overview.get("topics") or ())
            if isinstance(t, dict) and t.get("label")
        ]
        return DiscoveryWholeVideoSummary(
            video_id=video_id,
            transcript_id=None,
            transcript_version=0,
            transcript_source="metadata_fallback",
            timestamp_available=bool(cached_overview.get("timestamp_available", False)),
            executive_summary=str(cached_overview["executive_summary"]),
            detailed_summary=str(
                cached_overview.get("detailed_summary") or cached_overview["executive_summary"]
            ),
            key_takeaways=list(cached_overview.get("key_takeaways") or ()),
            topics=topics_fallback,
            model_used=cached_overview.get("model_used"),
            generated_at=cached_overview.get("generated_at"),
            cached=True,
            summary_mode="metadata_fallback",
            fallback_reason=cached_overview.get("fallback_reason"),
        )
    return None


def ensure_discovery_video_metadata(
    db: Session,
    *,
    video_id: str,
    settings: Settings | None = None,
    youtube_service: YouTubeService | None = None,
) -> tuple[DiscoveryVideoCard, bool]:
    """Load VideoMetadata from cache or YouTube videos.list (1 unit) and sync `videos` row."""
    cfg = settings or get_settings()
    cached_card = _read_cache_payload(db, f"video:v4:{video_id}")
    if not (isinstance(cached_card, dict) and cached_card.get("video_id") == video_id):
        cached_card = _read_cache_payload(db, f"video:v3:{video_id}")
    if not (isinstance(cached_card, dict) and cached_card.get("video_id") == video_id):
        cached_card = _read_cache_payload(db, f"video:v2:{video_id}")
    if not (isinstance(cached_card, dict) and cached_card.get("video_id") == video_id):
        cached_card = _read_cache_payload(db, f"video:{video_id}")
    if isinstance(cached_card, dict) and cached_card.get("video_id") == video_id:
        existing_row = repository.get_video_by_video_id(db, video_id)
        if existing_row is None or not existing_row.title:
            meta = VideoMetadata(
                video_id=video_id,
                title=cached_card.get("title"),
                channel_title=cached_card.get("channel_title"),
                channel_id=cached_card.get("channel_id"),
                description=cached_card.get("description"),
                published_at=None,
                thumbnail_url=cached_card.get("thumbnail_url"),
                view_count=cached_card.get("view_count"),
                like_count=cached_card.get("like_count"),
                comment_count=cached_card.get("comment_count"),
                duration_seconds=cached_card.get("duration_seconds"),
            )
            repository.get_or_create_video(
                db, meta, url=f"https://www.youtube.com/watch?v={video_id}"
            )
            db.commit()
        return _card_from_dict(cached_card), True

    yt = youtube_service or _build_youtube_service(cfg)
    if yt is not None:
        meta = yt.fetch_video_metadata(video_id)
        repository.get_or_create_video(
            db, meta, url=f"https://www.youtube.com/watch?v={video_id}"
        )
        db.commit()
        card_dict = _video_metadata_to_card_dict(meta)
        _write_cache_payload(
            db,
            cache_key=f"video:v3:{video_id}",
            cache_kind="video",
            payload=card_dict,
            ttl_seconds=cfg.discovery_video_cache_ttl_seconds,
        )
        return _card_from_dict(card_dict), False

    existing = repository.get_video_by_video_id(db, video_id)
    if existing is not None:
        ts = parse_description_timestamps(existing.description)
        return (
            DiscoveryVideoCard(
                video_id=existing.video_id,
                title=existing.title or f"YouTube Video ({existing.video_id})",
                channel_title=existing.channel_title,
                channel_id=existing.channel_id,
                description=existing.description,
                published_at=existing.published_at.isoformat() if existing.published_at else None,
                thumbnail_url=existing.thumbnail_url
                or f"https://i.ytimg.com/vi/{existing.video_id}/hqdefault.jpg",
                view_count=existing.view_count,
                like_count=existing.like_count,
                comment_count=existing.comment_count,
                duration_seconds=None,
                timestamp_count=len(ts),
                has_description_timestamps=bool(ts),
                youtube_url=existing.url or f"https://www.youtube.com/watch?v={existing.video_id}",
            ),
            True,
        )

    raise YouTubeApiNotConfiguredError(
        "YOUTUBE_API_KEY is not configured and this video is not in cache."
    )


def get_discovery_video_detail(
    db: Session,
    *,
    video_id: str,
    settings: Settings | None = None,
    youtube_service: YouTubeService | None = None,
    active_job_id: str | None = None,
) -> DiscoveryVideoDetailResult:
    """Return player embed info, `VideoMetadata.description` timestamps, and summary state."""
    card, from_cache = ensure_discovery_video_metadata(
        db, video_id=video_id, settings=settings, youtube_service=youtube_service
    )
    timestamps = parse_description_timestamps(
        card.description, duration_seconds=card.duration_seconds
    )
    summary = get_existing_whole_video_summary(db, video_id)

    if summary is not None:
        summary_status = "available"
    elif active_job_id:
        summary_status = "processing"
    else:
        summary_status = "not_started"

    card_with_summary = _card_from_dict(
        asdict(card), has_cached_summary=(summary is not None)
    )
    return DiscoveryVideoDetailResult(
        video=card_with_summary,
        embed_url=f"https://www.youtube.com/embed/{video_id}?enablejsapi=1&rel=0",
        timestamps=timestamps,
        summary_status=summary_status,
        summary=summary,
        active_job_id=active_job_id,
        from_cache=from_cache,
    )


# ---------------------------------------------------------------------------
# Signed-in User Interests & Bookmarks
# ---------------------------------------------------------------------------


def get_user_interests(db: Session, user_id: int) -> list[str]:
    rows = db.execute(
        select(UserInterest.topic_tag)
        .where(UserInterest.user_id == user_id)
        .order_by(UserInterest.id.asc())
    ).scalars().all()
    return list(rows)


def replace_user_interests(db: Session, user_id: int, tags: Sequence[str]) -> list[str]:
    normalized = normalize_interest_tags(tags)
    db.execute(delete(UserInterest).where(UserInterest.user_id == user_id))
    for tag in normalized:
        db.add(UserInterest(user_id=user_id, topic_tag=tag))
    db.commit()
    return normalized


def list_user_bookmarks(db: Session, user_id: int) -> list[UserBookmark]:
    return list(
        db.execute(
            select(UserBookmark)
            .where(UserBookmark.user_id == user_id)
            .order_by(UserBookmark.created_at.desc(), UserBookmark.id.desc())
        )
        .scalars()
        .all()
    )


def upsert_user_bookmark(
    db: Session,
    *,
    user_id: int,
    video_id: str,
    title: str | None = None,
    channel_title: str | None = None,
    thumbnail_url: str | None = None,
) -> UserBookmark:
    existing = db.execute(
        select(UserBookmark).where(
            UserBookmark.user_id == user_id,
            UserBookmark.video_id == video_id,
        )
    ).scalar_one_or_none()
    if existing is not None:
        if title:
            existing.title = title[:512]
        if channel_title:
            existing.channel_title = channel_title[:256]
        if thumbnail_url:
            existing.thumbnail_url = thumbnail_url[:512]
        db.commit()
        db.refresh(existing)
        return existing

    bookmark = UserBookmark(
        user_id=user_id,
        video_id=video_id,
        title=title[:512] if title else None,
        channel_title=channel_title[:256] if channel_title else None,
        thumbnail_url=thumbnail_url[:512] if thumbnail_url else None,
    )
    db.add(bookmark)
    db.commit()
    db.refresh(bookmark)
    return bookmark


def delete_user_bookmark(db: Session, *, user_id: int, video_id: str) -> bool:
    result = db.execute(
        delete(UserBookmark).where(
            UserBookmark.user_id == user_id,
            UserBookmark.video_id == video_id,
        )
    )
    db.commit()
    return (result.rowcount or 0) > 0
