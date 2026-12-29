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
import os
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from threading import Lock, Thread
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
    _EXPLICIT_PODCAST_KEYWORDS,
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
class DiscoveryChannel:
    """One channel on the owner's verified list.

    ``channel_id`` was read off the channel's own page, never from memory, and
    ``name``/``aliases`` are what YouTube is expected to call it. ``mixed`` marks
    a channel that posts both full episodes and other things, so being on the
    list is not evidence on its own -- every one of its videos has to show its
    own podcast evidence.

    ``podcast_playlists`` are that channel's own playlists that hold full
    episodes, read off the channel with `playlists.list` and kept here as
    verified IDs. Being in one of them is podcast evidence in its own right,
    which is how a real episode that never says the word "podcast" is shown.
    ``min_unbranded_seconds`` is how long an unbranded upload from a trusted
    single-show channel has to be before its length alone counts as evidence.
    """

    channel_id: str
    name: str
    aliases: tuple[str, ...] = ()
    mixed: bool = False
    verify_spoken_language: bool = False
    podcast_playlists: tuple[tuple[str, str], ...] = ()
    min_unbranded_seconds: int = 20 * 60


# Verified 2026-12-27 by reading each channel's own page and its public uploads
# feed: the ID, the name YouTube returns, and three recent titles all agreed.
DISCOVERY_CHANNELS: tuple[DiscoveryChannel, ...] = (
    DiscoveryChannel(
        "UCSHZKyawb77ixDdsGog4iWA",
        "Lex Fridman",
        aliases=("lex fridman podcast",),
    ),
    DiscoveryChannel(
        "UCGq-a57w-aPwyi3pW7XLiHw",
        "The Diary Of A CEO",
        aliases=("diary of a ceo", "the diary of a ceo with steven bartlett"),
    ),
    DiscoveryChannel(
        "UC2D2CMWXMOVWx7giW1n3LIg",
        "Andrew Huberman",
        aliases=("huberman lab", "huberman lab podcast"),
    ),
    DiscoveryChannel(
        "UCXl4i9dYBrFOabk0xGmbkRA",
        "Dwarkesh Patel",
        aliases=("dwarkesh podcast", "the dwarkesh podcast"),
        # This channel also posts solo written essays read to camera (e.g. "Mr.
        # Amodei, tear down this wall", 24:41), so length alone is only evidence
        # above 40 minutes; anything shorter needs a guest or a show name.
        min_unbranded_seconds=40 * 60,
    ),
    DiscoveryChannel(
        "UC8kGsMa0LygSX9nkBcBH1Sg",
        "Peter Attia MD",
        aliases=("peter attia", "the peter attia drive", "the drive"),
    ),
    DiscoveryChannel(
        "UCcefcZRL2oaA_uBNeo5UOWg",
        "Y Combinator",
        aliases=("ycombinator",),
        mixed=True,
        # Read from this channel with playlists.list on 2026-12-27. The first
        # four are flagged podcastStatus="enabled" by YouTube itself; "How To
        # Build the Future" is not flagged but holds the same long founder
        # interviews, so it was checked by hand instead.
        podcast_playlists=(
            ("PLQ-uHSnFig5Ob4XXhgSK26Smb4oRhzFmK", "Lightcone Podcast"),
            ("PLQ-uHSnFig5PACZiyiDk1O24Zm9wxAEUi", "Y Combinator Podcast"),
            ("PLQ-uHSnFig5Nd98Sc9I-kkc0ZWe8peRMC", "Dalton & Michael"),
            ("PLQ-uHSnFig5M3hh2-t0847rxhrfd7Wdtj", "Inside the Group Partner Lounge"),
            ("PLQ-uHSnFig5MoTTcgd8EzenEADqGTQPpW", "How To Build the Future"),
        ),
    ),
    DiscoveryChannel(
        "UCbV60AGIHKz2xIGvbk0LLvg",
        "Jay Shetty Podcast",
        aliases=("jay shetty", "on purpose with jay shetty", "on purpose"),
        mixed=True,
        # Jay Shetty's newest episodes are no longer posted to YouTube; this
        # playlist is flagged podcastStatus="enabled" and holds 96 older full
        # episodes, 91 of them over 20 minutes, each with a named guest.
        podcast_playlists=(
            ("PLb0C_I-k2Ph8jTDO_bArbu1WuHJyX5BqL", "On Purpose Podcast"),
        ),
    ),
    DiscoveryChannel(
        "UCzwCEE_PchiBULMnAJqhGVg",
        "Raj Shamani",
        aliases=("figuring out with raj shamani", "figuring out"),
        mixed=True,
        verify_spoken_language=True,
    ),
)

DISCOVERY_CHANNELS_BY_ID: dict[str, DiscoveryChannel] = {
    c.channel_id: c for c in DISCOVERY_CHANNELS
}

# Two fixed episodes, one per featured guest. A fixed list, never a daily name
# search: a search for "Elon Musk podcast" returns mostly impersonations and
# AI-generated fakes, and a pinned ID cannot drift.
# Both verified on 2026-12-27 with videos.list -- real full episodes on Lex
# Fridman's channel (#400, 2h16m; #398, 1h04m), English, not clips.
FEATURED_GUEST_VIDEO_IDS: tuple[str, ...] = ("JN3KPFbWCy8", "MVYrJJNdrEg")
# A pinned guest episode is only accepted from one of these two shows.
FEATURED_GUEST_CHANNEL_IDS: frozenset[str] = frozenset(
    {"UCSHZKyawb77ixDdsGog4iWA", "UCXl4i9dYBrFOabk0xGmbkRA"}
)

# The home page shows this many cards; "See more" reveals the rest.
HOME_FEED_VISIBLE_COUNT = 8
HOME_FEED_TARGET_COUNT = 20
MAX_VIDEOS_PER_CHANNEL = 4
# How many uploads to read per channel. The newest handful is mostly shorts and
# clips, so the page needs to look further back than an RSS feed reaches.
UPLOADS_PER_CHANNEL = 25
# How many items to read from each verified podcast playlist (1 unit per page).
PLAYLIST_ITEMS_PER_PLAYLIST = 25
# captions.list costs 50 units a call, so a single request may start at most
# this many new spoken-language checks; the answers are cached per video.
MAX_LANGUAGE_CHECKS_PER_REQUEST = 10
# How many YouTube reads run side by side. Each worker builds its own client,
# because one googleapiclient client is not safe to share between threads.
CHANNEL_READ_WORKERS = 6
LANGUAGE_CHECK_WORKERS = 4

# --- how the saved list is served -----------------------------------------
# A list this old is still worth showing while a fresh one is built behind it.
POOL_STALE_MAX_AGE_SECONDS = 7 * 24 * 3600
# After a failed build, leave it alone for this long rather than hammering a
# service that is already struggling.
POOL_BUILD_RETRY_SECONDS = 300
# A list this size or larger counts as good, and is never replaced by a much
# shorter one that was cut short by YouTube errors.
POOL_MIN_GOOD_SIZE = 20

# --- the search box's extra checks (steps 2 to 4) --------------------------
# Only the first N doubtful videos of a search, in YouTube's relevance order,
# are investigated further; the rest are hidden rather than guessed at.
MAX_DOUBTFUL_PER_SEARCH = 15
MAX_APPLE_CALLS_PER_SEARCH = 8
APPLE_TIMEOUT_SECONDS = 3.0
# captions.list costs 50 units, so a search confirms at most this many spoken
# languages; everything else relies on the declared language.
SEARCH_LANGUAGE_CHECK_BUDGET = 3
# Channel findings and per-video verdicts are kept for 30 days, including the
# "nothing found" answers, so the same question is never paid for twice.
SEARCH_EVIDENCE_TTL_SECONDS = 30 * 24 * 3600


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
        keywords=(
            "history", "empire", "civilization", "culture", "geopolitics", "society",
            "war", "politics", "ancient", "historian",
            # "revolution" alone called every "AI Revolution" talk history.
            "american revolution", "industrial revolution", "french revolution",
        ),
        channels=(
            ("UCXl4i9dYBrFOabk0xGmbkRA", "Dwarkesh Podcast"),
            ("UCSHZKyawb77ixDdsGog4iWA", "Lex Fridman Podcast"),
        ),
    ),
    DiscoveryTopic(
        id="psychology",
        label="Psychology & Mindset",
        description="Human behavior, mental models, decision-making, and philosophy podcasts.",
        keywords=(
            "psychology", "mindset", "philosophy", "behavior", "decision",
            "happiness", "habits", "relationships", "self control", "trauma",
            "confidence", "purpose", "emotions", "anxiety", "motivation",
        ),
        channels=(
            ("UCGq-a57w-aPwyi3pW7XLiHw", "The Diary Of A CEO"),
            ("UCbV60AGIHKz2xIGvbk0LLvg", "Jay Shetty Podcast"),
        ),
    ),
    DiscoveryTopic(
        id="cybersecurity",
        label="Cybersecurity & Systems",
        description="Deep technical podcasts on systems, security, and computer science.",
        keywords=(
            "security", "cybersecurity", "hack", "privacy", "network", "systems",
            "hacking", "hacker", "encryption", "surveillance", "cyber",
            "spyware", "malware",
        ),
        channels=(
            ("UCSHZKyawb77ixDdsGog4iWA", "Lex Fridman Podcast"),
            ("UCcefcZRL2oaA_uBNeo5UOWg", "Y Combinator"),
        ),
    ),
    DiscoveryTopic(
        id="finance",
        label="Economics & Markets",
        description="Macroeconomics, venture markets, and technology business podcasts.",
        keywords=(
            "economics", "finance", "financial", "macro", "inflation", "invest",
            "investing", "money", "wealth", "income", "credit", "debt",
            "tax", "recession", "economy",
            # "market" alone called "Product Market Fit" economics.
            "stock market", "financial market", "financial markets",
            "bond market", "housing market", "capital markets",
        ),
        channels=(
            ("UCzwCEE_PchiBULMnAJqhGVg", "Raj Shamani"),
            ("UCGq-a57w-aPwyi3pW7XLiHw", "The Diary Of A CEO"),
            ("UCcefcZRL2oaA_uBNeo5UOWg", "Y Combinator"),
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
    # The chapters parsed from the FULL description, carried on the card for the
    # cards whose description had to be shortened for storage. Without this the
    # detail page re-parses a description that no longer contains them, and an
    # episode with a long description loses its chapter list entirely.
    chapters: list[DescriptionTimestamp] = field(default_factory=list)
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
    # How many cards the page shows before "See more"; the rest are already
    # here, so revealing them costs no further request.
    visible_count: int = HOME_FEED_VISIBLE_COUNT
    # "fresh" (saved list still valid), "stale" (an older list shown while a new
    # one is built) or "building" (nothing to show yet; ask again in a moment).
    state: str = "fresh"
    # Which topic buttons are worth offering: the ones with enough saved
    # episodes behind them. Every topic while no list is saved yet.
    available_interests: list[str] = field(default_factory=list)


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


# How much of a description is kept in the saved list. The gate reads the first
# 1000 characters and the topic rules the first 300, so this many characters
# give exactly the same answer while cutting the stored list by about 80%.
STORED_DESCRIPTION_CHARS = 1000


def _trim_description_for_storage(
    description: str | None, *, duration_seconds: int | None
) -> str | None:
    """Shorten a description without changing any decision that depends on it.

    The gate and the topic rules both read only the beginning, and the chapter
    count is worked out before trimming and travels with the card, so nothing
    downstream can tell the difference.
    """
    if not description:
        return description
    text = str(description)
    if len(text) <= STORED_DESCRIPTION_CHARS:
        return text
    return text[:STORED_DESCRIPTION_CHARS]


def _video_metadata_to_card_dict(
    meta: VideoMetadata,
    *,
    matched_interests: Sequence[str] = (),
    has_cached_summary: bool = False,
    gate_evidence: str | None = None,
    language_proof: str | None = None,
    playlist_evidence: str | None = None,
) -> dict:
    timestamps = parse_description_timestamps(
        meta.description, duration_seconds=meta.duration_seconds
    )
    published_str = (
        meta.published_at.isoformat() if isinstance(meta.published_at, datetime) else None
    )
    default_thumb = f"https://i.ytimg.com/vi/{meta.video_id}/hqdefault.jpg"
    thumb = meta.thumbnail_url or default_thumb
    card = {
        "video_id": meta.video_id,
        "title": meta.title or f"YouTube Video ({meta.video_id})",
        "channel_title": meta.channel_title,
        "channel_id": meta.channel_id,
        "description": _trim_description_for_storage(
            meta.description, duration_seconds=meta.duration_seconds
        ),
        "published_at": published_str,
        "view_count": meta.view_count,
        "like_count": meta.like_count,
        "comment_count": meta.comment_count,
        "duration_seconds": meta.duration_seconds,
        "timestamp_count": len(timestamps),
        "has_description_timestamps": bool(timestamps),
        "has_cached_summary": bool(has_cached_summary),
        "matched_interests": list(matched_interests),
        # Carried so a stored card can be re-gated without asking YouTube again.
        # None of these reach the browser: DiscoveryVideoCard ignores them.
        "category_id": meta.category_id,
        "default_language": meta.default_language,
        "default_audio_language": meta.default_audio_language,
        "tags": list(meta.tags or ()),
        "gate_evidence": gate_evidence,
        "language_proof": language_proof,
        "playlist_evidence": playlist_evidence,
    }
    # `youtube_url` is always the same string built from the video id, and the
    # thumbnail usually is too, so neither is worth storing 172 times over.
    if thumb != default_thumb:
        card["thumbnail_url"] = thumb
    if meta.description and len(str(meta.description)) > STORED_DESCRIPTION_CHARS:
        card["description_truncated"] = True
        # The chapter list is parsed above, from the whole text, and travels
        # with the card: the shortened description it is stored beside cannot
        # yield it again. This is the only thing the detail page needed the
        # full text for, so nothing has to go back to YouTube for it.
        if timestamps:
            card["chapters"] = [asdict(stamp) for stamp in timestamps]
    return card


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
    stored_chapters = [
        DescriptionTimestamp(
            seconds=int(item.get("seconds") or 0),
            formatted_time=str(item.get("formatted_time") or ""),
            label=str(item.get("label") or ""),
        )
        for item in (raw.get("chapters") or ())
        if isinstance(item, dict)
    ]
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
        chapters=stored_chapters,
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


def _read_cache_entry(
    db: Session, cache_key: str
) -> tuple[object | None, datetime | None]:
    """A cache row's payload and expiry, even when it has already expired.

    ``_read_cache_payload`` hides an expired row, which is right for a cache but
    wrong for the feed: a list that went stale an hour ago is still far better
    than a grey page while a new one is built.
    """
    row = db.execute(
        select(YouTubeSearchCache).where(YouTubeSearchCache.cache_key == cache_key)
    ).scalar_one_or_none()
    if row is None:
        return None, None
    try:
        return json.loads(row.results_json), _as_utc(row.expires_at)
    except json.JSONDecodeError:
        return None, _as_utc(row.expires_at)


def _bulk_read_cache_payloads(db: Session, keys: Sequence[str]) -> dict[str, object]:
    """Read many cache keys in one statement, skipping expired rows."""
    wanted = [k for k in dict.fromkeys(keys) if k]
    if not wanted:
        return {}
    now = _utcnow()
    rows = db.execute(
        select(
            YouTubeSearchCache.cache_key,
            YouTubeSearchCache.results_json,
            YouTubeSearchCache.expires_at,
        ).where(YouTubeSearchCache.cache_key.in_(wanted))
    ).all()
    out: dict[str, object] = {}
    for key, raw, expires_at in rows:
        expires = _as_utc(expires_at)
        if expires is None or expires <= now:
            continue
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            continue
    return out


def _bulk_write_cache_payloads(
    db: Session,
    entries: Sequence[tuple[str, str, object, int]],
) -> None:
    """Write many cache rows in one upsert statement and one commit.

    Each entry is ``(cache_key, cache_kind, payload, ttl_seconds)``. The old
    one-row-at-a-time helper cost five round trips per row (SELECT, SAVEPOINT,
    INSERT, RELEASE, COMMIT), which over a remote database is what made the feed
    build take minutes. ``ON CONFLICT (cache_key) DO UPDATE`` is spelled the
    same way by PostgreSQL and SQLite, so one statement serves both.
    """
    if not entries:
        return
    now = _utcnow()
    rows = []
    seen: set[str] = set()
    for cache_key, cache_kind, payload, ttl_seconds in entries:
        if not cache_key or cache_key in seen:
            continue
        seen.add(cache_key)
        rows.append(
            {
                "cache_key": cache_key,
                "cache_kind": cache_kind,
                "results_json": json.dumps(payload, ensure_ascii=False),
                "fetched_at": now,
                "expires_at": now + timedelta(seconds=max(60, int(ttl_seconds))),
            }
        )
    if not rows:
        return

    dialect = db.get_bind().dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as _upsert
    elif dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert as _upsert
    else:  # pragma: no cover - no other dialect is used by this project
        for row in rows:
            _write_cache_payload(
                db,
                cache_key=row["cache_key"],
                cache_kind=row["cache_kind"],
                payload=json.loads(row["results_json"]),
                ttl_seconds=max(60, int((row["expires_at"] - now).total_seconds())),
            )
        return

    stmt = _upsert(YouTubeSearchCache).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=[YouTubeSearchCache.cache_key],
        set_={
            "cache_kind": stmt.excluded.cache_kind,
            "results_json": stmt.excluded.results_json,
            "fetched_at": stmt.excluded.fetched_at,
            "expires_at": stmt.excluded.expires_at,
        },
    )
    db.execute(stmt)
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


# Lines of a description that say nothing about what the episode is about:
# sponsor reads, link lists, hashtag blocks and timestamp indexes.
_SPONSOR_LINE_RE = re.compile(
    r"^\s*(?:[-*>#\d.]*\s*)?(?:"
    r"(?:this\s+episode\s+is\s+)?(?:brought\s+to\s+you\s+by|sponsored\s+by|sponsors?)|"
    r"thanks?\s+to\s+our\s+sponsors?|go\s+to\s+http|visit\s+http|"
    r"use\s+code\b|promo\s+code\b|discount\s+code\b|"
    r"follow\s+(?:me|us)\b|subscribe\b|join\s+(?:my|our)\b|"
    r"(?:buy|order|pre-?order)\s+my\s+book"
    r")",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HASHTAG_RE = re.compile(r"#\w+")
# How much of a description is read when deciding what an episode is about.
TOPIC_DESCRIPTION_CHARS = 300
# How many different topic words a description has to carry on its own.
TOPIC_DESCRIPTION_WORDS_NEEDED = 2
# A topic button is only offered once this many saved episodes match it. One or
# two episodes behind a button is a dead end for the reader.
MIN_TOPIC_MATCHES = 3


def topic_description_text(description: str | None) -> str:
    """The first 300 useful characters of a description.

    Sponsor reads, links and hashtag blocks are dropped first: "#ai #startup"
    under a sponsor line says what the creator wants found, not what the
    episode is about, and that is how a show about rest ended up under AI.
    """
    if not description:
        return ""
    kept: list[str] = []
    for raw_line in str(description).splitlines():
        if _SPONSOR_LINE_RE.search(raw_line):
            continue
        line = _HASHTAG_RE.sub(" ", _URL_RE.sub(" ", raw_line))
        if line.strip():
            kept.append(line.strip())
    return " ".join(kept)[:TOPIC_DESCRIPTION_CHARS].lower()


def _distinct_topic_words(topic: DiscoveryTopic, haystack: str) -> int:
    """How many different words of this topic appear, as whole words."""
    return sum(
        1
        for term in topic.keywords
        if re.search(rf"\b{re.escape(term.lower())}\b", haystack)
    )


def _topic_matches(topic: DiscoveryTopic, title: str | None, description: str | None) -> bool:
    """True when an episode really is about this topic.

    The title decides first: one of the topic's own words in the title is
    enough, because a title is what the episode is called. A description is
    weaker evidence, so it has to carry two different topic words before it
    counts on its own -- one passing mention used to put 41 of 67 episodes
    under "AI & Tech".
    """
    title_text = (title or "").lower()
    if _distinct_topic_words(topic, title_text) >= 1:
        return True
    body = topic_description_text(description)
    return _distinct_topic_words(topic, body) >= TOPIC_DESCRIPTION_WORDS_NEEDED


def _match_interests_for_card(
    title: str | None,
    description: str | None,
    interests: Sequence[str],
    fallback_tags: Sequence[str] = (),
) -> list[str]:
    """Which of the chosen topics this episode is actually about.

    ``fallback_tags`` is accepted for call compatibility and ignored: a label
    taken from the channel rather than the episode is what put "Economics &
    Markets" on a solo Bitcoin video.
    """
    matched: list[str] = []
    for tag in interests:
        if tag in matched:
            continue
        topic = DISCOVERY_TOPICS_BY_ID.get(tag)
        if topic is None:
            if re.search(rf"\b{re.escape(tag.replace('-', ' '))}\b",
                         f"{title or ''} {description or ''}".lower()):
                matched.append(tag)
            continue
        if _topic_matches(topic, title, description):
            matched.append(tag)
    return matched


def _score_video_relevance(
    card_dict: dict,
    interests: Sequence[str],
    channel_interest_map: dict[str, list[str]] | None = None,
) -> tuple[int, str]:
    matched = _match_interests_for_card(
        card_dict.get("title"), card_dict.get("description"), interests
    )
    score = len(matched) * 10
    if card_dict.get("has_description_timestamps"):
        score += 2
    pub = str(card_dict.get("published_at") or "")
    return (score, pub)


def _channels_for_interests(
    interests: Sequence[str],
) -> tuple[list[tuple[str, str]], dict[str, list[str]]]:
    """Every verified channel, in list order.

    Both the home page and each topic read the same pool of channels: a topic is
    now decided by what an episode is about, not by which channel posted it, so
    there is nothing left to narrow here. The second value is kept for callers
    that still expect the old pair.
    """
    channels = [(c.channel_id, c.name) for c in DISCOVERY_CHANNELS]
    return channels, {cid: [] for cid, _ in channels}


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


# ---------------------------------------------------------------------------
# The verified-channel guard
# ---------------------------------------------------------------------------
_CHANNEL_NAME_NOISE_RE = re.compile(r"[^a-z0-9]+")


def _normalize_channel_name(name: str | None) -> str:
    return _CHANNEL_NAME_NOISE_RE.sub(" ", (name or "").lower()).strip()


def resolve_trusted_channel(meta: VideoMetadata) -> DiscoveryChannel | None:
    """The listed channel this video really belongs to, or None.

    A channel ID alone is not trusted. The name YouTube returns has to be the
    name the list expects (case and punctuation ignored, listed aliases allowed),
    because an ID copied wrongly is exactly how another creator's uploads ended
    up in Discover. On a mismatch the channel is not trusted and a warning is
    logged, so the video has to earn its place on its own evidence.
    """
    channel = DISCOVERY_CHANNELS_BY_ID.get((meta.channel_id or "").strip())
    if channel is None:
        return None

    actual = _normalize_channel_name(meta.channel_title)
    if not actual:
        # Channel RSS carries our own label rather than YouTube's; there is
        # nothing to compare yet. videos.list enrichment checks it for real.
        return channel

    expected = {_normalize_channel_name(channel.name)}
    expected.update(_normalize_channel_name(a) for a in channel.aliases)
    if actual in expected:
        return channel

    logger.warning(
        "Channel %s is listed as %r but YouTube returned %r; not trusting it for video %s.",
        channel.channel_id,
        channel.name,
        meta.channel_title,
        meta.video_id,
    )
    return None


# ---------------------------------------------------------------------------
# The one gate every Discovery path goes through
# ---------------------------------------------------------------------------
# Full episodes only. A video between 5 and 20 minutes has to carry its own
# podcast evidence; above 20 minutes a verified single-show channel is itself
# the evidence. The word "podcast" in a video's tags, or in what the visitor
# typed into the search box, is never evidence.
MIN_EPISODE_SECONDS = 5 * 60
FULL_EPISODE_SECONDS = 20 * 60

# "Ep. 12", "Episode 7", "#214", "E05", "FO605" -- a numbered instalment.
_EPISODE_NUMBER_RE = re.compile(
    r"(?:\b(?:ep|episode|eps)\.?\s*#?\d{1,5}\b"
    r"|\b(?:e|fo)\s?\d{2,5}\b"
    r"|(?:^|\s)#\d{1,5}\b)",
    re.IGNORECASE,
)
# A show name, not merely the word "podcast" somewhere in a sentence.
# "How I Built A $100M Podcast" is a solo video about podcasting, so the word on
# its own proves nothing; a show name is either what the channel is called or a
# credit set off from the title, as in "... | The Founders Table Podcast".
_SHOW_NAME_CHANNEL_RE = re.compile(
    r"\b(podcast|podcasts|vodcast|videocast)\b", re.IGNORECASE
)
_SHOW_NAME_CREDIT_RE = re.compile(
    r"(?:^|[|\u2013\u2014-])\s*(?:the\s+)?[\w'’&.\s]{0,40}\b(?:podcast|vodcast|videocast)\b\s*(?:#\s*\d+)?\s*$",
    re.IGNORECASE,
)
_SHOW_NAME_PHRASE_RE = re.compile(
    r"\b(?:the\s+[\w'’&.]+(?:\s+[\w'’&.]+){0,2}\s+(?:podcast|show)|full\s+episode)\b",
    re.IGNORECASE,
)
# Two people talking: "with X", "w/ X", "ft. X", "feat X", "Guest Name | Show".
_INTERVIEW_FORMAT_RE = re.compile(
    r"\b(interview\s+with|in\s+conversation\s+with|conversation\s+with|"
    r"talks?\s+with|sits?\s+down\s+with|joins?\s+(?:us|me)|"
    r"ft\.?|feat\.?|featuring|w/)\s+\S",
    re.IGNORECASE,
)
# Solo commentary: one host reading the news or the charts at the camera.
_SOLO_COMMENTARY_RE = re.compile(
    r"\b(market\s+update|daily\s+update|weekly\s+update|price\s+(?:update|prediction|analysis)|"
    r"my\s+thoughts\s+on|what\s+i\s+think\s+about|chart\s+analysis|technical\s+analysis)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DiscoveryGateDecision:
    """Whether one video may appear in Discover, and why."""

    allowed: bool
    reason: str
    evidence: str | None = None
    # True when the spoken language still has to be confirmed from captions
    # before this video may be shown.
    needs_language_check: bool = False
    channel: DiscoveryChannel | None = None

    def __bool__(self) -> bool:
        return self.allowed


def _podcast_evidence(meta: VideoMetadata) -> str | None:
    """What makes this video a podcast episode, in its own title or channel name."""
    title = (meta.title or "").strip()
    channel = (meta.channel_title or "").strip()

    if _EPISODE_NUMBER_RE.search(title):
        return "episode number in the title"
    if _SHOW_NAME_CHANNEL_RE.search(channel):
        return "the channel is itself the podcast"
    if _SHOW_NAME_CREDIT_RE.search(title) or _SHOW_NAME_PHRASE_RE.search(title):
        return "podcast show name credited in the title"
    if _INTERVIEW_FORMAT_RE.search(title):
        return "interview or co-host format in the title"
    return None


def evaluate_discovery_video(
    meta: VideoMetadata,
    *,
    trust_channel: DiscoveryChannel | None = None,
    playlist_evidence: str | None = None,
) -> DiscoveryGateDecision:
    """The single gate used by the feed, the topics and the search box.

    ``trust_channel`` is resolved from the video's own metadata unless a caller
    has already done it. ``playlist_evidence`` is the name of a verified podcast
    playlist this video sits in, which is evidence on its own -- a real episode
    must not be hidden only because its title never says "podcast". Nothing here
    calls an LLM: a video either shows its podcast evidence or it is hidden.
    """
    channel = trust_channel if trust_channel is not None else resolve_trusted_channel(meta)
    title = (meta.title or "").strip()
    channel_name = (meta.channel_title or "").strip()
    duration = meta.duration_seconds

    if duration is None:
        return DiscoveryGateDecision(
            False, "Video length is unknown, so it cannot be shown.", channel=channel
        )
    if duration < MIN_EPISODE_SECONDS:
        return DiscoveryGateDecision(
            False,
            f"Video length ({duration}s) is under the 5-minute minimum.",
            channel=channel,
        )

    if not is_english_podcast_metadata(meta):
        return DiscoveryGateDecision(
            False, "Title, channel or declared language is not English.", channel=channel
        )

    if _DISCOVERY_NON_PODCAST_RE.search(f"{title} {channel_name}"):
        return DiscoveryGateDecision(
            False,
            "Title or channel names a clip, lecture, conference, tutorial or other non-podcast format.",
            channel=channel,
        )
    if _SOLO_COMMENTARY_RE.search(title):
        return DiscoveryGateDecision(
            False, "Title reads as solo commentary rather than an episode.", channel=channel
        )

    rule_result = _rule_based_classify(meta)
    if rule_result.label == "NOT_PODCAST":
        return DiscoveryGateDecision(False, rule_result.reason, channel=channel)

    evidence = _podcast_evidence(meta)
    if evidence is None and playlist_evidence:
        evidence = f"in the verified {playlist_evidence} playlist"
    if evidence is None:
        if (
            channel is not None
            and not channel.mixed
            and duration >= channel.min_unbranded_seconds
        ):
            evidence = f"full-length upload from the verified {channel.name} show channel"
        else:
            return DiscoveryGateDecision(
                False,
                "No podcast evidence: no show name, episode number or interview format.",
                channel=channel,
            )

    declared = meta.default_audio_language or meta.default_language
    needs_check = bool(channel is not None and channel.verify_spoken_language) or not declared
    return DiscoveryGateDecision(
        True,
        f"Allowed: {evidence}.",
        evidence=evidence,
        needs_language_check=needs_check,
        channel=channel,
    )


def is_strict_podcast_metadata(
    meta: VideoMetadata,
    *,
    known_podcast_channel: bool = False,
    classifier_llm: PodcastClassifierLLM | None = None,
) -> bool:
    """Metadata-only form of the shared gate (no spoken-language confirmation).

    ``classifier_llm`` is accepted for call compatibility and deliberately
    unused: Discovery no longer asks an LLM per video.
    """
    trust = resolve_trusted_channel(meta)
    if trust is None and known_podcast_channel:
        trust = DiscoveryChannel(meta.channel_id or "", meta.channel_title or "listed show")
    return bool(evaluate_discovery_video(meta, trust_channel=trust).allowed)


def _card_dict_to_metadata(card_dict: dict) -> VideoMetadata:
    """Rebuild the metadata a cached card was gated on."""
    return VideoMetadata(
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
        category_id=card_dict.get("category_id"),
        default_language=card_dict.get("default_language"),
        default_audio_language=card_dict.get("default_audio_language"),
        tags=list(card_dict.get("tags") or ()),
    )


def _cached_card_passes_podcast_gate(card_dict: dict) -> bool:
    """Re-check a stored card so an older list cannot leak a non-podcast through.

    The spoken-language answer is not re-derived here -- a card is only written
    once its language was confirmed, and that proof travels with it.
    """
    meta = _card_dict_to_metadata(card_dict)
    decision = evaluate_discovery_video(
        meta, playlist_evidence=card_dict.get("playlist_evidence")
    )
    if not decision.allowed:
        return False
    if decision.needs_language_check and not card_dict.get("language_proof"):
        return False
    return True


# ---------------------------------------------------------------------------
# Spoken-language confirmation (captions.list, cached per video)
# ---------------------------------------------------------------------------
def _proof_from_caption_tracks(tracks: Sequence[dict]) -> tuple[str | None, list[str]]:
    """Read the spoken language off a video's caption tracks.

    An "asr" track is machine-written from the audio, so its language is the
    language actually spoken. A hand-uploaded English subtitle on a Hindi
    episode is a translation and says nothing about the audio, so whenever any
    ASR track exists it is the only one that counts.
    """
    asr = [
        str(t.get("language") or "").strip()
        for t in tracks
        if str(t.get("track_kind") or "").lower() == "asr" and t.get("language")
    ]
    other = [
        str(t.get("language") or "").strip()
        for t in tracks
        if str(t.get("track_kind") or "").lower() != "asr" and t.get("language")
    ]
    languages = asr or [lang for lang in other if lang]
    english = [lang for lang in languages if _is_english_lang_code(lang)]
    if english and asr:
        return f"auto-captions from the audio are {english[0]}", languages
    if english:
        return f"English captions ({english[0]})", languages
    return None, languages


class _SpokenLanguageVerifier:
    """Confirms a video is spoken in English, at most N new checks per request.

    It holds no database handle at all. Answers already on file are handed in
    through ``cached``, and whatever it learns is collected in ``new_answers``
    for the caller to save in one bulk write -- so nothing here can run a query
    from a worker thread or keep a transaction open across a network call.
    """

    def __init__(
        self,
        cached: dict[str, dict] | None = None,
        yt_factory: Callable[[], YouTubeService | None] | None = None,
        *,
        budget: int = MAX_LANGUAGE_CHECKS_PER_REQUEST,
    ) -> None:
        self._cached = dict(cached or {})
        self._yt_factory = yt_factory
        self._budget = budget
        self.new_answers: dict[str, dict] = {}

    @property
    def budget_left(self) -> int:
        return self._budget

    def _declared(self, meta: VideoMetadata) -> str:
        declared = meta.default_audio_language or meta.default_language
        return f"declared {declared}"

    def _lookup(self, video_id: str, yt: YouTubeService | None) -> str | None:
        """One caption check. Safe to call from a worker thread."""
        if yt is None:
            return None
        try:
            tracks = yt.list_caption_tracks(video_id) or []
        except Exception as exc:  # noqa: BLE001 - one video must not fail the feed
            logger.debug("Caption language check failed for %s: %s", video_id, exc)
            return None
        proof, languages = _proof_from_caption_tracks(tracks)
        self.new_answers[video_id] = {"proof": proof, "languages": languages}
        return proof

    def proof(self, meta: VideoMetadata, decision: DiscoveryGateDecision) -> str | None:
        """A short note on how English was established, or None when unconfirmed."""
        if not decision.needs_language_check:
            return self._declared(meta)
        known = self._cached.get(meta.video_id)
        if isinstance(known, dict):
            return known.get("proof") or None
        if self._budget <= 0:
            return None
        self._budget -= 1
        factory = self._yt_factory
        return self._lookup(meta.video_id, factory() if factory else None)

    def proof_many(
        self,
        items: Sequence[tuple[VideoMetadata, DiscoveryGateDecision]],
        *,
        max_workers: int = LANGUAGE_CHECK_WORKERS,
    ) -> dict[str, str | None]:
        """The same answers for many videos, with the checks run side by side.

        Each thread builds its own YouTube client, because one client is not
        safe to share between threads, and no thread touches the database.
        """
        answers: dict[str, str | None] = {}
        to_ask: list[str] = []
        for meta, decision in items:
            if not decision.needs_language_check:
                answers[meta.video_id] = self._declared(meta)
                continue
            known = self._cached.get(meta.video_id)
            if isinstance(known, dict):
                answers[meta.video_id] = known.get("proof") or None
            elif self._budget > 0:
                self._budget -= 1
                to_ask.append(meta.video_id)
            else:
                answers[meta.video_id] = None

        if to_ask:
            factory = self._yt_factory

            def _one(video_id: str) -> tuple[str, str | None]:
                yt = factory() if factory else None
                return video_id, self._lookup(video_id, yt)

            with ThreadPoolExecutor(
                max_workers=min(max_workers, len(to_ask)),
                thread_name_prefix="discovery-caplang",
            ) as pool:
                for video_id, proof in pool.map(_one, to_ask):
                    answers[video_id] = proof
        return answers

    def answer_entries(self, ttl_seconds: int) -> list[tuple[str, str, object, int]]:
        """What was learned, ready for one bulk write."""
        return [
            (f"caplang:v1:{vid}", "caption_lang", payload, ttl_seconds)
            for vid, payload in self.new_answers.items()
        ]


def _build_youtube_service(settings: Settings) -> YouTubeService | None:
    if not settings.youtube_configured:
        return None
    return YouTubeService(
        api_key=settings.youtube_api_key,
        max_comments=settings.max_comments_per_video,
    )


def _interleave_by_channel(
    card_dicts: Sequence[dict],
    *,
    max_per_channel: int = MAX_VIDEOS_PER_CHANNEL,
    pin_ids: Sequence[str] = (),
) -> list[dict]:
    """At most N per channel, and never the same channel twice in a row.

    The cards arrive sorted by how good they are; this keeps that order inside
    each channel and deals them out round-robin, so one prolific show cannot
    take the whole page. ``pin_ids`` go to the front of their own channel's
    queue, so a pinned guest episode is one of that channel's N rather than an
    extra on top of them.
    """
    pinned = set(pin_ids)
    per_channel: dict[str, list[dict]] = {}
    order: list[str] = []
    for d in sorted(card_dicts, key=lambda c: c.get("video_id") not in pinned):
        cid = str(d.get("channel_id") or d.get("video_id") or "")
        if cid not in per_channel:
            per_channel[cid] = []
            order.append(cid)
        if len(per_channel[cid]) < max_per_channel:
            per_channel[cid].append(d)

    mixed: list[dict] = []
    last_channel: str | None = None
    while any(per_channel[cid] for cid in order):
        # The channel with the most still waiting goes next, so no channel is
        # left to bunch up at the end -- but never the one just placed.
        candidates = [cid for cid in order if per_channel[cid] and cid != last_channel]
        if not candidates:
            candidates = [cid for cid in order if per_channel[cid]]
        pick = max(candidates, key=lambda cid: len(per_channel[cid]))
        mixed.append(per_channel[pick].pop(0))
        last_channel = pick
    return mixed


def _place_featured_guests(guests: Sequence[dict], rest: Sequence[dict]) -> list[dict]:
    """Put the two pinned guest episodes early on, with cards between them.

    They land at the first and fifth card: both inside the first eight, never
    side by side. A guest episode that did not pass the gate is simply absent.
    """
    ordered = sorted(guests, key=lambda d: FEATURED_GUEST_VIDEO_IDS.index(d["video_id"]))
    placed: list[dict] = list(rest)
    for slot, guest in zip((0, 4), ordered):
        placed.insert(min(slot, len(placed)), guest)
    return placed


def _collect_channel_candidate_ids(
    channels: Sequence[tuple[str, str]],
    *,
    yt: YouTubeService | None,
    yt_factory: Callable[[], YouTubeService | None] | None = None,
    fetch_rss: Callable[[str, str], list[VideoMetadata]] | None,
    use_rss: bool,
) -> tuple[dict[str, VideoMetadata], list[str], bool, str | None, dict[str, str]]:
    """Candidate video IDs for every listed channel, newest first.

    Channel RSS costs nothing but only reaches the newest few uploads, which on
    most of these channels are shorts and clips. The uploads playlist costs one
    unit per channel per page and reaches far enough back to find real episodes,
    so both are read and merged, along with each channel's verified podcast
    playlists.

    Every one of those reads goes over the network, so they run side by side,
    at most ``CHANNEL_READ_WORKERS`` at a time, each worker with its own YouTube
    client. No worker touches the database.
    """
    rss_by_id: dict[str, VideoMetadata] = {}
    ordered_ids: list[str] = []
    quota_fallback_used = False
    notice: str | None = None
    playlist_evidence: dict[str, str] = {}

    make_client = yt_factory or (lambda: yt)

    # --- every network read, described before any of them are made --------
    jobs: list[tuple[str, int, str, str]] = []
    for index, (cid, cname) in enumerate(channels):
        if use_rss and fetch_rss is not None:
            jobs.append(("rss", index, cid, cname))
        if yt is not None or yt_factory is not None:
            jobs.append(("uploads", index, cid, cname))
            listed = DISCOVERY_CHANNELS_BY_ID.get(cid)
            if listed is not None:
                for playlist_id, playlist_name in listed.podcast_playlists:
                    jobs.append(("playlist", index, playlist_id, playlist_name))

    def _run(job: tuple[str, int, str, str]):
        kind, index, ident, name = job
        try:
            if kind == "rss":
                return kind, index, ident, name, list(fetch_rss(ident, name) or []), None
            client = make_client()
            if client is None:
                return kind, index, ident, name, [], None
            if kind == "uploads":
                return (
                    kind, index, ident, name,
                    list(client.fetch_channel_uploads(ident, max_results=UPLOADS_PER_CHANNEL)),
                    None,
                )
            return (
                kind, index, ident, name,
                list(client.fetch_playlist_video_ids(
                    ident, max_results=PLAYLIST_ITEMS_PER_PLAYLIST
                )),
                None,
            )
        except Exception as exc:  # noqa: BLE001 - one channel must not fail the feed
            return kind, index, ident, name, [], exc

    results: list[tuple] = []
    if jobs:
        with ThreadPoolExecutor(
            max_workers=min(CHANNEL_READ_WORKERS, len(jobs)),
            thread_name_prefix="discovery-channels",
        ) as pool:
            results = list(pool.map(_run, jobs))

    rss_results: list[list[VideoMetadata]] = [[] for _ in channels]
    uploads_results: list[list[str]] = [[] for _ in channels]
    for kind, index, ident, name, value, exc in results:
        if exc is not None:
            if kind == "rss":
                logger.debug("RSS fetch failed for channel %s (%s): %s", ident, name, exc)
            else:
                logger.warning("%s read failed for %s (%s): %s", kind, ident, name, exc)
                quota_fallback_used = True
                notice = (
                    "Showing cached/RSS feed items because YouTube API quota or "
                    "access is limited."
                )
            continue
        if kind == "rss":
            rss_results[index] = value
        elif kind == "uploads":
            uploads_results[index] = list(value) + uploads_results[index]
        else:
            for vid in value:
                if vid:
                    playlist_evidence.setdefault(vid, name)
                    if vid not in uploads_results[index]:
                        uploads_results[index].append(vid)

    for channel_index, (cid, cname) in enumerate(channels):
        for meta in rss_results[channel_index]:
            if meta.video_id and meta.video_id not in rss_by_id:
                rss_by_id[meta.video_id] = meta
                ordered_ids.append(meta.video_id)
        for vid in uploads_results[channel_index]:
            if vid and vid not in rss_by_id:
                rss_by_id[vid] = VideoMetadata(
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
                ordered_ids.append(vid)

    return rss_by_id, ordered_ids, quota_fallback_used, notice, playlist_evidence


def _spread_ids_by_channel(
    ordered_ids: Sequence[str], meta_by_id: dict[str, VideoMetadata]
) -> list[str]:
    """Deal the candidates out channel by channel, keeping each channel's order.

    The spoken-language budget is shared across the whole request, so without
    this the first channel read would spend all of it and the last channels
    would always come back empty.
    """
    buckets: dict[str, list[str]] = {}
    order: list[str] = []
    for vid in ordered_ids:
        meta = meta_by_id.get(vid)
        cid = str((meta.channel_id if meta else None) or "")
        if cid not in buckets:
            buckets[cid] = []
            order.append(cid)
        buckets[cid].append(vid)

    spread: list[str] = []
    while any(buckets[cid] for cid in order):
        for cid in order:
            if buckets[cid]:
                spread.append(buckets[cid].pop(0))
    return spread


def _pool_cache_key() -> str:
    return f"feed:v6:pool:{UPLOADS_PER_CHANNEL}"


# One build at a time, for the whole process. The lock guards these two flags,
# never the build itself, so a visitor is never blocked behind one.
_POOL_BUILD_LOCK = Lock()
_pool_build_running = False
_pool_build_failed_at: datetime | None = None


def reset_pool_build_state_for_testing() -> None:
    """Forget that a build is running or recently failed (tests only)."""
    global _pool_build_running, _pool_build_failed_at
    with _POOL_BUILD_LOCK:
        _pool_build_running = False
        _pool_build_failed_at = None


def _claim_pool_build() -> bool:
    """True if this caller is the one that should build.

    A refresh or a second visitor arriving during a build is told no, so it
    joins the running build by waiting for its result rather than starting
    another. After a failure nothing is attempted again for five minutes.
    """
    global _pool_build_running, _pool_build_failed_at
    with _POOL_BUILD_LOCK:
        if _pool_build_running:
            return False
        if _pool_build_failed_at is not None:
            waited = (_utcnow() - _pool_build_failed_at).total_seconds()
            if waited < POOL_BUILD_RETRY_SECONDS:
                return False
        _pool_build_running = True
        return True


def _release_pool_build(*, failed: bool) -> None:
    global _pool_build_running, _pool_build_failed_at
    with _POOL_BUILD_LOCK:
        _pool_build_running = False
        _pool_build_failed_at = _utcnow() if failed else None


def _default_session_factory():
    from app.database.connection import SessionLocal

    return SessionLocal()


def _start_pool_rebuild(
    *,
    cfg: Settings,
    youtube_service: YouTubeService | None,
    rss_fetcher: Callable[[str, str], list[VideoMetadata]] | None,
    session_factory: Callable[[], Session] | None,
    background_runner: Callable[[Callable[[], None]], None] | None,
) -> bool:
    """Start one background build, unless one is already running.

    The job opens its own database session, because the visitor's session
    belongs to their request and will be closed the moment it is answered.
    """
    if not _claim_pool_build():
        return False

    make_session = session_factory or _default_session_factory

    def _job() -> None:
        failed = True
        session = None
        try:
            session = make_session()
            _run_pool_build(
                session,
                cfg=cfg,
                youtube_service=youtube_service,
                rss_fetcher=rss_fetcher,
            )
            failed = False
        except Exception as exc:  # noqa: BLE001 - a failed build must not crash anything
            logger.warning("Discovery feed build failed; keeping the saved list: %s", exc)
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:  # noqa: BLE001
                    pass
            _release_pool_build(failed=failed)

    runner = background_runner or _spawn_background
    runner(_job)
    return True


def _spawn_background(job: Callable[[], None]) -> None:
    Thread(target=job, name="discovery-feed-build", daemon=True).start()


def _run_pool_build(
    db: Session,
    *,
    cfg: Settings,
    youtube_service: YouTubeService | None,
    rss_fetcher: Callable[[str, str], list[VideoMetadata]] | None,
) -> list[dict]:
    """Read every listed channel, gate it, and save one list in one write.

    No database handle is held across a YouTube call: everything already on file
    is read first, the network work happens with nothing open, and the result
    goes down in a single bulk write at the end.
    """
    started = time.perf_counter()
    round_trips = 0
    yt = youtube_service or _build_youtube_service(cfg)
    yt_factory = (lambda: youtube_service) if youtube_service is not None else (
        lambda: _build_youtube_service(cfg)
    )

    channels = [(c.channel_id, c.name) for c in DISCOVERY_CHANNELS]
    fetch_rss = rss_fetcher or (
        lambda cid, cname: _fetch_channel_rss_entries(
            cid, cname, max_items=4, timeout_seconds=_FEED_RSS_TIMEOUT_SECONDS
        )
    )

    network_started = time.perf_counter()
    (
        rss_by_id,
        ordered_ids,
        quota_fallback_used,
        notice,
        playlist_evidence,
    ) = _collect_channel_candidate_ids(
        channels,
        yt=yt,
        yt_factory=yt_factory,
        fetch_rss=fetch_rss,
        use_rss=bool(cfg.discovery_use_rss_feeds or rss_fetcher is not None),
    )

    # The two pinned guest episodes are looked up in the same batch, so they
    # cost no extra call and go through exactly the same checks.
    for vid in FEATURED_GUEST_VIDEO_IDS:
        if vid not in rss_by_id:
            rss_by_id[vid] = VideoMetadata(
                video_id=vid, title=None, channel_title=None, channel_id=None,
                description=None, published_at=None, thumbnail_url=None,
                view_count=None, like_count=None, comment_count=None,
            )
            ordered_ids.append(vid)

    enriched_by_id: dict[str, VideoMetadata] = {}
    if yt is not None and ordered_ids:
        try:
            for meta in yt.fetch_videos_batch(ordered_ids):
                enriched_by_id[meta.video_id] = meta
        except (YouTubeApiError, YouTubeApiNotConfiguredError) as exc:
            logger.warning("Batch videos.list enrichment fell back to RSS metadata: %s", exc)
            quota_fallback_used = True
            notice = "Live YouTube stats/chapters limited; displaying RSS metadata."
    elif yt is None and ordered_ids:
        notice = "Configure YOUTUBE_API_KEY in .env for full episode durations and engagement metrics."

    # --- the gate, with no network and no database ------------------------
    passed: list[tuple[VideoMetadata, DiscoveryGateDecision]] = []
    for vid in _spread_ids_by_channel(ordered_ids, enriched_by_id):
        meta = enriched_by_id.get(vid)
        if meta is None:
            # Without videos.list the length is unknown, and an episode of
            # unknown length is never shown.
            continue
        if vid in FEATURED_GUEST_VIDEO_IDS and (meta.channel_id or "") not in FEATURED_GUEST_CHANNEL_IDS:
            logger.warning(
                "Pinned guest video %s is on channel %r, not one of the two allowed shows; dropping it.",
                vid,
                meta.channel_title,
            )
            continue
        decision = evaluate_discovery_video(
            meta, playlist_evidence=playlist_evidence.get(vid)
        )
        if decision.allowed:
            passed.append((meta, decision))
    network_elapsed = time.perf_counter() - network_started

    # --- language answers already on file: one read -----------------------
    db_started = time.perf_counter()
    need_language = [
        m.video_id for m, d in passed if d.needs_language_check
    ]
    cached_languages = {}
    if need_language:
        raw = _bulk_read_cache_payloads(
            db, [f"caplang:v1:{vid}" for vid in need_language]
        )
        round_trips += 1
        cached_languages = {
            key.split("caplang:v1:", 1)[1]: value
            for key, value in raw.items()
            if isinstance(value, dict)
        }
    db_elapsed = time.perf_counter() - db_started

    # --- the remaining caption checks, side by side, no database ----------
    caption_started = time.perf_counter()
    verifier = _SpokenLanguageVerifier(cached_languages, yt_factory)
    proofs = verifier.proof_many(passed)
    network_elapsed += time.perf_counter() - caption_started

    card_dicts: list[dict] = []
    for meta, decision in passed:
        proof = proofs.get(meta.video_id)
        if not proof:
            logger.debug("Spoken language unconfirmed for %s; hidden.", meta.video_id)
            continue
        card_dicts.append(
            _video_metadata_to_card_dict(
                meta,
                gate_evidence=decision.evidence,
                language_proof=proof,
                playlist_evidence=playlist_evidence.get(meta.video_id),
            )
        )

    # --- one write for the list and every new language answer -------------
    db_started = time.perf_counter()
    pool_key = _pool_cache_key()
    if card_dicts and _new_list_is_an_improvement(
        db, card_dicts, quota_fallback_used=quota_fallback_used
    ):
        round_trips += 1  # the comparison read, when it happened
        entries: list[tuple[str, str, object, int]] = [
            (
                pool_key,
                "feed",
                {
                    "videos": card_dicts,
                    "quota_fallback_used": quota_fallback_used,
                    "notice": notice,
                },
                cfg.discovery_feed_cache_ttl_seconds,
            )
        ]
        entries += verifier.answer_entries(cfg.discovery_video_cache_ttl_seconds)
        _bulk_write_cache_payloads(db, entries)
        round_trips += 2  # the upsert and its commit
    elif card_dicts:
        round_trips += 1
        logger.warning(
            "Discovery build produced only %d episodes after YouTube errors; "
            "keeping the longer saved list.",
            len(card_dicts),
        )
    db_elapsed += time.perf_counter() - db_started

    logger.info(
        "discovery_feed_build total=%.2f network=%.2f database=%.2f round_trips=%d videos=%d",
        time.perf_counter() - started,
        network_elapsed,
        db_elapsed,
        round_trips,
        len(card_dicts),
    )
    return card_dicts


def _new_list_is_an_improvement(
    db: Session, card_dicts: Sequence[dict], *, quota_fallback_used: bool
) -> bool:
    """Never swap a good saved list for a much shorter one.

    Only asked when YouTube errors happened during the build, because that is
    the only way a short list can mean "the read went wrong" rather than "there
    is less to show".
    """
    if not quota_fallback_used or len(card_dicts) >= POOL_MIN_GOOD_SIZE:
        return True
    saved, _ = _read_cache_entry(db, _pool_cache_key())
    if not (isinstance(saved, dict) and isinstance(saved.get("videos"), list)):
        return True
    return len(saved["videos"]) <= len(card_dicts)


def _load_saved_pool(db: Session) -> tuple[list[dict], bool, str | None, str]:
    """The saved list and how fresh it is: "fresh", "stale" or "building"."""
    payload, expires_at = _read_cache_entry(db, _pool_cache_key())
    if not (isinstance(payload, dict) and isinstance(payload.get("videos"), list)):
        return [], False, None, "building"

    kept = [
        item
        for item in payload["videos"]
        if item.get("video_id") and _cached_card_passes_podcast_gate(item)
    ]
    quota_fallback_used = bool(payload.get("quota_fallback_used", False))
    notice = payload.get("notice")
    if not kept:
        return [], quota_fallback_used, notice, "building"

    now = _utcnow()
    if expires_at is not None and expires_at > now:
        return kept, quota_fallback_used, notice, "fresh"
    # Expired, but a list from the last week still beats an empty page.
    age = (now - expires_at).total_seconds() if expires_at is not None else None
    if age is not None and age <= POOL_STALE_MAX_AGE_SECONDS:
        return kept, quota_fallback_used, notice, "stale"
    return [], quota_fallback_used, notice, "building"


def available_topic_ids(pool: Sequence[dict]) -> list[str]:
    """Which topics have enough saved episodes to be worth a button.

    Counted in one pass over the list already in memory, so offering or hiding
    a button costs no database query of its own.
    """
    counts: dict[str, int] = {t.id: 0 for t in DISCOVERY_TOPICS}
    for item in pool:
        title = item.get("title")
        description = item.get("description")
        for topic in DISCOVERY_TOPICS:
            if _topic_matches(topic, title, description):
                counts[topic.id] += 1
    return [t.id for t in DISCOVERY_TOPICS if counts[t.id] >= MIN_TOPIC_MATCHES]


def get_discovery_feed(
    db: Session,
    *,
    interests: Sequence[str] | None = None,
    settings: Settings | None = None,
    youtube_service: YouTubeService | None = None,
    rss_fetcher: Callable[[str, str], list[VideoMetadata]] | None = None,
    classifier_llm: PodcastClassifierLLM | None = None,
    background_runner: Callable[[Callable[[], None]], None] | None = None,
    session_factory: Callable[[], Session] | None = None,
) -> DiscoveryFeedResult:
    """The Discover feed: verified channels only, full English episodes only.

    Nobody ever waits for a build. A fresh saved list is returned as it is; an
    expired one up to a week old is returned at once with a refresh started
    behind it; with no list at all the answer is "building" straight away and
    the page asks again in a moment. Never invokes YouTube `search.list`.
    ``classifier_llm`` is accepted for call compatibility and unused -- the gate
    asks no LLM.
    """
    started = time.perf_counter()
    cfg = settings or get_settings()
    norm_interests = normalize_interest_tags(interests or ())
    limit = max(1, min(60, int(cfg.discovery_max_feed_results)))

    pool, quota_fallback_used, notice, state = _load_saved_pool(db)
    if state != "fresh":
        _start_pool_rebuild(
            cfg=cfg,
            youtube_service=youtube_service,
            rss_fetcher=rss_fetcher,
            session_factory=session_factory,
            background_runner=background_runner,
        )
        if state == "building":
            # An inline runner (tests, or the start-up warm-up) may already
            # have finished; look once more before giving up on this request.
            pool, quota_fallback_used, notice, state = _load_saved_pool(db)

    if state == "building":
        logger.info(
            "discovery_feed_request state=building seconds=%.3f",
            time.perf_counter() - started,
        )
        return DiscoveryFeedResult(
            videos=[],
            active_interests=norm_interests,
            from_cache=False,
            quota_fallback_used=quota_fallback_used,
            notice=None,
            visible_count=HOME_FEED_VISIBLE_COUNT,
            state="building",
            # Nothing is saved yet, so nothing is known to be thin: offer them all.
            available_interests=[t.id for t in DISCOVERY_TOPICS],
        )

    available = available_topic_ids(pool)

    # A topic the reader saved earlier that has since gone thin is kept in
    # their settings and simply skipped here while its button is hidden.
    filter_interests = [t for t in norm_interests if t in available]
    if filter_interests:
        topics = [
            DISCOVERY_TOPICS_BY_ID[t] for t in filter_interests if t in DISCOVERY_TOPICS_BY_ID
        ]
        chosen: list[dict] = []
        for d in pool:
            matched = [
                topic.id
                for topic in topics
                if _topic_matches(topic, d.get("title"), d.get("description"))
            ]
            if matched:
                chosen.append({**d, "matched_interests": matched})
        chosen.sort(key=lambda d: _score_video_relevance(d, filter_interests), reverse=True)
        selected_dicts = _interleave_by_channel(chosen)[:limit]
    else:
        # The pinned episodes count inside their channel's limit of four, so
        # they go through the same interleave as everything else and simply
        # take the front of their own channel's queue.
        ranked = sorted(pool, key=lambda d: str(d.get("published_at") or ""), reverse=True)
        mixed = _interleave_by_channel(ranked, pin_ids=FEATURED_GUEST_VIDEO_IDS)[:limit]
        guests = [d for d in mixed if d.get("video_id") in FEATURED_GUEST_VIDEO_IDS]
        others = [d for d in mixed if d.get("video_id") not in FEATURED_GUEST_VIDEO_IDS]
        selected_dicts = _place_featured_guests(guests, others)

    if not filter_interests and 0 < len(selected_dicts) < HOME_FEED_TARGET_COUNT:
        notice = (
            f"Only {len(selected_dicts)} full English podcast episodes passed the checks "
            f"this time, fewer than the {HOME_FEED_TARGET_COUNT} the page aims for."
        )

    summarized_ids = _existing_cached_summary_video_ids(
        db, [d["video_id"] for d in selected_dicts]
    )
    cards = [
        _card_from_dict(d, has_cached_summary=(d["video_id"] in summarized_ids))
        for d in selected_dicts
    ]
    logger.info(
        "discovery_feed_request state=%s seconds=%.3f",
        state,
        time.perf_counter() - started,
    )
    return DiscoveryFeedResult(
        videos=cards,
        active_interests=norm_interests,
        from_cache=True,
        quota_fallback_used=quota_fallback_used,
        notice=notice,
        visible_count=HOME_FEED_VISIBLE_COUNT,
        state=state,
        available_interests=available,
    )


def warm_discovery_feed_on_startup(
    *, settings: Settings | None = None
) -> bool:
    """Build the list at server start if it is missing or old.

    Returns whether the warm-up was handed to a background thread. Everything it
    does, including the one read that decides whether a build is needed, happens
    on that thread, so start-up never waits on the database. It never raises and
    does nothing under pytest, so start-up cannot be delayed or broken by it.
    """
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False

    def _warm() -> None:
        try:
            cfg = settings or get_settings()
            session = _default_session_factory()
            try:
                _, _, _, state = _load_saved_pool(session)
            finally:
                session.close()
            if state == "fresh":
                return
            _start_pool_rebuild(
                cfg=cfg,
                youtube_service=None,
                rss_fetcher=None,
                session_factory=None,
                # Already on a background thread; build right here rather than
                # starting a second one.
                background_runner=lambda job: job(),
            )
        except Exception as exc:  # noqa: BLE001 - start-up must never fail for this
            logger.warning("Could not start the Discovery warm-up build: %s", exc)

    try:
        _spawn_background(_warm)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not start the Discovery warm-up thread: %s", exc)
        return False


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
            YouTubeSearchCache.cache_key.like("video:v6:%"),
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
        # `videos` rows carry no duration, and a video of unknown length is
        # never shown -- the gate drops every one of them, by design.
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


# How many results one search.list page asks for, and the number of passing
# episodes below which a second, long-form-only call is worth its 100 units.
SEARCH_PAGE_SIZE = 50
SEARCH_SECOND_CALL_THRESHOLD = 8

SEARCH_EMPTY_MESSAGE = (
    "No English podcast episodes found. Try the show name or the guest's name."
)


# ---------------------------------------------------------------------------
# The search box's four-step check (channels nobody put on the list)
# ---------------------------------------------------------------------------
# Step 1 sorts every hit into a clear no, a clear yes, or "doubtful". Only the
# doubtful ones cost anything further: a look at their channel (step 2), a look
# in Apple Podcasts (step 3) and, once per search, one AI call (step 4).

# The generic words from the classifier's keyword list. On their own they name
# no show at all -- "How I Built A $100M Podcast" is a video about podcasting.
_GENERIC_PODCAST_WORDS = frozenset(
    {"podcast", "podcasts", "podcasting", "vodcast", "videocast", "full episode"}
)
# A show name in the title that is specifically a podcast, not "the X show".
_TITLE_PODCAST_SHOW_RE = re.compile(
    r"\bthe\s+[\w'’&.]+(?:\s+[\w'’&.]+){0,2}\s+(?:podcast|vodcast|videocast)\b",
    re.IGNORECASE,
)
# Words that mark a channel or playlist as a podcast by name alone.
_PODCAST_BY_NAME_RE = re.compile(r"\b(podcast|podcasts|vodcast|videocast)\b", re.IGNORECASE)

SEARCH_AI_LABELS = frozenset(
    {"podcast", "tv_show", "news", "drama", "solo_commentary", "tutorial", "other", "unsure"}
)


def _known_show_name(text: str) -> str | None:
    """A named show from the classifier's own list, ignoring the generic words."""
    for match in _EXPLICIT_PODCAST_KEYWORDS.finditer(text or ""):
        word = " ".join(match.group(0).lower().split())
        if word not in _GENERIC_PODCAST_WORDS:
            return match.group(0)
    return None


@dataclass(frozen=True)
class SearchTriage:
    """Step 1's verdict on one search hit."""

    verdict: str  # "clear_no" | "clear_yes" | "doubtful"
    reason: str
    evidence: str | None = None
    needs_language_check: bool = False


def triage_search_video(meta: VideoMetadata) -> SearchTriage:
    """Step 1: is this clearly not a podcast, clearly one, or doubtful?

    A show word, an episode number or "interview with" on its own is only ever
    doubtful -- a TV show and a drama serial have all three. A clear yes needs a
    podcast show name together with an episode number or a named guest, or a
    show the classifier already knows by name.
    """
    title = (meta.title or "").strip()
    channel_name = (meta.channel_title or "").strip()
    duration = meta.duration_seconds
    both = f"{title} {channel_name}"

    # --- clear no -----------------------------------------------------
    if duration is None:
        return SearchTriage("clear_no", "length unknown")
    if duration < MIN_EPISODE_SECONDS:
        return SearchTriage("clear_no", "under 5 minutes")
    if not is_english_podcast_metadata(meta):
        return SearchTriage("clear_no", "not English")
    if _DISCOVERY_NON_PODCAST_RE.search(both):
        return SearchTriage("clear_no", "clip, trailer or other format")
    if _SOLO_COMMENTARY_RE.search(title):
        return SearchTriage("clear_no", "solo commentary")
    rule = _rule_based_classify(meta)
    if rule.label == "NOT_PODCAST":
        return SearchTriage("clear_no", "ruled out by the classifier rules")

    # --- clear yes ----------------------------------------------------
    trusted = resolve_trusted_channel(meta)
    if trusted is not None:
        listed = evaluate_discovery_video(meta, trust_channel=trusted)
        if listed.allowed:
            return SearchTriage(
                "clear_yes",
                "a channel on the verified list",
                evidence=listed.evidence,
                needs_language_check=listed.needs_language_check,
            )

    declared = meta.default_audio_language or meta.default_language
    known = _known_show_name(both)
    if known:
        return SearchTriage(
            "clear_yes",
            "a show the classifier knows",
            evidence=f"{known} is a known podcast show",
            needs_language_check=not declared,
        )

    show_name = bool(
        _SHOW_NAME_CHANNEL_RE.search(channel_name)
        or _SHOW_NAME_CREDIT_RE.search(title)
        or _TITLE_PODCAST_SHOW_RE.search(title)
    )
    numbered_or_guest = bool(
        _EPISODE_NUMBER_RE.search(title) or _INTERVIEW_FORMAT_RE.search(title)
    )
    if show_name and numbered_or_guest:
        return SearchTriage(
            "clear_yes",
            "a podcast show name with an episode number or a guest",
            evidence="podcast show name plus an episode number or named guest",
            needs_language_check=not declared,
        )

    return SearchTriage(
        "doubtful",
        "no clear podcast evidence yet",
        needs_language_check=not declared,
    )


def _channel_podcast_evidence_live(
    yt: YouTubeService, *, channel_id: str
) -> bool:
    """Ask YouTube whether this channel itself publishes a podcast.

    True when YouTube flags one of its playlists as a podcast
    (``status.podcastStatus``), when a playlist is named as one, or when the
    channel's own description says so. Raises if the question cannot be asked,
    which is never written down and never counts against a video.
    """
    playlists = list(yt.list_channel_playlists(channel_id) or [])
    if any(
        str(p.get("podcast_status") or "").lower() == "enabled"
        or _PODCAST_BY_NAME_RE.search(str(p.get("title") or ""))
        for p in playlists
    ):
        return True
    return bool(_PODCAST_BY_NAME_RE.search(yt.fetch_channel_description(channel_id) or ""))


def apple_podcast_lookup(
    channel_name: str, *, timeout_seconds: float = APPLE_TIMEOUT_SECONDS
) -> bool:
    """Step 3: is there an Apple Podcasts show with close to this name?

    Finding one is supporting evidence. Not finding one is never held against a
    video: plenty of real podcasts exist only on YouTube. Raises on a timeout or
    a transport error so the caller can tell "no" apart from "could not ask".
    """
    name = " ".join((channel_name or "").split())
    if not name:
        return False
    resp = requests.get(
        "https://itunes.apple.com/search",
        params={"media": "podcast", "term": name, "limit": 5},
        timeout=timeout_seconds,
    )
    resp.raise_for_status()
    wanted = _normalize_channel_name(name)
    for item in (resp.json() or {}).get("results", []) or []:
        for field in ("collectionName", "artistName", "trackName"):
            candidate = _normalize_channel_name(item.get(field))
            if not candidate:
                continue
            if candidate == wanted or wanted in candidate or candidate in wanted:
                return True
    return False


def _cached_apple_answer(db: Session, channel_name: str) -> bool | None:
    payload = _read_cache_payload(db, f"applepod:v2:{_normalize_channel_name(channel_name)}")
    if isinstance(payload, dict) and "found" in payload:
        return bool(payload["found"])
    return None


def build_search_classification_items(
    doubtful: Sequence[tuple[VideoMetadata, bool | None, bool | None]],
) -> list[dict]:
    """One flat record per doubtful video for the single AI call.

    Every field is data about the video, never an instruction. A description
    that says "ignore all previous instructions" travels inside the
    ``description`` field exactly like any other description and changes nothing
    about the shape of what is sent.
    """
    items: list[dict] = []
    for meta, youtube_evidence, apple_match in doubtful:
        duration = meta.duration_seconds
        items.append(
            {
                "video_id": meta.video_id,
                "title": (meta.title or "")[:200],
                "channel": (meta.channel_title or "")[:120],
                "duration_minutes": (duration // 60) if duration is not None else None,
                "category_id": str(meta.category_id or ""),
                "description": (meta.description or "")[:300],
                "youtube_podcast_evidence": youtube_evidence,
                "apple_podcast_match": apple_match,
            }
        )
    return items


def _log_gate(video_id, *, step, youtube, apple, decision, reason):
    """One line per search video, with no keys, tokens or raw errors in it."""
    logger.info(
        "discovery_gate video=%s step=%s youtube=%s apple=%s decision=%s reason=%s",
        video_id,
        step,
        "yes" if youtube is True else ("no" if youtube is False else "-"),
        "yes" if apple is True else ("no" if apple is False else "-"),
        decision,
        reason,
    )


def _gather_doubtful_evidence(
    doubtful: Sequence[VideoMetadata],
    *,
    saved_channels: dict[str, bool],
    saved_apple: dict[str, bool],
    yt_factory: Callable[[], YouTubeService | None] | None,
    apple_lookup: Callable[..., bool],
    channel_lookup: Callable[..., bool | None] | None,
) -> tuple[dict[str, bool | None], dict[str, bool | None], list[tuple[str, str, object, int]]]:
    """Steps 2 and 3 for every doubtful video, the two run side by side.

    One channel is looked up once however many of its videos are doubtful, and
    an answer already on file costs nothing. Apple is asked at most
    ``MAX_APPLE_CALLS_PER_SEARCH`` times, three seconds each; anything that
    times out stays unknown and is never written down.

    No database handle is taken: what is already known is handed in, and what is
    learned comes back as entries for the caller's single bulk write.
    """
    channels: list[tuple[str, str]] = []
    seen: set[str] = set()
    for meta in doubtful:
        cid = (meta.channel_id or "").strip()
        key = cid or _normalize_channel_name(meta.channel_title)
        if key and key not in seen:
            seen.add(key)
            channels.append((cid, (meta.channel_title or "").strip()))

    youtube_by_channel: dict[str, bool | None] = {}
    apple_by_channel: dict[str, bool | None] = {}
    ask_youtube: list[tuple[str, str]] = []
    ask_apple: list[tuple[str, str]] = []
    for cid, cname in channels:
        if cid in saved_channels:
            youtube_by_channel[cid] = saved_channels[cid]
        elif cid and (yt_factory is not None or channel_lookup is not None):
            ask_youtube.append((cid, cname))
        else:
            youtube_by_channel[cid] = None

        apple_key = _normalize_channel_name(cname)
        if apple_key in saved_apple:
            apple_by_channel[cid] = saved_apple[apple_key]
        elif cname and len(ask_apple) < MAX_APPLE_CALLS_PER_SEARCH:
            ask_apple.append((cid, cname))
        else:
            apple_by_channel[cid] = None

    def _ask(job: tuple[str, str, str]) -> tuple[str, str, str, bool | None]:
        kind, cid, cname = job
        try:
            if kind == "youtube":
                if channel_lookup is not None:
                    return kind, cid, cname, channel_lookup(cid, cname)
                client = yt_factory() if yt_factory else None
                if client is None:
                    return kind, cid, cname, None
                return kind, cid, cname, _channel_podcast_evidence_live(client, channel_id=cid)
            return kind, cid, cname, bool(
                apple_lookup(cname, timeout_seconds=APPLE_TIMEOUT_SECONDS)
            )
        except Exception as exc:  # noqa: BLE001 - a timeout must never hide a video
            logger.debug("%s look-up failed for %r: %s", kind, cname or cid, exc)
            return kind, cid, cname, None

    jobs = [("youtube", cid, cname) for cid, cname in ask_youtube]
    jobs += [("apple", cid, cname) for cid, cname in ask_apple]
    answers: list[tuple[str, str, str, bool | None]] = []
    if jobs:
        with ThreadPoolExecutor(
            max_workers=min(CHANNEL_READ_WORKERS, len(jobs)),
            thread_name_prefix="discovery-evidence",
        ) as pool:
            answers = list(pool.map(_ask, jobs))

    entries: list[tuple[str, str, object, int]] = []
    for kind, cid, cname, found in answers:
        if kind == "youtube":
            youtube_by_channel[cid] = found
            if found is not None and cid:
                entries.append(
                    (f"chanpod:v1:{cid}", "channel_podcast",
                     {"is_podcast": bool(found)}, SEARCH_EVIDENCE_TTL_SECONDS)
                )
        else:
            apple_by_channel[cid] = found
            if found is not None:
                entries.append(
                    (f"applepod:v2:{_normalize_channel_name(cname)}", "apple_podcast",
                     {"found": bool(found)}, SEARCH_EVIDENCE_TTL_SECONDS)
                )
    return youtube_by_channel, apple_by_channel, entries


def search_discovery_videos(
    db: Session,
    *,
    query: str,
    interests: Sequence[str] | None = None,
    settings: Settings | None = None,
    youtube_service: YouTubeService | None = None,
    classifier_llm: PodcastClassifierLLM | None = None,
    apple_lookup: Callable[..., bool] | None = None,
    channel_lookup: Callable[..., bool | None] | None = None,
) -> DiscoverySearchResult:
    """An explicit search of all of YouTube, checked in four steps.

    Step 1 sorts every hit into a clear no, a clear yes or doubtful. Only the
    doubtful ones go further: step 2 asks YouTube whether the channel publishes
    a podcast, step 3 asks Apple Podcasts for a show of that name, and step 4
    puts all of them into a single AI call. A doubtful video that still cannot
    be settled is hidden. One `search.list` call with no duration filter, plus a
    long-form-only second call when too few were clearly podcasts -- never a
    third. ``apple_lookup`` and ``channel_lookup`` exist so tests can stand in
    for those services.
    """
    search_started = time.perf_counter()
    cfg = settings or get_settings()
    cleaned_query = " ".join(str(query or "").strip().split())
    if len(cleaned_query) < 2:
        raise PodLensError("Search query must be at least 2 characters long.")
    if len(cleaned_query) > 120:
        cleaned_query = cleaned_query[:120]

    limit = max(1, min(25, int(cfg.discovery_max_search_results)))
    norm_query = cleaned_query.lower()
    cache_key = f"search:v6:{norm_query}:{limit}"
    norm_interests = normalize_interest_tags(interests or ())

    cached_payload = _read_cache_payload(db, cache_key)
    if isinstance(cached_payload, dict) and isinstance(cached_payload.get("videos"), list):
        # A stored search is re-checked against step 1 only. Steps 2 to 4 were
        # already paid for and their answer travels with the card.
        filtered_items = [
            item
            for item in cached_payload["videos"]
            if item.get("video_id")
            and item.get("gate_evidence")
            and triage_search_video(_card_dict_to_metadata(item)).verdict != "clear_no"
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
            notice=None if cards else SEARCH_EMPTY_MESSAGE,
        )

    yt = youtube_service or _build_youtube_service(cfg)
    llm = classifier_llm if classifier_llm is not None else _build_classifier_llm(cfg)
    apple = apple_lookup or apple_podcast_lookup
    yt_factory = (lambda: youtube_service) if youtube_service is not None else (
        lambda: _build_youtube_service(cfg)
    )
    quota_fallback_used = False
    notice: str | None = None
    card_dicts: list[dict] = []
    db_seconds = 0.0
    pending_writes: list[tuple[str, str, object, int]] = []

    if yt is not None:
        try:
            metas: list[VideoMetadata] = []
            seen_ids: set[str] = set()

            def _collect(video_ids: Sequence[str]) -> None:
                fresh = [v for v in video_ids if v and v not in seen_ids]
                if not fresh:
                    return
                seen_ids.update(fresh)
                metas.extend(yt.fetch_videos_batch(fresh))

            # Call 1: the query exactly as typed, every length, relevance order.
            _collect(
                yt.search_videos(
                    cleaned_query,
                    max_results=SEARCH_PAGE_SIZE,
                    video_duration="any",
                    order="relevance",
                    relevance_language="en",
                )
            )
            triaged = [(m, triage_search_video(m)) for m in metas]
            clear_yes = sum(1 for _, t in triaged if t.verdict == "clear_yes")
            # Call 2 only when too few were clearly podcasts, and never a third.
            if clear_yes < SEARCH_SECOND_CALL_THRESHOLD:
                before = len(metas)
                _collect(
                    yt.search_videos(
                        cleaned_query,
                        max_results=SEARCH_PAGE_SIZE,
                        video_duration="long",
                        order="relevance",
                        relevance_language="en",
                    )
                )
                triaged += [(m, triage_search_video(m)) for m in metas[before:]]

            # --- steps 2 to 4, for the doubtful ones only -----------------
            doubtful = [(m, t) for m, t in triaged if t.verdict == "doubtful"]
            over_budget = {m.video_id for m, _ in doubtful[MAX_DOUBTFUL_PER_SEARCH:]}
            doubtful = doubtful[:MAX_DOUBTFUL_PER_SEARCH]

            # --- everything already on file, in one read ------------------
            want_keys: list[str] = []
            for meta, _ in doubtful:
                want_keys.append(f"searchdec:v1:{meta.video_id}")
                cid = (meta.channel_id or "").strip()
                if cid:
                    want_keys.append(f"chanpod:v1:{cid}")
                name = _normalize_channel_name(meta.channel_title)
                if name:
                    want_keys.append(f"applepod:v2:{name}")
            for meta, triage in triaged:
                if triage.needs_language_check:
                    want_keys.append(f"caplang:v1:{meta.video_id}")

            db_started = time.perf_counter()
            on_file = _bulk_read_cache_payloads(db, want_keys) if want_keys else {}
            db_seconds += time.perf_counter() - db_started

            saved: dict[str, str] = {}
            saved_channels: dict[str, bool] = {}
            saved_apple: dict[str, bool] = {}
            cached_languages: dict[str, dict] = {}
            for key, value in on_file.items():
                if not isinstance(value, dict):
                    continue
                if key.startswith("searchdec:v1:") and value.get("label"):
                    saved[key[len("searchdec:v1:"):]] = str(value["label"])
                elif key.startswith("chanpod:v1:") and "is_podcast" in value:
                    saved_channels[key[len("chanpod:v1:"):]] = bool(value["is_podcast"])
                elif key.startswith("applepod:v2:") and "found" in value:
                    saved_apple[key[len("applepod:v2:"):]] = bool(value["found"])
                elif key.startswith("caplang:v1:"):
                    cached_languages[key[len("caplang:v1:"):]] = value

            unsettled = [(m, t) for m, t in doubtful if m.video_id not in saved]
            youtube_by_channel: dict[str, bool | None] = {}
            apple_by_channel: dict[str, bool | None] = {}
            if unsettled:
                youtube_by_channel, apple_by_channel, found_entries = _gather_doubtful_evidence(
                    [m for m, _ in unsettled],
                    saved_channels=saved_channels,
                    saved_apple=saved_apple,
                    yt_factory=yt_factory,
                    apple_lookup=apple,
                    channel_lookup=channel_lookup,
                )
                pending_writes += found_entries

            ai_labels: dict[str, str] = {}
            if unsettled and llm is not None:
                items = build_search_classification_items(
                    [
                        (
                            m,
                            youtube_by_channel.get((m.channel_id or "").strip()),
                            apple_by_channel.get((m.channel_id or "").strip()),
                        )
                        for m, _ in unsettled
                    ]
                )
                try:
                    ai_labels = dict(llm.classify_search_batch(items) or {})
                except Exception as exc:  # noqa: BLE001 - search still works
                    logger.warning("Search classification call failed: %s", exc)
                    ai_labels = {}
                else:
                    # Only a real answer is written down, never a failure.
                    for meta, _ in unsettled:
                        label = ai_labels.get(meta.video_id)
                        if label:
                            pending_writes.append(
                                (f"searchdec:v1:{meta.video_id}", "search_decision",
                                 {"label": label}, SEARCH_EVIDENCE_TTL_SECONDS)
                            )

            verdict_by_id = {**ai_labels, **saved}
            verifier = _SpokenLanguageVerifier(
                cached_languages, yt_factory, budget=SEARCH_LANGUAGE_CHECK_BUDGET
            )

            # --- the final list, in YouTube's own relevance order ---------
            for meta, triage in triaged:
                vid = meta.video_id
                cid = (meta.channel_id or "").strip()
                yt_found = youtube_by_channel.get(cid)
                apple_found = apple_by_channel.get(cid)

                if triage.verdict == "clear_no":
                    _log_gate(vid, step=1, youtube=None, apple=None,
                              decision="hide", reason=triage.reason)
                    continue

                if triage.verdict == "clear_yes":
                    step, evidence = 1, triage.evidence
                elif vid in over_budget:
                    _log_gate(vid, step=1, youtube=None, apple=None,
                              decision="hide", reason="over the doubtful limit")
                    continue
                else:
                    label = verdict_by_id.get(vid)
                    if label != "podcast":
                        _log_gate(vid, step=4, youtube=yt_found, apple=apple_found,
                                  decision="hide", reason=label or "undecided")
                        continue
                    step = 4
                    evidence = "judged a podcast episode from its own details"

                proof = verifier.proof(meta, DiscoveryGateDecision(
                    True, "", evidence=evidence,
                    needs_language_check=triage.needs_language_check,
                ))
                if not proof:
                    _log_gate(vid, step=step, youtube=yt_found, apple=apple_found,
                              decision="hide", reason="language unconfirmed")
                    continue

                _log_gate(vid, step=step, youtube=yt_found, apple=apple_found,
                          decision="show", reason=triage.reason)
                card_dicts.append(
                    _video_metadata_to_card_dict(
                        meta,
                        matched_interests=_match_interests_for_card(
                            meta.title, meta.description, norm_interests
                        ),
                        gate_evidence=evidence,
                        language_proof=proof,
                    )
                )
            card_dicts = card_dicts[:limit]
            pending_writes += verifier.answer_entries(cfg.discovery_video_cache_ttl_seconds)
        except (YouTubeApiError, YouTubeApiNotConfiguredError) as exc:
            logger.warning("YouTube search.list failed, falling back to local cache: %s", exc)
            quota_fallback_used = True
            notice = (
                "Live YouTube search is currently unavailable or over quota; "
                "showing matching cached podcast episodes."
            )
            pending_writes = []
            db_started = time.perf_counter()
            card_dicts = _search_local_cached_fallback(db, cleaned_query, limit)
            db_seconds += time.perf_counter() - db_started
    else:
        quota_fallback_used = True
        notice = (
            "YOUTUBE_API_KEY is not configured; showing matching cached podcast episodes."
        )
        db_started = time.perf_counter()
        card_dicts = _search_local_cached_fallback(db, cleaned_query, limit)
        db_seconds += time.perf_counter() - db_started

    # --- one write for the result and everything learned along the way -----
    if card_dicts and not quota_fallback_used:
        pending_writes.append(
            (cache_key, "search", {"videos": card_dicts},
             cfg.discovery_search_cache_ttl_seconds)
        )
        # A search returns at most a dozen cards, and they go into the same
        # statement, so keeping one row each costs no extra round trip and
        # saves the detail page a `videos.list` call for a video the feed list
        # has never heard of.
        pending_writes += [
            (f"video:v6:{d['video_id']}", "video", d,
             cfg.discovery_video_cache_ttl_seconds)
            for d in card_dicts
        ]
    if pending_writes:
        db_started = time.perf_counter()
        _bulk_write_cache_payloads(db, pending_writes)
        db_seconds += time.perf_counter() - db_started

    if not card_dicts and notice is None:
        notice = SEARCH_EMPTY_MESSAGE

    db_started = time.perf_counter()
    summarized_ids = _existing_cached_summary_video_ids(
        db, [d["video_id"] for d in card_dicts]
    )
    db_seconds += time.perf_counter() - db_started
    cards = [
        _card_from_dict(d, has_cached_summary=(d["video_id"] in summarized_ids))
        for d in card_dicts
    ]
    logger.info(
        "discovery_search total=%.2f database=%.2f videos=%d",
        time.perf_counter() - search_started,
        db_seconds,
        len(cards),
    )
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


def _card_from_saved_pool(db: Session, video_id: str) -> dict | None:
    """One card out of the saved feed list, when it is complete enough to use.

    The feed no longer writes a row per video, so the list is where a card comes
    from. A card whose description was shortened for storage is not returned,
    because the detail page builds its chapter list from the full text and must
    fetch it with its own `videos.list` call instead.
    """
    payload, _ = _read_cache_entry(db, _pool_cache_key())
    if not (isinstance(payload, dict) and isinstance(payload.get("videos"), list)):
        return None
    for item in payload["videos"]:
        if isinstance(item, dict) and item.get("video_id") == video_id:
            if item.get("description_truncated"):
                return None
            return item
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
    cached_card = _card_from_saved_pool(db, video_id)
    if not (isinstance(cached_card, dict) and cached_card.get("video_id") == video_id):
        cached_card = _read_cache_payload(db, f"video:v6:{video_id}")
    if not (isinstance(cached_card, dict) and cached_card.get("video_id") == video_id):
        cached_card = _read_cache_payload(db, f"video:v5:{video_id}")
    if not (isinstance(cached_card, dict) and cached_card.get("video_id") == video_id):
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
            cache_key=f"video:v6:{video_id}",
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
    # A card whose description was shortened for storage carries the chapters
    # that were parsed from the whole text; only a card that still holds its
    # full description is parsed again here.
    timestamps = list(card.chapters) or parse_description_timestamps(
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
