"""Unit tests for quota-safe YouTube discovery, description timestamps, and whole-video Groq summaries."""
from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import json
import time
from datetime import datetime, timezone
from threading import Event
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.core.exceptions import (
    LLMNotConfiguredError,
    PodLensError,
    TranscriptUnavailableError,
    YouTubeApiError,
)
from app.database import repository
from app.models.database_models import (
    Base,
    Transcript,
    TranscriptSourceType,
    TranscriptSummary,
    TranscriptSummaryStatus,
)
from app.services.caption_service import CaptionAcquisitionOutcome, YouTubeCaptionService
from app.services.discovery_service import (
    get_discovery_feed,
    select_topic_quote,
    get_discovery_video_detail,
    get_existing_whole_video_summary,
    is_english_podcast_metadata,
    is_strict_podcast_metadata,
    parse_description_timestamps,
    search_discovery_videos,
)
from app.services.discovery_summary_service import (
    SUMMARY_BUSY_MESSAGE,
    clean_topic_label,
    clean_topic_text,
    SummaryProviderBusyError,
    _call_groq_json_with_fallback,
    _select_chronological_coverage_text,
    generate_whole_video_summary,
    get_topics_status,
    reset_topics_jobs_for_testing,
    start_topics_job,
    wait_for_topics_jobs,
)
from app.services.podcast_classifier import ClassificationResult
from app.services.youtube_service import VideoMetadata, YouTubeService


@pytest.fixture()
def sqlite_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    yield Session
    engine.dispose()


def _meta(
    video_id: str,
    *,
    title: str = "AI Frontier Episode",
    channel_title: str = "Lex Fridman Podcast",
    channel_id: str = "UCSHZKyawb77ixDdsGog4iWA",
    description: str | None = None,
    duration_seconds: int | None = 3600,
    category_id: str | None = "22",
    default_language: str | None = None,
    default_audio_language: str | None = None,
) -> VideoMetadata:
    return VideoMetadata(
        video_id=video_id,
        title=title,
        channel_title=channel_title,
        channel_id=channel_id,
        description=description,
        published_at=datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc),
        thumbnail_url=f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
        view_count=125000,
        like_count=4500,
        comment_count=320,
        comments_disabled=False,
        category_id=category_id,
        duration_seconds=duration_seconds,
        default_language=default_language,
        default_audio_language=default_audio_language,
    )


# ---------------------------------------------------------------------------
# A. Description Timestamp Parsing
# ---------------------------------------------------------------------------


def test_parse_description_timestamps_extracts_standard_and_end_chapters():
    desc = """
    Great conversation today!
    0:00 Intro and background
    05:30 - Scaling laws vs reasoning
    [1:02:15] Agents & tool use
    (1:15:00) Safety and alignment
    Final Q&A - 1:30:00
    """
    parsed = parse_description_timestamps(desc, duration_seconds=6000)
    assert [(t.seconds, t.formatted_time, t.label) for t in parsed] == [
        (0, "00:00", "Intro and background"),
        (330, "05:30", "Scaling laws vs reasoning"),
        (3735, "1:02:15", "Agents & tool use"),
        (4500, "1:15:00", "Safety and alignment"),
        (5400, "1:30:00", "Final Q&A"),
    ]


def test_parse_description_timestamps_filters_invalid_and_beyond_duration():
    desc = """
    00:00 Opening
    00:75 Bad seconds
    2:50:00 Beyond known duration
    00:00 Duplicate zero should be ignored
    Not a timestamp 2026:12 text
    """
    parsed = parse_description_timestamps(desc, duration_seconds=1800)
    assert [(t.seconds, t.label) for t in parsed] == [(0, "Opening")]
    assert parse_description_timestamps(None) == []
    assert parse_description_timestamps("Plain description without chapters.") == []


# ---------------------------------------------------------------------------
# B. YouTubeService Batch, Uploads & Search Helpers
# ---------------------------------------------------------------------------


def test_youtube_service_fetch_videos_batch_and_channel_uploads():
    mock_client = MagicMock()
    mock_client.videos.return_value.list.return_value.execute.return_value = {
        "items": [
            {
                "id": "vid11111111",
                "snippet": {
                    "title": "Ep 1",
                    "channelTitle": "Chan",
                    "channelId": "UC12345",
                    "description": "00:00 Start",
                    "thumbnails": {"high": {"url": "https://img/1.jpg"}},
                },
                "statistics": {"viewCount": "100", "likeCount": "10", "commentCount": "2"},
                "contentDetails": {"duration": "PT45M"},
            }
        ]
    }
    mock_client.playlistItems.return_value.list.return_value.execute.return_value = {
        "items": [{"contentDetails": {"videoId": "vid11111111"}}]
    }
    mock_client.search.return_value.list.return_value.execute.return_value = {
        "items": [{"id": {"videoId": "vid11111111"}}]
    }

    svc = YouTubeService(api_key="fake-key")
    svc._client = mock_client

    uploads = svc.fetch_channel_uploads("UCabcd1234", max_results=5)
    assert uploads == ["vid11111111"]
    mock_client.playlistItems.return_value.list.assert_called_once_with(
        part="contentDetails", playlistId="UUabcd1234", maxResults=5
    )

    metas = svc.fetch_videos_batch(["vid11111111", "vid11111111"])
    assert len(metas) == 1
    assert metas[0].duration_seconds == 2700
    assert metas[0].description == "00:00 Start"

    searched = svc.search_videos("ai alignment", max_results=4)
    assert searched == ["vid11111111"]


# ---------------------------------------------------------------------------
# C. Quota-Safe Feed & Search Caching
# ---------------------------------------------------------------------------


def test_discovery_feed_uses_rss_plus_batch_and_caches_without_rehitting_youtube(db_session):
    settings = Settings(_env_file=None, youtube_api_key="yt-key")
    yt = MagicMock(spec=YouTubeService)
    yt.fetch_videos_batch.return_value = [
        _meta(
            "podcastvid01",
            title="Deep Learning & AI Agents",
            description="00:00 Intro\n10:00 Agents",
            duration_seconds=3200,
        ),
        _meta(
            "shortclip001",
            title="YouTube Short Clip",
            duration_seconds=45,  # filtered out (<180s)
        ),
    ]

    rss_calls = 0

    def _rss(cid: str, cname: str) -> list[VideoMetadata]:
        nonlocal rss_calls
        rss_calls += 1
        return [
            _meta("podcastvid01", channel_id=cid, channel_title=cname, duration_seconds=None),
            _meta("shortclip001", channel_id=cid, channel_title=cname, duration_seconds=None),
        ]

    res1 = get_discovery_feed(
        db_session, interests=["ai-tech"], settings=settings, youtube_service=yt, rss_fetcher=_rss
    )
    assert res1.from_cache is False
    assert len(res1.videos) == 1
    assert res1.videos[0].video_id == "podcastvid01"
    assert res1.videos[0].has_description_timestamps is True
    assert res1.videos[0].timestamp_count == 2
    assert yt.search_videos.call_count == 0
    assert yt.fetch_videos_batch.call_count == 1
    first_rss_calls = rss_calls
    assert first_rss_calls > 0

    # Second call with same interests must hit SQLite cache (0 RSS, 0 YouTube API calls)
    res2 = get_discovery_feed(
        db_session, interests=["ai-tech"], settings=settings, youtube_service=yt, rss_fetcher=_rss
    )
    assert res2.from_cache is True
    assert len(res2.videos) == 1
    assert yt.fetch_videos_batch.call_count == 1
    assert rss_calls == first_rss_calls


def test_discovery_search_caches_results_and_falls_back_on_quota_error(db_session):
    settings = Settings(_env_file=None, youtube_api_key="yt-key")
    yt = MagicMock(spec=YouTubeService)
    yt.search_videos.return_value = ["podsearch01"]
    yt.fetch_videos_batch.return_value = [
        _meta(
            "podsearch01",
            title="Transformers Explained Podcast",
            description="00:00 Attention\n12:00 Scaling",
        )
    ]

    r1 = search_discovery_videos(
        db_session, query="  Transformers   Explained ", settings=settings, youtube_service=yt
    )
    assert r1.from_cache is False
    assert len(r1.videos) == 1
    assert yt.search_videos.call_count == 1
    yt.search_videos.assert_called_once_with(
        "Transformers Explained english podcast",
        max_results=24,
        video_duration="long",
        relevance_language="en",
    )
    assert yt.fetch_videos_batch.call_count == 1

    # Normalized repeat query hits cache (0 YouTube quota units!)
    r2 = search_discovery_videos(
        db_session, query="transformers explained", settings=settings, youtube_service=yt
    )
    assert r2.from_cache is True
    assert yt.search_videos.call_count == 1

    # Opening video detail for cached search result uses 0 additional YouTube API units
    detail = get_discovery_video_detail(db_session, video_id="podsearch01", settings=settings, youtube_service=yt)
    assert detail.from_cache is True
    assert yt.fetch_video_metadata.call_count == 0
    assert [t.seconds for t in detail.timestamps] == [0, 720]

    # New query when YouTube hits quotaExceeded falls back cleanly to local cached entries
    yt.search_videos.side_effect = YouTubeApiError("YouTube API quota exceeded.")
    r3 = search_discovery_videos(
        db_session, query="Attention", settings=settings, youtube_service=yt
    )
    assert r3.quota_fallback_used is True
    assert len(r3.videos) == 1
    assert r3.videos[0].video_id == "podsearch01"


def test_discovery_search_rejects_tiny_queries(db_session):
    with pytest.raises(PodLensError):
        search_discovery_videos(db_session, query="a")


def test_discovery_strictly_filters_non_podcasts_from_feed_and_search(db_session):
    settings = Settings(_env_file=None, youtube_api_key="yt-key")
    yt = MagicMock(spec=YouTubeService)
    yt.search_videos.return_value = [
        "upsc_lec001",
        "vlog_short1",
        "uncert_vid1",
        "real_pod001",
    ]
    yt.fetch_videos_batch.return_value = [
        _meta(
            "upsc_lec001",
            title="Atomic & Nuclear Power Plants in India | Static GK | UPSC Prelims",
            channel_title="Exam Prep Academy",
            channel_id="UC_EXAM",
            duration_seconds=1900,
        ),
        _meta(
            "vlog_short1",
            title="I Built a Robot | Daily Vlog",
            channel_title="Tech Vlog",
            channel_id="UC_VLOG",
            duration_seconds=800,
        ),
        _meta(
            "uncert_vid1",
            title="How Nuclear Reactors Cool Down",
            channel_title="Engineering Channel",
            channel_id="UC_ENG",
            duration_seconds=1800,
        ),
        _meta(
            "real_pod001",
            title="Nuclear Fusion & Atomic Energy Future | Podcast #214",
            channel_title="Frontier Science Podcast",
            channel_id="UC_POD",
            duration_seconds=4800,
        ),
    ]

    mock_cls = MagicMock()
    mock_cls.is_configured.return_value = True
    mock_cls.classify.return_value = ClassificationResult("NOT_PODCAST", "Not a podcast")

    res = search_discovery_videos(
        db_session,
        query="atomic energy",
        settings=settings,
        youtube_service=yt,
        classifier_llm=mock_cls,
    )
    assert [v.video_id for v in res.videos] == ["real_pod001"]
    assert not is_strict_podcast_metadata(
        _meta("ed_short", title="How to walk correctly - TED-Ed", duration_seconds=342, category_id="27"),
        known_podcast_channel=True,
    )


def test_discovery_excludes_conference_3dueKjG3bXo_from_search_and_local_fallback(db_session):
    # Even if a legacy non-podcast row exists in DB, local fallback and live search must exclude it.
    non_pod = _meta(
        "3dueKjG3bXo",
        title="Preparing for the Next Major Collapse - ITC Conference 2026",
        channel_title="Benjamin Cowen",
        channel_id="UC_ITC",
        description="The ITC Conference came to Miami on November 20-22, 2026.",
        duration_seconds=3060,
        category_id="25",
    )
    repository.get_or_create_video(
        db_session, non_pod, url="https://www.youtube.com/watch?v=3dueKjG3bXo"
    )
    db_session.commit()

    settings = Settings(_env_file=None, youtube_api_key="yt-key")
    yt = MagicMock(spec=YouTubeService)
    yt.search_videos.return_value = ["3dueKjG3bXo", "real_macro1"]
    yt.fetch_videos_batch.return_value = [
        non_pod,
        _meta(
            "real_macro1",
            title="Ep. 142 - Macro Cycles & Inflation Outlook",
            channel_title="Macro Matters",
            channel_id="UC_MACRO",
            duration_seconds=3600,
        ),
    ]

    res = search_discovery_videos(
        db_session, query="major collapse", settings=settings, youtube_service=yt
    )
    assert [v.video_id for v in res.videos] == ["real_macro1"]

    # Quota fallback local search must NOT surface the legacy 3dueKjG3bXo video row either
    yt.search_videos.side_effect = YouTubeApiError("quotaExceeded")
    fallback_res = search_discovery_videos(
        db_session, query="ITC Conference", settings=settings, youtube_service=yt
    )
    assert "3dueKjG3bXo" not in [v.video_id for v in fallback_res.videos]


def test_discovery_strictly_rejects_hindi_urdu_and_non_english_podcasts(db_session):
    assert not is_english_podcast_metadata(
        _meta("hi_aud01", title="AI Podcast #45", default_audio_language="hi")
    )
    assert not is_english_podcast_metadata(
        _meta("ur_aud01", title="Tech Talk Podcast", default_language="ur")
    )
    assert not is_english_podcast_metadata(
        _meta("hi_lbl01", title="Black Holes & Space | Full Podcast in Hindi")
    )
    assert not is_english_podcast_metadata(
        _meta("ur_lbl01", title="Future of Pakistan Tech (Urdu Podcast)")
    )
    assert not is_english_podcast_metadata(
        _meta("hi_scr01", title="एआई और भविष्य Podcast")
    )
    assert not is_english_podcast_metadata(
        _meta("ur_scr01", title="پاکستان ٹیک پوڈکاسٹ")
    )
    assert not is_english_podcast_metadata(
        _meta("rom_hi01", title="Kya AI Duniya Badal Dega? | Kaise Kaam Karta Hai Podcast")
    )
    assert is_english_podcast_metadata(
        _meta(
            "en_pod01",
            title="The Future of Robotics & Artificial Intelligence | Podcast #104",
            default_audio_language="en-US",
        )
    )

    settings = Settings(_env_file=None, youtube_api_key="yt-key")
    yt = MagicMock(spec=YouTubeService)
    yt.search_videos.return_value = ["hi_aud01", "rom_hi01", "en_pod01"]
    yt.fetch_videos_batch.return_value = [
        _meta("hi_aud01", title="Future Tech Podcast #10", default_audio_language="hi", duration_seconds=3000),
        _meta("rom_hi01", title="Kya AI Duniya Badal Dega | Podcast", duration_seconds=3200),
        _meta("en_pod01", title="Future Tech Podcast #11", default_audio_language="en", duration_seconds=3400),
    ]
    res = search_discovery_videos(
        db_session, query="future tech", settings=settings, youtube_service=yt
    )
    assert [v.video_id for v in res.videos] == ["en_pod01"]


# ---------------------------------------------------------------------------
# D. Whole-Video Summary (Transcript + Groq, Never Comments)
# ---------------------------------------------------------------------------


def test_generate_whole_video_summary_requires_groq_key_and_uses_metadata_fallback_when_no_captions(
    sqlite_session_factory,
    monkeypatch,
):
    settings_no_key = Settings(_env_file=None, youtube_api_key="yt-key")
    yt = MagicMock(spec=YouTubeService)
    yt.fetch_video_metadata.return_value = _meta(
        "nocapvid001",
        title="No Captions Podcast | Guest",
        description="00:00 Intro\n15:00 Deep Tech",
    )

    with pytest.raises(LLMNotConfiguredError):
        generate_whole_video_summary(
            "nocapvid001",
            session_factory=sqlite_session_factory,
            settings=settings_no_key,
            youtube_service=yt,
        )

    settings_with_groq = Settings(
        _env_file=None, youtube_api_key="yt-key", groq_api_key="gsk_12345678"
    )
    cap_svc = MagicMock()
    cap_svc.acquire_captions.return_value = CaptionAcquisitionOutcome(
        outcome_status="no_captions",
        message="Captions disabled.",
        transcript=None,
    )

    groq_calls = 0

    def _fake_groq(**kwargs):
        nonlocal groq_calls
        groq_calls += 1
        return {
            "executive_summary": "Metadata overview of No Captions Podcast.",
            "detailed_summary": "Detailed overview based on chapters and title.",
            "key_takeaways": ["Covers Deep Tech at 15:00."],
            "topics": [{"label": "Deep Tech", "summary": "Discussed at 15:00"}],
        }

    monkeypatch.setattr("app.services.discovery_summary_service._call_groq_json_with_fallback", _fake_groq)

    fallback = generate_whole_video_summary(
        "nocapvid001",
        session_factory=sqlite_session_factory,
        settings=settings_with_groq,
        youtube_service=yt,
        caption_service=cap_svc,
    )
    assert fallback.summary_mode == "metadata_fallback"
    assert fallback.transcript_source == "metadata_fallback"
    assert fallback.executive_summary == "Metadata overview of No Captions Podcast."
    assert groq_calls == 1

    # Second run returns cached metadata overview without re-calling Groq
    fallback_cached = generate_whole_video_summary(
        "nocapvid001",
        session_factory=sqlite_session_factory,
        settings=settings_with_groq,
        youtube_service=yt,
        caption_service=cap_svc,
    )
    assert fallback_cached.cached is True
    assert fallback_cached.summary_mode == "metadata_fallback"
    assert groq_calls == 1


def test_long_podcast_uses_fast_chronological_coverage_summary(sqlite_session_factory, monkeypatch):
    video_id = "longpod0001"
    settings = Settings(_env_file=None, youtube_api_key="yt-key", groq_api_key="gsk_12345678")
    yt = MagicMock(spec=YouTubeService)
    yt.fetch_video_metadata.return_value = _meta(video_id, title="Long Episode", duration_seconds=9000)

    long_segments = [
        {
            "segment_index": i,
            "start_seconds": float(i * 45),
            "end_seconds": float((i + 1) * 45),
            "text": f"Segment {i} covers detailed science and podcast research concepts " + ("word " * 40),
        }
        for i in range(180)
    ]
    cap_svc = MagicMock()

    def _acquire(db, vid, *, preferred_language="en", force_refresh=False):
        video = repository.get_video_by_video_id(db, vid)
        t, _ = repository.create_transcript_with_segments(
            db,
            video,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            raw_content="long",
            segments=long_segments,
            language="en",
            timestamp_available=True,
        )
        db.commit()
        return CaptionAcquisitionOutcome(outcome_status="available", message="ok", transcript=t)

    cap_svc.acquire_captions.side_effect = _acquire

    monkeypatch.setattr(
        "app.services.discovery_summary_service.TopicExtractionService.extract_topics_for_transcript",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "app.services.discovery_summary_service.get_shared_embedding_service",
        lambda **kwargs: MagicMock(),
    )

    seen_prompts = []

    def _fake_groq(**kwargs):
        seen_prompts.append(kwargs["user_prompt"])
        return {
            "executive_summary": "Covers full arc of the 2.5-hour long episode.",
            "detailed_summary": "Detailed chronological summary across start, middle, and end.",
            "key_takeaways": ["Covers Segment 0 through the finale."],
        }

    monkeypatch.setattr("app.services.discovery_summary_service._call_groq_json_with_fallback", _fake_groq)

    result = generate_whole_video_summary(
        video_id,
        session_factory=sqlite_session_factory,
        settings=settings,
        youtube_service=yt,
        caption_service=cap_svc,
    )
    assert result.summary_mode == "full_transcript"
    assert result.transcript_source == "youtube_captions"
    assert "full arc" in result.executive_summary
    assert len(seen_prompts) == 1
    assert "[00:00]" in seen_prompts[0]
    assert "[1:" in seen_prompts[0] or "[9" in seen_prompts[0]


# ---------------------------------------------------------------------------
# E. Summary first, topics afterwards
# ---------------------------------------------------------------------------


_SUMMARY_JSON = {
    "executive_summary": "The episode walks from consensus basics to production trade-offs.",
    "detailed_summary": "A longer read across the whole episode, start to finish.",
    "key_takeaways": ["Raft separates leader election cleanly."],
}


def _segments(count: int = 6) -> list[dict]:
    return [
        {
            "segment_index": i,
            "start_seconds": float(i * 60),
            "end_seconds": float((i + 1) * 60),
            "text": f"Part {i} discusses consensus, replication and failure handling.",
        }
        for i in range(count)
    ]


def _caption_service_writing(session_factory, segments: list[dict] | None = None):
    """A caption service that stores a transcript the first time and reuses it after."""
    cap = MagicMock()

    def _acquire(db, vid, *, preferred_language="en", force_refresh=False):
        video = repository.get_video_by_video_id(db, vid)
        existing = (
            repository.resolve_selected_transcript(db, video.id) if video is not None else None
        )
        if existing is not None:
            return CaptionAcquisitionOutcome(
                outcome_status="available",
                message="reused",
                transcript=existing,
                provider_used="existing_database",
            )
        t, _ = repository.create_transcript_with_segments(
            db,
            video,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            raw_content="captions",
            segments=segments or _segments(),
            language="en",
            timestamp_available=True,
        )
        db.commit()
        return CaptionAcquisitionOutcome(
            outcome_status="available",
            message="ok",
            transcript=t,
            provider_used="youtube_transcript_api",
        )

    cap.acquire_captions.side_effect = _acquire
    return cap


def _store_topic(session_factory, transcript_id: int, label: str = "Consensus algorithms") -> None:
    with session_factory() as db:
        transcript = db.get(Transcript, transcript_id)
        repository.replace_topics_for_transcript(
            db,
            transcript,
            [
                {
                    "topic_index": 0,
                    "label": label,
                    "keywords": ["raft", "paxos"],
                    "representative_excerpt": "Compares Raft and Paxos.",
                    "start_seconds": 0.0,
                    "end_seconds": 60.0,
                    "segment_count": 1,
                }
            ],
            topic_segment_map={0: [0]},
        )
        db.commit()


def test_the_summary_is_ready_before_the_topics_step_finishes(
    sqlite_session_factory, monkeypatch
):
    """One LLM call returns a readable summary while topics are still running."""
    reset_topics_jobs_for_testing()
    video_id = "summaryfst1"
    settings = Settings(_env_file=None, youtube_api_key="yt-key", groq_api_key="gsk_12345678")
    yt = MagicMock(spec=YouTubeService)
    yt.fetch_video_metadata.return_value = _meta(video_id, duration_seconds=5400)
    cap_svc = _caption_service_writing(sqlite_session_factory)

    llm_prompts: list[str] = []

    def _fake_groq(**kwargs):
        llm_prompts.append(kwargs["user_prompt"])
        return dict(_SUMMARY_JSON)

    monkeypatch.setattr(
        "app.services.discovery_summary_service._call_groq_json_with_fallback", _fake_groq
    )

    release = Event()
    topics_started = Event()
    topic_runs: list[int] = []

    def _fake_topics(*, session_factory, settings, video_id, transcript_id, force_reprocess=False):
        topic_runs.append(transcript_id)
        topics_started.set()
        assert release.wait(timeout=10.0), "the test never released the topics step"
        _store_topic(session_factory, transcript_id)

    monkeypatch.setattr(
        "app.services.discovery_summary_service.run_topics_extraction", _fake_topics
    )

    result = generate_whole_video_summary(
        video_id,
        session_factory=sqlite_session_factory,
        settings=settings,
        youtube_service=yt,
        caption_service=cap_svc,
    )

    # The summary is back, from exactly one LLM call, with the topics still out.
    assert len(llm_prompts) == 1, f"{len(llm_prompts)} LLM calls for one new video"
    assert "Part 0" in llm_prompts[0] and "Part 5" in llm_prompts[0]
    assert "full arc" not in llm_prompts[0]
    assert result.executive_summary.startswith("The episode walks")
    assert result.topics == []
    assert topics_started.wait(timeout=10.0), "the topics step never started"
    assert get_topics_status(video_id) == "pending"

    release.set()
    wait_for_topics_jobs(timeout=10.0)
    assert get_topics_status(video_id) == "ready"
    assert len(topic_runs) == 1
    with sqlite_session_factory() as db:
        stored = get_existing_whole_video_summary(db, video_id)
    assert [t.label for t in stored.topics] == ["Consensus algorithms"]
    assert stored.topics[0].spans[0]["start_seconds"] == 0.0

    # A second request for the same video costs no LLM call and no second topics run.
    second = generate_whole_video_summary(
        video_id,
        session_factory=sqlite_session_factory,
        settings=settings,
        youtube_service=yt,
        caption_service=cap_svc,
    )
    assert second.cached is True
    assert len(llm_prompts) == 1
    assert len(topic_runs) == 1


def test_a_stored_transcript_is_reused_without_a_transcript_api_call(
    sqlite_session_factory, monkeypatch
):
    reset_topics_jobs_for_testing()
    video_id = "reusetxt001"
    settings = Settings(_env_file=None, youtube_api_key="yt-key", groq_api_key="gsk_12345678")
    yt = MagicMock(spec=YouTubeService)
    yt.fetch_video_metadata.return_value = _meta(video_id)

    with sqlite_session_factory() as db:
        video = repository.get_or_create_video(
            db, _meta(video_id), f"https://www.youtube.com/watch?v={video_id}"
        )
        repository.create_transcript_with_segments(
            db,
            video,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            raw_content="captions",
            segments=_segments(),
            language="en",
            timestamp_available=True,
        )
        db.commit()

    # A real caption service, with every outside source wired to fail the test.
    cap_svc = YouTubeCaptionService(enable_transcript_api=True, transcriptapi_key="unused-key")

    def _boom(*_args, **_kwargs):
        raise AssertionError("a transcript API was called although one was already stored")

    for provider in (
        "_try_official_youtube_api",
        "_try_youtube_transcript_api",
        "_try_transcript_api_com",
    ):
        monkeypatch.setattr(cap_svc, provider, _boom)

    monkeypatch.setattr(
        "app.services.discovery_summary_service._call_groq_json_with_fallback",
        lambda **kwargs: dict(_SUMMARY_JSON),
    )
    monkeypatch.setattr(
        "app.services.discovery_summary_service.run_topics_extraction",
        lambda **kwargs: None,
    )

    result = generate_whole_video_summary(
        video_id,
        session_factory=sqlite_session_factory,
        settings=settings,
        youtube_service=yt,
        caption_service=cap_svc,
    )
    assert result.transcript_source == "youtube_captions"
    assert result.executive_summary.startswith("The episode walks")
    wait_for_topics_jobs(timeout=10.0)


def test_a_summary_without_topics_runs_only_the_topics_step(
    sqlite_session_factory, monkeypatch
):
    """After a restart, a saved summary with no topics costs no LLM call."""
    reset_topics_jobs_for_testing()
    video_id = "topicsgap01"
    settings = Settings(_env_file=None, youtube_api_key="yt-key", groq_api_key="gsk_12345678")
    yt = MagicMock(spec=YouTubeService)
    yt.fetch_video_metadata.return_value = _meta(video_id)

    with sqlite_session_factory() as db:
        video = repository.get_or_create_video(
            db, _meta(video_id), f"https://www.youtube.com/watch?v={video_id}"
        )
        transcript, _ = repository.create_transcript_with_segments(
            db,
            video,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            raw_content="captions",
            segments=_segments(),
            language="en",
            timestamp_available=True,
        )
        db.add(
            TranscriptSummary(
                transcript_id=transcript.id,
                summary_version=1,
                content_hash="seeded",
                model_name="openai/gpt-oss-120b",
                prompt_version="discovery-v1",
                status=TranscriptSummaryStatus.COMPLETED,
                summary_text="Saved before the restart.\n\nIn full.",
                key_points_json=json.dumps([{"point": "Still here."}]),
            )
        )
        db.commit()
        transcript_id = transcript.id

    def _no_llm(**_kwargs):
        raise AssertionError("an LLM call was made for a summary that was already saved")

    monkeypatch.setattr(
        "app.services.discovery_summary_service._call_groq_json_with_fallback", _no_llm
    )

    topic_runs: list[int] = []

    def _fake_topics(*, session_factory, settings, video_id, transcript_id, force_reprocess=False):
        topic_runs.append(transcript_id)

    monkeypatch.setattr(
        "app.services.discovery_summary_service.run_topics_extraction", _fake_topics
    )

    cap_svc = MagicMock()
    cap_svc.acquire_captions.side_effect = AssertionError(
        "the transcript was acquired again for a saved summary"
    )

    result = generate_whole_video_summary(
        video_id,
        session_factory=sqlite_session_factory,
        settings=settings,
        youtube_service=yt,
        caption_service=cap_svc,
    )
    assert result.executive_summary == "Saved before the restart."
    wait_for_topics_jobs(timeout=10.0)
    assert topic_runs == [transcript_id], "the topics step did not run on its own"
    assert get_topics_status(video_id) == "ready"


def test_a_failed_topics_step_keeps_the_summary(sqlite_session_factory, monkeypatch):
    reset_topics_jobs_for_testing()
    video_id = "topicsfail1"
    settings = Settings(_env_file=None, youtube_api_key="yt-key", groq_api_key="gsk_12345678")
    yt = MagicMock(spec=YouTubeService)
    yt.fetch_video_metadata.return_value = _meta(video_id)
    cap_svc = _caption_service_writing(sqlite_session_factory)

    monkeypatch.setattr(
        "app.services.discovery_summary_service._call_groq_json_with_fallback",
        lambda **kwargs: dict(_SUMMARY_JSON),
    )

    def _failing_topics(**_kwargs):
        raise RuntimeError("the embedding model could not be loaded")

    monkeypatch.setattr(
        "app.services.discovery_summary_service.run_topics_extraction", _failing_topics
    )

    result = generate_whole_video_summary(
        video_id,
        session_factory=sqlite_session_factory,
        settings=settings,
        youtube_service=yt,
        caption_service=cap_svc,
    )
    wait_for_topics_jobs(timeout=10.0)

    assert result.executive_summary.startswith("The episode walks")
    assert get_topics_status(video_id) == "failed"
    with sqlite_session_factory() as db:
        stored = get_existing_whole_video_summary(db, video_id)
    assert stored is not None and stored.topics == []

    # A failure is reported once, not retried on every later read.
    assert (
        start_topics_job(
            video_id,
            session_factory=sqlite_session_factory,
            settings=settings,
            transcript_id=int(result.transcript_id),
        )
        is False
    ), "the failed topics step was started all over again by the next reader"


def test_the_provider_limit_is_reported_without_naming_the_provider(monkeypatch):
    """A 429 from the summary provider becomes one plain sentence."""

    class _RateLimited(Exception):
        status_code = 429

    class _Client:
        class chat:  # noqa: N801 - mirrors the OpenAI client shape
            class completions:
                @staticmethod
                def create(**_kwargs):
                    raise _RateLimited("Groq rate limit exceeded for model openai/gpt-oss-120b")

    with pytest.raises(SummaryProviderBusyError) as excinfo:
        _call_groq_json_with_fallback(
            api_key="gsk_12345678",
            api_base=None,
            model="openai/gpt-oss-120b",
            system_prompt="s",
            user_prompt="u",
            client_override=_Client(),
        )
    message = str(excinfo.value)
    assert message == SUMMARY_BUSY_MESSAGE
    for banned in ("groq", "gpt-oss", "429", "rate limit"):
        assert banned not in message.lower()


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2027 & Ai 2027", "AI 2027"),
        ("ai safety & AI Safety", "AI safety"),
        ("Ai alignment", "AI alignment"),
        ("Raft & Paxos", "Raft & Paxos"),
        ("", ""),
    ],
)
def test_a_topic_title_is_tidied_for_display(raw, expected):
    assert clean_topic_label(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        # Whole sentences only, at most two.
        (
            "The guest explains the forecast. He then disagrees with it. A third one.",
            "The guest explains the forecast. He then disagrees with it.",
        ),
        # A cut-off opening is dropped, the whole sentence after it is kept.
        (
            "things to s... The report sets out four scenarios.",
            "The report sets out four scenarios.",
        ),
        # Nothing complete left -> no text at all.
        ("Can you- ...", None),
        ("so then we were talking about the budget", None),
        ("", None),
    ],
)
def test_a_topic_excerpt_shows_only_whole_sentences(raw, expected):
    assert clean_topic_text(raw) == expected


def test_a_topic_excerpt_stays_near_two_hundred_characters():
    sentence = "The guest walks through the forecast in careful detail and explains why each step follows from the last one. "
    cleaned = clean_topic_text(sentence * 3)
    assert cleaned is not None
    assert len(cleaned) <= 260
    assert cleaned.endswith(".")
    # Only text that was already there: no word is invented and none is cut.
    assert cleaned in " ".join((sentence * 3).split())


def test_a_failed_topics_step_is_retried_once_by_itself(sqlite_session_factory, monkeypatch):
    """One automatic retry, then quiet -- and never two jobs at once."""
    reset_topics_jobs_for_testing()
    monkeypatch.setattr(
        "app.services.discovery_summary_service.TOPICS_RETRY_DELAY_SECONDS", 0.05
    )
    settings = Settings(_env_file=None, youtube_api_key="yt-key", groq_api_key="gsk_12345678")

    attempts: list[int] = []

    def _always_failing(**_kwargs):
        attempts.append(1)
        raise RuntimeError("the embedding model could not be loaded")

    monkeypatch.setattr(
        "app.services.discovery_summary_service.run_topics_extraction", _always_failing
    )

    assert (
        start_topics_job(
            "retryvid001",
            session_factory=sqlite_session_factory,
            settings=settings,
            transcript_id=1,
        )
        is True
    )
    wait_for_topics_jobs(timeout=10.0)
    deadline = time.monotonic() + 5.0
    while len(attempts) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
        wait_for_topics_jobs(timeout=1.0)

    assert len(attempts) == 2, f"the step ran {len(attempts)} times, not twice"
    assert get_topics_status("retryvid001") == "failed"

    # Opened again right away: no third run, because five minutes have not passed.
    assert (
        start_topics_job(
            "retryvid001",
            session_factory=sqlite_session_factory,
            settings=settings,
            transcript_id=1,
        )
        is False
    )
    assert len(attempts) == 2

    # Opened again more than five minutes after the failure: one fresh try.
    monkeypatch.setattr(
        "app.services.discovery_summary_service.TOPICS_REOPEN_RETRY_AFTER_SECONDS", 0.0
    )
    assert (
        start_topics_job(
            "retryvid001",
            session_factory=sqlite_session_factory,
            settings=settings,
            transcript_id=1,
        )
        is True
    )
    wait_for_topics_jobs(timeout=10.0)
    assert len(attempts) >= 3


def test_the_summary_prompt_says_a_year_in_a_title_is_not_a_deadline(
    sqlite_session_factory, monkeypatch
):
    reset_topics_jobs_for_testing()
    video_id = "titleyear01"
    settings = Settings(_env_file=None, youtube_api_key="yt-key", groq_api_key="gsk_12345678")
    yt = MagicMock(spec=YouTubeService)
    yt.fetch_video_metadata.return_value = _meta(video_id, title="AI 2027 explained")
    cap_svc = _caption_service_writing(sqlite_session_factory)

    systems: list[str] = []

    def _fake_groq(**kwargs):
        systems.append(kwargs["system_prompt"])
        return dict(_SUMMARY_JSON)

    monkeypatch.setattr(
        "app.services.discovery_summary_service._call_groq_json_with_fallback", _fake_groq
    )
    monkeypatch.setattr(
        "app.services.discovery_summary_service.run_topics_extraction", lambda **kwargs: None
    )

    generate_whole_video_summary(
        video_id,
        session_factory=sqlite_session_factory,
        settings=settings,
        youtube_service=yt,
        caption_service=cap_svc,
    )
    wait_for_topics_jobs(timeout=10.0)

    assert len(systems) == 1, "still exactly one LLM call per new video"
    assert "is a title, not a date or a deadline" in systems[0]


# ---------------------------------------------------------------------------
# F. Every topic card has something to say
# ---------------------------------------------------------------------------


def test_a_topic_quote_is_the_best_whole_sentence_of_its_own_text():
    """7a: a complete 8-30 word sentence, preferring one with a topic keyword."""
    text = (
        "Right. "
        "The two of them talked about the weather for a while before anything else happened. "
        "People don't have economic power anymore because the robots do all of the work now. "
        "and then he sa"
    )
    assert select_topic_quote(text, keywords=["robots", "economy"]) == (
        "People don't have economic power anymore because the robots do all of the work now."
    )


def test_a_topic_falls_back_to_its_own_transcript_segments():
    """7b: nothing usable in the stored text, so its linked segments are read."""
    quote = select_topic_quote(
        "no. ",
        keywords=["great filter"],
        fallback_texts=[
            "um yeah so",
            "The great filter is the idea that something stops civilisations before they spread.",
        ],
    )
    assert quote == (
        "The great filter is the idea that something stops civilisations before they spread."
    )


def test_a_topic_with_nothing_quotable_sends_no_quote():
    """7c: no invented text -- the card falls back to its keywords instead."""
    assert (
        select_topic_quote(
            "Can you- ...",
            keywords=["life"],
            fallback_texts=["things to s...", "so then"],
        )
        is None
    )


def test_an_exactly_repeated_title_is_shown_once():
    assert clean_topic_label("Plan Plan") == "Plan"
    assert clean_topic_label("Great Filter great filter") == "Great Filter"
    assert clean_topic_label("Power & Good") == "Power & Good"


def test_the_segments_of_every_topic_load_in_one_query(sqlite_session_factory):
    """Three topics must not mean three segment queries."""
    from sqlalchemy import event

    video_id = "onequery001"
    with sqlite_session_factory() as db:
        video = repository.get_or_create_video(
            db, _meta(video_id), f"https://www.youtube.com/watch?v={video_id}"
        )
        transcript, _ = repository.create_transcript_with_segments(
            db,
            video,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            raw_content="captions",
            segments=_segments(6),
            language="en",
            timestamp_available=True,
        )
        db.add(
            TranscriptSummary(
                transcript_id=transcript.id,
                summary_version=1,
                content_hash="seeded",
                model_name="openai/gpt-oss-120b",
                prompt_version="discovery-v1",
                status=TranscriptSummaryStatus.COMPLETED,
                summary_text="A summary.\n\nIn full.",
                key_points_json=json.dumps([]),
            )
        )
        repository.replace_topics_for_transcript(
            db,
            transcript,
            [
                {
                    "topic_index": i,
                    "label": f"Topic {i}",
                    "keywords": ["consensus"],
                    "representative_excerpt": None,
                    "start_seconds": float(i * 60),
                    "end_seconds": float((i + 1) * 60),
                    "segment_count": 1,
                }
                for i in range(3)
            ],
            topic_segment_map={0: [0], 1: [2], 2: [4]},
        )
        db.commit()

    statements: list[str] = []

    with sqlite_session_factory() as db:
        engine = db.get_bind()

        @event.listens_for(engine, "before_cursor_execute")
        def _record(conn, cursor, statement, params, context, executemany):
            statements.append(statement)

        try:
            summary = get_existing_whole_video_summary(db, video_id)
        finally:
            event.remove(engine, "before_cursor_execute", _record)

    assert summary is not None and len(summary.topics) == 3
    link_queries = [s for s in statements if "topic_segment_links" in s]
    assert len(link_queries) == 1, (
        f"the topics' segments took {len(link_queries)} queries, not one"
    )


def test_the_embedding_preload_never_runs_under_pytest():
    """Startup warms the embedding model -- but a test must never load one."""
    from app.services.embedding_service import start_embedding_model_preload

    settings = Settings(_env_file=None)
    assert start_embedding_model_preload(settings) is False


def test_settings_resolved_discovery_summary_config_prefers_groq():
    cfg_groq = Settings(_env_file=None, groq_api_key="gsk_only")
    key, base, model = cfg_groq.resolved_discovery_summary_config()
    assert key == "gsk_only"
    assert base == "https://api.groq.com/openai/v1"
    assert model == "openai/gpt-oss-120b"

    cfg_llm_groq = Settings(
        _env_file=None,
        llm_api_key="gsk_llm",
        llm_api_base="https://api.groq.com/openai/v1",
        summary_model="llama-3.3-70b-versatile",
    )
    assert cfg_llm_groq.resolved_discovery_summary_config() == (
        "gsk_llm",
        "https://api.groq.com/openai/v1",
        "llama-3.3-70b-versatile",
    )
