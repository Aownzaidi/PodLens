"""Unit tests for quota-safe YouTube discovery, description timestamps, and whole-video Groq summaries."""
from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import json
from datetime import datetime, timezone
from types import SimpleNamespace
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
    PodcastTopic,
    TopicSegmentLink,
    Transcript,
    TranscriptSourceType,
    TranscriptStatus,
    TranscriptSummary,
    TranscriptSummaryStatus,
)
from app.services.caption_service import CaptionAcquisitionOutcome
from app.services.discovery_service import (
    get_discovery_feed,
    get_discovery_video_detail,
    is_english_podcast_metadata,
    is_strict_podcast_metadata,
    parse_description_timestamps,
    search_discovery_videos,
)
from app.services.discovery_summary_service import (
    _select_chronological_coverage_text,
    generate_whole_video_summary,
)
from app.services.podcast_classifier import ClassificationResult
from app.services.transcript_intelligence_service import (
    SummarizationStageOutcome,
    TranscriptIntelligenceResult,
)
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


def test_generate_whole_video_summary_uses_transcript_pipeline_and_reuses_cache(
    sqlite_session_factory,
):
    video_id = "wholevid001"
    settings = Settings(
        _env_file=None,
        youtube_api_key="yt-key",
        groq_api_key="gsk_test_groq_key",
    )

    yt = MagicMock(spec=YouTubeService)
    yt.fetch_video_metadata.return_value = _meta(
        video_id,
        title="Podcast on Distributed Systems",
        description="00:00 Raft\n05:00 Paxos",
    )

    # Mock CaptionService creating a real Transcript + Segment rows in DB
    cap_svc = MagicMock()

    def _acquire(db, vid, *, preferred_language="en", force_refresh=False):
        video = repository.get_video_by_video_id(db, vid)
        t, _ = repository.create_transcript_with_segments(
            db,
            video,
            source_type=TranscriptSourceType.YOUTUBE_CAPTIONS,
            raw_content="00:00 --> 00:10\nRaft consensus overview",
            segments=[
                {"segment_index": 0, "start_seconds": 0.0, "end_seconds": 60.0, "text": "Raft consensus overview."},
                {"segment_index": 1, "start_seconds": 60.0, "end_seconds": 120.0, "text": "Paxos comparison."},
            ],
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

    cap_svc.acquire_captions.side_effect = _acquire

    # Mock TranscriptIntelligenceService persisting TranscriptSummary + PodcastTopic
    ti_svc = MagicMock()

    def _process(transcript_id, *, db=None, force_reprocess=False, include_topics=True, cancel_event=None):
        with sqlite_session_factory() as s:
            tr = s.get(Transcript, transcript_id)
            segs = repository.get_transcript_segments(s, transcript_id)
            topic = PodcastTopic(
                transcript_id=transcript_id,
                topic_index=0,
                label="Consensus Algorithms",
                keywords_json=json.dumps(["raft", "paxos"]),
                representative_excerpt="Compares Raft and Paxos.",
                segment_count=1,
            )
            s.add(topic)
            s.flush()
            s.add(TopicSegmentLink(topic_id=topic.id, segment_id=segs[0].id))
            s.add(
                TranscriptSummary(
                    transcript_id=transcript_id,
                    summary_version=1,
                    content_hash="abc123",
                    model_name="openai/gpt-oss-120b",
                    prompt_version="v2",
                    status=TranscriptSummaryStatus.COMPLETED,
                    summary_text=(
                        "This episode covers Raft and Paxos consensus.\n\n"
                        "Full transcript breakdown of distributed consensus."
                    ),
                    key_points_json=json.dumps([{"point": "Raft separates leader election cleanly."}]),
                )
            )
            s.commit()
        return TranscriptIntelligenceResult(
            video_id=video_id,
            transcript_id=transcript_id,
            transcript_version=1,
            selection_mode="auto",
            processing_run_id=1,
            status="completed",
            current_stage="completed",
            summarization=SummarizationStageOutcome(status="completed"),
            reused_cached=False,
        )

    ti_svc.process_transcript.side_effect = _process

    summary = generate_whole_video_summary(
        video_id,
        session_factory=sqlite_session_factory,
        settings=settings,
        youtube_service=yt,
        caption_service=cap_svc,
        intelligence_service=ti_svc,
    )
    assert summary.video_id == video_id
    assert summary.transcript_source == "youtube_captions"
    assert summary.executive_summary == "This episode covers Raft and Paxos consensus."
    assert summary.key_takeaways == ["Raft separates leader election cleanly."]
    assert len(summary.topics) == 1
    assert summary.topics[0].label == "Consensus Algorithms"
    assert summary.topics[0].spans[0]["start_seconds"] == 0.0
    assert cap_svc.acquire_captions.call_count == 1
    assert ti_svc.process_transcript.call_count == 1

    # Second run without force_reprocess reuses stored summary (0 caption/LLM calls)
    summary2 = generate_whole_video_summary(
        video_id,
        session_factory=sqlite_session_factory,
        settings=settings,
        youtube_service=yt,
        caption_service=cap_svc,
        intelligence_service=ti_svc,
    )
    assert summary2.cached is True
    assert cap_svc.acquire_captions.call_count == 1
    assert ti_svc.process_transcript.call_count == 1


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
