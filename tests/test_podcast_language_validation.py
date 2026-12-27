import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.connection import get_db
from app.main import app
from app.models.database_models import Base
from app.services.youtube_service import VideoMetadata

LANGUAGE_REJECTED_DETAIL = (
    "Only English podcasts are supported. This video is marked as being in another language."
)
VALIDATION_UNAVAILABLE_DETAIL = "We could not check this video right now. Please try again."
SPEECH_REJECTED_DETAIL = (
    "Only English podcasts are supported. The speech in this video appears to be in another language."
)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr("app.main.init_db", lambda: None)
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _podcast_metadata(audio_language):
    return VideoMetadata(
        video_id="dQw4w9WgXcQ",
        title="Episode 42 - The Deep Dive Podcast",
        channel_title="Deep Dive",
        channel_id="UC_deep",
        description="A long-form conversation with our guest.",
        published_at=datetime.now(timezone.utc),
        thumbnail_url=None,
        view_count=1000,
        like_count=50,
        comment_count=20,
        comments_disabled=False,
        category_id="22",
        duration_seconds=3600,
        default_audio_language=audio_language,
    )


def _track(language, track_kind):
    """One captions.list snippet, as YouTubeService.list_caption_tracks returns it."""
    return {"language": language, "track_kind": track_kind}


class _FakeCaptionLister:
    """Stands in for YouTubeService.list_caption_tracks: lists tracks, never downloads."""

    def __init__(self, tracks=(), error=None):
        self._tracks = list(tracks)
        self._error = error
        self.calls = []

    # Patched onto the class as a plain callable object, so it is not bound:
    # it receives only the call's own arguments, not the service instance.
    def __call__(self, video_id, **kwargs):
        self.calls.append(video_id)
        if self._error is not None:
            raise self._error
        return list(self._tracks)


def _setup(
    monkeypatch,
    *,
    metadata=None,
    fetch_error=None,
    podcast_allowed=True,
    caption_lister=None,
):
    """Wire fake settings, a fake metadata fetch, and a fake podcast classifier."""
    from app import config
    from app.api import routes
    from app.services import podcast_classifier

    config.get_settings.cache_clear()
    settings = config.Settings(_env_file=None, youtube_api_key="yt-fake")
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "_run_pipeline_background", lambda *a, **kw: None)

    def fake_fetch(self, vid):
        if fetch_error is not None:
            raise fetch_error
        return metadata

    monkeypatch.setattr(routes.YouTubeService, "fetch_video_metadata", fake_fetch)

    llm_calls = []

    def fake_is_podcast_video(meta, classifier_llm=None):
        llm_calls.append(meta)
        from app.services.podcast_classifier import PodcastGateDecision

        return PodcastGateDecision(
            allowed=podcast_allowed, label="PODCAST", reason="fake"
        )

    monkeypatch.setattr(podcast_classifier, "is_podcast_video", fake_is_podcast_video)

    # Default: a video with no caption tracks at all. Always patched, so no test
    # can reach the YouTube Data API or the network.
    lister = caption_lister if caption_lister is not None else _FakeCaptionLister(tracks=())
    monkeypatch.setattr(routes.YouTubeService, "list_caption_tracks", lister)

    return llm_calls


@pytest.mark.parametrize("code", ["en", "en-US", "EN-gb"])
def test_analyze_accepts_english_audio_language_variants(client, monkeypatch, code):
    _setup(monkeypatch, metadata=_podcast_metadata(code))

    response = client.post(
        "/api/analyze", json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}
    )

    assert response.status_code == 202, response.text


@pytest.mark.parametrize("code", ["hi", "ur"])
def test_analyze_rejects_non_english_audio_language_without_classifier_call(
    client, monkeypatch, code
):
    llm_calls = _setup(monkeypatch, metadata=_podcast_metadata(code))

    response = client.post(
        "/api/analyze", json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}
    )

    assert response.status_code == 422
    assert response.json()["detail"] == LANGUAGE_REJECTED_DETAIL
    assert llm_calls == []


def test_analyze_allows_video_with_missing_audio_language(client, monkeypatch):
    _setup(monkeypatch, metadata=_podcast_metadata(None))

    response = client.post(
        "/api/analyze", json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}
    )

    assert response.status_code == 202, response.text


def test_analyze_returns_safe_message_on_unexpected_validation_failure(client, monkeypatch):
    _setup(monkeypatch, fetch_error=RuntimeError("boom: internal token xyz"))

    response = client.post(
        "/api/analyze", json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}
    )

    assert response.status_code == 503
    assert response.json()["detail"] == VALIDATION_UNAVAILABLE_DETAIL


def _post(client):
    return client.post(
        "/api/analyze", json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}
    )


@pytest.mark.parametrize("declared", [None, "en-US"])
def test_analyze_rejects_non_english_auto_captions_without_classifier_call(
    client, monkeypatch, declared
):
    """EOikDa1Yuho's real shape: English/absent declared language, Hindi ASR track."""
    lister = _FakeCaptionLister(tracks=[_track("hi", "asr")])
    llm_calls = _setup(
        monkeypatch,
        metadata=_podcast_metadata(declared),
        caption_lister=lister,
    )

    response = _post(client)

    assert response.status_code == 422
    assert response.json()["detail"] == SPEECH_REJECTED_DETAIL
    assert llm_calls == []
    # captions.list costs 50 quota units, so it must be called at most once.
    assert lister.calls == ["dQw4w9WgXcQ"]


def test_analyze_rejects_non_english_auto_captions_with_uppercase_track_kind(
    client, monkeypatch
):
    """trackKind is compared case-insensitively."""
    llm_calls = _setup(
        monkeypatch,
        metadata=_podcast_metadata(None),
        caption_lister=_FakeCaptionLister(tracks=[_track("hi", "ASR")]),
    )

    response = _post(client)

    assert response.status_code == 422
    assert response.json()["detail"] == SPEECH_REJECTED_DETAIL
    assert llm_calls == []


def test_analyze_accepts_english_auto_captions(client, monkeypatch):
    _setup(
        monkeypatch,
        metadata=_podcast_metadata(None),
        caption_lister=_FakeCaptionLister(tracks=[_track("en", "asr")]),
    )

    assert _post(client).status_code == 202


def test_analyze_accepts_hindi_manual_track_alongside_english_auto_track(client, monkeypatch):
    """A manual track may be a translation, so it must never cause a rejection."""
    _setup(
        monkeypatch,
        metadata=_podcast_metadata(None),
        caption_lister=_FakeCaptionLister(
            tracks=[_track("hi", "standard"), _track("en", "asr")]
        ),
    )

    assert _post(client).status_code == 202


def test_analyze_accepts_hindi_manual_track_with_no_auto_tracks(client, monkeypatch):
    """Manual-only tracks are ignored entirely, whatever their language."""
    _setup(
        monkeypatch,
        metadata=_podcast_metadata(None),
        caption_lister=_FakeCaptionLister(tracks=[_track("hi", "standard")]),
    )

    assert _post(client).status_code == 202


def test_analyze_accepts_video_with_no_caption_tracks(client, monkeypatch):
    _setup(
        monkeypatch,
        metadata=_podcast_metadata(None),
        caption_lister=_FakeCaptionLister(tracks=[]),
    )

    assert _post(client).status_code == 202


def test_analyze_accepts_video_when_caption_listing_fails(client, monkeypatch):
    _setup(
        monkeypatch,
        metadata=_podcast_metadata(None),
        caption_lister=_FakeCaptionLister(error=RuntimeError("listing blocked")),
    )

    assert _post(client).status_code == 202


def test_analyze_accepts_video_when_caption_quota_is_exceeded(client, monkeypatch):
    from app.core.exceptions import YouTubeApiError

    _setup(
        monkeypatch,
        metadata=_podcast_metadata(None),
        caption_lister=_FakeCaptionLister(
            error=YouTubeApiError("YouTube API quota exceeded (403 quotaExceeded).")
        ),
    )

    assert _post(client).status_code == 202


def test_analyze_accepts_video_when_caption_listing_times_out(client, monkeypatch):
    """The HTTP client's own timeout surfaces as an exception; the video is allowed."""
    _setup(
        monkeypatch,
        metadata=_podcast_metadata(None),
        caption_lister=_FakeCaptionLister(error=TimeoutError("timed out")),
    )

    assert _post(client).status_code == 202


def test_caption_listing_warning_leaks_no_key_or_url(client, monkeypatch, caplog):
    _setup(
        monkeypatch,
        metadata=_podcast_metadata(None),
        caption_lister=_FakeCaptionLister(
            error=RuntimeError("https://youtube.googleapis.com/...?key=yt-fake")
        ),
    )

    with caplog.at_level("WARNING", logger="app.api.routes"):
        assert _post(client).status_code == 202

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings, "expected one warning about the failed caption listing"
    joined = " ".join(warnings)
    assert "yt-fake" not in joined
    assert "http" not in joined.lower()


def test_declared_non_english_language_is_rejected_before_caption_listing(client, monkeypatch):
    """Rule 1 still wins: a non-English declared language short-circuits."""
    lister = _FakeCaptionLister(tracks=[])

    _setup(
        monkeypatch,
        metadata=_podcast_metadata("hi"),
        caption_lister=lister,
    )

    response = _post(client)

    assert response.status_code == 422
    assert response.json()["detail"] == LANGUAGE_REJECTED_DETAIL
    assert lister.calls == []


def test_analyze_keeps_video_not_found_message(client, monkeypatch):
    from app.core.exceptions import VideoNotFoundError

    _setup(
        monkeypatch,
        fetch_error=VideoNotFoundError("Video 'dQw4w9WgXcQ' was not found, is private, or has been removed."),
    )

    response = client.post(
        "/api/analyze", json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}
    )

    assert response.status_code == 422
    assert "was not found" in response.json()["detail"]
