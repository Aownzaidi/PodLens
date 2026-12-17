import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.connection import get_db
from app.main import app
from app.models.database_models import Base


@pytest.fixture()
def client(monkeypatch):
    # Prevent TestClient lifespan from touching a real podlens.db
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


def test_analyze_rejects_invalid_url(client):
    response = client.post("/api/analyze", json={"url": "not a youtube url"})
    assert response.status_code == 422  # pydantic validation error


def test_status_returns_404_for_unknown_analysis(client):
    response = client.get("/api/analysis/9999/status")
    assert response.status_code == 404


def test_dashboard_returns_404_for_unknown_analysis(client):
    response = client.get("/api/analysis/9999/dashboard")
    assert response.status_code == 404


def test_report_returns_404_for_unknown_analysis(client):
    response = client.get("/api/analysis/9999/report")
    assert response.status_code == 404


def test_comments_returns_404_for_unknown_analysis(client):
    response = client.get("/api/analysis/9999/comments")
    assert response.status_code == 404


def test_analyze_without_youtube_key_returns_503(client, monkeypatch):
    from app import config
    from app.api import routes

    original_get_settings = config.get_settings
    original_get_settings.cache_clear()
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    isolated_settings = config.Settings(_env_file=None)
    monkeypatch.setattr(config, "get_settings", lambda: isolated_settings)
    monkeypatch.setattr(routes, "get_settings", lambda: isolated_settings)

    response = client.post(
        "/api/analyze", json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}
    )
    assert response.status_code == 503
    original_get_settings.cache_clear()


def test_comments_filter_query_validation(client):
    response = client.get("/api/analysis/1/comments?spam=invalid_value")
    assert response.status_code == 422


def test_analyze_rejects_non_podcast_conference_before_persisting_or_scraping(client, monkeypatch):
    from datetime import datetime, timezone
    from app import config
    from app.api import routes
    from app.models.database_models import AnalysisResult, Video
    from app.services.youtube_service import VideoMetadata

    original_get_settings = config.get_settings
    original_get_settings.cache_clear()
    settings = config.Settings(_env_file=None, youtube_api_key="yt-fake")
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)

    conference_meta = VideoMetadata(
        video_id="3dueKjG3bXo",
        title="Preparing for the Next Major Collapse - ITC Conference 2026",
        channel_title="Benjamin Cowen",
        channel_id="UC_ben",
        description="The ITC Conference came to Miami on November 20-22, 2026.",
        published_at=datetime.now(timezone.utc),
        thumbnail_url=None,
        view_count=50000,
        like_count=2000,
        comment_count=196,
        comments_disabled=False,
        category_id="25",
        duration_seconds=3060,
    )
    monkeypatch.setattr(
        routes.YouTubeService,
        "fetch_video_metadata",
        lambda self, vid: conference_meta,
    )
    monkeypatch.setattr(
        routes.YouTubeService,
        "fetch_comments",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Must not scrape comments for non-podcast!")),
    )

    response = client.post(
        "/api/analyze",
        json={"url": "https://www.youtube.com/watch?v=3dueKjG3bXo"},
    )
    assert response.status_code == 422
    assert "Only podcast videos are supported" in response.json()["detail"]

    # Confirm nothing was saved in DB
    db_gen = app.dependency_overrides[get_db]()
    db = next(db_gen)
    try:
        assert db.query(Video).filter(Video.video_id == "3dueKjG3bXo").first() is None
        assert db.query(AnalysisResult).count() == 0
    finally:
        db.close()
    original_get_settings.cache_clear()
