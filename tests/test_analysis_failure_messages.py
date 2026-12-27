"""An unexpected failure during an analysis must not show the user raw error text.

``AnalysisPipeline.run`` ends in a catch-all that saved
``f"Unexpected error: {exc}"`` into ``analysis_results.error_message``, and
``GET /api/analysis/{id}/status`` hands that column straight to the browser. A
dropped database connection therefore showed the SQL statement and the server's
connection string, and a failed network call showed the request URL -- which for
the YouTube Data API ends in ``?key=<YOUTUBE_API_KEY>``.

The two failures below are raised from inside the pipeline. The database one
poisons the session for real first, by running an invalid statement, because
that is what makes the *saving* of the FAILED status fail too: SQLAlchemy
refuses every further statement until the session is rolled back, so without a
rollback the analysis would silently stay stuck in its last stage.

Nothing here reaches the network, Supabase or a real database.
"""
from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.exceptions import YouTubeApiError
from app.database import repository
from app.database.connection import get_db
from app.main import app
from app.models.database_models import AnalysisStatus, Base, Video
from app.services.analysis_service import AnalysisPipeline
from app.services.llm_service import LLMService
from app.services.sentiment_service import SentimentService
from app.services.spam_service import SpamService

VIDEO_ID = "abc12345678"
VIDEO_URL = f"https://youtu.be/{VIDEO_ID}"

FAKE_DSN = "postgresql://podlens_user@db.fake-project.supabase.co:5432/postgres"
FAKE_SQL = "SELECT analysis_results.id, analysis_results.user_id FROM analysis_results"
FAKE_API_KEY = "AIzaSyFAKEKEYdoNOTleakME0123456789abc"
FAKE_REQUEST_URL = (
    "https://youtube.googleapis.com/youtube/v3/commentThreads"
    f"?part=snippet&videoId={VIDEO_ID}&key={FAKE_API_KEY}"
)

FRIENDLY = "Something went wrong while analyzing this video. Please try again."


class _DatabaseDropsDuringCollection:
    """Breaks the session for real, then raises what a dropped connection raises."""

    def __init__(self, db):
        self._db = db

    def collect(self, _video_id):
        try:
            self._db.execute(text("SELECT secret_col FROM no_such_table"))
        except Exception:
            pass  # the session now genuinely needs a rollback
        raise OperationalError(
            FAKE_SQL,
            {},
            Exception(
                "server closed the connection unexpectedly while connecting to "
                f"{FAKE_DSN}"
            ),
        )


class _NetworkDropsDuringCollection:
    """A plain network error whose text carries the request URL, key and all."""

    def collect(self, _video_id):
        raise ConnectionError(
            f"HTTPSConnectionPool: failed to establish a connection to {FAKE_REQUEST_URL}"
        )


class _YouTubeRefusesPolitely:
    """An *expected* error, whose own message must keep reaching the user."""

    def collect(self, _video_id):
        raise YouTubeApiError("YouTube API quota exceeded. Please try again later.")


def _unconfigured_pipeline(youtube_service) -> AnalysisPipeline:
    return AnalysisPipeline(
        youtube_service=youtube_service,
        spam_service=SpamService(None),
        sentiment_service=SentimentService(None),
        llm_service=LLMService(api_key=None, model="gpt-4o-mini"),
    )


@pytest.fixture()
def pipeline_env(monkeypatch):
    """A session and a TestClient sharing one in-memory database."""
    monkeypatch.setattr("app.main.init_db", lambda: None)
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    def override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    db = SessionLocal()
    video = Video(video_id=VIDEO_ID, url=VIDEO_URL, title="Episode")
    db.add(video)
    db.flush()
    analysis = repository.create_analysis_result(db, video)
    db.commit()
    analysis_id = analysis.id

    with TestClient(app) as client:
        yield db, client, analysis_id

    db.close()
    app.dependency_overrides.clear()
    engine.dispose()


def _status_of(client: TestClient, analysis_id: int) -> dict:
    response = client.get(f"/api/analysis/{analysis_id}/status")
    assert response.status_code == 200, response.text
    return response.json()


def test_a_dropped_database_connection_is_saved_as_a_friendly_message(pipeline_env):
    db, client, analysis_id = pipeline_env

    _unconfigured_pipeline(_DatabaseDropsDuringCollection(db)).run(
        db, analysis_id, VIDEO_URL
    )

    db.expire_all()
    result = repository.get_analysis_result(db, analysis_id)
    # Saving the failure must succeed even though the session was broken.
    assert result.status == AnalysisStatus.FAILED
    assert result.error_message == FRIENDLY

    body = client.get(f"/api/analysis/{analysis_id}/status").text
    for secret in (FAKE_DSN, "supabase.co", FAKE_SQL, "no_such_table", "OperationalError"):
        assert secret not in result.error_message
        assert secret not in body
    assert _status_of(client, analysis_id)["error_message"] == FRIENDLY


def test_a_network_failure_is_saved_as_a_friendly_message(pipeline_env):
    db, client, analysis_id = pipeline_env

    _unconfigured_pipeline(_NetworkDropsDuringCollection()).run(db, analysis_id, VIDEO_URL)

    db.expire_all()
    result = repository.get_analysis_result(db, analysis_id)
    assert result.status == AnalysisStatus.FAILED
    assert result.error_message == FRIENDLY

    body = client.get(f"/api/analysis/{analysis_id}/status").text
    for secret in (FAKE_API_KEY, "key=", FAKE_REQUEST_URL, "HTTPSConnectionPool"):
        assert secret not in result.error_message
        assert secret not in body


def test_the_details_still_reach_the_server_log_only(pipeline_env, caplog):
    import logging

    db, _client, analysis_id = pipeline_env

    with caplog.at_level(logging.ERROR):
        _unconfigured_pipeline(_NetworkDropsDuringCollection()).run(
            db, analysis_id, VIDEO_URL
        )

    assert FAKE_API_KEY in caplog.text, "the operator must still be able to diagnose this"


def test_an_expected_error_keeps_its_own_message(pipeline_env):
    """Guards point 3: only the catch-all changed."""
    db, client, analysis_id = pipeline_env

    _unconfigured_pipeline(_YouTubeRefusesPolitely()).run(db, analysis_id, VIDEO_URL)

    db.expire_all()
    result = repository.get_analysis_result(db, analysis_id)
    assert result.status == AnalysisStatus.FAILED
    assert result.current_stage == "collecting"
    assert result.error_message == "YouTube API quota exceeded. Please try again later."
    assert (
        _status_of(client, analysis_id)["error_message"]
        == "YouTube API quota exceeded. Please try again later."
    )
