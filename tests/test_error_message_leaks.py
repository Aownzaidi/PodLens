"""Nothing secret may ride out of the server inside an error message.

Two separate leaks are covered here.

1. A Google API client error (``HttpError``) carries the full request URL, and
   for the YouTube Data API that URL ends in ``?key=<the real API key>``. The
   old fallback in ``YouTubeService._describe_http_error`` pasted ``str(exc)``
   straight into the message that becomes the ``YouTubeApiError`` text -- and
   that text is handed to the browser by ``/api/analyze``, written into
   ``analysis_results.error_message``, and printed in the server log.

2. A dropped database connection must not show the browser any database text
   (statement, driver message or connection string). The details belong in the
   server log only.

Nothing here reaches the network, Supabase or a real database: the YouTube
client is a stub that raises, and the database failures are raised by hand.
"""
from __future__ import annotations

import logging
import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from googleapiclient.errors import HttpError
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.exceptions import YouTubeApiError
from app.database.connection import get_db
from app.main import app
from app.models.database_models import Base
from app.services.youtube_service import YouTubeService

FAKE_API_KEY = "AIzaSyFAKEKEYdoNOTleakME0123456789abc"
FAKE_VIDEO_ID = "dQw4w9WgXcQ"


def _request_uri(video_id: str = FAKE_VIDEO_ID) -> str:
    """The URI googleapiclient puts on every HttpError it raises."""
    return (
        "https://youtube.googleapis.com/youtube/v3/videos"
        f"?part=snippet&id={video_id}&key={FAKE_API_KEY}&alt=json"
    )


def _http_error(status: int, *, reason_body: str = "") -> HttpError:
    """An HttpError shaped the way googleapiclient builds one, URI and all."""
    resp = SimpleNamespace(status=status, reason="error")
    body = reason_body or (
        '{"error": {"code": %d, "message": "Request had an error.", '
        '"errors": [{"reason": "backendError"}]}}' % status
    )
    return HttpError(resp=resp, content=body.encode("utf-8"), uri=_request_uri())


def _quota_error() -> HttpError:
    return _http_error(
        403,
        reason_body=(
            '{"error": {"code": 403, "message": "The request cannot be completed '
            'because you have exceeded your quota.", '
            '"errors": [{"reason": "quotaExceeded", "domain": "youtube.quota"}]}}'
        ),
    )


# ---------------------------------------------------------------------------
# 1. YouTube API key leak
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [400, 403, 500])
def test_http_error_description_carries_no_key_url_or_raw_error_text(status):
    exc = _http_error(status)
    # Guard the test itself: the key really is in the raw exception.
    assert FAKE_API_KEY in str(exc)

    message = YouTubeService._describe_http_error(exc)

    assert FAKE_API_KEY not in message
    assert "key=" not in message
    assert "googleapis.com" not in message
    assert "http" not in message.lower()
    assert "HttpError" not in message


@pytest.mark.parametrize("status", [400, 403, 500])
def test_saved_error_message_for_a_failed_metadata_fetch_carries_no_key(status):
    """This is the exact string stored in ``analysis_results.error_message``."""
    service = YouTubeService(api_key=FAKE_API_KEY)
    service._client = _raising_client(_http_error(status))

    with pytest.raises(YouTubeApiError) as caught:
        service.fetch_video_metadata(FAKE_VIDEO_ID)

    assert FAKE_API_KEY not in str(caught.value)
    assert "key=" not in str(caught.value)


def test_quota_message_does_not_tell_the_user_to_swap_the_api_key():
    message = YouTubeService._describe_http_error(_quota_error())

    assert "quota" in message.lower()
    assert "API key" not in message
    assert "api key" not in message.lower()
    assert FAKE_API_KEY not in message


def _raising_client(exc: Exception):
    """A stand-in for the googleapiclient resource whose execute() fails."""

    def _execute():
        raise exc

    request = SimpleNamespace(execute=_execute)
    collection = SimpleNamespace(
        list=lambda **_kw: request,
        list_next=lambda *_a, **_kw: None,
    )
    return SimpleNamespace(
        videos=lambda: collection,
        captions=lambda: collection,
        commentThreads=lambda: collection,
        search=lambda: collection,
    )


@pytest.fixture()
def analyze_client(monkeypatch):
    """A TestClient whose YouTube client always fails, with settings that carry the fake key."""
    monkeypatch.setattr("app.main.init_db", lambda: None)
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True
    )

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    from app import config
    from app.api import routes

    settings = config.Settings(_env_file=None, youtube_api_key=FAKE_API_KEY)
    monkeypatch.setattr(routes, "get_settings", lambda: settings)

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    engine.dispose()


@pytest.mark.parametrize("status", [400, 403, 500])
def test_analyze_response_and_logs_never_contain_the_api_key(
    analyze_client, monkeypatch, caplog, status
):
    from app.services import youtube_service as yt_module

    failing = _raising_client(_http_error(status))
    monkeypatch.setattr(yt_module, "build", lambda *a, **kw: failing)

    with caplog.at_level(logging.DEBUG):
        response = analyze_client.post(
            "/api/analyze",
            json={"url": f"https://www.youtube.com/watch?v={FAKE_VIDEO_ID}"},
        )

    assert response.status_code in (422, 503)
    assert FAKE_API_KEY not in response.text
    assert "key=" not in response.text

    logged = "\n".join(
        [record.getMessage() for record in caplog.records] + [caplog.text]
    )
    assert FAKE_API_KEY not in logged
    assert "key=" + FAKE_API_KEY not in logged


# ---------------------------------------------------------------------------
# 5. Dropped database connection
# ---------------------------------------------------------------------------

FAKE_DSN = "postgresql://podlens_user@db.fake-project.supabase.co:5432/postgres"


def _dropped_connection_error() -> OperationalError:
    """What SQLAlchemy raises when the connection to the database goes away."""
    return OperationalError(
        "SELECT users.email FROM users WHERE users.email = ?",
        {},
        Exception(
            "server closed the connection unexpectedly while connecting to "
            f"{FAKE_DSN}"
        ),
    )


@pytest.fixture()
def dropping_client(monkeypatch):
    """A TestClient that returns the server's real response instead of re-raising."""
    monkeypatch.setattr("app.main.init_db", lambda: None)
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, future=True
    )

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    engine.dispose()


def test_dropped_connection_on_an_api_route_shows_the_browser_no_database_text(
    dropping_client, monkeypatch
):
    from app.api import routes

    def _drop(*_a, **_kw):
        raise _dropped_connection_error()

    monkeypatch.setattr(routes.repository, "get_analysis_history", _drop)

    response = dropping_client.get("/api/history")

    assert response.status_code >= 500
    body = response.text
    assert FAKE_DSN not in body
    assert "supabase.co" not in body
    assert "OperationalError" not in body
    assert "SELECT" not in body.upper()


@pytest.mark.real_auth
def test_dropped_connection_on_the_login_route_shows_the_browser_no_database_text(
    dropping_client, monkeypatch
):
    from app.services import auth_service

    def _drop(*_a, **_kw):
        raise _dropped_connection_error()

    monkeypatch.setattr(auth_service, "get_user_by_email", _drop)

    response = dropping_client.post(
        "/auth/login",
        json={"email": "someone@example.com", "password": "Correct-Horse-Battery!"},
    )

    assert response.status_code >= 500
    body = response.text
    assert FAKE_DSN not in body
    assert "supabase.co" not in body
    assert "OperationalError" not in body
    assert "SELECT" not in body.upper()
