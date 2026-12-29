"""One signed-in user must not reach another user's video through these routes.

Two groups of routes were missing the ownership check that every other
``/api/videos/{video_id}/...`` route already had:

* every transcript-intelligence route, including ``POST .../process``, which
  reads and re-processes another user's transcript;
* ``transcript/acquire-captions``, ``transcript/upload`` and
  ``transcript/audio``, which write a new transcript version onto the video.

Both now use ``repository.check_video_ownership_for_user``, exactly as
``comment_alignment.py`` does, and a non-owner gets the same 404 as on the
routes that were already protected -- so the response cannot be used to find out
whether somebody else's video exists.

A video with **no** owner at all stays readable by every approved user: that is
what ``check_video_ownership_for_user`` has always done (it only refuses a video
that someone *else* owns), and the Discover pages depend on it.

Nothing here touches the network, Supabase or a real database.
"""
from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.database import repository
from app.database.connection import get_db
from app.main import app
from app.models.database_models import (
    Base,
    Transcript,
    TranscriptSourceType,
    Video,
)
from app.services import auth_service

pytestmark = pytest.mark.real_auth

PASSWORD = "Correct-Horse-Battery!"

ALICE_VIDEO = "aliceVid001"
ORPHAN_VIDEO = "orphanVid01"

TI_READ_ROUTES = [
    "/transcript-intelligence",
    "/transcript-intelligence/status",
    "/transcript-intelligence/topics",
    "/transcript-intelligence/summary",
    "/transcript-intelligence/runs",
]

WRITE_ROUTES = [
    "/transcript/acquire-captions",
    "/transcript/upload",
    "/transcript/audio",
]

SENTINEL_STATUS = 418  # "the podcast check ran", i.e. the request got that far


@pytest.fixture()
def session_factory(monkeypatch):
    monkeypatch.setattr("app.main.init_db", lambda: None)
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    yield sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    engine.dispose()


@pytest.fixture()
def settings():
    return Settings(_env_file=None)


@pytest.fixture()
def make_client(session_factory, settings, monkeypatch):
    from app.api import routes

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: settings
    monkeypatch.setattr(routes, "get_settings", lambda: settings)
    yield lambda: TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture()
def db(session_factory):
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


def _sign_up(client: TestClient, name: str, email: str) -> None:
    response = client.post(
        "/auth/signup", json={"name": name, "email": email, "password": PASSWORD}
    )
    assert response.status_code == 201, response.text


def _seed_video_with_transcript(db, video_id: str, *, owner_id: int | None) -> int:
    video = Video(
        video_id=video_id,
        url=f"https://www.youtube.com/watch?v={video_id}",
        title=f"Episode {video_id}",
    )
    db.add(video)
    db.flush()
    if owner_id is not None:
        repository.link_user_video(db, owner_id, video.id)
    transcript, _segments = repository.create_transcript_with_segments(
        db,
        video,
        source_type=TranscriptSourceType.UPLOADED_SRT,
        raw_content="Opening remarks. Closing remarks.",
        segments=[
            {
                "segment_index": 0,
                "start_seconds": 0.0,
                "end_seconds": 20.0,
                "text": "Opening remarks about distributed consensus.",
            },
            {
                "segment_index": 1,
                "start_seconds": 21.0,
                "end_seconds": 40.0,
                "text": "Closing remarks about studio microphones.",
            },
        ],
        language="en",
        timestamp_available=True,
    )
    db.commit()
    return transcript.id


@pytest.fixture()
def two_users(make_client, db):
    """Alice owns ALICE_VIDEO; Bob is approved but owns nothing."""
    with make_client() as alice, make_client() as bob:
        _sign_up(alice, "Alice", "alice@example.com")
        _sign_up(bob, "Bob", "bob@example.com")
        alice_row = auth_service.get_user_by_email(db, "alice@example.com")
        _seed_video_with_transcript(db, ALICE_VIDEO, owner_id=alice_row.id)
        yield alice, bob


# ---------------------------------------------------------------------------
# 2. Transcript intelligence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", TI_READ_ROUTES)
def test_transcript_intelligence_reads_are_refused_for_another_user(two_users, route):
    alice, bob = two_users

    owner = alice.get(f"/api/videos/{ALICE_VIDEO}{route}")
    assert owner.status_code == 200, owner.text

    other = bob.get(f"/api/videos/{ALICE_VIDEO}{route}")
    assert other.status_code == 404

    # Indistinguishable from a video that does not exist at all: the same status
    # and the same wording, with only the requested id swapped in.
    missing = bob.get(f"/api/videos/noSuchVid01{route}")
    assert missing.status_code == 404
    assert other.json()["detail"] == f"Video '{ALICE_VIDEO}' was not found."
    assert missing.json()["detail"] == "Video 'noSuchVid01' was not found."


def test_transcript_intelligence_process_is_refused_for_another_user(
    two_users, monkeypatch
):
    from app.api import transcript_intelligence as ti_api

    scheduled: list[dict] = []

    def _fake_schedule(**kwargs):
        scheduled.append(kwargs)
        return (
            SimpleNamespace(
                job_id="j" * 32,
                baseline_run_id=kwargs["baseline_run_id"],
                accepted_at=datetime.now(timezone.utc),
            ),
            False,
        )

    monkeypatch.setattr(ti_api._JOB_MANAGER, "schedule_or_reuse", _fake_schedule)
    monkeypatch.setattr(
        ti_api,
        "build_transcript_intelligence_service",
        lambda *a, **kw: SimpleNamespace(embedding_service=None),
    )
    alice, bob = two_users

    refused = bob.post(f"/api/videos/{ALICE_VIDEO}/transcript-intelligence/process")
    assert refused.status_code == 404
    assert scheduled == [], "a non-owner must not start any processing"

    accepted = alice.post(f"/api/videos/{ALICE_VIDEO}/transcript-intelligence/process")
    assert accepted.status_code == 202, accepted.text
    assert len(scheduled) == 1


def test_an_admin_is_not_given_a_bypass_on_transcript_intelligence(make_client, db):
    """Admins were never exempt from this check elsewhere; they are not here either."""
    with make_client() as alice, make_client() as admin:
        _sign_up(alice, "Alice", "alice@example.com")
        _sign_up(admin, "Root", "root@example.com")
        alice_row = auth_service.get_user_by_email(db, "alice@example.com")
        admin_row = auth_service.get_user_by_email(db, "root@example.com")
        admin_row.is_admin = True
        db.commit()
        _seed_video_with_transcript(db, ALICE_VIDEO, owner_id=alice_row.id)

        assert admin.get("/api/admin/users").status_code == 200  # still an admin
        # Same verdict as on a route that already carried the check.
        already_checked = admin.get(f"/api/videos/{ALICE_VIDEO}/transcript/status")
        new_check = admin.get(f"/api/videos/{ALICE_VIDEO}/transcript-intelligence")
        assert already_checked.status_code == 404
        assert new_check.status_code == 404


# ---------------------------------------------------------------------------
# 3. Transcript writes
# ---------------------------------------------------------------------------


@pytest.fixture()
def podcast_check_sentinel(monkeypatch):
    """Replace the podcast validation -- the first network call these routes make.

    Reaching it proves the ownership check already passed; never reaching it
    proves the refusal happened before any network call, file read or write.
    """
    from app.api import routes

    calls: list[str] = []

    def _sentinel(_settings, video_id: str) -> None:
        calls.append(video_id)
        raise HTTPException(status_code=SENTINEL_STATUS, detail="podcast check reached")

    monkeypatch.setattr(routes, "_validate_podcast_video", _sentinel)
    return calls


def _post_write_route(client: TestClient, video_id: str, route: str):
    url = f"/api/videos/{video_id}{route}"
    if route == "/transcript/acquire-captions":
        return client.post(url, json={})
    if route == "/transcript/upload":
        return client.post(
            url, files={"file": ("t.txt", b"hello transcript", "text/plain")}
        )
    return client.post(url, files={"file": ("a.wav", b"RIFF0000WAVE", "audio/wav")})


@pytest.mark.parametrize("route", WRITE_ROUTES)
def test_transcript_writes_are_refused_for_another_user(
    two_users, podcast_check_sentinel, db, route
):
    alice, bob = two_users
    before = db.query(Transcript).count()

    refused = _post_write_route(bob, ALICE_VIDEO, route)
    assert refused.status_code == 404
    assert podcast_check_sentinel == [], (
        "the refusal must happen before any network call or file read"
    )
    db.expire_all()
    assert db.query(Transcript).count() == before, "nothing may be written"

    allowed = _post_write_route(alice, ALICE_VIDEO, route)
    if route == "/transcript/acquire-captions":
        # ALICE_VIDEO already has a transcript, and acquire-captions now answers
        # with it before the podcast check, so no YouTube or AI call is spent on
        # an episode that needs nothing fetched. The owner still gets through;
        # only the point at which the request stops has moved.
        assert allowed.status_code == 200, allowed.text
        assert allowed.json()["provider_used"] == "existing_database"
        assert podcast_check_sentinel == []
    else:
        assert allowed.status_code == SENTINEL_STATUS, allowed.text
        assert podcast_check_sentinel == [ALICE_VIDEO]


@pytest.mark.parametrize("route", WRITE_ROUTES)
def test_transcript_writes_still_reject_a_malformed_video_id_first(
    two_users, podcast_check_sentinel, route
):
    _alice, bob = two_users

    response = _post_write_route(bob, "short", route)

    assert response.status_code == 422
    assert podcast_check_sentinel == []


# ---------------------------------------------------------------------------
# A video nobody owns stays open to every approved user
# ---------------------------------------------------------------------------


def test_a_video_with_no_owner_stays_readable_by_any_approved_user(make_client, db):
    with make_client() as alice, make_client() as bob:
        _sign_up(alice, "Alice", "alice@example.com")
        _sign_up(bob, "Bob", "bob@example.com")
        _seed_video_with_transcript(db, ORPHAN_VIDEO, owner_id=None)

        for client in (alice, bob):
            assert (
                client.get(f"/api/videos/{ORPHAN_VIDEO}/transcript-intelligence").status_code
                == 200
            )
            assert (
                client.get(f"/api/videos/{ORPHAN_VIDEO}/transcript/status").status_code
                == 200
            )


def test_discover_summaries_keep_working_for_a_signed_in_non_owner(
    make_client, db, monkeypatch
):
    """Discover is shared by design: its own routes carry no ownership check, and
    adding one to the transcript routes must not change that."""
    from app.api import discovery as discovery_api

    started: list[str] = []

    async def _fake_start(video_id, **_kwargs):
        started.append(video_id)
        return SimpleNamespace(
            job_id="d" * 16,
            video_id=video_id,
            status="completed",
            stage="completed",
            cached=True,
            error_message=None,
            result=None,
        )

    monkeypatch.setattr(
        discovery_api,
        "get_discovery_job_manager",
        lambda: SimpleNamespace(start_or_reuse_job=_fake_start),
    )

    with make_client() as alice, make_client() as bob:
        _sign_up(alice, "Alice", "alice@example.com")
        _sign_up(bob, "Bob", "bob@example.com")
        alice_row = auth_service.get_user_by_email(db, "alice@example.com")
        _seed_video_with_transcript(db, ALICE_VIDEO, owner_id=alice_row.id)

        response = bob.post(f"/discovery/videos/{ALICE_VIDEO}/summarize")

        assert response.status_code in (200, 202), response.text
        assert started == [ALICE_VIDEO]
