"""FastAPI integration, guest/user isolation, and responsive frontend tests for Pod Discovery."""
from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.database.connection import get_db
from app.main import app
from app.models.database_models import Base, User
from app.services import auth_service
from app.services.discovery_service import (
    DiscoveryTopicSummaryItem,
    DiscoveryVideoCard,
    DiscoveryVideoDetailResult,
    DiscoveryWholeVideoSummary,
    DescriptionTimestamp,
    DiscoveryFeedResult,
    DiscoverySearchResult,
)
from app.services.discovery_summary_service import get_discovery_job_manager

pytestmark = pytest.mark.real_auth

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"


@pytest.fixture()
def discovery_client(monkeypatch):
    monkeypatch.setattr("app.main.init_db", lambda: None)
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    get_discovery_job_manager().reset_for_testing()
    with TestClient(app) as client:
        yield client, SessionLocal
    get_discovery_job_manager().reset_for_testing()
    app.dependency_overrides.clear()
    engine.dispose()


def _sign_in_user(client: TestClient, SessionLocal, *, email: str = "pod@example.com") -> User:
    settings = Settings(_env_file=None)
    with SessionLocal() as db:
        user = auth_service.create_user(
            db,
            email=email,
            name="Podcast Fan",
            settings=settings,
            password="Correct-Horse-Battery9",
        )
        user.is_approved = True
        db.commit()
        db.refresh(user)
    resp = client.post(
        "/auth/login",
        json={"email": email, "password": "Correct-Horse-Battery9"},
    )
    assert resp.status_code == 200
    return user


# ---------------------------------------------------------------------------
# A. Guest vs Signed-In Topics, Interests & Bookmarks
# ---------------------------------------------------------------------------


def test_topics_and_guest_vs_signed_in_interests_isolation(discovery_client, monkeypatch):
    client, SessionLocal = discovery_client
    captured_interests = []

    def _fake_feed(db, *, interests=None, settings=None):
        captured_interests.append(list(interests or ()))
        return DiscoveryFeedResult(
            videos=[
                DiscoveryVideoCard(
                    video_id="dQw4w9WgXcQ",
                    title="AI Agents Podcast",
                    channel_title="Lex Fridman",
                    channel_id="UC123",
                    description="00:00 Intro\n12:00 Agents",
                    published_at="2026-05-01T12:00:00+00:00",
                    thumbnail_url="https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
                    view_count=50000,
                    like_count=1200,
                    comment_count=80,
                    duration_seconds=3600,
                    timestamp_count=2,
                    has_description_timestamps=True,
                    matched_interests=list(interests or ()),
                    youtube_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                )
            ],
            active_interests=list(interests or ()),
            from_cache=False,
            quota_fallback_used=False,
        )

    monkeypatch.setattr("app.api.discovery.get_discovery_feed", _fake_feed)

    # Guest can load topics & feed with temporary browser-supplied interests
    r_topics = client.get("/discovery/topics")
    assert r_topics.status_code == 200
    body_topics = r_topics.json()
    assert len(body_topics["topics"]) >= 6
    assert body_topics["user"]["authenticated"] is False

    r_guest_feed = client.get("/discovery/feed?interests=ai-tech,science")
    assert r_guest_feed.status_code == 200
    assert r_guest_feed.json()["active_interests"] == ["ai-tech", "science"]

    # Guest cannot persist interests or bookmarks server-side
    assert client.get("/discovery/interests").status_code == 401
    assert client.put("/discovery/interests", json={"interests": ["ai-tech"]}).status_code == 401
    assert client.get("/discovery/bookmarks").status_code == 401

    # Sign in -> persistent DB interests & bookmarks work
    _sign_in_user(client, SessionLocal)
    r_put = client.put("/discovery/interests", json={"interests": ["health", "ai-tech"]})
    assert r_put.status_code == 200
    assert r_put.json()["interests"] == ["health", "ai-tech"]

    # Signed-in feed defaults to saved DB interests when ?interests is omitted
    r_user_feed = client.get("/discovery/feed")
    assert r_user_feed.status_code == 200
    assert captured_interests[-1] == ["health", "ai-tech"]

    # Bookmark create / list / delete
    r_bm = client.post(
        "/discovery/bookmarks",
        json={"video_id": "dQw4w9WgXcQ", "title": "AI Agents Podcast"},
    )
    assert r_bm.status_code == 201
    assert len(client.get("/discovery/bookmarks").json()["bookmarks"]) == 1
    assert client.delete("/discovery/bookmarks/dQw4w9WgXcQ").status_code == 200
    assert client.get("/discovery/bookmarks").json()["bookmarks"] == []


# ---------------------------------------------------------------------------
# B. Search, Video Detail & Whole-Video Summary Job Lifecycle
# ---------------------------------------------------------------------------


def test_discovery_search_validation_detail_and_summary_job(discovery_client, monkeypatch):
    client, SessionLocal = discovery_client

    assert client.post("/discovery/search", json={"query": "x"}).status_code == 422
    assert (
        client.post("/discovery/search", json={"query": "ai", "unexpected": 1}).status_code == 422
    )

    monkeypatch.setattr(
        "app.api.discovery.search_discovery_videos",
        lambda db, *, query, interests=None, settings=None: DiscoverySearchResult(
            query=query,
            videos=[
                DiscoveryVideoCard(
                    video_id="dQw4w9WgXcQ",
                    title="Deep Dive Episode",
                    channel_title="Science FM",
                    channel_id="UC999",
                    description="00:00 Start\n05:30 Middle",
                    published_at=None,
                    thumbnail_url="https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
                    view_count=100,
                    like_count=10,
                    comment_count=1,
                    duration_seconds=1800,
                    timestamp_count=2,
                    has_description_timestamps=True,
                    youtube_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                )
            ],
            from_cache=True,
            quota_fallback_used=False,
            notice="Served from cache.",
        ),
    )
    r_search = client.post("/discovery/search", json={"query": "Deep Dive"})
    assert r_search.status_code == 200
    assert r_search.json()["from_cache"] is True
    assert r_search.json()["videos"][0]["video_id"] == "dQw4w9WgXcQ"

    # Invalid video_id -> 422
    assert client.get("/discovery/videos/bad-id").status_code == 422

    # Valid video detail returns embed URL & description timestamps
    monkeypatch.setattr(
        "app.api.discovery.get_discovery_video_detail",
        lambda db, *, video_id, settings=None, active_job_id=None: DiscoveryVideoDetailResult(
            video=DiscoveryVideoCard(
                video_id=video_id,
                title="Deep Dive Episode",
                channel_title="Science FM",
                channel_id="UC999",
                description="00:00 Start\n05:30 Middle",
                published_at=None,
                thumbnail_url="https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
                view_count=100,
                like_count=10,
                comment_count=1,
                duration_seconds=1800,
                timestamp_count=2,
                has_description_timestamps=True,
                youtube_url=f"https://www.youtube.com/watch?v={video_id}",
            ),
            embed_url=f"https://www.youtube.com/embed/{video_id}?enablejsapi=1&rel=0",
            timestamps=[
                DescriptionTimestamp(seconds=0, formatted_time="00:00", label="Start"),
                DescriptionTimestamp(seconds=330, formatted_time="05:30", label="Middle"),
            ],
            summary_status="not_started",
            summary=None,
            active_job_id=active_job_id,
            from_cache=True,
        ),
    )
    r_detail = client.get("/discovery/videos/dQw4w9WgXcQ")
    assert r_detail.status_code == 200
    detail_json = r_detail.json()
    assert detail_json["embed_url"].startswith("https://www.youtube.com/embed/dQw4w9WgXcQ")
    assert len(detail_json["timestamps"]) == 2

    # Trigger background whole-video summary job and poll until completed
    gate = Event()

    def _fake_summary_worker(
        video_id: str,
        *,
        session_factory,
        settings=None,
        force_reprocess=False,
        stage_callback=None,
        cancel_event=None,
    ) -> DiscoveryWholeVideoSummary:
        if stage_callback:
            stage_callback("acquiring_transcript")
        gate.wait(timeout=3.0)
        if stage_callback:
            stage_callback("analyzing_topics_and_summary")
        return DiscoveryWholeVideoSummary(
            video_id=video_id,
            transcript_id=7,
            transcript_version=1,
            transcript_source="youtube_captions",
            timestamp_available=True,
            executive_summary="Full transcript summary of the whole episode.",
            detailed_summary="Detailed breakdown covering every major segment.",
            key_takeaways=["Key finding A", "Key finding B"],
            topics=[
                DiscoveryTopicSummaryItem(
                    id=1,
                    label="Introduction",
                    keywords=["start", "overview"],
                    summary="Covers initial motivation.",
                    segment_count=2,
                    spans=[{"start_seconds": 0.0, "end_seconds": 45.0, "segment_count": 2}],
                )
            ],
            model_used="openai/gpt-oss-120b",
            generated_at=datetime.now(timezone.utc).isoformat(),
            cached=False,
        )

    monkeypatch.setattr(
        "app.services.discovery_summary_service.generate_whole_video_summary",
        _fake_summary_worker,
    )

    r_start = client.post("/discovery/videos/dQw4w9WgXcQ/summarize", json={})
    assert r_start.status_code == 202
    job_id = r_start.json()["job_id"]

    # Concurrent duplicate request for the same video returns the exact same active job_id
    r_dup = client.post("/discovery/videos/dQw4w9WgXcQ/summarize", json={})
    assert r_dup.status_code == 202
    assert r_dup.json()["job_id"] == job_id

    gate.set()
    final_job = None
    for _ in range(40):
        poll = client.get(f"/discovery/jobs/{job_id}")
        assert poll.status_code == 200
        if poll.json()["status"] in ("completed", "failed"):
            final_job = poll.json()
            break
        time.sleep(0.05)

    assert final_job is not None
    assert final_job["status"] == "completed"
    assert final_job["summary"]["executive_summary"] == "Full transcript summary of the whole episode."
    assert final_job["summary"]["transcript_source"] == "youtube_captions"
    assert final_job["summary"]["topics"][0]["label"] == "Introduction"
    assert client.get("/discovery/jobs/missing-id").status_code == 404


# ---------------------------------------------------------------------------
# C. Static Discovery Frontend, Security & Responsive Contract
# ---------------------------------------------------------------------------


def test_discovery_frontend_routes_and_responsive_security_contract(discovery_client):
    client, _ = discovery_client
    for path in ("/discovery.html", "/css/discovery.css", "/js/discovery.js"):
        r = client.get(path)
        assert r.status_code == 200, f"{path} failed to serve"

    html = (FRONTEND / "discovery.html").read_text(encoding="utf-8")
    css = (FRONTEND / "css" / "discovery.css").read_text(encoding="utf-8")
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")

    # Responsive viewport + breakpoints for desktop, tablet, and small phones
    assert 'name="viewport"' in html
    assert "width=device-width, initial-scale=1.0" in html
    for bp in ("1024px", "720px", "480px"):
        assert bp in css, f"Missing responsive breakpoint {bp} in discovery.css"
    assert "overflow-x: hidden" in css

    # Security: zero innerHTML in discovery.js & no per-keystroke search listener
    assert ".innerHTML" not in js
    assert "sessionStorage" in js
    assert 'addEventListener("submit"' in js
    assert 'addEventListener("input"' not in js
    assert 'addEventListener("keyup"' not in js

    # Valid JS syntax check when node is available
    node = shutil.which("node")
    if node:
        proc = subprocess.run(
            [node, "--check", str(FRONTEND / "js" / "discovery.js")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"JS syntax error: {proc.stderr}"


def test_discover_reserves_its_space_before_the_first_answer():
    """Nothing on Discover may move once /discovery/topics answers.

    The page used to draw itself as a guest -- no Analyze button, empty
    avatar, "Guest" hint, no pills, no cards -- and then rearrange a second
    later. Each stand-in below is what holds one of those spaces open.
    """
    from app.services.discovery_service import DISCOVERY_TOPICS

    html = (FRONTEND / "discovery.html").read_text(encoding="utf-8")
    css = (FRONTEND / "css" / "discovery.css").read_text(encoding="utf-8")
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")

    # The pills are stood in for by the catalogue's own labels, which is what
    # makes the row break in the same place and the block the same height.
    assert 'id="discovery-topics-skeleton"' in html
    for topic in DISCOVERY_TOPICS:
        assert topic.label.replace("&", "&amp;") in html, (
            f"no placeholder pill for the topic {topic.label!r}; "
            "the reserved height will not match the real one"
        )
    assert "discovery-topics-skeleton" in js, "nothing ever removes the stand-in pills"

    # Both wordings of the storage line exist at once and neither is shown
    # until js/discovery.js sets the state, so its height is final from the
    # first paint and it never says "Guest" to a signed-in reader.
    assert 'data-hint="out"' in html and 'data-hint="in"' in html
    assert ".disc-hint-line" in css and "visibility: hidden" in css
    assert 'storageHint.dataset.state = "in"' in js
    assert 'storageHint.dataset.state = "out"' in js

    # Cards of the real size while the feed is in flight.
    assert 'id="discovery-grid-skeleton"' in html
    assert "discovery-grid-skeleton" in js

    # The display hint is a hint: it is read for drawing, and the server's
    # answer is still what decides. It never stands in for a permission.
    assert "PodLensSessionHint.markKnown()" in js
    assert "PodLensSessionHint.clear()" in js
    assert "session-hint.js" in html
