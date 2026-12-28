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

    # Starting a summary is for approved accounts only; everything above this
    # line (browsing, searching, opening the episode) was done as a guest.
    _sign_in_user(client, SessionLocal)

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


# ---------------------------------------------------------------------------
# D. A summary happens only when the reader asks for one
# ---------------------------------------------------------------------------


def _no_llm_allowed(*_args, **_kwargs):
    raise AssertionError("an LLM call was made without the reader asking for a summary")


def test_opening_an_episode_starts_nothing(discovery_client, monkeypatch):
    """Opening an episode must not summarize, fetch a transcript or call an LLM."""
    client, SessionLocal = discovery_client
    _sign_in_user(client, SessionLocal)

    started: list[str] = []

    def _fake_detail(db, *, video_id, settings=None, youtube_service=None, active_job_id=None):
        return DiscoveryVideoDetailResult(
            video=DiscoveryVideoCard(
                video_id=video_id,
                title="Episode",
                channel_title="Channel",
                channel_id="UC1",
                description="",
                published_at=None,
                thumbnail_url=None,
                view_count=None,
                like_count=None,
                comment_count=None,
                duration_seconds=1200,
                timestamp_count=0,
                has_description_timestamps=False,
                matched_interests=[],
                youtube_url=f"https://www.youtube.com/watch?v={video_id}",
            ),
            embed_url=f"https://www.youtube.com/embed/{video_id}",
            timestamps=[],
            summary_status="not_started",
            summary=None,
            active_job_id=None,
            from_cache=True,
        )

    monkeypatch.setattr("app.api.discovery.get_discovery_video_detail", _fake_detail)
    monkeypatch.setattr(
        "app.services.discovery_summary_service.generate_whole_video_summary",
        lambda *a, **k: started.append("worker") or _no_llm_allowed(),
    )
    monkeypatch.setattr(
        "app.services.discovery_summary_service._call_groq_json_with_fallback",
        _no_llm_allowed,
    )

    assert client.get("/discovery/videos/dQw4w9WgXcQ").status_code == 200
    assert started == [], "opening an episode started the summary pipeline"

    # And the page itself never calls the start endpoint on open: the only two
    # callers of the trigger are the button and Regenerate.
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")
    assert "onGetSummaryClick" in js
    opens = js.split("async function openVideoPlayer", 1)[1].split("\n  // ---", 1)[0]
    assert "triggerWholeVideoSummary" not in opens, (
        "opening an episode still kicks off a summary"
    )


def test_a_guest_gets_401_and_no_llm_call(discovery_client, monkeypatch):
    client, _ = discovery_client
    monkeypatch.setattr(
        "app.services.discovery_summary_service.generate_whole_video_summary",
        _no_llm_allowed,
    )
    assert client.post("/discovery/videos/dQw4w9WgXcQ/summarize", json={}).status_code == 401
    assert client.get("/discovery/jobs/disc-whatever").status_code == 401
    assert client.get("/discovery/videos/dQw4w9WgXcQ/topics").status_code == 401


def test_an_unapproved_account_gets_403(discovery_client):
    client, SessionLocal = discovery_client
    settings = Settings(_env_file=None)
    with SessionLocal() as db:
        user = auth_service.create_user(
            db,
            email="waiting@example.com",
            name="Waiting",
            settings=settings,
            password="Correct-Horse-Battery9",
        )
        user.is_approved = False
        db.commit()
    client.post(
        "/auth/login",
        json={"email": "waiting@example.com", "password": "Correct-Horse-Battery9"},
    )
    assert client.post("/discovery/videos/dQw4w9WgXcQ/summarize", json={}).status_code == 403


def test_one_click_starts_exactly_one_job(discovery_client, monkeypatch):
    """Two presses in a row must reuse the running job, never start a second."""
    client, SessionLocal = discovery_client
    _sign_in_user(client, SessionLocal)

    calls: list[str] = []
    gate = Event()

    def _worker(video_id, *, session_factory, settings=None, force_reprocess=False,
                stage_callback=None, cancel_event=None):
        calls.append(video_id)
        gate.wait(timeout=3.0)
        return DiscoveryWholeVideoSummary(
            video_id=video_id,
            transcript_id=1,
            transcript_version=1,
            transcript_source="youtube_captions",
            timestamp_available=True,
            executive_summary="Summary.",
            detailed_summary="Longer summary.",
            key_takeaways=[],
            topics=[],
            model_used="openai/gpt-oss-120b",
            generated_at=datetime.now(timezone.utc).isoformat(),
            cached=False,
        )

    monkeypatch.setattr(
        "app.services.discovery_summary_service.generate_whole_video_summary", _worker
    )

    first = client.post("/discovery/videos/dQw4w9WgXcQ/summarize", json={})
    second = client.post("/discovery/videos/dQw4w9WgXcQ/summarize", json={})
    gate.set()
    assert first.status_code == 202
    assert second.json()["job_id"] == first.json()["job_id"]
    for _ in range(40):
        if client.get(f"/discovery/jobs/{first.json()['job_id']}").json()["status"] == "completed":
            break
        time.sleep(0.05)
    assert calls == ["dQw4w9WgXcQ"], f"the worker ran {len(calls)} times, not once"

    # The browser guards the same thing on its side, so a double click cannot
    # even send the second request.
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")
    assert "summaryStartInFlight" in js


def test_a_saved_summary_needs_no_llm_call(discovery_client, monkeypatch):
    client, SessionLocal = discovery_client
    _sign_in_user(client, SessionLocal)

    saved = DiscoveryWholeVideoSummary(
        video_id="dQw4w9WgXcQ",
        transcript_id=1,
        transcript_version=1,
        transcript_source="youtube_captions",
        timestamp_available=True,
        executive_summary="Already saved.",
        detailed_summary="Saved in full.",
        key_takeaways=["A"],
        topics=[],
        model_used="openai/gpt-oss-120b",
        generated_at=datetime.now(timezone.utc).isoformat(),
        cached=True,
    )
    monkeypatch.setattr(
        "app.services.discovery_summary_service.get_existing_whole_video_summary",
        lambda db, video_id: saved,
    )
    monkeypatch.setattr(
        "app.services.discovery_summary_service.generate_whole_video_summary",
        _no_llm_allowed,
    )

    r = client.post("/discovery/videos/dQw4w9WgXcQ/summarize", json={})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "completed"
    assert body["cached"] is True
    assert body["summary"]["executive_summary"] == "Already saved."


def _summary_with(topics: list[DiscoveryTopicSummaryItem]) -> DiscoveryWholeVideoSummary:
    return DiscoveryWholeVideoSummary(
        video_id="dQw4w9WgXcQ",
        transcript_id=1,
        transcript_version=1,
        transcript_source="youtube_captions",
        timestamp_available=True,
        executive_summary="The short version.",
        detailed_summary="The long version.",
        key_takeaways=["One thing."],
        topics=topics,
        model_used="openai/gpt-oss-120b",
        generated_at=datetime.now(timezone.utc).isoformat(),
        cached=True,
    )


def test_the_topics_arrive_after_the_summary_without_a_refresh(discovery_client, monkeypatch):
    """The summary is handed over while the topics are still being worked out."""
    client, SessionLocal = discovery_client
    _sign_in_user(client, SessionLocal)

    state = {"status": "pending", "topics": []}

    def _existing(db, video_id):
        return _summary_with(list(state["topics"]))

    monkeypatch.setattr(
        "app.services.discovery_summary_service.get_existing_whole_video_summary", _existing
    )
    monkeypatch.setattr("app.api.discovery.get_existing_whole_video_summary", _existing)
    monkeypatch.setattr("app.api.discovery.get_topics_status", lambda vid: state["status"])

    started = client.post("/discovery/videos/dQw4w9WgXcQ/summarize", json={}).json()
    assert started["status"] == "completed"
    assert started["summary"]["executive_summary"] == "The short version."
    assert started["summary"]["topics"] == []
    assert started["summary"]["topics_status"] == "pending"

    waiting = client.get("/discovery/videos/dQw4w9WgXcQ/topics").json()
    assert waiting["status"] == "pending"
    assert waiting["topics"] == []

    state["status"] = "ready"
    state["topics"] = [
        DiscoveryTopicSummaryItem(
            id=7,
            label="Consensus algorithms",
            keywords=["raft"],
            summary="Compares Raft and Paxos.",
            segment_count=1,
            spans=[{"start_seconds": 0.0, "end_seconds": 60.0, "segment_count": 1}],
        )
    ]
    arrived = client.get("/discovery/videos/dQw4w9WgXcQ/topics").json()
    assert arrived["status"] == "ready"
    assert [t["label"] for t in arrived["topics"]] == ["Consensus algorithms"]

    # And the page asks for them by itself, rather than making the reader reload.
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")
    assert "/topics`" in js and "TOPICS_POLL_INTERVAL_MS" in js
    assert "Finding the topics" in js
    html = (FRONTEND / "discovery.html").read_text(encoding="utf-8")
    assert 'id="discovery-topics-note"' in html, "nowhere to say the topics are coming"
    assert "Made from parts across the whole video." in js
    assert "Made from the full video transcript." not in js


def test_topic_cards_leave_the_server_tidied(discovery_client, monkeypatch):
    """What the card shows is cleaned on the way out; nothing stored changes."""
    client, SessionLocal = discovery_client
    _sign_in_user(client, SessionLocal)

    stored = [
        DiscoveryTopicSummaryItem(
            id=1,
            label="2027 & Ai 2027",
            keywords=["ai"],
            summary="things to s... The report sets out four scenarios.",
            segment_count=3,
            spans=[{"start_seconds": 0.0, "end_seconds": 60.0, "segment_count": 3}],
        ),
        DiscoveryTopicSummaryItem(
            id=2,
            label="Timelines",
            keywords=[],
            summary="Can you- ...",
            segment_count=1,
            spans=[{"start_seconds": 90.0, "end_seconds": 150.0, "segment_count": 1}],
        ),
    ]

    def _existing(db, video_id):
        return _summary_with(list(stored))

    monkeypatch.setattr(
        "app.services.discovery_summary_service.get_existing_whole_video_summary", _existing
    )
    monkeypatch.setattr("app.api.discovery.get_existing_whole_video_summary", _existing)

    topics = client.get("/discovery/videos/dQw4w9WgXcQ/topics").json()["topics"]
    assert [t["label"] for t in topics] == ["AI 2027", "Timelines"]
    assert topics[0]["summary"] == "The report sets out four scenarios."
    # No complete sentence survived, so this card shows its title and jumps only.
    assert topics[1]["summary"] is None
    assert topics[1]["spans"][0]["start_seconds"] == 90.0

    # The stored items themselves were not rewritten.
    assert stored[0].label == "2027 & Ai 2027"

    # The section says once what the cards show, and each card is drawn with a
    # number, a quote and real time buttons.
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")
    html = (FRONTEND / "discovery.html").read_text(encoding="utf-8")
    assert "Press a time to watch that part." in html
    assert 'id="discovery-topics-more"' in html
    for piece in ("disc-tcard", "disc-tn", "disc-tq", "disc-tk", "disc-tt"):
        assert piece in js, f"{piece} is not drawn"
    assert "`Play from ${clock}`" in js
    assert "Words that came up" in js
    assert "`Show all ${total} topics`" in js and '"Show fewer"' in js


def test_pressing_a_time_takes_the_reader_to_the_player():
    """No dot strip anywhere, and one bar under the player saying what plays."""
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")
    css = (FRONTEND / "css" / "discovery.css").read_text(encoding="utf-8")
    html = (FRONTEND / "discovery.html").read_text(encoding="utf-8")

    for source, name in ((js, "discovery.js"), (css, "discovery.css"), (html, "discovery.html")):
        assert "tmap" not in source, f"the dot strip is still in {name}"

    assert 'id="discovery-now-playing"' in html
    assert 'id="discovery-now-playing-back"' in html
    assert 'id="discovery-player-frame-wrap"' in html
    assert "Playing from ${clock}" in js
    assert '"Back to topics"' in js and '"Back"' in js
    # The bar is revealed before the scroll is worked out, or the page would
    # be measured at a position it is about to leave.
    press = js.split("function seekPlayerTo(", 1)[1].split("\n  }", 1)[0]
    assert press.index("showNowPlaying(") < press.index("scrollPlayerIntoView()")
    assert "preventScroll: true" in js
    assert "prefers-reduced-motion" in js


def test_an_unsafe_return_address_is_ignored():
    """Only a bare 11-character video id may steer where sign-in returns to."""
    from app.api.auth import safe_discovery_video_id

    assert safe_discovery_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    for hostile in (
        "https://evil.example/steal",
        "//evil.example",
        "/discovery.html?x=1",
        "dQw4w9WgXcQ/../../etc",
        "javascript:alert(1)",
        "short",
        "",
        None,
    ):
        assert safe_discovery_video_id(hostile) is None, hostile

    # And the browser applies the same rule before it ever builds a URL.
    for name in ("js/login.js", "js/discovery.js"):
        js = (FRONTEND / name).read_text(encoding="utf-8")
        assert "[A-Za-z0-9_-]{11}" in js, f"{name} does not validate the return address"


def test_no_provider_or_model_name_reaches_the_browser(discovery_client, monkeypatch):
    """Which AI vendor and model wrote the summary stays on the server."""
    client, SessionLocal = discovery_client
    _sign_in_user(client, SessionLocal)

    saved = DiscoveryWholeVideoSummary(
        video_id="dQw4w9WgXcQ",
        transcript_id=1,
        transcript_version=1,
        transcript_source="youtube_captions",
        timestamp_available=True,
        executive_summary="Saved.",
        detailed_summary="Saved in full.",
        key_takeaways=[],
        topics=[],
        model_used="openai/gpt-oss-120b",
        generated_at=datetime.now(timezone.utc).isoformat(),
        cached=True,
    )
    monkeypatch.setattr(
        "app.services.discovery_summary_service.get_existing_whole_video_summary",
        lambda db, video_id: saved,
    )

    body = client.post("/discovery/videos/dQw4w9WgXcQ/summarize", json={}).text.lower()
    for banned in ("groq", "gpt-oss", "openai", "model_used"):
        assert banned not in body, f"{banned!r} leaked into the summary response"

    for name in ("discovery.html", "index.html", "login.html"):
        page = (FRONTEND / name).read_text(encoding="utf-8").lower()
        for banned in ("groq", "gpt-oss"):
            assert banned not in page, f"{banned!r} is still printed on {name}"
    for name in ("js/discovery.js", "js/login.js", "js/alignment.js", "js/report.js"):
        js = (FRONTEND / name).read_text(encoding="utf-8").lower()
        for banned in ("groq", "gpt-oss"):
            assert banned not in js, f"{banned!r} is still printed by {name}"


def test_the_error_text_shown_to_a_reader_names_no_vendor():
    from app.core.redaction import scrub_provider_names

    assert "Groq" not in scrub_provider_names("Groq rate limit exceeded during summarization")
    assert "gpt-oss" not in scrub_provider_names("model openai/gpt-oss-120b rejected the request")
    assert scrub_provider_names("") == ""
    assert scrub_provider_names(None) is None


def test_the_home_grid_shows_only_full_rows_before_see_more():
    """The wide feature card plus whole rows: 1+8, 1+9, 1+8, 1+7 by column."""
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")

    # The column count is read from the grid, not guessed from a hard-coded
    # breakpoint, and a resize redraws from the episodes already in hand.
    assert "gridTemplateColumns" in js, "the page does not read the real column count"
    assert "Math.ceil((base - 1) / cols) * cols" in js, "the rows are not rounded up"
    assert 'addEventListener("resize"' in js, "a resize never refills the rows"
    assert "gridColumnsDrawn" in js, "a resize would redraw even without a column change"

    # Enough episodes behind the first row for every column count: 1 + 24.
    config = (FRONTEND.parent / "app" / "config.py").read_text(encoding="utf-8")
    assert "discovery_max_feed_results: int = 25" in config

    # The logic itself, in the same arithmetic the page uses.
    def shown(base: int, cols: int) -> int:
        return 1 + -(-(base - 1) // cols) * cols

    assert [shown(8, c) for c in (4, 3, 2, 1)] == [9, 10, 9, 8]


def test_the_home_grid_holds_the_rest_of_the_feed_behind_see_more():
    """Cards, then a button that reveals episodes already in hand."""
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")
    css = (FRONTEND / "css" / "discovery.css").read_text(encoding="utf-8")

    assert "visible_count" in js, "the page ignores how many cards the server says to show"
    # The button counts what is really left, not a fixed remainder.
    assert "renderSeeMore(videos.length - shown.length)" in js
    assert "discovery-see-more" in js
    assert "See more" in js
    assert ".disc-see-more" in css, "the reveal button has no styling"
    # Revealing must not go back to YouTube.
    assert "gridExpanded = true" in js
    assert "No episodes for this topic yet." in js


def test_the_page_waits_for_a_build_without_blocking_the_request():
    """A "building" answer keeps the grey cards and asks again in a moment."""
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")
    assert '"building"' in js, "the page recognises the building state"
    assert "Getting the latest podcasts..." in js
    assert "This is taking longer than usual. Please try again." in js
    assert "BUILD_POLL_MS = 2000" in js, "asks again every 2 seconds"
    assert "BUILD_GIVE_UP_MS = 60000" in js, "gives up after 60 seconds"
    assert "discovery-retry-build" in js, "and offers a button"
    # The server has to say which state it is in.
    api = (FRONTEND.parent / "app" / "api" / "discovery.py").read_text(encoding="utf-8")
    assert "state=result.state" in api


def test_a_late_feed_answer_cannot_replace_what_the_reader_is_looking_at():
    """Searching, opening a video, Saved or a topic change ends the polling."""
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")
    # One generation counter decides whose answer still counts.
    assert "feedRequestId" in js
    assert "feedRequestId !== myFeedRequest" in js, "a late answer is dropped"
    # Only one timer can exist, and it is cleared before another is set.
    assert js.count("buildPollTimer = setTimeout") == 1
    assert "clearTimeout(buildPollTimer)" in js
    # Every way of leaving the feed behind stops the polling first.
    for caller in (
        "stopBuildPolling(); // search",
        "stopBuildPolling(); // saved tab",
        "stopBuildPolling(); // player",
        "stopBuildPolling(); // topics",
    ):
        assert caller in js, f"missing: {caller}"


def test_a_topic_button_is_hidden_until_enough_saved_videos_match_it():
    js = (FRONTEND / "js" / "discovery.js").read_text(encoding="utf-8")
    assert "availableInterests" in js, "the page knows which topics are offered"
    assert "data.available_interests" in js
    api = (FRONTEND.parent / "app" / "api" / "discovery.py").read_text(encoding="utf-8")
    assert "available_interests" in api


def test_the_building_state_polling_behaves_correctly_in_node():
    """Run the real polling code in node against a fake clock and fake answers.

    Proves the behaviour, not the wording: the "taking longer" message appears
    only after a full 60 seconds of waiting, never more than one timer exists,
    coming back from Saved starts the polling again, a list already on screen is
    not reloaded, a late answer is dropped, and topics that are hidden for being
    too thin do not make the page claim to be picked for them.
    """
    node = shutil.which("node")
    if node is None:  # pragma: no cover - node is present in this project's setup
        pytest.skip("node is not installed")
    harness = Path(__file__).resolve().parent / "_discovery_polling_harness.js"
    assert harness.exists()
    result = subprocess.run(
        [node, str(harness), str(FRONTEND / "js" / "discovery.js")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = (result.stdout or "") + (result.stderr or "")
    assert "ALL_BEHAVIOUR_CHECKS_PASSED" in output, output
    assert result.returncode == 0, output


# ---------------------------------------------------------------------------
# I. The chapters a long description carries must survive being cached
# ---------------------------------------------------------------------------


class _FakeYouTube:
    """A videos.list stand-in that counts how often it was asked."""

    def __init__(self, meta):
        self._meta = meta
        self.calls = 0

    def fetch_video_metadata(self, video_id):
        self.calls += 1
        return self._meta


def _long_description_with_late_chapters() -> str:
    """A real episode's shape: a wall of links, then the chapter list.

    The chapters of a long podcast description start well past the first
    thousand characters -- "Elon Musk: War, AI, Aliens ... #400" is the episode
    this was measured on -- so any copy of the description that keeps only the
    beginning carries none of them.
    """
    filler = "\n".join(f"Sponsor link number {i}: https://example.invalid/{i}" for i in range(40))
    assert len(filler) > 1000
    chapters = "\n".join(
        [
            "0:00 - Introduction",
            "1:06:40 - Aliens",
            "1:23:20 - God",
            "1:40:00 - Diablo 4 and video games",
        ]
    )
    return f"{filler}\n\nTIMESTAMPS:\n{chapters}\n"


def test_description_chapters_survive_a_cached_detail_read(discovery_client):
    """The bug: opening the episode again replaced its chapters with nothing.

    The detail page builds its chapter list from the description, and the card
    written to the per-video cache keeps only the first 1000 characters. The
    saved-pool read already refuses such a copy, but the per-video cache reads
    did not, so the second and every later open of a long-description episode
    came back with an empty `timestamps` list -- and the panel beside the player
    then had nothing of the episode's own to show.
    """
    from app.services.youtube_service import VideoMetadata
    from app.services.discovery_service import get_discovery_video_detail

    _, SessionLocal = discovery_client
    meta = VideoMetadata(
        video_id="lex400xxxxx",
        title="Elon Musk: War, AI, Aliens",
        channel_title="Lex Fridman Podcast",
        channel_id="UC_lex",
        description=_long_description_with_late_chapters(),
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        thumbnail_url=None,
        view_count=10,
        like_count=1,
        comment_count=1,
        duration_seconds=30000,
    )
    yt = _FakeYouTube(meta)
    settings = Settings(_env_file=None)

    with SessionLocal() as db:
        first = get_discovery_video_detail(
            db, video_id="lex400xxxxx", settings=settings, youtube_service=yt
        )
    labels = [t.label for t in first.timestamps]
    assert "Aliens" in labels and "God" in labels, labels
    assert yt.calls == 1

    # Opened again: this one is answered from the cache the first read wrote.
    with SessionLocal() as db:
        second = get_discovery_video_detail(
            db, video_id="lex400xxxxx", settings=settings, youtube_service=yt
        )
    assert [t.label for t in second.timestamps] == labels, (
        "a cached read lost the episode's own chapters"
    )
    assert [t.seconds for t in second.timestamps] == [t.seconds for t in first.timestamps]
