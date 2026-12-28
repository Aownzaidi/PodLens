"""Automatic, shared, locked transcript preparation.

Nothing here touches the network, Supabase, YouTube, Google, a transcript API or
an AI service: every provider is a local fake, and the only "paid" provider is a
counting stand-in for the TranscriptAPI.com HTTP session.
"""
from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import json
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.api import routes
from app.config import Settings, get_settings
from app.database import repository
from app.database.connection import get_db
from app.main import app
from app.models.database_models import (
    AnalysisStatus,
    Base,
    TranscriptSourceType,
    Video,
    YouTubeSearchCache,
)
from app.services import transcript_preparation_service as prep
from app.services.caption_service import YouTubeCaptionService

VIDEO_ID = "prepVid0001"


# ---------------------------------------------------------------------------
# Local fakes
# ---------------------------------------------------------------------------


class _PaidSession:
    """Counting stand-in for the TranscriptAPI.com session. No network at all."""

    def __init__(self, *, status_code: int = 200, gate: threading.Event | None = None):
        self.calls = 0
        self._status_code = status_code
        self._gate = gate
        self.entered = threading.Event()

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls += 1
        self.entered.set()
        if self._gate is not None:
            assert self._gate.wait(10), "the test never released the paid provider"
        payload = {
            "language": "en",
            "transcript": [
                {"text": "Paid provider line one.", "start": 0.0, "duration": 2.0},
                {"text": "Paid provider line two.", "start": 2.0, "duration": 2.0},
            ],
        }
        return SimpleNamespace(status_code=self._status_code, json=lambda: payload)


def _free_track_factory(counter: dict):
    """A youtube-transcript-api stand-in that yields one manual English cue."""

    class _Fetched:
        def __iter__(self):
            return iter(
                [SimpleNamespace(text="Free caption cue.", start=0.0, duration=2.0)]
            )

    class _Track:
        language_code = "en"

        def fetch(self):
            return _Fetched()

    class _List:
        def find_manually_created_transcript(self, languages):
            counter["calls"] = counter.get("calls", 0) + 1
            return _Track()

        def find_generated_transcript(self, languages):  # pragma: no cover
            raise AssertionError("the manual track must be preferred")

    return lambda: SimpleNamespace(list=lambda video_id: _List())


def _service(*, free_counter=None, paid_session=None) -> YouTubeCaptionService:
    """A caption service whose only reachable providers are local fakes."""
    return YouTubeCaptionService(
        oauth_token_file=None,
        enable_transcript_api=free_counter is not None,
        transcript_api_factory=(
            _free_track_factory(free_counter) if free_counter is not None else None
        ),
        transcriptapi_key="not-a-real-key" if paid_session is not None else None,
        transcriptapi_session=paid_session,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def session_factory(tmp_path):
    """A file-backed SQLite engine, deliberately not StaticPool.

    The concurrency tests need each thread to get its own connection, exactly as
    a running server does. A shared in-memory connection would hide both the
    savepoint collisions and the write locking that matter here.
    """
    engine = create_engine(
        f"sqlite:///{tmp_path.as_posix()}/prep.db",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    yield sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        future=True,
    )
    engine.dispose()


@pytest.fixture()
def auto_settings():
    """Automatic preparation ON (the suite default is OFF, see conftest.py)."""
    return Settings(
        _env_file=None,
        auto_transcript_on_analyze=True,
        youtube_api_key="fake-yt-key",
        enable_youtube_transcript_api=False,
    )


@pytest.fixture()
def client(session_factory, auto_settings, monkeypatch):
    """TestClient wired to the per-test engine, with the podcast gate stubbed out."""
    monkeypatch.setattr(routes, "get_settings", lambda: auto_settings)
    monkeypatch.setattr(routes, "_validate_podcast_video", lambda settings, video_id: None)

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: auto_settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _seed_video(session_factory, video_id: str = VIDEO_ID) -> int:
    with session_factory() as db:
        video = Video(
            video_id=video_id, url=f"https://www.youtube.com/watch?v={video_id}"
        )
        db.add(video)
        db.commit()
        return int(video.id)


def _seed_transcript(
    session_factory,
    video_id: str = VIDEO_ID,
    *,
    source_type: TranscriptSourceType = TranscriptSourceType.UPLOADED_SRT,
    text: str = "An already saved transcript segment.",
) -> int:
    with session_factory() as db:
        video = repository.get_video_by_video_id(db, video_id)
        if video is None:
            video = Video(
                video_id=video_id, url=f"https://www.youtube.com/watch?v={video_id}"
            )
            db.add(video)
            db.flush()
        transcript, _ = repository.create_transcript_with_segments(
            db,
            video,
            source_type=source_type,
            raw_content=text,
            segments=[
                {
                    "segment_index": 0,
                    "start_seconds": 0.0,
                    "end_seconds": 20.0,
                    "text": text,
                }
            ],
            language="en",
            timestamp_available=True,
        )
        db.commit()
        return int(transcript.id)


# ---------------------------------------------------------------------------
# 1. A saved transcript costs nothing
# ---------------------------------------------------------------------------


def test_a_saved_transcript_is_returned_with_no_external_call(session_factory):
    saved_id = _seed_transcript(session_factory)
    paid = _PaidSession()
    free_counter: dict = {}

    outcome = prep.prepare_transcript(
        VIDEO_ID,
        session_factory=session_factory,
        caption_service=_service(free_counter=free_counter, paid_session=paid),
    )

    assert outcome.outcome_status == "available"
    assert outcome.provider_used == "existing_database"
    assert outcome.transcript is not None and int(outcome.transcript.id) == saved_id
    assert paid.calls == 0
    assert free_counter.get("calls", 0) == 0


# ---------------------------------------------------------------------------
# 2. Two callers at the same moment share one paid call
# ---------------------------------------------------------------------------


def test_two_simultaneous_callers_make_one_paid_call_and_share_the_transcript(
    session_factory,
):
    _seed_video(session_factory)
    release = threading.Event()
    paid = _PaidSession(gate=release)
    service = _service(paid_session=paid)
    results: dict[str, object] = {}

    def _call(name: str) -> None:
        results[name] = prep.prepare_transcript(
            VIDEO_ID, session_factory=session_factory, caption_service=service
        )

    analyze = threading.Thread(target=_call, args=("analyze",), daemon=True)
    analyze.start()
    assert paid.entered.wait(5), "the first caller never reached the paid provider"

    # The second caller arrives while the first still holds the per-video lock.
    summary = threading.Thread(target=_call, args=("summary",), daemon=True)
    summary.start()
    assert prep.is_preparing(VIDEO_ID)

    release.set()
    analyze.join(10)
    summary.join(10)

    assert paid.calls == 1, "the paid provider must be called once for the two callers"
    first, second = results["analyze"], results["summary"]
    assert first.outcome_status == "available"
    assert second.outcome_status == "available"
    assert int(first.transcript.id) == int(second.transcript.id)

    with session_factory() as db:
        video = repository.get_video_by_video_id(db, VIDEO_ID)
        assert len(repository.list_transcripts_for_video(db, video.id)) == 1


# ---------------------------------------------------------------------------
# 3. A free source costs no paid credits
# ---------------------------------------------------------------------------


def test_a_working_free_source_makes_no_paid_call(session_factory):
    _seed_video(session_factory)
    paid = _PaidSession()
    free_counter: dict = {}

    outcome = prep.prepare_transcript(
        VIDEO_ID,
        session_factory=session_factory,
        caption_service=_service(free_counter=free_counter, paid_session=paid),
    )

    assert outcome.outcome_status == "available"
    assert outcome.provider_used == "youtube_transcript_api"
    assert free_counter["calls"] == 1
    assert paid.calls == 0


# ---------------------------------------------------------------------------
# 4. "No captions" is remembered, and tried again once it expires
# ---------------------------------------------------------------------------


def test_no_captions_is_remembered_and_retried_after_the_memory_expires(
    session_factory,
):
    _seed_video(session_factory)
    paid = _PaidSession(status_code=404)
    service = _service(paid_session=paid)

    first = prep.prepare_transcript(
        VIDEO_ID, session_factory=session_factory, caption_service=service
    )
    assert first.outcome_status == "no_captions"
    assert paid.calls == 1

    # While remembered: no external call at all.
    second = prep.prepare_transcript(
        VIDEO_ID, session_factory=session_factory, caption_service=service
    )
    assert second.outcome_status == "no_captions"
    assert paid.calls == 1

    with session_factory() as db:
        row = db.execute(
            select(YouTubeSearchCache).where(
                YouTubeSearchCache.cache_key == prep.failure_memory_key(VIDEO_ID)
            )
        ).scalar_one()
        payload = json.loads(row.results_json)
        assert payload["outcome_status"] == "no_captions"
        # A confirmed "this video has no captions" is kept for seven days.
        kept = row.expires_at.replace(tzinfo=timezone.utc) - row.fetched_at.replace(
            tzinfo=timezone.utc
        )
        assert kept == timedelta(seconds=prep.NO_CAPTIONS_MEMORY_SECONDS)
        row.expires_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(
            minutes=1
        )
        db.commit()

    third = prep.prepare_transcript(
        VIDEO_ID, session_factory=session_factory, caption_service=service
    )
    assert third.outcome_status == "no_captions"
    assert paid.calls == 2, "an expired memory must allow one more attempt"


def test_a_temporary_failure_is_remembered_only_briefly(session_factory):
    _seed_video(session_factory)
    paid = _PaidSession(status_code=429)  # credits used up / rate limited

    outcome = prep.prepare_transcript(
        VIDEO_ID, session_factory=session_factory, caption_service=_service(paid_session=paid)
    )

    assert outcome.outcome_status == "blocked"
    with session_factory() as db:
        row = db.execute(
            select(YouTubeSearchCache).where(
                YouTubeSearchCache.cache_key == prep.failure_memory_key(VIDEO_ID)
            )
        ).scalar_one()
        kept = row.expires_at.replace(tzinfo=timezone.utc) - row.fetched_at.replace(
            tzinfo=timezone.utc
        )
        assert kept == timedelta(seconds=prep.TEMPORARY_FAILURE_MEMORY_SECONDS)


def test_an_upload_still_works_while_a_failure_is_remembered(session_factory):
    _seed_video(session_factory)
    paid = _PaidSession(status_code=404)
    prep.prepare_transcript(
        VIDEO_ID, session_factory=session_factory, caption_service=_service(paid_session=paid)
    )

    uploaded_id = _seed_transcript(session_factory, text="Uploaded after the refusal.")

    outcome = prep.prepare_transcript(
        VIDEO_ID, session_factory=session_factory, caption_service=_service(paid_session=paid)
    )
    assert outcome.provider_used == "existing_database"
    assert int(outcome.transcript.id) == uploaded_id
    assert paid.calls == 1


# ---------------------------------------------------------------------------
# 5-7. The Analyze route
# ---------------------------------------------------------------------------


def _stub_pipeline(monkeypatch, session_factory, ran: list) -> None:
    """Replace the comment pipeline with a stand-in that completes the analysis."""

    def _fake_pipeline(analysis_id: int, url: str) -> None:
        ran.append(analysis_id)
        with session_factory() as db:
            analysis = repository.get_analysis_result(db, analysis_id)
            analysis.status = AnalysisStatus.COMPLETED
            db.commit()

    monkeypatch.setattr(routes, "_run_pipeline_background", _fake_pipeline)


def test_a_transcript_failure_never_stops_the_comment_analysis(
    client, session_factory, monkeypatch
):
    ran: list = []
    _stub_pipeline(monkeypatch, session_factory, ran)

    class _ExplodingService:
        def set_reuse_check(self, _check):
            pass

        def acquire_captions(self, *args, **kwargs):
            raise RuntimeError("provider blew up")

    monkeypatch.setattr(routes, "_build_caption_service", _ExplodingService)

    response = client.post(
        "/api/analyze", json={"url": f"https://www.youtube.com/watch?v={VIDEO_ID}"}
    )

    assert response.status_code == 202, response.text
    prep.wait_for_transcript_preparation(timeout=10)
    analysis_id = response.json()["analysis_id"]
    assert ran == [analysis_id]
    with session_factory() as db:
        analysis = repository.get_analysis_result(db, analysis_id)
        assert analysis.status == AnalysisStatus.COMPLETED
        video = repository.get_video_by_video_id(db, VIDEO_ID)
        assert repository.get_latest_valid_transcript(db, video.id) is None


def test_analyze_answers_without_waiting_for_a_slow_transcript(
    client, session_factory, monkeypatch
):
    _stub_pipeline(monkeypatch, session_factory, [])
    release = threading.Event()
    paid = _PaidSession(gate=release)
    monkeypatch.setattr(
        routes, "_build_caption_service", lambda: _service(paid_session=paid)
    )

    response = client.post(
        "/api/analyze", json={"url": f"https://www.youtube.com/watch?v={VIDEO_ID}"}
    )

    assert response.status_code == 202, response.text
    # The answer came back while the transcript fetch is still blocked.
    assert paid.entered.wait(5)
    assert release.is_set() is False
    assert prep.is_preparing(VIDEO_ID)

    release.set()
    prep.wait_for_transcript_preparation(timeout=10)
    with session_factory() as db:
        video = repository.get_video_by_video_id(db, VIDEO_ID)
        assert repository.get_latest_valid_transcript(db, video.id) is not None


def test_analyze_also_prepares_a_transcript_while_an_analysis_is_running(
    client, session_factory, monkeypatch
):
    """A second Analyze for a video whose run is still active returns early --
    the transcript must still be prepared on that path."""
    _stub_pipeline(monkeypatch, session_factory, [])
    free_counter: dict = {}
    monkeypatch.setattr(
        routes, "_build_caption_service", lambda: _service(free_counter=free_counter)
    )

    video_pk = _seed_video(session_factory)
    with session_factory() as db:
        video = db.get(Video, video_pk)
        repository.create_analysis_result(db, video)
        db.commit()

    response = client.post(
        "/api/analyze", json={"url": f"https://www.youtube.com/watch?v={VIDEO_ID}"}
    )

    assert response.status_code == 202
    assert "already in progress" in response.json()["message"]
    prep.wait_for_transcript_preparation(timeout=10)
    assert free_counter["calls"] == 1


def test_with_the_setting_off_analyze_starts_nothing_but_the_others_still_work(
    session_factory, monkeypatch
):
    off_settings = Settings(
        _env_file=None,
        auto_transcript_on_analyze=False,
        youtube_api_key="fake-yt-key",
        enable_youtube_transcript_api=False,
    )
    monkeypatch.setattr(routes, "get_settings", lambda: off_settings)
    monkeypatch.setattr(routes, "_validate_podcast_video", lambda settings, video_id: None)
    _stub_pipeline(monkeypatch, session_factory, [])

    free_counter: dict = {}
    monkeypatch.setattr(
        routes, "_build_caption_service", lambda: _service(free_counter=free_counter)
    )

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: off_settings
    try:
        with TestClient(app) as test_client:
            analyzed = test_client.post(
                "/api/analyze",
                json={"url": f"https://www.youtube.com/watch?v={VIDEO_ID}"},
            )
            assert analyzed.status_code == 202
            prep.wait_for_transcript_preparation(timeout=5)
            assert free_counter.get("calls", 0) == 0, "Analyze must start nothing"

            # The manual button still works with the setting off.
            acquired = test_client.post(
                f"/api/videos/{VIDEO_ID}/transcript/acquire-captions", json={}
            )
            assert acquired.status_code == 200
            assert acquired.json()["outcome_status"] == "available"
            assert free_counter["calls"] == 1
    finally:
        app.dependency_overrides.clear()

    # Discover's Get summary path uses the same shared function, also with the
    # setting off: the setting only governs the Analyze route.
    second = prep.prepare_transcript(
        VIDEO_ID,
        session_factory=session_factory,
        settings=off_settings,
        caption_service=_service(free_counter=free_counter),
    )
    assert second.provider_used == "existing_database"


# ---------------------------------------------------------------------------
# 8. An upload during preparation stays the selected transcript
# ---------------------------------------------------------------------------


def test_an_upload_made_during_preparation_stays_the_selected_transcript(
    session_factory,
):
    _seed_video(session_factory)
    release = threading.Event()
    paid = _PaidSession(gate=release)
    service = _service(paid_session=paid)
    outcomes: list = []

    def _prepare() -> None:
        outcomes.append(
            prep.prepare_transcript(
                VIDEO_ID, session_factory=session_factory, caption_service=service
            )
        )

    worker = threading.Thread(target=_prepare, daemon=True)
    worker.start()
    assert paid.entered.wait(5)

    uploaded_id = _seed_transcript(session_factory, text="Uploaded mid-fetch.")
    release.set()
    worker.join(10)

    assert outcomes[0].outcome_status == "available"
    with session_factory() as db:
        video = repository.get_video_by_video_id(db, VIDEO_ID)
        selected = repository.resolve_selected_transcript(db, video.id)
        assert int(selected.id) == uploaded_id, (
            "the transcript uploaded during the fetch must stay selected"
        )
        assert int(outcomes[0].transcript.id) == uploaded_id


# ---------------------------------------------------------------------------
# 9. transcript_state
# ---------------------------------------------------------------------------


def _state(client, video_id: str = VIDEO_ID) -> str:
    response = client.get(f"/api/videos/{video_id}/transcript/status")
    assert response.status_code == 200, response.text
    return response.json()["transcript_state"]


def test_transcript_state_reports_none_when_nothing_is_known(client, session_factory):
    _seed_video(session_factory)
    assert _state(client) == "none"


def test_transcript_state_reports_ready_for_a_saved_transcript(client, session_factory):
    _seed_transcript(session_factory)
    assert _state(client) == "ready"


def test_transcript_state_reports_preparing_while_the_lock_is_held(
    client, session_factory
):
    _seed_video(session_factory)
    with prep.hold_for_testing(VIDEO_ID):
        assert _state(client) == "preparing"
    assert _state(client) == "none"


def test_transcript_state_reports_unavailable_while_a_failure_is_remembered(
    client, session_factory
):
    _seed_video(session_factory)
    with session_factory() as db:
        prep.remember_failure(
            db,
            VIDEO_ID,
            SimpleNamespace(
                outcome_status="no_captions",
                message="No caption tracks are available for this video on YouTube.",
                captions_exist=False,
            ),
        )
    assert _state(client) == "unavailable"


def test_reading_the_status_never_starts_a_fetch(client, session_factory, monkeypatch):
    _seed_video(session_factory)
    paid = _PaidSession()
    free_counter: dict = {}
    monkeypatch.setattr(
        routes,
        "_build_caption_service",
        lambda: _service(free_counter=free_counter, paid_session=paid),
    )

    assert _state(client) == "none"

    assert paid.calls == 0
    assert free_counter.get("calls", 0) == 0
