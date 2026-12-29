import io
from types import SimpleNamespace
import wave

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import routes
from app.core.exceptions import WhisperTranscriptionError
from app.database.connection import get_db
from app.main import app
from app.models.database_models import Base, TranscriptStatus
from app.services.caption_service import YouTubeCaptionService
from app.services.whisper_service import GroqWhisperService


def _make_wav_bytes(duration_seconds: float = 0.5, framerate: int = 8000) -> bytes:
    buf = io.BytesIO()
    nframes = int(duration_seconds * framerate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(framerate)
        wf.writeframes(b"\x01\x00" * nframes)
    return buf.getvalue()


@pytest.fixture()
def api_ctx(monkeypatch):
    from app import config
    from app.services import podcast_classifier

    fake_settings = config.Settings(
        _env_file=None,
        youtube_api_key="fake-yt-key",
        enable_youtube_transcript_api=False,
    )
    monkeypatch.setattr(routes, "get_settings", lambda: fake_settings)

    class _StubPodcastYT:
        def __init__(self, *args, **kwargs):
            pass

        def fetch_video_metadata(self, video_id):
            return SimpleNamespace(
                video_id=video_id,
                title=f"Podcast Test Episode ({video_id})",
                category_id="22",
                duration_seconds=3600,
            )

    monkeypatch.setattr(routes, "YouTubeService", _StubPodcastYT)
    monkeypatch.setattr(
        podcast_classifier,
        "classify_podcast",
        lambda metadata, llm: podcast_classifier.ClassificationResult("PODCAST", "ok"),
    )
    # Prevent TestClient lifespan from touching a real podlens.db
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
    with TestClient(app) as client:
        yield client, TestingSessionLocal
    app.dependency_overrides.clear()
    engine.dispose()


def test_transcript_status_and_caption_acquisition_flow(api_ctx, monkeypatch):
    client, _ = api_ctx
    vid = "pod12345678"

    # Invalid video ID rejected cleanly
    bad_resp = client.get("/api/videos/bad_id/transcript/status")
    assert bad_resp.status_code == 422

    # Unconfigured OAuth and disabled free transcript API reports authorization_required cleanly
    monkeypatch.setattr(
        routes,
        "_build_caption_service",
        lambda: YouTubeCaptionService(
            oauth_token_file=None, enable_transcript_api=False
        ),
    )
    monkeypatch.setattr(
        routes,
        "_build_whisper_service",
        lambda: GroqWhisperService(api_key=None),
    )

    status_resp = client.get(f"/api/videos/{vid}/transcript/status")
    assert status_resp.status_code == 200
    body = status_resp.json()
    assert body["has_transcript"] is False
    assert body["caption_authorization_configured"] is False
    assert body["whisper_configured"] is False
    assert "No transcript was provided" in body["confirmation_prompt"]
    assert set(body["available_upload_options"]) == {
        "upload_audio_whisper",
        "upload_transcript_file",
    }

    cap_resp = client.post(
        f"/api/videos/{vid}/transcript/acquire-captions", json={"language": "en"}
    )
    assert cap_resp.status_code == 200
    assert cap_resp.json()["outcome_status"] == "authorization_required"

    # Mocked free youtube-transcript-api succeeds without OAuth -> persists v1
    class _FakeFetched:
        language_code = "en"
        is_generated = False
        snippets = [
            SimpleNamespace(text="Free manual caption cue.", start=0.5, duration=2.5)
        ]

        def __iter__(self):
            return iter(self.snippets)

    class _FakeTrack:
        language_code = "en"
        is_generated = False

        def fetch(self):
            return _FakeFetched()

    class _FakeList:
        def find_manually_created_transcript(self, languages):
            return _FakeTrack()

        def find_generated_transcript(self, languages):
            raise AssertionError("manual should be chosen first")

    monkeypatch.setattr(
        routes,
        "_build_caption_service",
        lambda: YouTubeCaptionService(
            oauth_token_file=None,
            enable_transcript_api=True,
            transcript_api_factory=lambda: SimpleNamespace(
                list=lambda video_id: _FakeList()
            ),
        ),
    )
    free_cap = client.post(
        f"/api/videos/{vid}/transcript/acquire-captions", json={"language": "en"}
    )
    assert free_cap.status_code == 200
    free_data = free_cap.json()
    assert free_data["outcome_status"] == "available"
    assert free_data["provider_used"] == "youtube_transcript_api"
    assert free_data["caption_kind"] == "manual"
    assert free_data["transcript"]["transcript"]["version_number"] == 1
    assert free_data["transcript"]["transcript"]["source_type"] == "youtube_captions"

    # Subsequent call without force_refresh reuses existing DB transcript
    reuse_cap = client.post(
        f"/api/videos/{vid}/transcript/acquire-captions", json={"language": "en"}
    )
    assert reuse_cap.status_code == 200
    assert reuse_cap.json()["provider_used"] == "existing_database"
    assert reuse_cap.json()["transcript"]["transcript"]["version_number"] == 1

    # Mock authorized captions client with force_refresh=True -> succeeds and persists v2
    srt_payload = b"1\n00:00:01,000 --> 00:00:04,000\nAuthorized caption line.\n"
    fake_captions_res = SimpleNamespace(
        list=lambda part, videoId: SimpleNamespace(
            execute=lambda: {
                "items": [{"id": "cap1", "snippet": {"language": "en", "trackKind": "standard"}}]
            }
        ),
        download=lambda id, tfmt: SimpleNamespace(execute=lambda: srt_payload),
    )
    monkeypatch.setattr(
        routes,
        "_build_caption_service",
        lambda: YouTubeCaptionService(
            client_override=SimpleNamespace(captions=lambda: fake_captions_res),
            enable_transcript_api=False,
        ),
    )
    ok_cap = client.post(
        f"/api/videos/{vid}/transcript/acquire-captions",
        json={"language": "en", "force_refresh": True},
    )
    assert ok_cap.status_code == 200
    ok_data = ok_cap.json()
    assert ok_data["outcome_status"] == "available"
    assert ok_data["provider_used"] == "youtube_data_api_v3"
    assert ok_data["caption_kind"] == "manual"
    assert ok_data["transcript"]["transcript"]["version_number"] == 2
    assert ok_data["transcript"]["transcript"]["source_type"] == "youtube_captions"
    assert ok_data["transcript"]["segments"][0]["start_seconds"] == pytest.approx(1.0)


def test_manual_upload_versioning_selection_and_error_handling(api_ctx):
    client, SessionLocal = api_ctx
    vid = "upl12345678"
    other_vid = "oth12345678"

    # 1. Valid TXT upload -> v1
    r1 = client.post(
        f"/api/videos/{vid}/transcript/upload",
        files={"file": ("notes.txt", b"Plain text podcast notes.", "text/plain")},
        data={"language": "en"},
    )
    assert r1.status_code == 201
    d1 = r1.json()
    assert d1["transcript"]["version_number"] == 1
    assert d1["transcript"]["timestamp_available"] is False
    assert d1["segments"][0]["start_seconds"] is None
    t1_id = d1["transcript"]["id"]

    # 2. Valid VTT upload -> v2
    vtt = b"WEBVTT\n\n00:00:02.000 --> 00:00:06.000\nWelcome everyone.\n"
    r2 = client.post(
        f"/api/videos/{vid}/transcript/upload",
        files={"file": ("subs.vtt", vtt, "text/vtt")},
    )
    assert r2.status_code == 201
    t2_id = r2.json()["transcript"]["id"]
    assert r2.json()["transcript"]["version_number"] == 2
    assert r2.json()["transcript"]["timestamp_available"] is True

    # 3. Malformed SRT upload -> 422, v2 remains selected
    r_bad = client.post(
        f"/api/videos/{vid}/transcript/upload",
        files={"file": ("broken.srt", b"Not a valid SRT", "application/x-subrip")},
    )
    assert r_bad.status_code == 422

    # Upload on another video to test cross-video rejection
    r_other = client.post(
        f"/api/videos/{other_vid}/transcript/upload",
        files={"file": ("other.txt", b"Other video text", "text/plain")},
    )
    assert r_other.status_code == 201
    other_tid = r_other.json()["transcript"]["id"]

    # 4. Manual selection to v1, verify cross-video rejection
    r_cross = client.post(
        f"/api/videos/{vid}/transcript/select",
        json={"mode": "manual", "transcript_id": other_tid},
    )
    assert r_cross.status_code == 422

    r_sel = client.post(
        f"/api/videos/{vid}/transcript/select",
        json={"mode": "manual", "transcript_id": t1_id},
    )
    assert r_sel.status_code == 200
    assert r_sel.json()["selection_mode"] == "manual"
    assert r_sel.json()["resolved_transcript"]["id"] == t1_id

    # 5. Upload valid SRT v4 -> manual selection remains on t1_id
    srt = b"1\n00:00:00,000 --> 00:00:05,000\nFourth version.\n"
    r4 = client.post(
        f"/api/videos/{vid}/transcript/upload",
        files={"file": ("v4.srt", srt, "application/x-subrip")},
    )
    assert r4.status_code == 201
    t4_id = r4.json()["transcript"]["id"]

    cur = client.get(f"/api/videos/{vid}/transcript")
    assert cur.status_code == 200
    assert cur.json()["selection_mode"] == "manual"
    assert cur.json()["transcript"]["id"] == t1_id

    # 6. List versions shows all 4 (including failed v3)
    vers = client.get(f"/api/videos/{vid}/transcripts")
    assert vers.status_code == 200
    assert len(vers.json()["versions"]) == 4

    # 7. Switch back to automatic -> resolves t4_id
    r_auto = client.post(
        f"/api/videos/{vid}/transcript/select",
        json={"mode": "automatic"},
    )
    assert r_auto.status_code == 200
    assert r_auto.json()["selection_mode"] == "automatic"
    assert r_auto.json()["selected_transcript_id"] is None
    assert r_auto.json()["resolved_transcript"]["id"] == t4_id

    # 8. Unavailable manual selection returns 409 (never silent fallback)
    client.post(
        f"/api/videos/{vid}/transcript/select",
        json={"mode": "manual", "transcript_id": t1_id},
    )
    with SessionLocal() as db:
        from app.models.database_models import Transcript

        row = db.get(Transcript, t1_id)
        row.status = TranscriptStatus.UNAVAILABLE
        db.commit()

    broken_get = client.get(f"/api/videos/{vid}/transcript")
    assert broken_get.status_code == 409


def test_audio_upload_whisper_endpoints_and_error_mapping(api_ctx, monkeypatch):
    client, _ = api_ctx
    vid = "aud12345678"

    # Unconfigured Whisper -> 503
    monkeypatch.setattr(
        routes, "_build_whisper_service", lambda: GroqWhisperService(api_key=None)
    )
    r503 = client.post(
        f"/api/videos/{vid}/transcript/audio",
        files={"file": ("sample.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert r503.status_code == 503

    # Configured Whisper with mocked client -> 201
    fake_transcriptions = SimpleNamespace(
        create=lambda **kwargs: SimpleNamespace(
            text="Spoken audio segment.",
            language="en",
            segments=[{"start": 0.0, "end": 3.5, "text": "Spoken audio segment."}],
        )
    )
    monkeypatch.setattr(
        routes,
        "_build_whisper_service",
        lambda: GroqWhisperService(
            api_key="mock-key",
            client_override=SimpleNamespace(
                audio=SimpleNamespace(transcriptions=fake_transcriptions)
            ),
        ),
    )

    # Corrupted fake WAV -> 422
    r_bad = client.post(
        f"/api/videos/{vid}/transcript/audio",
        files={"file": ("bad.wav", b"not-wav", "audio/wav")},
    )
    assert r_bad.status_code == 422

    # Valid WAV -> 201
    r_ok = client.post(
        f"/api/videos/{vid}/transcript/audio",
        files={"file": ("good.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert r_ok.status_code == 201
    body = r_ok.json()
    assert body["transcript"]["source_type"] == "whisper"
    assert body["transcript"]["timestamp_available"] is True
    assert body["segments"][0]["end_seconds"] == pytest.approx(3.5)

    # Rate limit failure -> 429
    class RateLimitedSvc(GroqWhisperService):
        def transcribe_audio_bytes(self, *args, **kwargs):
            raise WhisperTranscriptionError("Groq Whisper rate limit exceeded.")

    monkeypatch.setattr(
        routes, "_build_whisper_service", lambda: RateLimitedSvc(api_key="mock-key")
    )
    r429 = client.post(
        f"/api/videos/{vid}/transcript/audio",
        files={"file": ("good.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert r429.status_code == 429


def test_comment_only_confirmation_workflow_and_backward_compatibility(api_ctx, monkeypatch):
    client, _ = api_ctx
    from app import config
    from app.services import podcast_classifier, youtube_service

    vid = "pod98765432"
    url = f"https://www.youtube.com/watch?v={vid}"

    fake_settings = config.Settings(_env_file=None, youtube_api_key="fake-yt-key")
    monkeypatch.setattr(routes, "get_settings", lambda: fake_settings)

    class StubYT:
        def __init__(self, *args, **kwargs):
            pass

        def fetch_video_metadata(self, video_id):
            return SimpleNamespace(
                video_id=video_id,
                title="AI Podcast Episode 1",
                category_id="22",
                duration_seconds=3600,
            )

    monkeypatch.setattr(routes, "YouTubeService", StubYT)
    monkeypatch.setattr(
        podcast_classifier,
        "classify_podcast",
        lambda metadata, llm: podcast_classifier.ClassificationResult("PODCAST", "ok"),
    )
    monkeypatch.setattr(routes, "_run_pipeline_background", lambda analysis_id, u: None)

    # 1. require_transcript_check=True with no transcript -> 409 confirmation prompt, no DB analysis started
    r_confirm = client.post(
        "/api/analyze",
        json={"url": url, "require_transcript_check": True},
    )
    assert r_confirm.status_code == 409
    assert (
        r_confirm.json()["detail"]
        == "No transcript was provided. Would you like to continue with audience comment analysis only?"
    )

    # 2. Explicitly declined -> 400 cancelled, analysis not initiated
    r_declined = client.post(
        "/api/analyze",
        json={"url": url, "require_transcript_check": True, "confirm_comment_only": False},
    )
    assert r_declined.status_code == 400

    # 3. Explicitly confirmed -> 202 starts comment-only analysis
    r_confirmed = client.post(
        "/api/analyze",
        json={"url": url, "require_transcript_check": True, "confirm_comment_only": True},
    )
    assert r_confirmed.status_code == 202

    # 4. Existing callers omitting new flags -> still 202 backward compatible
    r_legacy = client.post(
        "/api/analyze",
        json={"url": "https://www.youtube.com/watch?v=leg12345678"},
    )
    assert r_legacy.status_code == 202


def test_oversized_upload_413_and_invalid_manual_selection_blocks_analyze_409(api_ctx, monkeypatch):
    client, SessionLocal = api_ctx
    from app import config
    from app.models.database_models import Transcript
    from app.services import podcast_classifier

    vid = "ovr12345678"
    small_settings = config.Settings(
        _env_file=None,
        youtube_api_key="fake-yt-key",
        max_transcript_file_bytes=16,
        max_audio_upload_bytes=32,
        whisper_api_key="mock-key",
    )
    monkeypatch.setattr(routes, "get_settings", lambda: small_settings)
    monkeypatch.setattr(
        routes, "_build_whisper_service", lambda: GroqWhisperService(api_key="mock-key")
    )

    r_txt_big = client.post(
        f"/api/videos/{vid}/transcript/upload",
        files={"file": ("big.txt", b"x" * 64, "text/plain")},
    )
    assert r_txt_big.status_code == 413

    r_aud_big = client.post(
        f"/api/videos/{vid}/transcript/audio",
        files={"file": ("big.wav", b"RIFF" + b"0" * 64, "audio/wav")},
    )
    assert r_aud_big.status_code == 413

    # Content-Length header pre-check rejects oversized uploads before reading full stream
    r_hdr_big = client.post(
        f"/api/videos/{vid}/transcript/upload",
        headers={"Content-Length": str(500 * 1024)},
        files={"file": ("tiny.txt", b"hello", "text/plain")},
    )
    assert r_hdr_big.status_code == 413

    # Create valid transcript, select manually, then mark UNAVAILABLE -> /api/analyze(require_transcript_check=True) returns 409
    monkeypatch.setattr(
        routes,
        "get_settings",
        lambda: config.Settings(_env_file=None, youtube_api_key="fake-yt-key"),
    )
    r_ok = client.post(
        f"/api/videos/{vid}/transcript/upload",
        files={"file": ("ok.txt", b"Valid text.", "text/plain")},
    )
    assert r_ok.status_code == 201
    t_id = r_ok.json()["transcript"]["id"]
    client.post(
        f"/api/videos/{vid}/transcript/select",
        json={"mode": "manual", "transcript_id": t_id},
    )
    with SessionLocal() as db:
        row = db.get(Transcript, t_id)
        row.status = TranscriptStatus.UNAVAILABLE
        db.commit()

    monkeypatch.setattr(routes, "_run_pipeline_background", lambda analysis_id, u: None)

    r_409 = client.post(
        "/api/analyze",
        json={"url": f"https://www.youtube.com/watch?v={vid}", "require_transcript_check": True},
    )
    assert r_409.status_code == 409
    assert "selected" in r_409.json()["detail"].lower()


def test_transcript_endpoints_enforce_podcast_validation(api_ctx, monkeypatch):
    client, SessionLocal = api_ctx
    from app.models.database_models import Transcript, Video
    from app.services import podcast_classifier

    vid = "dQw4w9WgXcQ"

    class _MusicYT:
        def __init__(self, *args, **kwargs):
            pass

        def fetch_video_metadata(self, video_id):
            return SimpleNamespace(
                video_id=video_id,
                title="Official Music Video",
                category_id="10",
                duration_seconds=212,
            )

    monkeypatch.setattr(routes, "YouTubeService", _MusicYT)
    monkeypatch.setattr(
        podcast_classifier,
        "classify_podcast",
        lambda metadata, llm: podcast_classifier.ClassificationResult(
            "NOT_PODCAST", "Music video"
        ),
    )
    monkeypatch.setattr(
        routes, "_build_whisper_service", lambda: GroqWhisperService(api_key="mock-key")
    )

    r_cap = client.post(f"/api/videos/{vid}/transcript/acquire-captions", json={"language": "en"})
    assert r_cap.status_code == 422
    assert "podcast" in r_cap.json()["detail"].lower()

    r_txt = client.post(
        f"/api/videos/{vid}/transcript/upload",
        files={"file": ("notes.txt", b"Non-podcast text.", "text/plain")},
    )
    assert r_txt.status_code == 422

    r_aud = client.post(
        f"/api/videos/{vid}/transcript/audio",
        files={"file": ("clip.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert r_aud.status_code == 422

    # Ensure no Video or Transcript rows were persisted for rejected content
    with SessionLocal() as db:
        assert db.query(Video).filter_by(video_id=vid).count() == 0
        assert db.query(Transcript).count() == 0




def test_acquire_captions_holds_no_connection_while_preparing(api_ctx, monkeypatch):
    """The request's own session must let go before prepare_transcript waits.

    prepare_transcript takes a per-video lock and may then go to the network.
    The route had already run the ownership check and the saved-transcript
    lookup on its own session, which autobegins a transaction and keeps a
    pooled connection checked out -- so every caller waiting on that lock was
    also holding a connection for the whole wait.
    """
    from app.database.connection import get_db as real_get_db
    from app.services.transcript_preparation_service import CaptionAcquisitionOutcome

    client, TestingSessionLocal = api_ctx
    vid = "pod99999999"

    sessions = []

    def _tracking_db():
        db = TestingSessionLocal()
        sessions.append(db)
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[real_get_db] = _tracking_db

    held = {}

    def _spy_prepare(video_id, **kwargs):
        held["in_transaction"] = sessions[-1].in_transaction()
        return CaptionAcquisitionOutcome(
            outcome_status="unavailable",
            message="no captions",
            provider_used=None,
            caption_kind=None,
            captions_exist=False,
            transcript=None,
            confirmation_prompt=None,
        )

    monkeypatch.setattr(routes, "prepare_transcript", _spy_prepare)

    resp = client.post(f"/api/videos/{vid}/transcript/acquire-captions", json={})
    assert resp.status_code == 200
    body = resp.json()
    assert body["outcome_status"] == "unavailable"
    assert body["video_id"] == vid
    assert "available_upload_options" in body

    assert held, "prepare_transcript was never reached"
    assert held["in_transaction"] is False, (
        "the request's session was still holding a connection while "
        "prepare_transcript waited for the lock or the network"
    )
