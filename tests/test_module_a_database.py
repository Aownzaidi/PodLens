from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import threading

import pytest
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import sessionmaker

from app.core.exceptions import InvalidTranscriptSelectionError
from app.database import repository
from app.models.database_models import (
    AlignmentSource,
    AnalysisResult,
    AnalysisStatus,
    Base,
    Comment,
    CommentAnalysis,
    CommentTranscriptMatch,
    ModuleARun,
    ModuleARunStatus,
    PodcastTopic,
    SentimentLabel,
    TopicSegmentLink,
    Transcript,
    TranscriptSegment,
    TranscriptSelectionMode,
    TranscriptSourceType,
    TranscriptStatus,
    Video,
    VideoTranscriptPreference,
)
from app.services.youtube_service import CollectedComment, VideoMetadata


def _metadata(video_id: str = "abc12345678") -> VideoMetadata:
    return VideoMetadata(
        video_id=video_id,
        title="Module A Test Podcast",
        channel_title="Test Channel",
        channel_id="chan_1",
        description="Podcast episode description",
        published_at=datetime.now(timezone.utc),
        thumbnail_url="https://example.com/thumb.jpg",
        view_count=1000,
        like_count=100,
        comment_count=2,
        comments_disabled=False,
    )


def _add_video_with_comments(db_session, video_id: str = "abc12345678"):
    video = repository.get_or_create_video(
        db_session, _metadata(video_id), f"https://youtu.be/{video_id}"
    )
    db_session.flush()
    c1 = CollectedComment(
        youtube_comment_id=f"yt_c1_{video_id}",
        text="Loved the AI discussion!",
        author_display_name="Alice",
        author_channel_id="ua1",
        like_count=12,
        published_at=datetime.now(timezone.utc),
        updated_at=None,
    )
    c2 = CollectedComment(
        youtube_comment_id=f"yt_c2_{video_id}",
        text="Great episode",
        author_display_name="Bob",
        author_channel_id="ub2",
        like_count=1,
        published_at=datetime.now(timezone.utc),
        updated_at=None,
    )
    persisted = repository.upsert_comments(
        db_session,
        video,
        [(c1, "Loved the AI discussion!"), (c2, "Great episode")],
    )
    analysis = repository.create_analysis_result(db_session, video)
    db_session.commit()
    return video, persisted, analysis


def test_module_a_tables_created_alongside_existing_tables(db_session):
    inspector = inspect(db_session.bind)
    table_names = set(inspector.get_table_names())

    expected_existing = {"videos", "comments", "comment_analyses", "analysis_results"}
    expected_module_a = {
        "transcripts",
        "video_transcript_preferences",
        "transcript_segments",
        "podcast_topics",
        "topic_segment_links",
        "comment_transcript_matches",
        "module_a_runs",
    }
    assert expected_existing.issubset(table_names)
    assert expected_module_a.issubset(table_names)

    transcript_cols = {c["name"] for c in inspector.get_columns("transcripts")}
    assert "is_active" not in transcript_cols

    segment_cols = {c["name"] for c in inspector.get_columns("transcript_segments")}
    assert "topic_id" not in segment_cols


def test_transcript_versioning_preserves_history_and_handles_failed_uploads(db_session):
    video, _, _ = _add_video_with_comments(db_session)

    # No valid transcript yet -> resolves to None
    assert repository.resolve_selected_transcript(db_session, video.id) is None

    # Failed upload only -> still resolves to None
    v1_failed = repository.create_transcript_version(
        db_session,
        video,
        source_type=TranscriptSourceType.UPLOADED_TXT,
        raw_content="",
        status=TranscriptStatus.FAILED,
        error_message="Empty file",
    )
    db_session.commit()
    assert v1_failed.version_number == 1
    assert repository.resolve_selected_transcript(db_session, video.id) is None

    # Version 2: TXT without timestamps
    v2 = repository.create_transcript_version(
        db_session,
        video,
        source_type=TranscriptSourceType.UPLOADED_TXT,
        raw_content="Hello world. This is a transcript.",
        language="en",
        timestamp_available=False,
        status=TranscriptStatus.AVAILABLE,
    )
    db_session.commit()
    assert v2.version_number == 2
    assert repository.resolve_selected_transcript(db_session, video.id).id == v2.id

    # Version 3: SRT with timestamps becomes latest automatically
    v3 = repository.create_transcript_version(
        db_session,
        video,
        source_type=TranscriptSourceType.UPLOADED_SRT,
        raw_content="1\n00:00:00,000 --> 00:00:10,000\nHello world.\n",
        language="en",
        timestamp_available=True,
        status=TranscriptStatus.AVAILABLE,
    )
    db_session.commit()
    assert v3.version_number == 3
    assert repository.resolve_selected_transcript(db_session, video.id).id == v3.id

    # Version 4: Failed upload must NOT replace v3
    v4_failed = repository.create_transcript_version(
        db_session,
        video,
        source_type=TranscriptSourceType.UPLOADED_VTT,
        raw_content="",
        language="en",
        timestamp_available=False,
        status=TranscriptStatus.FAILED,
        error_message="Empty VTT file",
    )
    db_session.commit()
    assert v4_failed.version_number == 4
    assert repository.resolve_selected_transcript(db_session, video.id).id == v3.id

    all_versions = repository.list_transcripts_for_video(db_session, video.id)
    assert [t.version_number for t in all_versions] == [4, 3, 2, 1]


def test_transcript_unique_version_constraint_enforced(db_session):
    video, _, _ = _add_video_with_comments(db_session)

    t1 = Transcript(
        video_id=video.id,
        version_number=1,
        source_type=TranscriptSourceType.UPLOADED_TXT,
        raw_content="v1",
        timestamp_available=False,
        status=TranscriptStatus.AVAILABLE,
    )
    t_dup = Transcript(
        video_id=video.id,
        version_number=1,
        source_type=TranscriptSourceType.UPLOADED_TXT,
        raw_content="dup",
        timestamp_available=False,
        status=TranscriptStatus.AVAILABLE,
    )
    db_session.add(t1)
    db_session.flush()
    db_session.add(t_dup)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_option_c_automatic_and_manual_selection_across_sessions(tmp_path):
    db_file = tmp_path / "option_c.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    with SessionLocal() as db:
        video1, _, _ = _add_video_with_comments(db, "vid11111111")
        video2, _, _ = _add_video_with_comments(db, "vid22222222")

        v1 = repository.create_transcript_version(
            db, video1, source_type=TranscriptSourceType.UPLOADED_TXT, raw_content="Version 1"
        )
        v2 = repository.create_transcript_version(
            db,
            video1,
            source_type=TranscriptSourceType.UPLOADED_SRT,
            raw_content="Version 2",
            timestamp_available=True,
        )
        v_other = repository.create_transcript_version(
            db, video2, source_type=TranscriptSourceType.UPLOADED_TXT, raw_content="Other video"
        )
        v_failed = repository.create_transcript_version(
            db,
            video1,
            source_type=TranscriptSourceType.UPLOADED_VTT,
            raw_content="broken",
            status=TranscriptStatus.FAILED,
            error_message="Malformed",
        )
        db.commit()

        # Cross-video or failed manual selection must be rejected
        with pytest.raises(ValueError):
            repository.set_transcript_preference_manual(db, video1.id, v_other.id)
        with pytest.raises(ValueError):
            repository.set_transcript_preference_manual(db, video1.id, v_failed.id)

        # Manual override to v1
        pref = repository.set_transcript_preference_manual(db, video1.id, v1.id)
        db.commit()
        assert pref.selection_mode == TranscriptSelectionMode.MANUAL
        assert pref.selected_transcript_id == v1.id
        v1_id, video1_id = v1.id, video1.id

    # New session: manual selection persists across sessions
    with SessionLocal() as db:
        assert repository.resolve_selected_transcript(db, video1_id).id == v1_id

        # Uploading a newer valid v4 while in manual mode saves v4 but keeps v1 selected
        video1_reloaded = db.get(Video, video1_id)
        v4 = repository.create_transcript_version(
            db,
            video1_reloaded,
            source_type=TranscriptSourceType.UPLOADED_VTT,
            raw_content="Version 4",
            timestamp_available=True,
        )
        db.commit()
        assert v4.version_number == 4
        assert repository.resolve_selected_transcript(db, video1_id).id == v1_id

        # Failed upload while in manual mode also preserves v1
        repository.create_transcript_version(
            db,
            video1_reloaded,
            source_type=TranscriptSourceType.UPLOADED_VTT,
            raw_content="bad",
            status=TranscriptStatus.FAILED,
        )
        db.commit()
        assert repository.resolve_selected_transcript(db, video1_id).id == v1_id

        # Returning to automatic mode stores NULL in selected_transcript_id and selects v4
        pref_auto = repository.set_transcript_preference_automatic(db, video1_id)
        db.commit()
        assert pref_auto.selection_mode == TranscriptSelectionMode.AUTOMATIC
        assert pref_auto.selected_transcript_id is None
        assert repository.resolve_selected_transcript(db, video1_id).id == v4.id

        # If manual selection becomes unavailable/missing, do NOT silently fall back
        repository.set_transcript_preference_manual(db, video1_id, v1_id)
        v1_obj = repository.get_transcript_by_id(db, v1_id)
        v1_obj.status = TranscriptStatus.UNAVAILABLE
        db.commit()
        with pytest.raises(InvalidTranscriptSelectionError, match="unavailable"):
            repository.resolve_selected_transcript(db, video1_id)

        # If selected_transcript_id points to a deleted/missing transcript (FK off)
        db.execute(text("DELETE FROM transcripts WHERE id = :tid"), {"tid": v1_id})
        db.commit()
        with pytest.raises(InvalidTranscriptSelectionError, match="missing"):
            repository.resolve_selected_transcript(db, video1_id)

    engine.dispose()


def test_many_to_many_topic_segment_links_and_replacement(db_session):
    video1, _, _ = _add_video_with_comments(db_session, "m2m11111111")
    video2, _, _ = _add_video_with_comments(db_session, "m2m22222222")

    t1, segs1 = repository.create_transcript_with_segments(
        db_session,
        video1,
        source_type=TranscriptSourceType.UPLOADED_SRT,
        raw_content="1\n00:00:00,000 --> 00:00:10,000\nSeg0\n2\n00:00:10,000 --> 00:00:20,000\nSeg1\n3\n00:00:20,000 --> 00:00:30,000\nSeg2\n",
        segments=[
            {"segment_index": 0, "start_seconds": 0.0, "end_seconds": 10.0, "text": "AI and robotics"},
            {"segment_index": 1, "start_seconds": 10.0, "end_seconds": 20.0, "text": "Ethics only"},
            {"segment_index": 2, "start_seconds": 20.0, "end_seconds": 30.0, "text": "Unassigned outro"},
        ],
        timestamp_available=True,
    )
    t2, segs2 = repository.create_transcript_with_segments(
        db_session,
        video2,
        source_type=TranscriptSourceType.UPLOADED_TXT,
        raw_content="Other transcript",
        segments=[{"segment_index": 0, "start_seconds": None, "end_seconds": None, "text": "Other segment"}],
        timestamp_available=False,
    )
    db_session.commit()

    # Segment 0 belongs to BOTH Topic 0 and Topic 1; Segment 1 belongs to Topic 1; Segment 2 belongs to 0 topics
    topics = repository.replace_topics_for_transcript(
        db_session,
        t1,
        [
            {"topic_index": 0, "label": "AI", "keywords": ["ai"], "start_seconds": 0.0, "end_seconds": 10.0},
            {"topic_index": 1, "label": "Ethics", "keywords": ["ethics"], "start_seconds": 0.0, "end_seconds": 20.0},
        ],
        segment_topic_map={0: [0, 1], 1: [1]},
    )
    db_session.commit()

    assert topics[0].segment_count == 1
    assert topics[1].segment_count == 2
    assert len(repository.get_topics_for_segment(db_session, segs1[0].id)) == 2
    assert len(repository.get_topics_for_segment(db_session, segs1[1].id)) == 1
    assert len(repository.get_topics_for_segment(db_session, segs1[2].id)) == 0
    assert [s.segment_index for s in repository.get_segments_for_topic(db_session, topics[1].id)] == [0, 1]

    # Duplicate link prevented by composite PK & idempotent helper
    link_again = repository.link_topic_to_segment(db_session, topics[0].id, segs1[0].id)
    assert link_again.topic_id == topics[0].id
    assert db_session.query(TopicSegmentLink).count() == 3

    dup_row = TopicSegmentLink(topic_id=topics[0].id, segment_id=segs1[0].id)
    db_session.add(dup_row)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()

    # Cross-transcript link rejected
    with pytest.raises(ValueError, match="different transcripts"):
        repository.link_topic_to_segment(db_session, topics[0].id, segs2[0].id)

    # Replacing topics cleans old topic_segment_links without leaving orphans
    new_topics = repository.replace_topics_for_transcript(
        db_session,
        t1,
        [{"topic_index": 0, "label": "Merged Topic", "keywords": ["ai", "ethics"]}],
        topic_segment_map={0: [0, 1, 0]},  # duplicate index 0 in list should deduplicate to count=2
    )
    db_session.commit()
    assert len(new_topics) == 1
    assert new_topics[0].segment_count == 2
    assert db_session.query(TopicSegmentLink).count() == 2


def test_concurrent_file_sqlite_transcript_creation(tmp_path):
    db_file = tmp_path / "concurrent.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 10},
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    with SessionLocal() as db:
        video, _, _ = _add_video_with_comments(db, "conc1234567")
        vid_id = video.id

    worker_count = 4
    barrier = threading.Barrier(worker_count)

    def _worker(idx: int):
        with SessionLocal() as session:
            v = session.get(Video, vid_id)
            barrier.wait(timeout=5)
            try:
                t = repository.create_transcript_version(
                    session,
                    v,
                    source_type=TranscriptSourceType.UPLOADED_TXT,
                    raw_content=f"Concurrent transcript {idx}",
                    timestamp_available=False,
                    max_retries=5,
                )
                session.commit()
                return ("ok", t.version_number)
            except (OperationalError, ValueError) as exc:
                session.rollback()
                return ("err", str(exc))

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        results = list(pool.map(_worker, range(worker_count)))

    ok_versions = [val for status, val in results if status == "ok"]
    assert len(ok_versions) >= 1
    assert len(ok_versions) == len(set(ok_versions))

    with SessionLocal() as db:
        stored = repository.list_transcripts_for_video(db, vid_id)
        stored_versions = [t.version_number for t in stored]
        assert len(stored_versions) == len(ok_versions)
        assert sorted(stored_versions) == sorted(ok_versions)
        assert db.execute(text("PRAGMA integrity_check")).fetchall() == [("ok",)]

    engine.dispose()


def test_cross_table_consistency_validations(db_session):
    video1, comments1, analysis1 = _add_video_with_comments(db_session, "vid11111111")
    video2, comments2, analysis2 = _add_video_with_comments(db_session, "vid22222222")

    t1, segs1 = repository.create_transcript_with_segments(
        db_session,
        video1,
        source_type=TranscriptSourceType.UPLOADED_SRT,
        raw_content="1\n00:00:00,000 --> 00:00:10,000\nSegment 1\n",
        segments=[{"segment_index": 0, "start_seconds": 0.0, "end_seconds": 10.0, "text": "Segment 1"}],
        timestamp_available=True,
    )
    t2, segs2 = repository.create_transcript_with_segments(
        db_session,
        video2,
        source_type=TranscriptSourceType.UPLOADED_SRT,
        raw_content="1\n00:00:00,000 --> 00:00:10,000\nSegment 2\n",
        segments=[{"segment_index": 0, "start_seconds": 0.0, "end_seconds": 10.0, "text": "Segment 2"}],
        timestamp_available=True,
    )
    db_session.commit()

    # 1. Comment from video2 cannot match transcript from video1
    with pytest.raises(ValueError, match="does not belong to video"):
        repository.upsert_comment_transcript_matches(
            db_session,
            t1.id,
            [
                {
                    "comment_id": comments2[0].id,
                    "segment_id": segs1[0].id,
                    "similarity_score": 0.8,
                    "threshold_used": 0.35,
                    "is_matched": True,
                    "alignment_source": AlignmentSource.SEMANTIC,
                }
            ],
        )

    # 2. Segment from transcript t2 cannot be used in match for transcript t1
    with pytest.raises(ValueError, match="does not belong to transcript"):
        repository.upsert_comment_transcript_matches(
            db_session,
            t1.id,
            [
                {
                    "comment_id": comments1[0].id,
                    "segment_id": segs2[0].id,
                    "similarity_score": 0.8,
                    "threshold_used": 0.35,
                    "is_matched": True,
                    "alignment_source": AlignmentSource.SEMANTIC,
                }
            ],
        )

    # 3. Topic-to-segment link referencing non-existent segment index in transcript must fail
    with pytest.raises(ValueError, match="does not belong to transcript"):
        repository.replace_topics_for_transcript(
            db_session,
            t1,
            [{"topic_index": 0, "label": "Topic", "keywords": ["k"], "segment_count": 1}],
            segment_topic_map={99: 0},
        )

    # 4. ModuleARun referencing transcript from video2 for analysis of video1 must fail
    with pytest.raises(ValueError, match="does not belong to video"):
        repository.create_module_a_run(db_session, analysis1.id, t2.id)

    run = repository.create_module_a_run(db_session, analysis1.id, t1.id)
    with pytest.raises(ValueError, match="does not belong to video"):
        repository.finalize_module_a_run(
            db_session,
            run,
            status=ModuleARunStatus.COMPLETED,
            transcript_id=t2.id,
            matched_count=0,
            unmatched_count=0,
            timeline=[],
            warnings=[],
        )


def test_transaction_safety_atomic_save_and_concurrent_retry(db_session, monkeypatch):
    video, _, _ = _add_video_with_comments(db_session)

    # Atomic create_transcript_with_segments rolls back transcript if a segment is invalid
    with pytest.raises(ValueError, match="end_seconds"):
        repository.create_transcript_with_segments(
            db_session,
            video,
            source_type=TranscriptSourceType.UPLOADED_SRT,
            raw_content="valid content",
            segments=[{"segment_index": 0, "start_seconds": 10.0, "end_seconds": 5.0, "text": "Bad times"}],
            timestamp_available=True,
        )

    # No partial AVAILABLE transcript left behind
    assert repository.list_transcripts_for_video(db_session, video.id) == []

    # Simulate one concurrent IntegrityError on flush inside create_transcript_version
    original_flush = db_session.flush
    calls = {"count": 0}

    def flaky_flush(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise IntegrityError("INSERT", {}, Exception("UNIQUE constraint failed: transcripts.video_id, transcripts.version_number"))
        return original_flush(*args, **kwargs)

    monkeypatch.setattr(db_session, "flush", flaky_flush)
    t_retry = repository.create_transcript_version(
        db_session,
        video,
        source_type=TranscriptSourceType.UPLOADED_TXT,
        raw_content="Recovered after conflict",
    )
    db_session.commit()
    assert t_retry.version_number == 1
    assert calls["count"] >= 2


def test_field_and_state_validations(db_session):
    video, comments, _ = _add_video_with_comments(db_session)

    # Empty raw_content for AVAILABLE transcript rejected
    with pytest.raises(ValueError, match="non-empty raw_content"):
        repository.create_transcript_version(
            db_session,
            video,
            source_type=TranscriptSourceType.UPLOADED_TXT,
            raw_content="   ",
            status=TranscriptStatus.AVAILABLE,
        )

    # TXT / timestamp_available=False must reject non-NULL segment timestamps
    t_no_ts = repository.create_transcript_version(
        db_session,
        video,
        source_type=TranscriptSourceType.UPLOADED_TXT,
        raw_content="Plain text",
        timestamp_available=False,
    )
    with pytest.raises(ValueError, match="timestamps must be NULL"):
        repository.save_transcript_segments(
            db_session,
            t_no_ts,
            [{"segment_index": 0, "start_seconds": 0.0, "end_seconds": 5.0, "text": "Chunk"}],
        )

    t_ts, segs = repository.create_transcript_with_segments(
        db_session,
        video,
        source_type=TranscriptSourceType.UPLOADED_SRT,
        raw_content="1\n00:00:00,000 --> 00:00:10,000\nChunk\n",
        segments=[{"segment_index": 0, "start_seconds": 0.0, "end_seconds": 10.0, "text": "Chunk"}],
        timestamp_available=True,
    )

    # Negative timestamp, half-NULL timestamp, negative index
    with pytest.raises(ValueError):
        repository.save_transcript_segments(
            db_session, t_ts, [{"segment_index": 1, "start_seconds": -1.0, "end_seconds": 5.0, "text": "Bad"}]
        )
    with pytest.raises(ValueError):
        repository.save_transcript_segments(
            db_session, t_ts, [{"segment_index": 1, "start_seconds": 1.0, "end_seconds": None, "text": "Bad"}]
        )
    with pytest.raises(ValueError):
        repository.save_transcript_segments(
            db_session, t_ts, [{"segment_index": -1, "start_seconds": 0.0, "end_seconds": 1.0, "text": "Bad"}]
        )

    # Invalid match similarity / threshold / state consistency
    with pytest.raises(ValueError, match="similarity_score"):
        repository.upsert_comment_transcript_matches(
            db_session,
            t_ts.id,
            [
                {
                    "comment_id": comments[0].id,
                    "segment_id": segs[0].id,
                    "similarity_score": 1.5,
                    "threshold_used": 0.35,
                    "is_matched": True,
                    "alignment_source": AlignmentSource.SEMANTIC,
                }
            ],
        )
    with pytest.raises(ValueError, match="threshold_used"):
        repository.upsert_comment_transcript_matches(
            db_session,
            t_ts.id,
            [
                {
                    "comment_id": comments[0].id,
                    "segment_id": None,
                    "similarity_score": 0.1,
                    "threshold_used": -0.2,
                    "is_matched": False,
                    "alignment_source": AlignmentSource.UNMATCHED,
                }
            ],
        )
    with pytest.raises(ValueError, match="segment_id=None"):
        repository.upsert_comment_transcript_matches(
            db_session,
            t_ts.id,
            [
                {
                    "comment_id": comments[0].id,
                    "segment_id": segs[0].id,
                    "similarity_score": 0.1,
                    "threshold_used": 0.35,
                    "is_matched": False,
                    "alignment_source": AlignmentSource.UNMATCHED,
                }
            ],
        )

    # DB CheckConstraint prevents invalid automatic preference with non-NULL selected_transcript_id
    bad_pref = VideoTranscriptPreference(
        video_id=video.id,
        selected_transcript_id=t_ts.id,
        selection_mode=TranscriptSelectionMode.AUTOMATIC,
    )
    db_session.add(bad_pref)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


@pytest.mark.parametrize("enforce_fk", [False, True])
def test_delete_video_isolated_and_handles_rollback(tmp_path, enforce_fk, monkeypatch):
    db_file = tmp_path / f"fk_{enforce_fk}.db"
    engine = create_engine(
        f"sqlite:///{db_file}", connect_args={"check_same_thread": False}
    )
    if enforce_fk:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    with SessionLocal() as db:
        v1, c1, a1 = _add_video_with_comments(db, "del12345678")
        v2, c2, a2 = _add_video_with_comments(db, "keep1234567")

        for vid, comms, ana in [(v1, c1, a1), (v2, c2, a2)]:
            repository.save_comment_analysis(
                db,
                comms[0],
                is_spam=False,
                spam_confidence=0.9,
                spam_model_version="bert-tiny",
                sentiment_label="positive",
                sentiment_confidence=0.95,
                sentiment_model_version="roberta",
                importance_score=0.9,
                is_important=True,
            )
            t, segs = repository.create_transcript_with_segments(
                db,
                vid,
                source_type=TranscriptSourceType.UPLOADED_SRT,
                raw_content="1\n00:00:00,000 --> 00:00:10,000\nSegment 1\n",
                segments=[{"segment_index": 0, "start_seconds": 0.0, "end_seconds": 10.0, "text": "Segment 1"}],
                timestamp_available=True,
            )
            repository.set_transcript_preference_manual(db, vid.id, t.id)
            repository.replace_topics_for_transcript(
                db,
                t,
                [{"topic_index": 0, "label": "Intro", "keywords": ["intro"], "segment_count": 1}],
                segment_topic_map={0: 0},
            )
            repository.upsert_comment_transcript_matches(
                db,
                t.id,
                [
                    {
                        "comment_id": comms[0].id,
                        "segment_id": segs[0].id,
                        "similarity_score": 0.6,
                        "threshold_used": 0.35,
                        "is_matched": True,
                        "alignment_source": AlignmentSource.SEMANTIC,
                    }
                ],
            )
            run = repository.create_module_a_run(db, ana.id, t.id)
            repository.finalize_module_a_run(
                db,
                run,
                status=ModuleARunStatus.COMPLETED,
                transcript_id=t.id,
                matched_count=1,
                unmatched_count=1,
                timeline=[],
                warnings=[],
            )
        db.commit()

        # Simulate a mid-deletion failure -> must roll back atomically leaving v1 intact
        def broken_delete(_obj):
            raise RuntimeError("Simulated deletion failure")

        monkeypatch.setattr(db, "delete", broken_delete)
        with pytest.raises(RuntimeError, match="Simulated deletion failure"):
            repository.delete_video_by_video_id(db, "del12345678")
        monkeypatch.undo()

        assert db.query(Video).count() == 2
        assert db.query(Transcript).count() == 2

        # Real deletion of v1 removes only v1's records and leaves v2 completely intact
        deleted = repository.delete_video_by_video_id(db, "del12345678")
        assert deleted is True

        assert db.query(Video).count() == 1
        assert repository.get_video_by_video_id(db, "keep1234567") is not None
        assert db.query(Comment).count() == 2
        assert db.query(CommentAnalysis).count() == 1
        assert db.query(AnalysisResult).count() == 1
        assert db.query(Transcript).count() == 1
        assert db.query(VideoTranscriptPreference).count() == 1
        assert db.query(TranscriptSegment).count() == 1
        assert db.query(PodcastTopic).count() == 1
        assert db.query(TopicSegmentLink).count() == 1
        assert db.query(CommentTranscriptMatch).count() == 1
        assert db.query(ModuleARun).count() == 1

    engine.dispose()


def test_create_all_preserves_existing_legacy_records(tmp_path):
    """Simulate an existing podlens.db with only the 4 legacy tables and existing rows,
    then run Base.metadata.create_all() and verify zero data loss."""
    db_file = tmp_path / "legacy_podlens.db"
    engine = create_engine(
        f"sqlite:///{db_file}", connect_args={"check_same_thread": False}
    )

    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE videos (
                id INTEGER NOT NULL PRIMARY KEY,
                video_id VARCHAR(32) NOT NULL UNIQUE,
                url VARCHAR(512) NOT NULL,
                title VARCHAR(512),
                channel_title VARCHAR(256),
                channel_id VARCHAR(64),
                description TEXT,
                published_at DATETIME,
                thumbnail_url VARCHAR(512),
                view_count INTEGER,
                like_count INTEGER,
                comment_count INTEGER,
                comments_disabled BOOLEAN NOT NULL,
                collected_at DATETIME NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE comments (
                id INTEGER NOT NULL PRIMARY KEY,
                video_id INTEGER NOT NULL REFERENCES videos(id),
                youtube_comment_id VARCHAR(64) NOT NULL,
                parent_youtube_comment_id VARCHAR(64),
                is_reply BOOLEAN NOT NULL,
                author_display_name VARCHAR(256),
                author_channel_id VARCHAR(64),
                original_text TEXT NOT NULL,
                processed_text TEXT NOT NULL,
                like_count INTEGER NOT NULL,
                reply_count INTEGER NOT NULL,
                published_at DATETIME,
                updated_at DATETIME,
                collected_at DATETIME NOT NULL,
                UNIQUE (video_id, youtube_comment_id)
            )
        """))
        conn.execute(text("""
            CREATE TABLE comment_analyses (
                id INTEGER NOT NULL PRIMARY KEY,
                comment_id INTEGER NOT NULL UNIQUE REFERENCES comments(id),
                is_spam BOOLEAN,
                spam_confidence FLOAT,
                spam_model_version VARCHAR(128),
                sentiment_label VARCHAR(8),
                sentiment_confidence FLOAT,
                sentiment_model_version VARCHAR(128),
                importance_score FLOAT,
                is_important BOOLEAN NOT NULL,
                analyzed_at DATETIME
            )
        """))
        conn.execute(text("""
            CREATE TABLE analysis_results (
                id INTEGER NOT NULL PRIMARY KEY,
                video_id INTEGER NOT NULL REFERENCES videos(id),
                -- Part of the legacy shape since the per-user ownership
                -- migration; nullable, as rows written before it have no owner.
                user_id INTEGER REFERENCES users(id),
                status VARCHAR(19) NOT NULL,
                current_stage VARCHAR(64),
                error_message TEXT,
                warnings TEXT,
                total_comments_collected INTEGER NOT NULL,
                total_comments_analyzed INTEGER NOT NULL,
                spam_count INTEGER NOT NULL,
                spam_percentage FLOAT NOT NULL,
                positive_count INTEGER NOT NULL,
                negative_count INTEGER NOT NULL,
                neutral_count INTEGER NOT NULL,
                important_comment_ids TEXT,
                audience_summary TEXT,
                discussion_themes TEXT,
                future_topics TEXT,
                insights_status VARCHAR(32),
                insights_error TEXT,
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL,
                completed_at DATETIME
            )
        """))
        conn.execute(text("""
            INSERT INTO videos (id, video_id, url, title, comments_disabled, collected_at)
            VALUES (1, 'legacy12345', 'https://youtu.be/legacy12345', 'Legacy Podcast', 0, '2026-01-01 00:00:00')
        """))
        conn.execute(text("""
            INSERT INTO comments (id, video_id, youtube_comment_id, is_reply, original_text, processed_text, like_count, reply_count, collected_at)
            VALUES (1, 1, 'yt_leg_1', 0, 'Legacy comment', 'Legacy comment', 5, 0, '2026-01-01 00:00:00')
        """))
        conn.execute(text("""
            INSERT INTO comment_analyses (id, comment_id, is_spam, sentiment_label, is_important)
            VALUES (1, 1, 0, 'POSITIVE', 1)
        """))
        conn.execute(text("""
            INSERT INTO analysis_results (
                id, video_id, status, total_comments_collected, total_comments_analyzed,
                spam_count, spam_percentage, positive_count, negative_count, neutral_count,
                created_at, updated_at
            ) VALUES (1, 1, 'COMPLETED', 1, 1, 0, 0.0, 1, 0, 0, '2026-01-01 00:00:00', '2026-01-01 00:00:00')
        """))

    Base.metadata.create_all(bind=engine)

    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    with SessionLocal() as db:
        v = repository.get_video_by_video_id(db, "legacy12345")
        assert v is not None
        assert v.title == "Legacy Podcast"
        assert len(v.comments) == 1
        assert v.comments[0].analysis.sentiment_label == SentimentLabel.POSITIVE
        assert v.analyses[0].status == AnalysisStatus.COMPLETED

        t = repository.create_transcript_version(
            db,
            v,
            source_type=TranscriptSourceType.UPLOADED_TXT,
            raw_content="Added later to legacy video",
            timestamp_available=False,
        )
        db.commit()
        assert t.version_number == 1
        assert repository.resolve_selected_transcript(db, v.id).id == t.id

    engine.dispose()
