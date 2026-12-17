from datetime import datetime, timezone

from app.database import repository
from app.models.database_models import AnalysisStatus
from app.services.youtube_service import CollectedComment, VideoMetadata


def _metadata(video_id="abc12345678"):
    return VideoMetadata(
        video_id=video_id,
        title="Test Podcast Episode",
        channel_title="Test Channel",
        channel_id="chan1",
        description="desc",
        published_at=datetime.now(timezone.utc),
        thumbnail_url="http://example.com/thumb.jpg",
        view_count=1000,
        like_count=100,
        comment_count=2,
        comments_disabled=False,
    )


def test_get_or_create_video_is_idempotent(db_session):
    video1 = repository.get_or_create_video(db_session, _metadata(), "https://youtu.be/abc12345678")
    db_session.commit()
    video2 = repository.get_or_create_video(db_session, _metadata(), "https://youtu.be/abc12345678")
    db_session.commit()

    assert video1.id == video2.id
    assert db_session.query(type(video1)).count() == 1


def test_upsert_comments_creates_and_updates(db_session):
    video = repository.get_or_create_video(db_session, _metadata(), "https://youtu.be/abc12345678")
    db_session.commit()

    comment = CollectedComment(
        youtube_comment_id="c1",
        text="Great episode!",
        author_display_name="Author",
        author_channel_id="a1",
        like_count=5,
        published_at=datetime.now(timezone.utc),
        updated_at=None,
    )

    persisted = repository.upsert_comments(db_session, video, [(comment, "Great episode!")])
    db_session.commit()
    assert len(persisted) == 1
    assert persisted[0].original_text == "Great episode!"

    # Re-upsert with updated like count should update, not duplicate.
    comment.like_count = 10
    persisted_again = repository.upsert_comments(db_session, video, [(comment, "Great episode!")])
    db_session.commit()

    assert len(persisted_again) == 1
    assert persisted_again[0].like_count == 10
    assert repository.get_comments_for_video(db_session, video.id).__len__() == 1


def test_save_comment_analysis_and_finalize_result(db_session):
    video = repository.get_or_create_video(db_session, _metadata(), "https://youtu.be/abc12345678")
    db_session.commit()

    comment = CollectedComment(
        youtube_comment_id="c1",
        text="Great episode!",
        author_display_name="Author",
        author_channel_id="a1",
        like_count=5,
        published_at=datetime.now(timezone.utc),
        updated_at=None,
    )
    persisted = repository.upsert_comments(db_session, video, [(comment, "Great episode!")])
    db_session.commit()

    repository.save_comment_analysis(
        db_session,
        persisted[0],
        is_spam=False,
        spam_confidence=0.9,
        spam_model_version="bert-tiny",
        sentiment_label="positive",
        sentiment_confidence=0.95,
        sentiment_model_version="roberta",
        importance_score=0.8,
        is_important=True,
    )
    db_session.commit()

    assert persisted[0].analysis.is_spam is False
    assert persisted[0].analysis.sentiment_label.value == "positive"

    analysis_result = repository.create_analysis_result(db_session, video)
    db_session.commit()

    repository.finalize_analysis_result(
        db_session,
        analysis_result,
        status=AnalysisStatus.COMPLETED,
        total_comments_collected=1,
        total_comments_analyzed=1,
        spam_count=0,
        spam_percentage=0.0,
        positive_count=1,
        negative_count=0,
        neutral_count=0,
        important_comment_ids=[persisted[0].id],
        audience_summary="Audience loved it.",
        discussion_themes=["career advice"],
        future_topics=["More guest interviews"],
        insights_status="available",
        insights_error=None,
        warnings=[],
    )
    db_session.commit()

    fetched = repository.get_analysis_result(db_session, analysis_result.id)
    assert fetched.status == AnalysisStatus.COMPLETED
    assert fetched.positive_count == 1
    assert fetched.video_id == video.id


def test_get_comments_and_history_avoid_n_plus_one_queries(db_session):
    from sqlalchemy import event
    from app.models.database_models import Video

    # Seed 8 videos: some with completed analyses, some pending-only, some without analyses.
    for v_idx in range(8):
        vid = f"vid_{v_idx:07d}"
        meta = VideoMetadata(
            video_id=vid,
            title=f"Episode {v_idx}",
            channel_title="Channel",
            channel_id=f"ch_{v_idx}",
            description=None,
            published_at=datetime.now(timezone.utc),
            thumbnail_url=None,
            view_count=100,
            like_count=10,
            comment_count=5,
            comments_disabled=False,
        )
        video = repository.get_or_create_video(db_session, meta, f"https://youtu.be/{vid}")
        comments = [
            CollectedComment(
                youtube_comment_id=f"{vid}_c{c_idx}",
                text=f"Comment {c_idx} for video {v_idx}",
                author_display_name="User",
                author_channel_id=f"u_{c_idx}",
                like_count=c_idx,
                published_at=datetime.now(timezone.utc),
                updated_at=None,
            )
            for c_idx in range(5)
        ]
        persisted = repository.upsert_comments(
            db_session, video, [(c, c.text) for c in comments]
        )
        for c in persisted:
            repository.save_comment_analysis(
                db_session,
                c,
                is_spam=False,
                spam_confidence=0.1,
                spam_model_version="bert-tiny",
                sentiment_label="positive",
                sentiment_confidence=0.9,
                sentiment_model_version="roberta",
                importance_score=0.5,
                is_important=False,
                flush=False,
            )
        if v_idx < 5:
            ar = repository.create_analysis_result(db_session, video)
            repository.finalize_analysis_result(
                db_session,
                ar,
                status=AnalysisStatus.COMPLETED,
                total_comments_collected=5,
                total_comments_analyzed=5,
                spam_count=0,
                spam_percentage=0.0,
                positive_count=5,
                negative_count=0,
                neutral_count=0,
                important_comment_ids=[],
                audience_summary="Good",
                discussion_themes=[],
                future_topics=[],
                insights_status="available",
                insights_error=None,
                warnings=[],
            )
        elif v_idx < 7:
            repository.create_analysis_result(db_session, video)
    db_session.commit()

    sql_log: list[str] = []

    def _trace(_conn, _cur, stmt, *_a):
        sql_log.append(stmt.strip().split()[0].upper())

    engine = db_session.get_bind()
    event.listen(engine, "before_cursor_execute", _trace)
    try:
        # 1. Eager loading comments + analysis should take 1 SELECT regardless of comment count
        sql_log.clear()
        loaded = repository.get_comments_for_video(db_session, 1)
        assert len(loaded) == 5
        assert [c.analysis.sentiment_label.value for c in loaded] == ["positive"] * 5
        assert sql_log == ["SELECT"]

        # 2. History across 8 videos should run O(1) bulk queries (<= 4 SELECTs), never 2N-3N
        db_session.expire_all()
        sql_log.clear()
        hist = repository.get_analysis_history(db_session)
        assert len(hist) == 8
        assert len(sql_log) <= 4
        statuses = {item["video_id"]: item["status"] for item in hist}
        assert statuses["vid_0000000"] == "completed"
        assert statuses["vid_0000005"] == "pending"
        assert statuses["vid_0000007"] == "pending"
    finally:
        event.remove(engine, "before_cursor_execute", _trace)


def test_delete_video_bulk_deletes_without_per_comment_cascade_queries(db_session):
    from sqlalchemy import event

    vid = "bulkdel1234"
    meta = VideoMetadata(
        video_id=vid,
        title="Bulk Delete Test",
        channel_title="Channel",
        channel_id="ch_del",
        description=None,
        published_at=datetime.now(timezone.utc),
        thumbnail_url=None,
        view_count=10,
        like_count=1,
        comment_count=50,
        comments_disabled=False,
    )
    video = repository.get_or_create_video(db_session, meta, f"https://youtu.be/{vid}")
    comments = [
        CollectedComment(
            youtube_comment_id=f"{vid}_c{i}",
            text=f"Comment {i}",
            author_display_name="User",
            author_channel_id=f"u_{i}",
            like_count=i,
            published_at=datetime.now(timezone.utc),
            updated_at=None,
        )
        for i in range(50)
    ]
    persisted = repository.upsert_comments(
        db_session, video, [(c, c.text) for c in comments]
    )
    for c in persisted:
        repository.save_comment_analysis(
            db_session,
            c,
            is_spam=False,
            spam_confidence=0.1,
            spam_model_version="bert-tiny",
            sentiment_label="positive",
            sentiment_confidence=0.9,
            sentiment_model_version="roberta",
            importance_score=0.5,
            is_important=False,
            flush=False,
        )
    repository.create_analysis_result(db_session, video)
    db_session.commit()
    db_session.expire_all()

    sql_stmts: list[str] = []

    def _trace(_conn, _cur, stmt, *_a):
        sql_stmts.append(stmt.strip().split()[0].upper())

    engine = db_session.get_bind()
    event.listen(engine, "before_cursor_execute", _trace)
    try:
        assert repository.delete_video_by_video_id(db_session, vid) is True
    finally:
        event.remove(engine, "before_cursor_execute", _trace)

    assert repository.get_video_by_video_id(db_session, vid) is None
    # Constant number of bulk SQL statements regardless of the 50 comments
    assert len(sql_stmts) <= 20, f"Too many queries ({len(sql_stmts)}) during delete"
