"""Data-access helpers for PodLens entities.

Thin wrappers around SQLAlchemy session operations, kept separate from
business logic (analysis_service) so persistence concerns don't leak into
the pipeline orchestration code.
"""
from __future__ import annotations

import json
import math
import struct
from datetime import datetime, timezone

from sqlalchemy import and_, delete, func, select, update
from sqlalchemy import or_ as sa_or
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from app.core.exceptions import InvalidTranscriptSelectionError
from app.models.database_models import (
    AlignmentSource,
    AnalysisResult,
    AnalysisStatus,
    Comment,
    CommentAlignmentDecision,
    CommentAlignmentRun,
    CommentAlignmentSegmentMatch,
    CommentAnalysis,
    CommentTranscriptMatch,
    ModuleARun,
    ModuleARunStatus,
    OTHER_LANGUAGE_MARKER,
    PodcastTopic,
    SentimentLabel,
    TopicSegmentLink,
    Transcript,
    TranscriptProcessingRun,
    TranscriptProcessingStatus,
    TranscriptSegment,
    TranscriptSegmentEmbedding,
    TranscriptSelectionMode,
    TranscriptSourceType,
    TranscriptStatus,
    TranscriptSummary,
    TranscriptSummaryStatus,
    UserVideo,
    Video,
    VideoTranscriptPreference,
)
from app.services.youtube_service import CollectedComment, VideoMetadata


def get_video_by_video_id(db: Session, video_id: str) -> Video | None:
    return db.execute(select(Video).where(Video.video_id == video_id)).scalar_one_or_none()


def get_latest_completed_analysis(db: Session, video_id: int) -> AnalysisResult | None:
    return (
        db.execute(
            select(AnalysisResult)
            .where(
                AnalysisResult.video_id == video_id,
                AnalysisResult.status.in_([AnalysisStatus.COMPLETED, AnalysisStatus.PARTIAL]),
            )
            .order_by(AnalysisResult.id.desc())
        )
        .scalars()
        .first()
    )


def get_comments_map_for_video(db: Session, video_id: int) -> dict[str, Comment]:
    comments = get_comments_for_video(db, video_id)
    return {c.youtube_comment_id: c for c in comments}


def get_or_create_video(db: Session, metadata: VideoMetadata, url: str) -> Video:
    existing = db.execute(
        select(Video).where(Video.video_id == metadata.video_id)
    ).scalar_one_or_none()

    if existing:
        existing.title = metadata.title
        existing.channel_title = metadata.channel_title
        existing.channel_id = metadata.channel_id
        existing.description = metadata.description
        existing.published_at = metadata.published_at
        existing.thumbnail_url = metadata.thumbnail_url
        existing.view_count = metadata.view_count
        existing.like_count = metadata.like_count
        existing.comment_count = metadata.comment_count
        existing.comments_disabled = metadata.comments_disabled
        db.flush()
        return existing

    video = Video(
        video_id=metadata.video_id,
        url=url,
        title=metadata.title,
        channel_title=metadata.channel_title,
        channel_id=metadata.channel_id,
        description=metadata.description,
        published_at=metadata.published_at,
        thumbnail_url=metadata.thumbnail_url,
        view_count=metadata.view_count,
        like_count=metadata.like_count,
        comment_count=metadata.comment_count,
        comments_disabled=metadata.comments_disabled,
    )
    db.add(video)
    db.flush()
    return video


def sync_comments(
    db: Session, video: Video, comments: list[tuple[CollectedComment, str]]
) -> tuple[list[Comment], list[Comment], list[Comment]]:
    """Synchronize incoming comments with stored comments for the video.

    Returns:
        (all_persisted, new_comments, edited_comments)
    Never deletes stored comments.
    """
    existing_rows = (
        db.execute(
            select(Comment)
            .options(joinedload(Comment.analysis))
            .where(Comment.video_id == video.id)
        )
        .unique()
        .scalars()
        .all()
    )
    existing_by_ytid = {c.youtube_comment_id: c for c in existing_rows}

    all_persisted: list[Comment] = []
    new_comments: list[Comment] = []
    edited_comments: list[Comment] = []

    for source, processed_text in comments:
        existing = existing_by_ytid.get(source.youtube_comment_id)
        if existing:
            text_changed = (
                existing.original_text != source.text
                or existing.processed_text != processed_text
            )
            if text_changed:
                existing.original_text = source.text
                existing.processed_text = processed_text
                existing.updated_at = source.updated_at or datetime.now(timezone.utc)
                existing.like_count = source.like_count
                edited_comments.append(existing)
            else:
                existing.like_count = source.like_count
                existing.author_display_name = source.author_display_name
                if source.updated_at:
                    existing.updated_at = source.updated_at

            all_persisted.append(existing)
            continue

        comment = Comment(
            video_id=video.id,
            youtube_comment_id=source.youtube_comment_id,
            parent_youtube_comment_id=source.parent_youtube_comment_id,
            is_reply=source.is_reply,
            author_display_name=source.author_display_name,
            author_channel_id=source.author_channel_id,
            original_text=source.text,
            processed_text=processed_text,
            like_count=source.like_count,
            reply_count=0,
            published_at=source.published_at,
            updated_at=source.updated_at,
        )
        db.add(comment)
        new_comments.append(comment)
        all_persisted.append(comment)

    db.flush()
    return all_persisted, new_comments, edited_comments


def upsert_comments(
    db: Session, video: Video, comments: list[tuple[CollectedComment, str]]
) -> list[Comment]:
    """Insert new comments, update existing ones (matched by youtube_comment_id),
    and return the full persisted list for this video's incoming batch."""
    all_persisted, _, _ = sync_comments(db, video, comments)
    return all_persisted


def save_comment_analysis(
    db: Session,
    comment: Comment,
    is_spam: bool | None,
    spam_confidence: float | None,
    spam_model_version: str | None,
    sentiment_label: str | None,
    sentiment_confidence: float | None,
    sentiment_model_version: str | None,
    importance_score: float | None,
    is_important: bool,
    *,
    flush: bool = True,
) -> CommentAnalysis:
    analysis = comment.analysis
    if analysis is None:
        analysis = CommentAnalysis(comment_id=comment.id)
        comment.analysis = analysis
        db.add(analysis)

    analysis.is_spam = is_spam
    analysis.spam_confidence = spam_confidence
    analysis.spam_model_version = spam_model_version
    analysis.sentiment_label = SentimentLabel(sentiment_label) if sentiment_label else None
    analysis.sentiment_confidence = sentiment_confidence
    analysis.sentiment_model_version = sentiment_model_version
    analysis.importance_score = importance_score
    analysis.is_important = is_important
    analysis.analyzed_at = datetime.now(timezone.utc)
    if flush:
        db.flush()
    return analysis


def effective_user_id(user) -> int | None:
    """Return a real persisted user PK (> 0), or None for detached test-harness stubs."""
    if user is None:
        return None
    uid = getattr(user, "id", None)
    if uid is None or int(uid) <= 0:
        return None
    return int(uid)


def link_user_video(db: Session, user_id: int, video_db_id: int) -> None:
    """Idempotently record that ``user_id`` owns/analyzed ``video_db_id``."""
    existing = db.execute(
        select(UserVideo.id).where(
            UserVideo.user_id == user_id,
            UserVideo.video_id == video_db_id,
        )
    ).scalar_one_or_none()
    if existing is not None:
        return
    try:
        with db.begin_nested():
            db.add(UserVideo(user_id=user_id, video_id=video_db_id))
            db.flush()
    except IntegrityError:
        pass


def user_owns_video(db: Session, user_id: int, video_id_or_pk: str | int) -> bool:
    """Return True iff ``user_id`` has a UserVideo ownership link for the given video."""
    if isinstance(video_id_or_pk, int):
        stmt = select(UserVideo.id).where(
            UserVideo.user_id == user_id,
            UserVideo.video_id == video_id_or_pk,
        )
    else:
        stmt = (
            select(UserVideo.id)
            .join(Video, Video.id == UserVideo.video_id)
            .where(UserVideo.user_id == user_id, Video.video_id == video_id_or_pk)
        )
    return db.execute(stmt).scalar_one_or_none() is not None


def check_video_ownership_for_user(db: Session, user, video_id: str, *, video=None) -> bool:
    """Return False if ``video_id`` is owned by other user(s) and not by ``user``.

    ``video`` lets a caller that has already loaded the row pass it in, so a single
    request does not re-SELECT the same video for the ownership check and again for
    transcript resolution. Passing it changes nothing about the access decision --
    it must be the row for ``video_id``.
    """
    uid = effective_user_id(user)
    if uid is None:
        return True
    if video is None:
        video = get_video_by_video_id(db, video_id)
    if video is None:
        return True
    if user_owns_video(db, uid, video.id):
        return True
    any_owner = db.execute(
        select(UserVideo.id).where(UserVideo.video_id == video.id).limit(1)
    ).scalar_one_or_none()
    return any_owner is None


def create_analysis_result(
    db: Session, video: Video, *, user_id: int | None = None
) -> AnalysisResult:
    result = AnalysisResult(
        video_id=video.id,
        user_id=user_id,
        status=AnalysisStatus.PENDING,
    )
    db.add(result)
    db.flush()
    if user_id is not None:
        link_user_video(db, user_id, video.id)
    return result


def get_analysis_result(db: Session, analysis_id: int) -> AnalysisResult | None:
    return db.get(
        AnalysisResult,
        analysis_id,
        options=[joinedload(AnalysisResult.video)],
    )


def update_analysis_status(
    db: Session,
    analysis: AnalysisResult,
    status: AnalysisStatus,
    current_stage: str | None = None,
    error_message: str | None = None,
    warnings: list[str] | None = None,
) -> None:
    analysis.status = status
    if current_stage is not None:
        analysis.current_stage = current_stage
    if error_message is not None:
        analysis.error_message = error_message
    if warnings is not None:
        analysis.warnings = json.dumps(warnings)
    if status in (AnalysisStatus.COMPLETED, AnalysisStatus.PARTIAL, AnalysisStatus.FAILED):
        analysis.completed_at = datetime.now(timezone.utc)
    db.flush()


def finalize_analysis_result(
    db: Session,
    analysis: AnalysisResult,
    status: AnalysisStatus,
    total_comments_collected: int,
    total_comments_analyzed: int,
    spam_count: int,
    spam_percentage: float,
    positive_count: int,
    negative_count: int,
    neutral_count: int,
    important_comment_ids: list[int],
    audience_summary: str | None,
    discussion_themes: list[str],
    future_topics: list[str],
    insights_status: str,
    insights_error: str | None,
    warnings: list[str],
    error_message: str | None = None,
) -> None:
    analysis.status = status
    analysis.total_comments_collected = total_comments_collected
    analysis.total_comments_analyzed = total_comments_analyzed
    analysis.spam_count = spam_count
    analysis.spam_percentage = spam_percentage
    analysis.positive_count = positive_count
    analysis.negative_count = negative_count
    analysis.neutral_count = neutral_count
    analysis.important_comment_ids = json.dumps(important_comment_ids)
    analysis.audience_summary = audience_summary
    analysis.discussion_themes = json.dumps(discussion_themes)
    analysis.future_topics = json.dumps(future_topics)
    analysis.insights_status = insights_status
    analysis.insights_error = insights_error
    analysis.warnings = json.dumps(warnings)
    analysis.error_message = error_message
    analysis.completed_at = datetime.now(timezone.utc)
    db.flush()


def _comment_count_subquery(video_id_expression, *, spam_filter: str):
    """A correlated ``COUNT(*)`` over one of the comments page's own filters.

    Built from ``_comment_page_filters`` so a count can never drift from the list
    its filter produces, and correlated on ``AnalysisResult`` so it rides along on
    a query that already runs instead of costing its own Supabase round-trip.
    Counts only: no comment row is transferred.
    """
    clauses = _comment_page_filters(
        video_id_expression, spam_filter=spam_filter, sentiment_filter=None, search=None
    )
    return (
        select(func.count())
        .select_from(Comment)
        .where(*clauses)
        .correlate(AnalysisResult)
        .scalar_subquery()
    )


def get_analysis_result_with_comment_counts(
    db: Session, analysis_id: int
) -> tuple[AnalysisResult | None, int, int]:
    """One analysis row plus ``(other_language_count, not_spam_count)``.

    The two counts come back as scalar subqueries on the analysis query itself,
    so the dashboard and the report pay one round-trip for all three instead of
    three. Callers that do not show the counts keep using
    ``get_analysis_result``, which stays a plain primary-key load.
    """
    row = (
        db.execute(
            select(
                AnalysisResult,
                _comment_count_subquery(
                    AnalysisResult.video_id, spam_filter="other_language"
                ).label("other_language_count"),
                _comment_count_subquery(
                    AnalysisResult.video_id, spam_filter="not_spam"
                ).label("not_spam_count"),
            )
            .options(joinedload(AnalysisResult.video))
            .where(AnalysisResult.id == analysis_id)
        )
        .unique()
        .first()
    )
    if row is None:
        return None, 0, 0
    analysis, other_language_count, not_spam_count = row
    return analysis, int(other_language_count or 0), int(not_spam_count or 0)


def count_other_language_comments(db: Session, video_id: int) -> int:
    """How many of this video's comments were written in another language.

    Counted on demand rather than stored on ``analysis_results``: adding a column
    there would be a schema change, and this is one cheap COUNT on an indexed
    ``video_id``. Built from ``_comment_page_filters`` so it counts exactly what
    the "Other language" filter lists.
    """
    clauses = _comment_page_filters(
        video_id, spam_filter="other_language", sentiment_filter=None, search=None
    )
    return int(
        db.execute(select(func.count()).select_from(Comment).where(*clauses)).scalar_one()
    )


def count_not_spam_comments(db: Session, video_id: int) -> int:
    """How many comments the "Not spam" filter lists for this video.

    Built from ``_comment_page_filters`` with the same ``not_spam`` filter the
    comments page uses, so the pill's number cannot drift from its list. It is
    not the sum of the sentiment buckets: a kept comment that never received a
    sentiment is in the list and so is counted here too.
    """
    clauses = _comment_page_filters(
        video_id, spam_filter="not_spam", sentiment_filter=None, search=None
    )
    return int(
        db.execute(select(func.count()).select_from(Comment).where(*clauses)).scalar_one()
    )


def get_comments_for_video(db: Session, video_id: int) -> list[Comment]:
    return (
        db.execute(
            select(Comment)
            .options(joinedload(Comment.analysis))
            .where(Comment.video_id == video_id)
        )
        .unique()
        .scalars()
        .all()
    )


def _comment_page_filters(
    video_id: int,
    *,
    spam_filter: str | None,
    sentiment_filter: str | None,
    search: str | None,
):
    """Build the WHERE clauses for a comments page.

    These mirror ``report_service.filter_comments`` exactly, so the SQL path and
    the in-memory path select the same rows:

    * ``spam``/``not_spam`` both require an analysis row to exist, and
      ``not_spam`` means ``is_spam`` is literally ``False`` (never NULL), matching
      the Python ``is False`` identity test.
    * a sentiment filter requires a non-NULL label, so spam comments -- which never
      receive one -- can never match.
    * ``search`` is a case-insensitive substring test. ``%`` ``_`` and the escape
      character are escaped so a user searching for "100%" gets a literal match
      rather than a wildcard, which is what the Python ``in`` test did.
    """
    clauses = [Comment.video_id == video_id]

    if spam_filter == "spam":
        clauses.append(Comment.analysis.has(CommentAnalysis.is_spam.is_(True)))
    elif spam_filter == "not_spam":
        clauses.append(
            Comment.analysis.has(
                and_(
                    CommentAnalysis.is_spam.is_(False),
                    sa_or(
                        CommentAnalysis.sentiment_model_version.is_(None),
                        CommentAnalysis.sentiment_model_version != OTHER_LANGUAGE_MARKER,
                    ),
                )
            )
        )
    elif spam_filter == "other_language":
        clauses.append(
            Comment.analysis.has(
                CommentAnalysis.sentiment_model_version == OTHER_LANGUAGE_MARKER
            )
        )

    if sentiment_filter in {"positive", "negative", "neutral"}:
        clauses.append(
            Comment.analysis.has(
                and_(
                    CommentAnalysis.sentiment_label.is_not(None),
                    CommentAnalysis.sentiment_label == SentimentLabel(sentiment_filter),
                )
            )
        )

    if search:
        needle = search.strip().lower()
        if needle:
            escaped = (
                needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            clauses.append(
                func.lower(Comment.original_text).like(f"%{escaped}%", escape="\\")
            )

    return clauses


def get_comments_page(
    db: Session,
    video_id: int,
    *,
    spam_filter: str | None = None,
    sentiment_filter: str | None = None,
    search: str | None = None,
    limit: int,
    offset: int,
) -> tuple[list[Comment], int]:
    """Return one filtered page of comments plus the total matching count.

    Replaces "load every comment for the video, filter in Python, slice". The
    total comes from a COUNT over the same predicates, so it still reports all
    matches rather than the length of the page.

    Ordered by ``Comment.id``. The previous implementation had no ORDER BY and
    relied on whatever order the database happened to return, which is stable on
    SQLite but not guaranteed on PostgreSQL -- so this also makes paging
    deterministic, where before two pages could in principle overlap or skip.

    The total rides along on the page via ``count(*) OVER ()`` instead of a second
    COUNT query. That matters: measured against the deployed Supabase instance a
    round-trip costs ~150 ms, while the full 235-row pull this replaces took only
    ~177 ms -- so paying an extra round-trip for the count would have made the
    endpoint *slower* at today's data sizes and only paid off on much larger
    videos. One statement keeps the round-trip count at one and the transferred
    rows bounded by ``limit``, which is better than both shapes.

    A separate COUNT is issued only when the page comes back empty, because a
    window function over zero rows cannot report the total. That is the rare path
    (no matches, or an offset past the end).
    """
    clauses = _comment_page_filters(
        video_id,
        spam_filter=spam_filter,
        sentiment_filter=sentiment_filter,
        search=search,
    )

    rows = (
        db.execute(
            select(Comment, func.count().over().label("match_total"))
            .options(joinedload(Comment.analysis))
            .where(*clauses)
            .order_by(Comment.id)
            .limit(limit)
            .offset(offset)
        )
        .unique()
        .all()
    )

    if not rows:
        total = int(
            db.execute(select(func.count(Comment.id)).where(*clauses)).scalar_one() or 0
        )
        return [], total

    total = int(rows[0][1] or 0)
    return [row[0] for row in rows], total


def get_comments_by_ids_for_analysis(db: Session, comment_ids: list[int]) -> list[Comment]:
    """Load specific comments alongside their CommentAnalysis in one query."""
    if not comment_ids:
        return []
    return (
        db.execute(
            select(Comment)
            .options(joinedload(Comment.analysis))
            .where(Comment.id.in_(comment_ids))
        )
        .unique()
        .scalars()
        .all()
    )


def get_analysis_history(db: Session, *, user_id: int | None = None) -> list[dict]:
    """Retrieve analyzed videos along with their latest analysis status and comment count.

    When ``user_id`` is provided, only videos owned by that user (via ``user_videos``)
    are returned, isolating history per user.
    """
    if user_id is not None:
        videos = (
            db.execute(
                select(Video)
                .join(UserVideo, UserVideo.video_id == Video.id)
                .where(UserVideo.user_id == user_id)
                .order_by(Video.id.desc())
            )
            .scalars()
            .all()
        )
    else:
        videos = db.execute(select(Video).order_by(Video.id.desc())).scalars().all()
    if not videos:
        return []

    video_ids = [v.id for v in videos]
    comment_counts = dict(
        db.execute(
            select(Comment.video_id, func.count(Comment.id))
            .where(Comment.video_id.in_(video_ids))
            .group_by(Comment.video_id)
        ).all()
    )

    completed_filters = [
        AnalysisResult.video_id.in_(video_ids),
        AnalysisResult.status.in_([AnalysisStatus.COMPLETED, AnalysisStatus.PARTIAL]),
    ]
    if user_id is not None:
        completed_filters.append(AnalysisResult.user_id == user_id)

    completed_subq = (
        select(func.max(AnalysisResult.id))
        .where(*completed_filters)
        .group_by(AnalysisResult.video_id)
    )
    latest_by_video: dict[int, AnalysisResult] = {
        ar.video_id: ar
        for ar in db.execute(
            select(AnalysisResult).where(AnalysisResult.id.in_(completed_subq))
        )
        .scalars()
        .all()
    }

    missing_vids = [vid for vid in video_ids if vid not in latest_by_video]
    if missing_vids:
        fallback_filters = [AnalysisResult.video_id.in_(missing_vids)]
        if user_id is not None:
            fallback_filters.append(AnalysisResult.user_id == user_id)
        fallback_subq = (
            select(func.max(AnalysisResult.id))
            .where(*fallback_filters)
            .group_by(AnalysisResult.video_id)
        )
        for ar in (
            db.execute(select(AnalysisResult).where(AnalysisResult.id.in_(fallback_subq)))
            .scalars()
            .all()
        ):
            latest_by_video[ar.video_id] = ar

    history: list[dict] = []
    for v in videos:
        latest = latest_by_video.get(v.id)
        comment_count = int(comment_counts.get(v.id, 0) or 0)

        analyzed_at = None
        if latest:
            analyzed_at = latest.completed_at or latest.created_at
        if analyzed_at is None:
            analyzed_at = v.collected_at

        history.append({
            "id": v.id,
            "video_id": v.video_id,
            "url": v.url,
            "title": v.title or f"Video ({v.video_id})",
            "channel_title": v.channel_title,
            "comment_count": comment_count,
            "analyzed_at": analyzed_at,
            "analysis_id": latest.id if latest else None,
            "status": latest.status.value if latest else "pending",
        })

    # Sort newest analyzed first
    history.sort(key=lambda item: item["analyzed_at"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return history


def delete_video_for_user(db: Session, video_id: str, user_id: int) -> bool:
    """Remove ``user_id``'s ownership & analyses for ``video_id``; delete video only if unowned."""
    video = db.execute(select(Video).where(Video.video_id == video_id)).scalar_one_or_none()
    if not video and video_id.isdigit():
        video = db.get(Video, int(video_id))
    if not video:
        return False

    link = db.execute(
        select(UserVideo).where(
            UserVideo.user_id == user_id,
            UserVideo.video_id == video.id,
        )
    ).scalar_one_or_none()
    if link is None:
        return False

    other_owner = db.execute(
        select(UserVideo.id).where(
            UserVideo.video_id == video.id,
            UserVideo.user_id != user_id,
        )
    ).scalar_one_or_none()

    if other_owner is None:
        return delete_video_by_video_id(db, video.video_id)

    user_analysis_ids = list(
        db.execute(
            select(AnalysisResult.id).where(
                AnalysisResult.video_id == video.id,
                AnalysisResult.user_id == user_id,
            )
        )
        .scalars()
        .all()
    )
    if user_analysis_ids:
        db.execute(delete(ModuleARun).where(ModuleARun.analysis_id.in_(user_analysis_ids)))
        db.execute(delete(AnalysisResult).where(AnalysisResult.id.in_(user_analysis_ids)))
    db.execute(delete(UserVideo).where(UserVideo.id == link.id))
    db.commit()
    return True


def delete_video_by_video_id(db: Session, video_id: str) -> bool:
    """Delete a video and all associated comments, analyses, results, and Module A data from SQLite."""
    video = db.execute(select(Video).where(Video.video_id == video_id)).scalar_one_or_none()
    if not video:
        # Check if video_id is numeric database id
        if video_id.isdigit():
            video = db.get(Video, int(video_id))
    if not video:
        return False

    try:
        # Clean up Module A records in FK-safe order so deletion works regardless
        # of whether SQLite PRAGMA foreign_keys is ON or OFF.
        transcript_ids = list(
            db.execute(select(Transcript.id).where(Transcript.video_id == video.id)).scalars().all()
        )
        analysis_ids = list(
            db.execute(select(AnalysisResult.id).where(AnalysisResult.video_id == video.id)).scalars().all()
        )
        comment_ids = list(
            db.execute(select(Comment.id).where(Comment.video_id == video.id)).scalars().all()
        )

        comment_ids_subq = select(Comment.id).where(Comment.video_id == video.id)

        db.execute(delete(UserVideo).where(UserVideo.video_id == video.id))
        db.execute(
            delete(VideoTranscriptPreference).where(VideoTranscriptPreference.video_id == video.id)
        )
        if analysis_ids:
            db.execute(delete(ModuleARun).where(ModuleARun.analysis_id.in_(analysis_ids)))
        if transcript_ids:
            db.execute(delete(ModuleARun).where(ModuleARun.transcript_id.in_(transcript_ids)))
            db.execute(
                delete(CommentTranscriptMatch).where(
                    CommentTranscriptMatch.transcript_id.in_(transcript_ids)
                )
            )
        if comment_ids:
            db.execute(
                delete(CommentTranscriptMatch).where(
                    CommentTranscriptMatch.comment_id.in_(comment_ids_subq)
                )
            )
        # Clean up Phase 4 additive alignment tables in FK-safe bottom-up order
        if transcript_ids or comment_ids:
            dec_filters = []
            if transcript_ids:
                dec_filters.append(CommentAlignmentDecision.transcript_id.in_(transcript_ids))
            if comment_ids:
                dec_filters.append(CommentAlignmentDecision.comment_id.in_(comment_ids_subq))
            dec_cond = dec_filters[0] if len(dec_filters) == 1 else (dec_filters[0] | dec_filters[1])
            target_dec_ids_subq = select(CommentAlignmentDecision.id).where(dec_cond)

            seg_match_filters = [CommentAlignmentSegmentMatch.decision_id.in_(target_dec_ids_subq)]
            if transcript_ids:
                seg_ids_for_align_subq = select(TranscriptSegment.id).where(
                    TranscriptSegment.transcript_id.in_(transcript_ids)
                )
                seg_match_filters.append(
                    CommentAlignmentSegmentMatch.segment_id.in_(seg_ids_for_align_subq)
                )
            seg_match_cond = (
                seg_match_filters[0]
                if len(seg_match_filters) == 1
                else (seg_match_filters[0] | seg_match_filters[1])
            )
            db.execute(delete(CommentAlignmentSegmentMatch).where(seg_match_cond))
            db.execute(
                update(CommentAlignmentDecision)
                .where(CommentAlignmentDecision.reused_from_decision_id.in_(target_dec_ids_subq))
                .values(reused_from_decision_id=None)
            )
            db.execute(delete(CommentAlignmentDecision).where(dec_cond))
        if transcript_ids:
            db.execute(
                delete(CommentAlignmentRun).where(
                    CommentAlignmentRun.transcript_id.in_(transcript_ids)
                )
            )
            topic_ids_subq = select(PodcastTopic.id).where(
                PodcastTopic.transcript_id.in_(transcript_ids)
            )
            segment_ids_subq = select(TranscriptSegment.id).where(
                TranscriptSegment.transcript_id.in_(transcript_ids)
            )
            db.execute(
                delete(TopicSegmentLink).where(
                    TopicSegmentLink.topic_id.in_(topic_ids_subq)
                    | TopicSegmentLink.segment_id.in_(segment_ids_subq)
                )
            )
            db.execute(
                delete(TranscriptSegmentEmbedding).where(
                    TranscriptSegmentEmbedding.transcript_id.in_(transcript_ids)
                    | TranscriptSegmentEmbedding.segment_id.in_(segment_ids_subq)
                )
            )
            db.execute(
                delete(TranscriptSummary).where(
                    TranscriptSummary.transcript_id.in_(transcript_ids)
                )
            )
            db.execute(
                delete(TranscriptProcessingRun).where(
                    TranscriptProcessingRun.transcript_id.in_(transcript_ids)
                )
            )
            db.execute(
                delete(TranscriptSegment).where(
                    TranscriptSegment.transcript_id.in_(transcript_ids)
                )
            )
            db.execute(
                delete(PodcastTopic).where(PodcastTopic.transcript_id.in_(transcript_ids))
            )
            db.execute(delete(Transcript).where(Transcript.id.in_(transcript_ids)))

        if comment_ids:
            db.execute(
                delete(CommentAnalysis).where(CommentAnalysis.comment_id.in_(comment_ids_subq))
            )
            db.execute(delete(Comment).where(Comment.video_id == video.id))
        if analysis_ids:
            db.execute(delete(AnalysisResult).where(AnalysisResult.video_id == video.id))

        db.flush()
        db.expire(video, ["comments", "analyses", "transcripts", "transcript_preference"])
        db.delete(video)
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise


# ---------------------------------------------------------------------------
# Module A — Podcast Content Intelligence Repository Helpers
# ---------------------------------------------------------------------------

def get_transcript_by_id(db: Session, transcript_id: int) -> Transcript | None:
    return db.get(Transcript, transcript_id)


def list_transcripts_for_video(db: Session, video_id: int) -> list[Transcript]:
    return list(
        db.execute(
            select(Transcript)
            .where(Transcript.video_id == video_id)
            .order_by(Transcript.version_number.desc())
        )
        .scalars()
        .all()
    )


def get_latest_valid_transcript(db: Session, video_id: int) -> Transcript | None:
    return (
        db.execute(
            select(Transcript)
            .where(
                Transcript.video_id == video_id,
                Transcript.status == TranscriptStatus.AVAILABLE,
            )
            .order_by(Transcript.version_number.desc())
        )
        .scalars()
        .first()
    )


def get_transcript_preference(db: Session, video_id: int) -> VideoTranscriptPreference | None:
    return db.execute(
        select(VideoTranscriptPreference).where(VideoTranscriptPreference.video_id == video_id)
    ).scalar_one_or_none()


def _validate_timestamp_pair(
    start_seconds: float | None,
    end_seconds: float | None,
    *,
    require_null: bool = False,
    context: str = "record",
) -> tuple[float | None, float | None]:
    if require_null:
        if start_seconds is not None or end_seconds is not None:
            raise ValueError(
                f"{context}: timestamps must be NULL when transcript timestamps are unavailable."
            )
        return None, None

    if (start_seconds is None) != (end_seconds is None):
        raise ValueError(
            f"{context}: start_seconds and end_seconds must either both be provided or both be NULL."
        )
    if start_seconds is not None and end_seconds is not None:
        start_val = float(start_seconds)
        end_val = float(end_seconds)
        if start_val < 0.0 or end_val < 0.0:
            raise ValueError(f"{context}: timestamps must be non-negative.")
        if end_val < start_val:
            raise ValueError(
                f"{context}: end_seconds ({end_val}) must be >= start_seconds ({start_val})."
            )
        return start_val, end_val
    return None, None


def create_transcript_version(
    db: Session,
    video: Video,
    *,
    source_type: TranscriptSourceType | str,
    raw_content: str,
    language: str | None = None,
    timestamp_available: bool = False,
    status: TranscriptStatus | str = TranscriptStatus.AVAILABLE,
    error_message: str | None = None,
    max_retries: int = 3,
) -> Transcript:
    """Create a new versioned transcript without overwriting or deleting older versions.

    - Enforces unique incremental (video_id, version_number) with bounded retry on
      concurrent IntegrityError conflicts using a savepoint.
    - Never touches video_transcript_preferences, so existing manual overrides persist.
    - Failed/unavailable uploads never replace the resolved active transcript.
    """
    source_enum = (
        source_type
        if isinstance(source_type, TranscriptSourceType)
        else TranscriptSourceType(source_type)
    )
    status_enum = (
        status if isinstance(status, TranscriptStatus) else TranscriptStatus(status)
    )

    if status_enum == TranscriptStatus.AVAILABLE and not (raw_content and raw_content.strip()):
        raise ValueError("Available transcript must have non-empty raw_content.")

    last_exc: IntegrityError | None = None
    for _ in range(max(1, max_retries)):
        max_version = db.scalar(
            select(func.max(Transcript.version_number)).where(Transcript.video_id == video.id)
        ) or 0
        next_version = int(max_version) + 1

        transcript = Transcript(
            video_id=video.id,
            version_number=next_version,
            source_type=source_enum,
            language=language,
            raw_content=raw_content,
            timestamp_available=bool(timestamp_available),
            status=status_enum,
            error_message=error_message,
        )
        try:
            with db.begin_nested():
                db.add(transcript)
                db.flush()
            return transcript
        except IntegrityError as exc:
            last_exc = exc
            continue

    raise ValueError(
        f"Concurrent transcript version conflict for video '{video.id}' after {max_retries} attempts."
    ) from last_exc


def create_transcript_with_segments(
    db: Session,
    video: Video,
    *,
    source_type: TranscriptSourceType | str,
    raw_content: str,
    segments: list[dict],
    language: str | None = None,
    timestamp_available: bool = False,
) -> tuple[Transcript, list[TranscriptSegment]]:
    """Atomically persist an available transcript and its segments inside a savepoint.

    If segment validation or insertion fails, the entire savepoint rolls back so
    no partial/invalid transcript marked AVAILABLE is left in the database.
    """
    with db.begin_nested():
        transcript = create_transcript_version(
            db,
            video,
            source_type=source_type,
            raw_content=raw_content,
            language=language,
            timestamp_available=timestamp_available,
            status=TranscriptStatus.AVAILABLE,
        )
        saved_segments = save_transcript_segments(db, transcript, segments)
    return transcript, saved_segments


def set_transcript_preference_automatic(
    db: Session, video_id: int
) -> VideoTranscriptPreference:
    """Switch video transcript selection to automatic (latest valid version)."""
    video = db.get(Video, video_id)
    if video is None:
        raise ValueError(f"Video '{video_id}' does not exist.")

    pref = get_transcript_preference(db, video_id)
    if pref is None:
        pref = VideoTranscriptPreference(
            video_id=video_id,
            selected_transcript_id=None,
            selection_mode=TranscriptSelectionMode.AUTOMATIC,
        )
        db.add(pref)
    else:
        pref.selection_mode = TranscriptSelectionMode.AUTOMATIC
        pref.selected_transcript_id = None
    db.flush()
    return pref


def set_transcript_preference_manual(
    db: Session, video_id: int, transcript_id: int
) -> VideoTranscriptPreference:
    """Persist a user's manual transcript version selection after verifying ownership & status."""
    transcript = get_transcript_by_id(db, transcript_id)
    if transcript is None or transcript.video_id != video_id:
        raise ValueError(
            f"Transcript '{transcript_id}' does not exist for video '{video_id}'."
        )
    if transcript.status != TranscriptStatus.AVAILABLE:
        raise ValueError(
            f"Transcript '{transcript_id}' has status '{transcript.status.value}' and cannot be selected."
        )

    pref = get_transcript_preference(db, video_id)
    if pref is None:
        pref = VideoTranscriptPreference(
            video_id=video_id,
            selected_transcript_id=transcript.id,
            selection_mode=TranscriptSelectionMode.MANUAL,
        )
        db.add(pref)
    else:
        pref.selection_mode = TranscriptSelectionMode.MANUAL
        pref.selected_transcript_id = transcript.id
    db.flush()
    return pref


_PREF_NOT_SUPPLIED = object()


def resolve_selected_transcript(db: Session, video_id: int, *, pref=_PREF_NOT_SUPPLIED) -> Transcript | None:
    """Resolve the transcript to use for a video under Option C (manual override or latest).

    In manual mode, if the selected transcript is missing, belongs to another
    video, or is no longer AVAILABLE, raise InvalidTranscriptSelectionError
    instead of silently falling back to a different transcript.

    ``pref`` lets a caller that has already read the preference row pass it in
    (including ``None`` for "no preference exists"), so one request does not read
    ``video_transcript_preferences`` twice. The sentinel default keeps every
    existing caller on the original self-loading behaviour.
    """
    if pref is _PREF_NOT_SUPPLIED:
        pref = get_transcript_preference(db, video_id)
    if pref is not None and pref.selection_mode == TranscriptSelectionMode.MANUAL:
        if pref.selected_transcript_id is None:
            raise InvalidTranscriptSelectionError(
                f"Manual transcript preference for video '{video_id}' has no selected_transcript_id."
            )
        selected = get_transcript_by_id(db, pref.selected_transcript_id)
        if selected is None or selected.video_id != video_id:
            raise InvalidTranscriptSelectionError(
                f"Manually selected transcript '{pref.selected_transcript_id}' is missing "
                f"or does not belong to video '{video_id}'."
            )
        if selected.status != TranscriptStatus.AVAILABLE:
            raise InvalidTranscriptSelectionError(
                f"Manually selected transcript '{selected.id}' (version {selected.version_number}) "
                f"is unavailable (status: '{selected.status.value}')."
            )
        return selected

    return get_latest_valid_transcript(db, video_id)


def save_transcript_segments(
    db: Session,
    transcript: Transcript,
    segments: list[dict],
) -> list[TranscriptSegment]:
    """Validate and persist ordered transcript segments without fabricating missing timestamps."""
    seen_indices: set[int] = set()
    validated_rows: list[TranscriptSegment] = []

    for item in segments:
        seg_index = int(item["segment_index"])
        if seg_index < 0:
            raise ValueError(f"segment_index must be non-negative, got {seg_index}.")
        if seg_index in seen_indices:
            raise ValueError(f"Duplicate segment_index {seg_index} for transcript {transcript.id}.")
        seen_indices.add(seg_index)

        text_val = item.get("text", "")
        if not text_val or not str(text_val).strip():
            raise ValueError(f"Segment {seg_index} text must not be empty.")

        start_s, end_s = _validate_timestamp_pair(
            item.get("start_seconds"),
            item.get("end_seconds"),
            require_null=not transcript.timestamp_available,
            context=f"Segment {seg_index}",
        )

        validated_rows.append(
            TranscriptSegment(
                transcript_id=transcript.id,
                segment_index=seg_index,
                start_seconds=start_s,
                end_seconds=end_s,
                text=str(text_val),
            )
        )

    for seg in validated_rows:
        db.add(seg)
    db.flush()
    return validated_rows


def get_transcript_segments(db: Session, transcript_id: int) -> list[TranscriptSegment]:
    return list(
        db.execute(
            select(TranscriptSegment)
            .where(TranscriptSegment.transcript_id == transcript_id)
            .order_by(TranscriptSegment.segment_index.asc())
        )
        .scalars()
        .all()
    )


def replace_topics_for_transcript(
    db: Session,
    transcript: Transcript,
    topics: list[dict],
    segment_topic_map: dict[int, int | list[int]] | None = None,
    topic_segment_map: dict[int, list[int]] | None = None,
) -> list[PodcastTopic]:
    """Validate and store extracted topics for a transcript and many-to-many segment links.

    - segment_topic_map maps segment_index -> topic_index or list[topic_index].
    - topic_segment_map maps topic_index -> list[segment_index].
    - Deduplicates links and sets each topic's segment_count to the count of
      distinct linked segments when links are provided.
    """
    seen_topic_indices: set[int] = set()
    pending_topics: list[PodcastTopic] = []
    for item in topics:
        t_index = int(item["topic_index"])
        if t_index < 0:
            raise ValueError(f"topic_index must be non-negative, got {t_index}.")
        if t_index in seen_topic_indices:
            raise ValueError(f"Duplicate topic_index {t_index} for transcript {transcript.id}.")
        seen_topic_indices.add(t_index)

        seg_count = int(item.get("segment_count", 0))
        if seg_count < 0:
            raise ValueError(f"segment_count must be non-negative, got {seg_count}.")

        label_val = str(item.get("label", "")).strip()
        if not label_val:
            raise ValueError(f"Topic {t_index} label must not be empty.")

        start_s, end_s = _validate_timestamp_pair(
            item.get("start_seconds"),
            item.get("end_seconds"),
            require_null=not transcript.timestamp_available,
            context=f"Topic {t_index}",
        )

        keywords = item.get("keywords", [])
        keywords_json = (
            item["keywords_json"]
            if "keywords_json" in item
            else json.dumps(keywords)
        )
        pending_topics.append(
            PodcastTopic(
                transcript_id=transcript.id,
                topic_index=t_index,
                label=label_val,
                keywords_json=keywords_json,
                representative_excerpt=item.get("representative_excerpt"),
                start_seconds=start_s,
                end_seconds=end_s,
                segment_count=seg_count,
            )
        )

    existing_segments = get_transcript_segments(db, transcript.id)
    segments_by_index = {seg.segment_index: seg for seg in existing_segments}

    # Build deduplicated (topic_index, segment_index) pairs and validate ownership
    link_pairs: set[tuple[int, int]] = set()
    if segment_topic_map:
        for seg_idx, t_indices in segment_topic_map.items():
            if seg_idx not in segments_by_index:
                raise ValueError(
                    f"Segment index {seg_idx} does not belong to transcript '{transcript.id}'."
                )
            t_list = t_indices if isinstance(t_indices, (list, tuple, set)) else [t_indices]
            for t_idx in t_list:
                if t_idx not in seen_topic_indices:
                    raise ValueError(
                        f"Topic index {t_idx} referenced by segment {seg_idx} does not exist in topics."
                    )
                link_pairs.add((int(t_idx), int(seg_idx)))

    if topic_segment_map:
        for t_idx, seg_indices in topic_segment_map.items():
            if t_idx not in seen_topic_indices:
                raise ValueError(
                    f"Topic index {t_idx} does not exist in topics."
                )
            for seg_idx in seg_indices:
                if seg_idx not in segments_by_index:
                    raise ValueError(
                        f"Segment index {seg_idx} does not belong to transcript '{transcript.id}'."
                    )
                link_pairs.add((int(t_idx), int(seg_idx)))

    if link_pairs:
        counts_by_topic: dict[int, set[int]] = {}
        for t_idx, seg_idx in link_pairs:
            counts_by_topic.setdefault(t_idx, set()).add(seg_idx)
        for topic in pending_topics:
            topic.segment_count = len(counts_by_topic.get(topic.topic_index, set()))

    with db.begin_nested():
        old_topic_ids = select(PodcastTopic.id).where(
            PodcastTopic.transcript_id == transcript.id
        )
        old_segment_ids = select(TranscriptSegment.id).where(
            TranscriptSegment.transcript_id == transcript.id
        )
        db.execute(
            delete(TopicSegmentLink).where(
                TopicSegmentLink.topic_id.in_(old_topic_ids)
                | TopicSegmentLink.segment_id.in_(old_segment_ids)
            )
        )
        db.execute(
            delete(PodcastTopic).where(PodcastTopic.transcript_id == transcript.id)
        )
        db.flush()

        topic_by_index: dict[int, PodcastTopic] = {}
        for topic in pending_topics:
            db.add(topic)
            topic_by_index[topic.topic_index] = topic
        db.flush()

        for t_idx, seg_idx in sorted(link_pairs):
            db.add(
                TopicSegmentLink(
                    topic_id=topic_by_index[t_idx].id,
                    segment_id=segments_by_index[seg_idx].id,
                )
            )
        db.flush()

    return pending_topics


def link_topic_to_segment(
    db: Session, topic_id: int, segment_id: int
) -> TopicSegmentLink:
    """Create a validated many-to-many link between a topic and segment of the same transcript."""
    topic = db.get(PodcastTopic, topic_id)
    if topic is None:
        raise ValueError(f"Topic '{topic_id}' does not exist.")
    segment = db.get(TranscriptSegment, segment_id)
    if segment is None:
        raise ValueError(f"Segment '{segment_id}' does not exist.")
    if topic.transcript_id != segment.transcript_id:
        raise ValueError(
            f"Topic '{topic_id}' (transcript '{topic.transcript_id}') and segment "
            f"'{segment_id}' (transcript '{segment.transcript_id}') belong to different transcripts."
        )

    existing = db.get(TopicSegmentLink, (topic.id, segment.id))
    if existing is not None:
        return existing

    link = TopicSegmentLink(topic_id=topic.id, segment_id=segment.id)
    db.add(link)
    db.flush()
    distinct_count = db.scalar(
        select(func.count(TopicSegmentLink.segment_id)).where(
            TopicSegmentLink.topic_id == topic.id
        )
    ) or 0
    topic.segment_count = int(distinct_count)
    db.flush()
    return link


def get_segments_for_topic(db: Session, topic_id: int) -> list[TranscriptSegment]:
    return list(
        db.execute(
            select(TranscriptSegment)
            .join(TopicSegmentLink, TopicSegmentLink.segment_id == TranscriptSegment.id)
            .where(TopicSegmentLink.topic_id == topic_id)
            .order_by(TranscriptSegment.segment_index.asc())
        )
        .scalars()
        .all()
    )


def get_segments_for_topics(
    db: Session, topic_ids: list[int]
) -> dict[int, list[TranscriptSegment]]:
    """Linked segments for many topics in ONE query, keyed by topic id.

    The per-topic version above costs one round trip per topic, which against a
    remote database is the difference between one wait and a dozen.
    """
    if not topic_ids:
        return {}
    rows = db.execute(
        select(TopicSegmentLink.topic_id, TranscriptSegment)
        .join(TranscriptSegment, TranscriptSegment.id == TopicSegmentLink.segment_id)
        .where(TopicSegmentLink.topic_id.in_(list(topic_ids)))
        .order_by(TopicSegmentLink.topic_id.asc(), TranscriptSegment.segment_index.asc())
    ).all()
    grouped: dict[int, list[TranscriptSegment]] = {int(tid): [] for tid in topic_ids}
    for topic_id, segment in rows:
        grouped.setdefault(int(topic_id), []).append(segment)
    return grouped


def get_topics_for_segment(db: Session, segment_id: int) -> list[PodcastTopic]:
    return list(
        db.execute(
            select(PodcastTopic)
            .join(TopicSegmentLink, TopicSegmentLink.topic_id == PodcastTopic.id)
            .where(TopicSegmentLink.segment_id == segment_id)
            .order_by(PodcastTopic.topic_index.asc())
        )
        .scalars()
        .all()
    )


def get_topics_for_transcript(db: Session, transcript_id: int) -> list[PodcastTopic]:
    return list(
        db.execute(
            select(PodcastTopic)
            .where(PodcastTopic.transcript_id == transcript_id)
            .order_by(PodcastTopic.topic_index.asc())
        )
        .scalars()
        .all()
    )


def upsert_comment_transcript_matches(
    db: Session,
    transcript_id: int,
    matches: list[dict],
) -> list[CommentTranscriptMatch]:
    """Validate cross-table consistency and upsert comment-to-transcript alignment rows."""
    transcript = get_transcript_by_id(db, transcript_id)
    if transcript is None:
        raise ValueError(f"Transcript '{transcript_id}' does not exist.")

    # Pre-validate all rows before mutating DB state
    validated_items: list[dict] = []
    seen_comments: set[int] = set()
    for item in matches:
        comment_id = int(item["comment_id"])
        if comment_id in seen_comments:
            raise ValueError(f"Duplicate comment_id {comment_id} in match batch.")
        seen_comments.add(comment_id)

        comment = db.get(Comment, comment_id)
        if comment is None or comment.video_id != transcript.video_id:
            raise ValueError(
                f"Comment '{comment_id}' does not belong to video '{transcript.video_id}' of transcript '{transcript_id}'."
            )

        is_matched = bool(item.get("is_matched", False))
        source = item.get("alignment_source", AlignmentSource.UNMATCHED)
        source_enum = (
            source if isinstance(source, AlignmentSource) else AlignmentSource(source)
        )
        segment_id = item.get("segment_id")

        if is_matched:
            if segment_id is None:
                raise ValueError(
                    f"Matched comment '{comment_id}' must reference a valid segment_id."
                )
            if source_enum == AlignmentSource.UNMATCHED:
                raise ValueError(
                    f"Matched comment '{comment_id}' cannot have alignment_source='unmatched'."
                )
            segment = db.get(TranscriptSegment, int(segment_id))
            if segment is None or segment.transcript_id != transcript_id:
                raise ValueError(
                    f"Segment '{segment_id}' does not belong to transcript '{transcript_id}'."
                )
            segment_id_val = int(segment_id)
        else:
            if segment_id is not None:
                raise ValueError(
                    f"Unmatched comment '{comment_id}' must have segment_id=None."
                )
            if source_enum != AlignmentSource.UNMATCHED:
                raise ValueError(
                    f"Unmatched comment '{comment_id}' must have alignment_source='unmatched'."
                )
            segment_id_val = None

        similarity_score = float(item.get("similarity_score", 0.0))
        if not (-1.0 <= similarity_score <= 1.0):
            raise ValueError(
                f"similarity_score ({similarity_score}) must be in [-1.0, 1.0]."
            )

        threshold_used = float(item.get("threshold_used", 0.35))
        if not (0.0 <= threshold_used <= 1.0):
            raise ValueError(f"threshold_used ({threshold_used}) must be in [0.0, 1.0].")

        explicit_ts = item.get("explicit_timestamp_seconds")
        if explicit_ts is not None:
            explicit_ts = float(explicit_ts)
            if explicit_ts < 0.0:
                raise ValueError(
                    f"explicit_timestamp_seconds ({explicit_ts}) must be non-negative."
                )

        validated_items.append(
            {
                "comment_id": comment_id,
                "segment_id": segment_id_val,
                "similarity_score": similarity_score,
                "threshold_used": threshold_used,
                "is_matched": is_matched,
                "explicit_timestamp_seconds": explicit_ts,
                "alignment_source": source_enum,
            }
        )

    existing_rows = db.execute(
        select(CommentTranscriptMatch).where(
            CommentTranscriptMatch.transcript_id == transcript_id
        )
    ).scalars().all()
    existing_by_comment = {m.comment_id: m for m in existing_rows}

    persisted: list[CommentTranscriptMatch] = []
    for item in validated_items:
        existing = existing_by_comment.get(item["comment_id"])
        if existing is not None:
            existing.segment_id = item["segment_id"]
            existing.similarity_score = item["similarity_score"]
            existing.threshold_used = item["threshold_used"]
            existing.is_matched = item["is_matched"]
            existing.explicit_timestamp_seconds = item["explicit_timestamp_seconds"]
            existing.alignment_source = item["alignment_source"]
            persisted.append(existing)
        else:
            row = CommentTranscriptMatch(
                comment_id=item["comment_id"],
                transcript_id=transcript_id,
                segment_id=item["segment_id"],
                similarity_score=item["similarity_score"],
                threshold_used=item["threshold_used"],
                is_matched=item["is_matched"],
                explicit_timestamp_seconds=item["explicit_timestamp_seconds"],
                alignment_source=item["alignment_source"],
            )
            db.add(row)
            persisted.append(row)

    db.flush()
    return persisted


def get_matches_for_transcript(
    db: Session, transcript_id: int
) -> list[CommentTranscriptMatch]:
    return list(
        db.execute(
            select(CommentTranscriptMatch)
            .where(CommentTranscriptMatch.transcript_id == transcript_id)
            .order_by(CommentTranscriptMatch.id.asc())
        )
        .scalars()
        .all()
    )


def _validate_run_transcript_consistency(
    db: Session, analysis_id: int, transcript_id: int | None
) -> None:
    analysis = db.get(AnalysisResult, analysis_id)
    if analysis is None:
        raise ValueError(f"AnalysisResult '{analysis_id}' does not exist.")
    if transcript_id is not None:
        transcript = get_transcript_by_id(db, transcript_id)
        if transcript is None or transcript.video_id != analysis.video_id:
            raise ValueError(
                f"Transcript '{transcript_id}' does not belong to video '{analysis.video_id}' "
                f"of analysis '{analysis_id}'."
            )


def create_module_a_run(
    db: Session,
    analysis_id: int,
    transcript_id: int | None = None,
) -> ModuleARun:
    _validate_run_transcript_consistency(db, analysis_id, transcript_id)
    run = ModuleARun(
        analysis_id=analysis_id,
        transcript_id=transcript_id,
        status=ModuleARunStatus.PENDING,
    )
    db.add(run)
    db.flush()
    return run


def get_module_a_run(db: Session, run_id: int) -> ModuleARun | None:
    return db.get(ModuleARun, run_id)


def get_latest_module_a_run_for_analysis(
    db: Session, analysis_id: int
) -> ModuleARun | None:
    return (
        db.execute(
            select(ModuleARun)
            .where(ModuleARun.analysis_id == analysis_id)
            .order_by(ModuleARun.id.desc())
        )
        .scalars()
        .first()
    )


def update_module_a_run_status(
    db: Session,
    run: ModuleARun,
    status: ModuleARunStatus | str,
    *,
    transcript_id: int | None = None,
    warnings: list[str] | None = None,
) -> None:
    status_enum = status if isinstance(status, ModuleARunStatus) else ModuleARunStatus(status)
    if transcript_id is not None:
        _validate_run_transcript_consistency(db, run.analysis_id, transcript_id)
        run.transcript_id = transcript_id
    run.status = status_enum
    if warnings is not None:
        run.warnings_json = json.dumps(warnings)
    if status_enum in (
        ModuleARunStatus.COMPLETED,
        ModuleARunStatus.UNAVAILABLE,
        ModuleARunStatus.FAILED,
    ):
        run.completed_at = datetime.now(timezone.utc)
    db.flush()


def finalize_module_a_run(
    db: Session,
    run: ModuleARun,
    *,
    status: ModuleARunStatus | str,
    transcript_id: int | None,
    matched_count: int,
    unmatched_count: int,
    timeline: list[dict] | dict | None,
    warnings: list[str],
) -> None:
    status_enum = status if isinstance(status, ModuleARunStatus) else ModuleARunStatus(status)
    if matched_count < 0 or unmatched_count < 0:
        raise ValueError("matched_count and unmatched_count must be non-negative.")
    _validate_run_transcript_consistency(db, run.analysis_id, transcript_id)

    run.status = status_enum
    run.transcript_id = transcript_id
    run.matched_count = matched_count
    run.unmatched_count = unmatched_count
    run.timeline_json = json.dumps(timeline) if timeline is not None else None
    run.warnings_json = json.dumps(warnings)
    run.completed_at = datetime.now(timezone.utc)
    db.flush()


# ---------------------------------------------------------------------------
# Module A — Phase 3: Embeddings, Summaries & Processing Run Helpers
# ---------------------------------------------------------------------------

def serialize_embedding_vector(vector) -> bytes:
    """Serialize a dense 1D float vector into compact little-endian IEEE-754 float32 bytes."""
    floats = [float(x) for x in vector]
    if not floats:
        raise ValueError("Embedding vector must not be empty.")
    if not all(math.isfinite(x) for x in floats):
        raise ValueError("Embedding vector contains non-finite values (NaN/Inf).")
    return struct.pack(f"<{len(floats)}f", *floats)


def deserialize_embedding_vector(blob: bytes, expected_dim: int) -> list[float]:
    """Decode compact float32 embedding bytes while verifying exact expected dimensions."""
    if expected_dim <= 0:
        raise ValueError(f"expected_dim must be positive, got {expected_dim}.")
    expected_bytes = expected_dim * 4
    if len(blob) != expected_bytes:
        raise ValueError(
            f"Embedding blob length ({len(blob)} bytes) does not match expected {expected_bytes} bytes "
            f"for {expected_dim} dimensions."
        )
    return list(struct.unpack(f"<{expected_dim}f", blob))


def upsert_transcript_segment_embeddings(
    db: Session,
    transcript_id: int,
    *,
    model_name: str,
    model_revision: str,
    embedding_dim: int,
    items: list[dict],
) -> list[TranscriptSegmentEmbedding]:
    """Validate ownership and atomically store or refresh segment embeddings.

    Each item requires: {"segment_id": int, "text_hash": str, "vector": Sequence[float]}.
    """
    transcript = get_transcript_by_id(db, transcript_id)
    if transcript is None:
        raise ValueError(f"Transcript '{transcript_id}' does not exist.")
    clean_model = (model_name or "").strip()
    clean_rev = (model_revision or "").strip()
    if not clean_model or not clean_rev:
        raise ValueError("model_name and model_revision must be non-empty.")
    if embedding_dim <= 0:
        raise ValueError(f"embedding_dim must be positive, got {embedding_dim}.")

    # Pre-validate all items before touching DB state
    seen_segments: set[int] = set()
    validated: list[tuple[int, str, bytes]] = []
    for item in items:
        seg_id = int(item["segment_id"])
        if seg_id in seen_segments:
            raise ValueError(f"Duplicate segment_id {seg_id} in embedding batch.")
        seen_segments.add(seg_id)

        text_hash = str(item.get("text_hash") or "").strip()
        if not text_hash:
            raise ValueError(f"Segment '{seg_id}' is missing text_hash.")

        vec = item["vector"]
        if len(vec) != embedding_dim:
            raise ValueError(
                f"Segment '{seg_id}' embedding length ({len(vec)}) != expected {embedding_dim}."
            )
        blob = serialize_embedding_vector(vec)
        validated.append((seg_id, text_hash, blob))

    if not validated:
        return []

    # Bulk-verify segment ownership in chunks (avoids N+1 db.get round-trips over remote PostgreSQL)
    requested_seg_ids = [seg_id for seg_id, _, _ in validated]
    valid_seg_ids: set[int] = set()
    for start in range(0, len(requested_seg_ids), 500):
        chunk = requested_seg_ids[start : start + 500]
        found_ids = db.execute(
            select(TranscriptSegment.id).where(
                TranscriptSegment.transcript_id == transcript_id,
                TranscriptSegment.id.in_(chunk),
            )
        ).scalars().all()
        valid_seg_ids.update(int(sid) for sid in found_ids)
    for seg_id in requested_seg_ids:
        if seg_id not in valid_seg_ids:
            raise ValueError(
                f"Segment '{seg_id}' does not belong to transcript '{transcript_id}'."
            )

    existing_rows = db.execute(
        select(TranscriptSegmentEmbedding).where(
            TranscriptSegmentEmbedding.transcript_id == transcript_id,
            TranscriptSegmentEmbedding.model_name == clean_model,
            TranscriptSegmentEmbedding.model_revision == clean_rev,
        )
    ).scalars().all()
    existing_by_seg = {row.segment_id: row for row in existing_rows}

    persisted: list[TranscriptSegmentEmbedding] = []
    new_rows: list[TranscriptSegmentEmbedding] = []
    with db.begin_nested():
        for seg_id, text_hash, blob in validated:
            existing = existing_by_seg.get(seg_id)
            if existing is not None:
                existing.text_hash = text_hash
                existing.embedding_dim = embedding_dim
                existing.vector_blob = blob
                persisted.append(existing)
            else:
                row = TranscriptSegmentEmbedding(
                    transcript_id=transcript_id,
                    segment_id=seg_id,
                    model_name=clean_model,
                    model_revision=clean_rev,
                    text_hash=text_hash,
                    embedding_dim=embedding_dim,
                    vector_blob=blob,
                )
                new_rows.append(row)
                persisted.append(row)
        if new_rows:
            db.add_all(new_rows)
        db.flush()
    return persisted


def get_cached_embeddings_for_transcript(
    db: Session,
    transcript_id: int,
    *,
    model_name: str,
    model_revision: str,
    embedding_dim: int,
    expected_hashes: dict[int, str],
) -> dict[int, TranscriptSegmentEmbedding]:
    """Return strictly validated cached embeddings keyed by segment_id.

    Rejects any cached row whose text_hash, model_name, model_revision,
    embedding_dim, byte length, or transcript ownership does not match.
    """
    if not expected_hashes or embedding_dim <= 0:
        return {}

    clean_model = (model_name or "").strip()
    clean_rev = (model_revision or "").strip()
    if not clean_model or not clean_rev:
        return {}

    rows = db.execute(
        select(TranscriptSegmentEmbedding)
        .join(TranscriptSegment, TranscriptSegment.id == TranscriptSegmentEmbedding.segment_id)
        .where(
            TranscriptSegmentEmbedding.transcript_id == transcript_id,
            TranscriptSegment.transcript_id == transcript_id,
            TranscriptSegmentEmbedding.model_name == clean_model,
            TranscriptSegmentEmbedding.model_revision == clean_rev,
            TranscriptSegmentEmbedding.embedding_dim == embedding_dim,
        )
    ).scalars().all()

    expected_bytes = embedding_dim * 4
    valid: dict[int, TranscriptSegmentEmbedding] = {}
    for row in rows:
        expected_hash = expected_hashes.get(row.segment_id)
        if expected_hash is None:
            continue
        if row.text_hash != expected_hash:
            continue
        if len(row.vector_blob) != expected_bytes:
            continue
        valid[row.segment_id] = row
    return valid


def is_embedding_cache_valid(
    db: Session,
    transcript_id: int,
    *,
    model_name: str,
    model_revision: str,
    embedding_dim: int,
    expected_hashes: dict[int, str],
) -> bool:
    """Return True iff every segment in expected_hashes has a valid matching cached embedding."""
    if not expected_hashes:
        return False
    cached = get_cached_embeddings_for_transcript(
        db,
        transcript_id,
        model_name=model_name,
        model_revision=model_revision,
        embedding_dim=embedding_dim,
        expected_hashes=expected_hashes,
    )
    return len(cached) == len(expected_hashes)


def create_transcript_summary_record(
    db: Session,
    transcript_id: int,
    *,
    content_hash: str,
    model_name: str,
    prompt_version: str,
    status: TranscriptSummaryStatus | str = TranscriptSummaryStatus.IN_PROGRESS,
    summary_text: str | None = None,
    key_points: list[dict] | None = None,
    chunk_summaries: list[dict] | None = None,
    token_usage: dict | None = None,
    error_message: str | None = None,
    is_force_reprocessed: bool = False,
    max_retries: int = 3,
) -> TranscriptSummary:
    """Create a new versioned summary record without overwriting prior completed summaries."""
    transcript = get_transcript_by_id(db, transcript_id)
    if transcript is None:
        raise ValueError(f"Transcript '{transcript_id}' does not exist.")

    status_enum = (
        status
        if isinstance(status, TranscriptSummaryStatus)
        else TranscriptSummaryStatus(status)
    )
    if status_enum == TranscriptSummaryStatus.COMPLETED and not (summary_text and summary_text.strip()):
        raise ValueError("Completed summary must include non-empty summary_text.")

    last_exc: IntegrityError | None = None
    for _ in range(max(1, max_retries)):
        max_ver = db.scalar(
            select(func.max(TranscriptSummary.summary_version)).where(
                TranscriptSummary.transcript_id == transcript_id
            )
        ) or 0
        next_ver = int(max_ver) + 1
        row = TranscriptSummary(
            transcript_id=transcript_id,
            summary_version=next_ver,
            content_hash=content_hash,
            model_name=model_name,
            prompt_version=prompt_version,
            status=status_enum,
            summary_text=summary_text,
            key_points_json=json.dumps(key_points) if key_points is not None else None,
            chunk_summaries_json=(
                json.dumps(chunk_summaries) if chunk_summaries is not None else None
            ),
            token_usage_json=json.dumps(token_usage) if token_usage is not None else None,
            error_message=error_message,
            is_force_reprocessed=bool(is_force_reprocessed),
        )
        try:
            with db.begin_nested():
                db.add(row)
                db.flush()
            return row
        except IntegrityError as exc:
            last_exc = exc
            continue

    raise ValueError(
        f"Concurrent summary version conflict for transcript '{transcript_id}' after {max_retries} attempts."
    ) from last_exc


def update_transcript_summary_progress(
    db: Session,
    summary: TranscriptSummary,
    *,
    status: TranscriptSummaryStatus | str | None = None,
    summary_text: str | None = None,
    key_points: list[dict] | None = None,
    chunk_summaries: list[dict] | None = None,
    token_usage: dict | None = None,
    error_message: str | None = None,
) -> TranscriptSummary:
    """Update checkpoints or finalize an in-progress summary without mutating historical completed records."""
    if summary.status == TranscriptSummaryStatus.COMPLETED:
        raise ValueError(
            f"Summary '{summary.id}' (v{summary.summary_version}) is already COMPLETED and immutable."
        )

    if status is not None:
        status_enum = (
            status
            if isinstance(status, TranscriptSummaryStatus)
            else TranscriptSummaryStatus(status)
        )
        if status_enum == TranscriptSummaryStatus.COMPLETED:
            final_text = summary_text if summary_text is not None else summary.summary_text
            if not (final_text and final_text.strip()):
                raise ValueError("Completed summary must include non-empty summary_text.")
        summary.status = status_enum

    if summary_text is not None:
        summary.summary_text = summary_text
    if key_points is not None:
        summary.key_points_json = json.dumps(key_points)
    if chunk_summaries is not None:
        summary.chunk_summaries_json = json.dumps(chunk_summaries)
    if token_usage is not None:
        summary.token_usage_json = json.dumps(token_usage)
    if error_message is not None:
        summary.error_message = error_message

    summary.updated_at = datetime.now(timezone.utc)
    db.flush()
    return summary


def get_latest_completed_summary(
    db: Session,
    transcript_id: int,
    *,
    content_hash: str | None = None,
    model_name: str | None = None,
    prompt_version: str | None = None,
) -> TranscriptSummary | None:
    stmt = select(TranscriptSummary).where(
        TranscriptSummary.transcript_id == transcript_id,
        TranscriptSummary.status == TranscriptSummaryStatus.COMPLETED,
    )
    if content_hash is not None:
        stmt = stmt.where(TranscriptSummary.content_hash == content_hash)
    if model_name is not None:
        stmt = stmt.where(TranscriptSummary.model_name == model_name)
    if prompt_version is not None:
        stmt = stmt.where(TranscriptSummary.prompt_version == prompt_version)
    return (
        db.execute(stmt.order_by(TranscriptSummary.summary_version.desc()))
        .scalars()
        .first()
    )


def get_resumable_in_progress_summary(
    db: Session,
    transcript_id: int,
    *,
    content_hash: str,
    model_name: str,
    prompt_version: str,
) -> TranscriptSummary | None:
    return (
        db.execute(
            select(TranscriptSummary)
            .where(
                TranscriptSummary.transcript_id == transcript_id,
                TranscriptSummary.content_hash == content_hash,
                TranscriptSummary.model_name == model_name,
                TranscriptSummary.prompt_version == prompt_version,
                TranscriptSummary.status == TranscriptSummaryStatus.IN_PROGRESS,
            )
            .order_by(TranscriptSummary.summary_version.desc())
        )
        .scalars()
        .first()
    )


def list_transcript_summaries(
    db: Session, transcript_id: int
) -> list[TranscriptSummary]:
    return list(
        db.execute(
            select(TranscriptSummary)
            .where(TranscriptSummary.transcript_id == transcript_id)
            .order_by(TranscriptSummary.summary_version.desc())
        )
        .scalars()
        .all()
    )


def create_transcript_processing_run(
    db: Session,
    transcript_id: int,
    *,
    content_hash: str,
    algorithm_version: str,
    config_snapshot: dict,
    force_reprocess: bool = False,
) -> TranscriptProcessingRun:
    transcript = get_transcript_by_id(db, transcript_id)
    if transcript is None:
        raise ValueError(f"Transcript '{transcript_id}' does not exist.")
    run = TranscriptProcessingRun(
        transcript_id=transcript_id,
        status=TranscriptProcessingStatus.PENDING,
        content_hash=content_hash,
        algorithm_version=algorithm_version,
        config_snapshot_json=json.dumps(config_snapshot, sort_keys=True),
        force_reprocess=bool(force_reprocess),
    )
    db.add(run)
    db.flush()
    return run


def update_transcript_processing_run(
    db: Session,
    run: TranscriptProcessingRun,
    *,
    status: TranscriptProcessingStatus | str | None = None,
    topic_count: int | None = None,
    topics_status: str | None = None,
    summary_status: str | None = None,
    warnings: list[str] | None = None,
    error_message: str | None = None,
) -> TranscriptProcessingRun:
    if topic_count is not None:
        if topic_count < 0:
            raise ValueError(f"topic_count must be non-negative, got {topic_count}.")
        run.topic_count = int(topic_count)
    if topics_status is not None:
        run.topics_status = topics_status
    if summary_status is not None:
        run.summary_status = summary_status
    if warnings is not None:
        run.warnings_json = json.dumps(warnings)
    if error_message is not None:
        run.error_message = error_message
    if status is not None:
        status_enum = (
            status
            if isinstance(status, TranscriptProcessingStatus)
            else TranscriptProcessingStatus(status)
        )
        run.status = status_enum
        if status_enum in (
            TranscriptProcessingStatus.COMPLETED,
            TranscriptProcessingStatus.PARTIAL,
            TranscriptProcessingStatus.FAILED,
        ):
            run.completed_at = datetime.now(timezone.utc)
    db.flush()
    return run


def get_transcript_processing_run(
    db: Session, run_id: int
) -> TranscriptProcessingRun | None:
    return db.get(TranscriptProcessingRun, run_id)


def get_latest_transcript_processing_run(
    db: Session, transcript_id: int
) -> TranscriptProcessingRun | None:
    return (
        db.execute(
            select(TranscriptProcessingRun)
            .where(TranscriptProcessingRun.transcript_id == transcript_id)
            .order_by(TranscriptProcessingRun.id.desc())
        )
        .scalars()
        .first()
    )


def get_latest_successful_processing_run(
    db: Session,
    transcript_id: int,
    *,
    content_hash: str | None = None,
    algorithm_version: str | None = None,
) -> TranscriptProcessingRun | None:
    stmt = select(TranscriptProcessingRun).where(
        TranscriptProcessingRun.transcript_id == transcript_id,
        TranscriptProcessingRun.status.in_(
            [
                TranscriptProcessingStatus.COMPLETED,
                TranscriptProcessingStatus.PARTIAL,
            ]
        ),
    )
    if content_hash is not None:
        stmt = stmt.where(TranscriptProcessingRun.content_hash == content_hash)
    if algorithm_version is not None:
        stmt = stmt.where(TranscriptProcessingRun.algorithm_version == algorithm_version)
    return (
        db.execute(stmt.order_by(TranscriptProcessingRun.id.desc()))
        .scalars()
        .first()
    )


def has_up_to_date_processing_run(
    db: Session,
    transcript_id: int,
    *,
    content_hash: str,
    algorithm_version: str,
    require_completed_summary: bool = False,
) -> bool:
    """Detect whether an unchanged transcript already completed Phase 3 cleanly."""
    run = get_latest_successful_processing_run(
        db,
        transcript_id,
        content_hash=content_hash,
        algorithm_version=algorithm_version,
    )
    if run is None:
        return False
    if require_completed_summary:
        return (
            run.status == TranscriptProcessingStatus.COMPLETED
            and run.summary_status == "completed"
        )
    return run.topics_status in ("completed", "insufficient_data")


