"""Data-access helpers for PodLens entities.

Thin wrappers around SQLAlchemy session operations, kept separate from
business logic (analysis_service) so persistence concerns don't leak into
the pipeline orchestration code.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import InvalidTranscriptSelectionError
from app.models.database_models import (
    AlignmentSource,
    AnalysisResult,
    AnalysisStatus,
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
    existing_rows = db.execute(
        select(Comment).where(Comment.video_id == video.id)
    ).scalars().all()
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
) -> CommentAnalysis:
    analysis = comment.analysis
    if analysis is None:
        analysis = CommentAnalysis(comment_id=comment.id)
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
    db.flush()
    return analysis


def create_analysis_result(db: Session, video: Video) -> AnalysisResult:
    result = AnalysisResult(video_id=video.id, status=AnalysisStatus.PENDING)
    db.add(result)
    db.flush()
    return result


def get_analysis_result(db: Session, analysis_id: int) -> AnalysisResult | None:
    return db.get(AnalysisResult, analysis_id)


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


def get_comments_for_video(db: Session, video_id: int) -> list[Comment]:
    return (
        db.execute(select(Comment).where(Comment.video_id == video_id))
        .scalars()
        .all()
    )


def get_analysis_history(db: Session) -> list[dict]:
    """Retrieve all analyzed videos along with their latest analysis status and comment count."""
    videos = db.execute(select(Video).order_by(Video.id.desc())).scalars().all()
    history: list[dict] = []

    for v in videos:
        # Latest completed or partial analysis, falling back to most recent
        latest = get_latest_completed_analysis(db, v.id)
        if latest is None:
            latest = (
                db.execute(
                    select(AnalysisResult)
                    .where(AnalysisResult.video_id == v.id)
                    .order_by(AnalysisResult.id.desc())
                )
                .scalars()
                .first()
            )

        comment_count = db.scalar(
            select(func.count(Comment.id)).where(Comment.video_id == v.id)
        ) or 0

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
                    CommentTranscriptMatch.comment_id.in_(comment_ids)
                )
            )
        if transcript_ids:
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
                delete(TranscriptSegment).where(
                    TranscriptSegment.transcript_id.in_(transcript_ids)
                )
            )
            db.execute(
                delete(PodcastTopic).where(PodcastTopic.transcript_id.in_(transcript_ids))
            )
            db.execute(delete(Transcript).where(Transcript.id.in_(transcript_ids)))

        db.flush()
        db.expire(video, ["transcripts", "transcript_preference"])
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


def resolve_selected_transcript(db: Session, video_id: int) -> Transcript | None:
    """Resolve the transcript to use for a video under Option C (manual override or latest).

    In manual mode, if the selected transcript is missing, belongs to another
    video, or is no longer AVAILABLE, raise InvalidTranscriptSelectionError
    instead of silently falling back to a different transcript.
    """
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

