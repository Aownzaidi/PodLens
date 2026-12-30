"""Builds dashboard and report data from persisted analysis results.

Both the dashboard endpoint and the report endpoint call into this module so
they always reflect the same underlying stored results (per spec: report
and dashboard must stay consistent).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.exceptions import AnalysisNotFoundError
from app.database import repository
from app.models.database_models import AnalysisResult, Comment, Video
from app.services import spam_rules


@dataclass
class CommentView:
    id: int
    original_text: str
    author_display_name: str | None
    like_count: int
    published_at: object
    is_spam: bool | None
    is_other_language: bool
    spam_confidence: float | None
    sentiment_label: str | None
    sentiment_confidence: float | None
    is_important: bool
    importance_score: float | None


@dataclass
class AnalysisView:
    analysis: AnalysisResult
    video: Video
    comments: list[Comment]
    important_comments: list[CommentView]
    warnings: list[str]
    discussion_themes: list[str]
    future_topics: list[str]
    #: Comments written in another language: not spam, and not part of the
    #: analysed set. Counted on demand, so no stored column was needed.
    other_language_count: int = 0
    #: Comments the "Not spam" filter lists: kept, and not another language.
    #: Counted through the filter itself so the pill matches its own list.
    not_spam_count: int = 0


def comment_to_view(comment: Comment) -> CommentView:
    analysis = comment.analysis
    return CommentView(
        id=comment.id,
        original_text=comment.original_text,
        author_display_name=comment.author_display_name,
        like_count=comment.like_count,
        published_at=comment.published_at,
        is_spam=analysis.is_spam if analysis else None,
        is_other_language=spam_rules.is_other_language(analysis),
        spam_confidence=analysis.spam_confidence if analysis else None,
        sentiment_label=(analysis.sentiment_label.value if analysis and analysis.sentiment_label else None),
        sentiment_confidence=analysis.sentiment_confidence if analysis else None,
        is_important=analysis.is_important if analysis else False,
        importance_score=analysis.importance_score if analysis else None,
    )


def load_analysis_view(
    db: Session,
    analysis_id: int,
    *,
    analysis: AnalysisResult | None = None,
    comment_counts: tuple[int, int] | None = None,
) -> AnalysisView:
    """Load an analysis with just the comments the dashboard and report render.

    ``analysis`` lets a caller that has already loaded and access-checked the row
    pass it in, so one request does not SELECT ``analysis_results`` twice.

    Only the important comments are fetched, by id. The dashboard and report show
    nothing else, and the comments table pages straight from SQL via
    ``repository.get_comments_page``, so pulling every comment for the video here
    was transferring the whole comment set to serve a handful of rows.

    ``AnalysisView.comments`` therefore holds only those important comments. It is
    no longer a full set to filter in memory -- ``filter_comments`` stays available
    for callers that load their own list.

    ``comment_counts`` is ``(other_language_count, not_spam_count)`` already read
    by the caller's own analysis query, as the dashboard and the report do. Given
    it, this issues no count query at all. Without it the two counts are read here
    with one COUNT each, so a caller that needs no counts is unaffected either way.
    """
    if analysis is None:
        analysis = repository.get_analysis_result(db, analysis_id)
    if analysis is None:
        raise AnalysisNotFoundError(f"Analysis '{analysis_id}' was not found.")

    video = analysis.video

    important_ids = set(json.loads(analysis.important_comment_ids) if analysis.important_comment_ids else [])
    comments = (
        repository.get_comments_by_ids_for_analysis(db, sorted(important_ids))
        if important_ids
        else []
    )
    important_comments = [
        comment_to_view(c) for c in comments if c.id in important_ids
    ]
    # Keep the dashboard's important-comment ordering stable: highest importance first.
    important_comments.sort(key=lambda c: (c.importance_score or 0), reverse=True)

    warnings = json.loads(analysis.warnings) if analysis.warnings else []
    discussion_themes = json.loads(analysis.discussion_themes) if analysis.discussion_themes else []
    future_topics = json.loads(analysis.future_topics) if analysis.future_topics else []

    if comment_counts is None:
        other_language_count = repository.count_other_language_comments(db, video.id)
        not_spam_count = repository.count_not_spam_comments(db, video.id)
    else:
        other_language_count, not_spam_count = comment_counts

    return AnalysisView(
        analysis=analysis,
        video=video,
        comments=comments,
        important_comments=important_comments,
        warnings=warnings,
        discussion_themes=discussion_themes,
        future_topics=future_topics,
        other_language_count=other_language_count,
        not_spam_count=not_spam_count,
    )


def filter_comments(
    comments: list[Comment],
    spam_filter: str | None = None,
    sentiment_filter: str | None = None,
    search: str | None = None,
) -> list[Comment]:
    """Apply dashboard/comments-table filters against real stored analysis data.

    spam_filter: "spam" | "not_spam" | "other_language" | None
    sentiment_filter: "positive" | "negative" | "neutral" | None
    Sentiment filtering only ever matches comments that were actually
    analyzed for sentiment (non-spam, successfully classified) - spam
    comments never get a sentiment label by construction.

    An other-language comment is never spam, but it is not part of the analysed
    set either, so "not_spam" excludes it and it has its own filter value.
    """
    result = comments

    if spam_filter == "spam":
        result = [c for c in result if c.analysis and c.analysis.is_spam is True]
    elif spam_filter == "not_spam":
        result = [
            c
            for c in result
            if c.analysis
            and c.analysis.is_spam is False
            and not spam_rules.is_other_language(c.analysis)
        ]
    elif spam_filter == "other_language":
        result = [c for c in result if spam_rules.is_other_language(c.analysis)]

    if sentiment_filter in {"positive", "negative", "neutral"}:
        result = [
            c
            for c in result
            if c.analysis
            and c.analysis.sentiment_label
            and c.analysis.sentiment_label.value == sentiment_filter
        ]

    if search:
        needle = search.strip().lower()
        if needle:
            result = [c for c in result if needle in c.original_text.lower()]

    return result
