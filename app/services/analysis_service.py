"""End-to-end analysis pipeline orchestration.

Runs stages in order, persisting progress after each stage so status can be
polled, and ensures the pipeline never reports COMPLETED if a required
model inference step failed. Partial results (e.g. LLM unavailable) are
reported as PARTIAL with clear warnings rather than silently omitted.
"""
from __future__ import annotations

import json
import logging

from sqlalchemy.orm import Session

from app.core.exceptions import (
    CommentsDisabledError,
    InvalidYouTubeUrlError,
    ModelInferenceError,
    ModelNotAvailableError,
    NotAPodcastError,
    VideoNotFoundError,
    YouTubeApiError,
    YouTubeApiNotConfiguredError,
)
from app.database import repository
from app.models.database_models import AnalysisResult, AnalysisStatus, Comment, SentimentLabel
from app.services.audience_insight_service import (
    AnalyzedCommentForInsights,
    generate_audience_insights,
)
from app.services.importance_service import RankableComment, rank_comments
from app.services.llm_service import LLMService
from app.services.preprocessing_service import preprocess_comments
from app.services.sentiment_service import SentimentService
from app.services.spam_review_service import CommentForSpamCheck, classify_comments
from app.services.spam_service import SpamService
from app.services import spam_rules
from app.services.youtube_service import YouTubeService
from app.utils.youtube_url import extract_video_id

logger = logging.getLogger(__name__)

# Shown to the user when the pipeline fails for a reason it does not recognise.
# Deliberately says nothing about the cause: see the catch-all in `run`.
UNEXPECTED_FAILURE_MESSAGE = (
    "Something went wrong while analyzing this video. Please try again."
)


class AnalysisPipeline:
    def __init__(
        self,
        youtube_service: YouTubeService,
        spam_service: SpamService,
        sentiment_service: SentimentService,
        llm_service: LLMService,
        spam_ai_review_enabled: bool = True,
    ):
        self._youtube = youtube_service
        self._spam = spam_service
        self._sentiment = sentiment_service
        self._llm = llm_service
        self._spam_ai_review_enabled = spam_ai_review_enabled

    def run(self, db: Session, analysis_id: int, url: str) -> None:
        analysis = repository.get_analysis_result(db, analysis_id)
        if analysis is None:
            logger.error("Analysis %s not found when starting pipeline", analysis_id)
            return

        warnings: list[str] = []
        try:
            video_id = extract_video_id(url)

            repository.update_analysis_status(
                db, analysis, AnalysisStatus.COLLECTING, current_stage="collecting"
            )
            db.commit()

            # 1. Check whether the video already exists in SQLite
            existing_video = repository.get_video_by_video_id(db, video_id)
            previous_analysis = (
                repository.get_latest_completed_analysis(db, existing_video.id)
                if existing_video
                else None
            )

            # 2. Fetch video metadata and comments from YouTube
            collection = self._youtube.collect(video_id)

            # Defense-in-depth: reject obvious non-podcast videos before persisting
            from app.services.podcast_classifier import (
                PODCAST_REJECTED_MESSAGE,
                _rule_based_classify,
            )

            if _rule_based_classify(collection.metadata).label == "NOT_PODCAST":
                raise NotAPodcastError(PODCAST_REJECTED_MESSAGE)
            if collection.truncated:
                limit_val = getattr(self._youtube, "_max_comments", 200)
                warnings.append(
                    f"Limited synchronization: checked the most recent {len(collection.comments)} "
                    f"comments up to the configured limit ({limit_val}). "
                    "Additional comments may exist on YouTube."
                )

            video = repository.get_or_create_video(db, collection.metadata, url)
            analysis.video_id = video.id
            if analysis.user_id is not None:
                repository.link_user_video(db, analysis.user_id, video.id)
            db.commit()

            repository.update_analysis_status(
                db, analysis, AnalysisStatus.PREPROCESSING, current_stage="preprocessing"
            )
            db.commit()

            preprocessing = preprocess_comments(collection.comments)
            if preprocessing.invalid_removed or preprocessing.duplicates_removed:
                warnings.append(
                    f"Removed {preprocessing.invalid_removed} invalid/empty and "
                    f"{preprocessing.duplicates_removed} duplicate comments during preprocessing."
                )

            # 3. Categorize and synchronize comments
            all_persisted, new_comments, edited_comments = repository.sync_comments(
                db, video, [(pc.source, pc.processed_text) for pc in preprocessing.valid]
            )
            # Capture plain Python identifiers/text before committing so later status
            # commits never trigger per-comment lazy SELECTs (even when expire_on_commit=True).
            video_pk = int(video.id)
            video_title = video.title
            video_channel_id = video.channel_id
            new_count = len(new_comments)
            edited_count = len(edited_comments)
            new_comment_ids = {int(c.id) for c in new_comments}
            edited_comment_ids = {int(c.id) for c in edited_comments}

            needing_items: list[CommentForSpamCheck] = []
            seen_needing_ids: set[int] = set()
            # Comments picked up only because an older build decided them: their
            # text has not changed, so a saved sentiment is still valid. It is
            # captured here, before the spam step rewrites the analysis row.
            saved_sentiment: dict[int, tuple[str | None, float | None, str | None]] = {}
            for c in all_persisted:
                cid = int(c.id)
                if cid in seen_needing_ids:
                    continue
                changed = cid in new_comment_ids or cid in edited_comment_ids
                # `c.analysis` is only touched for comments that are not new or
                # edited: for a fresh video that relationship is unloaded, and
                # reading it per comment would fire one SELECT each.
                if changed:
                    needs_check = True
                    stored = None
                else:
                    stored = c.analysis
                    needs_check = (
                        stored is None
                        or stored.is_spam is None
                        # Decided by an older build: correct it once, then leave it.
                        or stored.spam_model_version != spam_rules.SPAM_DECISION_VERSION
                    )

                if needs_check:
                    needing_items.append(
                        CommentForSpamCheck(
                            comment_id=cid,
                            original_text=c.original_text,
                            processed_text=c.processed_text,
                            author_channel_id=c.author_channel_id,
                        )
                    )
                    seen_needing_ids.add(cid)
                    if stored is not None and stored.sentiment_label:
                        saved_sentiment[cid] = (
                            stored.sentiment_label.value,
                            stored.sentiment_confidence,
                            stored.sentiment_model_version,
                        )

            db.commit()

            all_video_comments = repository.get_comments_for_video(db, video_pk)
            total_collected = len(all_video_comments)

            if not all_video_comments:
                repository.finalize_analysis_result(
                    db,
                    analysis,
                    status=AnalysisStatus.PARTIAL,
                    total_comments_collected=0,
                    total_comments_analyzed=0,
                    spam_count=0,
                    spam_percentage=0.0,
                    positive_count=0,
                    negative_count=0,
                    neutral_count=0,
                    important_comment_ids=[],
                    audience_summary=None,
                    discussion_themes=[],
                    future_topics=[],
                    insights_status="unavailable",
                    insights_error="No valid comments to analyze.",
                    warnings=warnings + ["No valid comments remained after preprocessing."],
                )
                db.commit()
                return

            # 4. Check if NO new or edited comments were detected:
            if len(needing_items) == 0 and previous_analysis is not None:
                needs_insights = (
                    self._llm.is_configured()
                    and (
                        previous_analysis.insights_status != "available"
                        or not previous_analysis.audience_summary
                    )
                )

                if not needs_insights:
                    logger.info(
                        "No new or edited comments detected for video %s. Reusing previous analysis %s.",
                        video_id,
                        previous_analysis.id,
                    )
                    prev_warnings = (
                        json.loads(previous_analysis.warnings) if previous_analysis.warnings else []
                    )
                    combined_warnings = list(
                        dict.fromkeys(
                            warnings
                            + prev_warnings
                            + ["No new or edited comments detected; reused saved analysis."]
                        )
                    )
                    prev_important_ids = (
                        json.loads(previous_analysis.important_comment_ids)
                        if previous_analysis.important_comment_ids
                        else []
                    )
                    prev_themes = (
                        json.loads(previous_analysis.discussion_themes)
                        if previous_analysis.discussion_themes
                        else []
                    )
                    prev_topics = (
                        json.loads(previous_analysis.future_topics)
                        if previous_analysis.future_topics
                        else []
                    )

                    repository.finalize_analysis_result(
                        db,
                        analysis,
                        status=previous_analysis.status,
                        total_comments_collected=total_collected,
                        total_comments_analyzed=previous_analysis.total_comments_analyzed,
                        spam_count=previous_analysis.spam_count,
                        spam_percentage=previous_analysis.spam_percentage,
                        positive_count=previous_analysis.positive_count,
                        negative_count=previous_analysis.negative_count,
                        neutral_count=previous_analysis.neutral_count,
                        important_comment_ids=prev_important_ids,
                        audience_summary=previous_analysis.audience_summary,
                        discussion_themes=prev_themes,
                        future_topics=prev_topics,
                        insights_status=previous_analysis.insights_status or "unavailable",
                        insights_error=previous_analysis.insights_error,
                        warnings=combined_warnings,
                    )
                    db.commit()
                    return

                # If previous run missed LLM insights (e.g. key was not set) but LLM is now configured,
                # generate insights directly without re-running ML models
                logger.info(
                    "Generating missing LLM insights for video %s without re-running ML models.",
                    video_id,
                )
                all_non_spam = [
                    c
                    for c in all_video_comments
                    if c.analysis
                    and c.analysis.is_spam is False
                    and not spam_rules.is_other_language(c.analysis)
                ]
                insight_input = [
                    AnalyzedCommentForInsights(
                        text=comment.original_text,
                        like_count=comment.like_count,
                        sentiment=(
                            comment.analysis.sentiment_label.value
                            if comment.analysis and comment.analysis.sentiment_label
                            else None
                        ),
                        is_spam=False,
                        is_important=comment.analysis.is_important if comment.analysis else False,
                    )
                    for comment in all_non_spam
                ]
                prev_pos = previous_analysis.positive_count
                prev_neg = previous_analysis.negative_count
                prev_neu = previous_analysis.neutral_count
                prev_total_analyzed = previous_analysis.total_comments_analyzed
                prev_spam_count = previous_analysis.spam_count
                prev_spam_pct = previous_analysis.spam_percentage
                prev_important_ids = (
                    json.loads(previous_analysis.important_comment_ids)
                    if previous_analysis.important_comment_ids
                    else []
                )

                repository.update_analysis_status(
                    db, analysis, AnalysisStatus.GENERATING_INSIGHTS, current_stage="generating_insights"
                )
                db.commit()

                outcome = generate_audience_insights(
                    self._llm,
                    video_title,
                    insight_input,
                    {
                        "positive": prev_pos,
                        "negative": prev_neg,
                        "neutral": prev_neu,
                    },
                )

                if outcome.status == "failed":
                    warnings.append(f"Audience insight generation failed: {outcome.error}")
                elif outcome.status == "unavailable":
                    warnings.append(f"Audience insights unavailable: {outcome.error}")

                final_status = (
                    AnalysisStatus.COMPLETED if outcome.status == "available" else AnalysisStatus.PARTIAL
                )

                repository.finalize_analysis_result(
                    db,
                    analysis,
                    status=final_status,
                    total_comments_collected=total_collected,
                    total_comments_analyzed=prev_total_analyzed,
                    spam_count=prev_spam_count,
                    spam_percentage=prev_spam_pct,
                    positive_count=prev_pos,
                    negative_count=prev_neg,
                    neutral_count=prev_neu,
                    important_comment_ids=prev_important_ids,
                    audience_summary=outcome.insights.audience_summary if outcome.insights else None,
                    discussion_themes=outcome.insights.discussion_themes if outcome.insights else [],
                    future_topics=outcome.insights.future_topics if outcome.insights else [],
                    insights_status=outcome.status,
                    insights_error=outcome.error,
                    warnings=warnings + ["Generated audience insights using configured LLM."],
                )
                db.commit()
                return

            # 5. New or edited comments detected: Run incremental ML inference
            # --- Spam detection (ONLY on needing_items) ---
            repository.update_analysis_status(
                db, analysis, AnalysisStatus.SPAM_DETECTION, current_stage="spam_detection"
            )
            db.commit()

            spam_failed = False
            non_spam_items: list[tuple[int, str, bool | None, float | None, str | None]] = []
            if needing_items:
                try:
                    check = classify_comments(
                        needing_items,
                        video_channel_id=video_channel_id,
                        spam_service=self._spam,
                        llm_service=self._llm,
                        ai_enabled=self._spam_ai_review_enabled,
                    )
                    outcomes = check.outcomes
                    spam_version = check.version
                    for w in check.warnings:
                        if w not in warnings:
                            warnings.append(w)
                except (ModelNotAvailableError, ModelInferenceError) as exc:
                    logger.warning("Spam detection unavailable: %s", exc)
                    warnings.append(f"Spam detection unavailable: {exc}")
                    outcomes = [None] * len(needing_items)
                    spam_version = None
                    spam_failed = True

                needing_by_id = {
                    int(c.id): c
                    for c in repository.get_comments_by_ids_for_analysis(
                        db, [item.comment_id for item in needing_items]
                    )
                }
                for item, outcome in zip(needing_items, outcomes):
                    cid = item.comment_id
                    comment = needing_by_id[cid]
                    other_language = outcome is not None and outcome.is_other_language
                    spam_now = outcome is not None and outcome.is_spam
                    # An other-language comment is never spam and never gets a
                    # sentiment, so the sentiment version column records why. A
                    # comment that is still normal with unchanged text keeps the
                    # sentiment already stored for it.
                    if other_language or spam_now:
                        kept_label, kept_conf, kept_version = (
                            None,
                            None,
                            spam_rules.OTHER_LANGUAGE_MARKER if other_language else None,
                        )
                    else:
                        kept_label, kept_conf, kept_version = saved_sentiment.get(
                            cid, (None, None, None)
                        )
                    repository.save_comment_analysis(
                        db,
                        comment,
                        is_spam=outcome.is_spam if outcome else None,
                        spam_confidence=outcome.stored_confidence if outcome else None,
                        spam_model_version=spam_version,
                        sentiment_label=kept_label,
                        sentiment_confidence=kept_conf,
                        sentiment_model_version=kept_version,
                        importance_score=None,
                        is_important=False,
                        flush=False,
                    )
                    if other_language:
                        continue
                    if outcome is None or not outcome.is_spam:
                        non_spam_items.append(
                            (
                                cid,
                                item.processed_text,
                                outcome.is_spam if outcome else None,
                                outcome.stored_confidence if outcome else None,
                                spam_version,
                            )
                        )
                db.flush()
                db.commit()

            # --- Sentiment analysis (ONLY on non_spam_items) ---
            repository.update_analysis_status(
                db, analysis, AnalysisStatus.SENTIMENT_ANALYSIS, current_stage="sentiment_analysis"
            )
            db.commit()

            sentiment_results: dict[int, tuple[str, float | None]] = {}
            if non_spam_items:
                non_spam_by_id = {
                    int(c.id): c
                    for c in repository.get_comments_by_ids_for_analysis(
                        db, [cid for cid, _, _, _, _ in non_spam_items]
                    )
                }
                # A comment re-checked only because an older build decided its spam
                # state keeps the sentiment already stored for it: the text has not
                # changed, so re-running the model would spend time to get the same
                # answer (and would overwrite a good answer if the model were down).
                keep_saved_sentiment = {
                    cid for cid, _, _, _, _ in non_spam_items if cid in saved_sentiment
                }
                to_score = [
                    (cid, txt)
                    for cid, txt, _, _, _ in non_spam_items
                    if cid not in keep_saved_sentiment
                ]
                if to_score:
                    try:
                        sentiment_preds = self._sentiment.classify_batch(
                            [txt for _, txt in to_score]
                        )
                        for (cid, _), pred in zip(to_score, sentiment_preds):
                            sentiment_results[cid] = (pred.label, pred.confidence)
                    except (ModelNotAvailableError, ModelInferenceError) as exc:
                        logger.warning("Sentiment analysis unavailable: %s", exc)
                        warnings.append(f"Sentiment analysis unavailable: {exc}")

                for cid, _, is_spam, spam_conf, spam_ver in non_spam_items:
                    comment = non_spam_by_id[cid]
                    if cid in keep_saved_sentiment:
                        label, confidence, stored_version = saved_sentiment[cid]
                        sentiment_version = stored_version or "roberta"
                    else:
                        label, confidence = sentiment_results.get(cid, (None, None))
                        sentiment_version = "roberta" if label else None
                    repository.save_comment_analysis(
                        db,
                        comment,
                        is_spam=is_spam,
                        spam_confidence=spam_conf,
                        spam_model_version=spam_ver,
                        sentiment_label=label,
                        sentiment_confidence=confidence,
                        sentiment_model_version=sentiment_version,
                        importance_score=None,
                        is_important=False,
                        flush=False,
                    )
                db.flush()
                db.commit()

            # 6. Recalculate aggregate stats across ALL stored comments for this video
            all_video_comments = repository.get_comments_for_video(db, video_pk)
            total_collected = len(all_video_comments)

            spam_count = sum(1 for c in all_video_comments if c.analysis and c.analysis.is_spam)
            spam_percentage = (
                round(100 * spam_count / total_collected, 1) if total_collected else 0.0
            )

            # Other-language comments are not spam, but they carry no English
            # sentiment and belong in no summary, ranking or alignment either.
            all_non_spam = [
                c for c in all_video_comments
                if c.analysis
                and c.analysis.is_spam is False
                and not spam_rules.is_other_language(c.analysis)
            ]

            positive_count = sum(
                1 for c in all_non_spam
                if c.analysis and c.analysis.sentiment_label == SentimentLabel.POSITIVE
            )
            negative_count = sum(
                1 for c in all_non_spam
                if c.analysis and c.analysis.sentiment_label == SentimentLabel.NEGATIVE
            )
            neutral_count = sum(
                1 for c in all_non_spam
                if c.analysis and c.analysis.sentiment_label == SentimentLabel.NEUTRAL
            )
            total_analyzed = positive_count + negative_count + neutral_count

            # 7. Re-rank important comments across all non-spam comments
            rankable = [
                RankableComment(
                    comment_id=c.id,
                    text=c.original_text,
                    like_count=c.like_count,
                    reply_count=c.reply_count,
                )
                for c in all_non_spam
            ]
            importance_scores = rank_comments(rankable)
            importance_by_id = {s.comment_id: s for s in importance_scores}

            for comment in all_non_spam:
                score_info = importance_by_id.get(comment.id)
                if comment.analysis:
                    comment.analysis.importance_score = score_info.score if score_info else None
                    comment.analysis.is_important = score_info.is_important if score_info else False

            important_ids = [s.comment_id for s in importance_scores if s.is_important]

            # Build LLM insight input BEFORE committing so no lazy SELECTs fire after commit.
            insight_input = []
            for comment in all_non_spam:
                sentiment_val = (
                    comment.analysis.sentiment_label.value
                    if comment.analysis and comment.analysis.sentiment_label
                    else None
                )
                insight_input.append(
                    AnalyzedCommentForInsights(
                        text=comment.original_text,
                        like_count=comment.like_count,
                        sentiment=sentiment_val,
                        is_spam=False,
                        is_important=comment.analysis.is_important if comment.analysis else False,
                    )
                )

            # 8. Regenerate LLM audience insights for updated non-spam comment set
            repository.update_analysis_status(
                db, analysis, AnalysisStatus.GENERATING_INSIGHTS, current_stage="generating_insights"
            )
            db.commit()

            outcome = generate_audience_insights(
                self._llm,
                video_title,
                insight_input,
                {"positive": positive_count, "negative": negative_count, "neutral": neutral_count},
            )

            if outcome.status == "failed":
                warnings.append(f"Audience insight generation failed: {outcome.error}")
            elif outcome.status == "unavailable":
                warnings.append(f"Audience insights unavailable: {outcome.error}")

            if spam_failed or (not sentiment_results and non_spam_items):
                final_status = AnalysisStatus.PARTIAL
            elif outcome.status != "available":
                final_status = AnalysisStatus.PARTIAL
            else:
                final_status = AnalysisStatus.COMPLETED

            if new_count or edited_count:
                warnings.append(
                    f"Incremental update complete: processed {new_count} new and {edited_count} edited comments."
                )

            repository.finalize_analysis_result(
                db,
                analysis,
                status=final_status,
                total_comments_collected=total_collected,
                total_comments_analyzed=total_analyzed,
                spam_count=spam_count,
                spam_percentage=spam_percentage,
                positive_count=positive_count,
                negative_count=negative_count,
                neutral_count=neutral_count,
                important_comment_ids=important_ids,
                audience_summary=outcome.insights.audience_summary if outcome.insights else None,
                discussion_themes=outcome.insights.discussion_themes if outcome.insights else [],
                future_topics=outcome.insights.future_topics if outcome.insights else [],
                insights_status=outcome.status,
                insights_error=outcome.error,
                warnings=warnings,
            )
            db.commit()

        except (
            InvalidYouTubeUrlError,
            NotAPodcastError,
            YouTubeApiNotConfiguredError,
            YouTubeApiError,
            VideoNotFoundError,
            CommentsDisabledError,
        ) as exc:
            logger.warning("Analysis %s failed at collection stage: %s", analysis_id, exc)
            repository.update_analysis_status(
                db, analysis, AnalysisStatus.FAILED, current_stage="collecting", error_message=str(exc)
            )
            db.commit()
        except Exception:
            # Catch-all: the cause is unknown, so its text is unknown too. A
            # dropped database connection carries the SQL statement and the
            # server's connection string, and a failed network call carries the
            # request URL -- which for the YouTube Data API ends in
            # ?key=<YOUTUBE_API_KEY>. Since error_message is handed straight to
            # the browser by GET /api/analysis/{id}/status, none of it may go in
            # there; logger.exception keeps the full detail server-side.
            logger.exception("Analysis %s failed unexpectedly", analysis_id)
            # A statement that failed leaves the session refusing every further
            # one, so without this the FAILED status could not be saved and the
            # analysis would stay stuck in its last stage. A no-op when the
            # session is clean; nothing worth keeping is pending by this point.
            db.rollback()
            repository.update_analysis_status(
                db, analysis, AnalysisStatus.FAILED, error_message=UNEXPECTED_FAILURE_MESSAGE
            )
            db.commit()
