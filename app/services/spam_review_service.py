"""Decides the final spam label: free rules, then the model, then the AI.

The local classifier's "spam" is only a suspicion. This module turns it into a
decision:

1. a free rule settles the comment, or
2. the comment is suspected by the model, or carries a clear spam sign, a
   possible hidden advert, or Latin text that is probably not English — then the
   AI gives a second opinion, or
3. nothing applies and the comment is normal.

If the AI is switched off, not configured, or fails, only comments that the
model suspects *and* that carry a clear spam sign are marked spam. Everything
else stays normal, so a real comment is never lost to an outage.

The AI call is made here with no database session held open, and comments are
passed as quoted data rather than as prompt text.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from app.core.exceptions import LLMNotConfiguredError, LLMRequestError, ModelInferenceError
from app.services import spam_rules

logger = logging.getLogger(__name__)

#: Comments per AI request, and the per-comment text budget.
AI_BATCH_SIZE = 25
AI_MAX_CHARS_PER_COMMENT = 500

#: Deliberately names no provider, model or key.
AI_UNAVAILABLE_WARNING = (
    "The spam second opinion was unavailable for this run, so only comments with a "
    "clear spam sign were marked as spam. The rest were kept and analysed."
)

#: Which step produced the label. Used to decide whether a model percentage may
#: be shown next to it.
BY_RULE = "rule"
BY_MODEL = "model"
BY_AI = "ai"
BY_FALLBACK = "fallback"


@dataclass
class CommentForSpamCheck:
    comment_id: int
    original_text: str
    processed_text: str
    author_channel_id: str | None


@dataclass
class SpamOutcome:
    comment_id: int
    label: str  # spam_rules.NORMAL | SPAM | OTHER_LANGUAGE
    decided_by: str
    model_confidence: float | None = None

    @property
    def is_spam(self) -> bool:
        return self.label == spam_rules.SPAM

    @property
    def is_other_language(self) -> bool:
        return self.label == spam_rules.OTHER_LANGUAGE

    @property
    def stored_confidence(self) -> float | None:
        """A percentage is only stored when the model alone decided.

        Showing the classifier's own number next to a label a rule or the AI
        chose would contradict it, so in those cases nothing is stored.
        """
        return self.model_confidence if self.decided_by == BY_MODEL else None


@dataclass
class SpamCheckResult:
    outcomes: list[SpamOutcome]
    warnings: list[str]
    #: A second opinion was wanted but the call failed. Only this marks the saved
    #: rows for another look; the AI being switched off is a settled state, not a
    #: failure, so those rows are not re-checked on every run.
    ai_failed: bool = False
    #: The AI step was skipped because it is switched off or has no key.
    ai_skipped: bool = False

    @property
    def version(self) -> str:
        return (
            spam_rules.SPAM_DECISION_VERSION_DEGRADED
            if self.ai_failed
            else spam_rules.SPAM_DECISION_VERSION
        )


def _batches(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def classify_comments(
    comments: list[CommentForSpamCheck],
    *,
    video_channel_id: str | None,
    spam_service,
    llm_service,
    ai_enabled: bool = True,
) -> SpamCheckResult:
    """Return one outcome per comment, in the order they were given.

    Raises whatever ``spam_service`` raises when the local model cannot run —
    the caller already degrades that case to "spam state unknown".
    """
    if not comments:
        return SpamCheckResult(outcomes=[], warnings=[])

    # --- 1. Free rules -----------------------------------------------------
    decisions: dict[int, SpamOutcome] = {}
    undecided: list[CommentForSpamCheck] = []
    for c in comments:
        rule = spam_rules.rule_decision(
            original_text=c.original_text,
            processed_text=c.processed_text,
            author_channel_id=c.author_channel_id,
            video_channel_id=video_channel_id,
        )
        if rule is None:
            undecided.append(c)
        else:
            decisions[c.comment_id] = SpamOutcome(c.comment_id, rule, BY_RULE)

    # --- 2. Local model: a suspicion only ----------------------------------
    suspicion: dict[int, tuple[bool, float | None]] = {}
    if undecided:
        predictions = spam_service.classify_batch([c.processed_text for c in undecided])
        if len(predictions) != len(undecided):
            # Never pair a comment with another comment's prediction.
            raise ModelInferenceError(
                f"Spam model returned {len(predictions)} predictions for "
                f"{len(undecided)} comments."
            )
        for c, pred in zip(undecided, predictions):
            suspicion[c.comment_id] = (pred.is_spam, pred.confidence)

    # --- 3. Who gets a second opinion --------------------------------------
    candidates = [
        c
        for c in undecided
        if spam_rules.needs_ai_review(
            model_suspects=suspicion[c.comment_id][0],
            original_text=c.original_text,
            processed_text=c.processed_text,
        )
    ]

    warnings: list[str] = []
    ai_failed = False
    ai_skipped = False
    verdicts: dict[str, str] = {}

    ai_available = (
        ai_enabled and llm_service is not None and llm_service.is_configured()
    )

    if candidates and not ai_available:
        ai_skipped = True
    elif candidates:
        for batch in _batches(candidates, AI_BATCH_SIZE):
            payload = [
                {"id": str(c.comment_id), "text": (c.original_text or "")[:AI_MAX_CHARS_PER_COMMENT]}
                for c in batch
            ]
            try:
                verdicts.update(llm_service.review_spam_batch(payload))
            except (LLMNotConfiguredError, LLMRequestError) as exc:
                # The message can carry a provider or model name, so it is
                # logged and never surfaced to the reader.
                logger.warning("Spam second opinion failed: %s", exc)
                ai_failed = True
                verdicts = {}
                break
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Spam second opinion failed unexpectedly: %s", exc)
                ai_failed = True
                verdicts = {}
                break

    if ai_failed or ai_skipped:
        warnings.append(AI_UNAVAILABLE_WARNING)

    # --- 4. Settle every remaining comment ---------------------------------
    candidate_ids = {c.comment_id for c in candidates}
    for c in undecided:
        model_suspects, confidence = suspicion[c.comment_id]

        if c.comment_id not in candidate_ids:
            decisions[c.comment_id] = SpamOutcome(
                c.comment_id, spam_rules.NORMAL, BY_MODEL, model_confidence=confidence
            )
            continue

        answer = verdicts.get(str(c.comment_id))
        if answer in spam_rules.VALID_LABELS:
            decisions[c.comment_id] = SpamOutcome(c.comment_id, answer, BY_AI)
            continue

        # Missing, unknown or invalid answer, or no AI at all: only a suspected
        # comment with a clear spam sign is spam. In doubt it stays normal.
        fallback = (
            spam_rules.SPAM
            if (model_suspects and spam_rules.has_spam_signal(c.original_text))
            else spam_rules.NORMAL
        )
        decisions[c.comment_id] = SpamOutcome(c.comment_id, fallback, BY_FALLBACK)

    return SpamCheckResult(
        outcomes=[decisions[c.comment_id] for c in comments],
        warnings=warnings,
        ai_failed=ai_failed,
        ai_skipped=ai_skipped,
    )
