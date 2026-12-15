"""Abstract inference contracts for the two externally-trained ML models.

The rest of the application (spam_service, sentiment_service) depends only
on these interfaces, never on transformers/torch directly. This keeps model
loading swappable and makes the services trivially unit-testable with mock
implementations.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ClassificationPrediction:
    """A single model prediction for one input text."""

    label: str
    confidence: float | None
    raw_label_id: int | None = None


class TextClassifier(ABC):
    """Common contract for batch text classification models."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return True if the model is loaded and able to run inference."""

    @abstractmethod
    def predict_batch(self, texts: list[str]) -> list[ClassificationPrediction]:
        """Run inference on a batch of texts, returning one prediction per input.

        Must raise ModelNotAvailableError if the model is not loaded, or
        ModelInferenceError if inference fails partway through.
        """


class SpamClassifier(TextClassifier):
    """Contract for the fine-tuned BERT-tiny spam/not-spam classifier."""


class SentimentClassifier(TextClassifier):
    """Contract for the fine-tuned RoBERTa positive/negative/neutral classifier."""
