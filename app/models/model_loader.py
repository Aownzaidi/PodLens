"""Hugging Face model loading for the spam (BERT-tiny) and sentiment (RoBERTa)
classifiers.

This module contains the shared, generic loading/inference machinery. It
deliberately does NOT hardcode label order, label count, or thresholds -
those come from the model artifacts' own config.json (id2label) or, if that
is missing/ambiguous, from an explicit label map supplied via environment
variables. If neither is available, loading fails loudly rather than
guessing.

Nothing here trains or fine-tunes a model. It only loads already-trained
artifacts that will be supplied later and runs inference.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from threading import Lock

from app.core.exceptions import ModelInferenceError, ModelNotAvailableError
from app.models.model_interfaces import ClassificationPrediction, TextClassifier

logger = logging.getLogger(__name__)

# Files that must exist in a directory for it to even be considered a
# candidate Hugging Face model directory. Weight files vary by format
# (pytorch_model.bin, model.safetensors, etc.) so those are checked separately.
_REQUIRED_CONFIG_FILES = ("config.json",)
_WEIGHT_FILE_CANDIDATES = (
    "pytorch_model.bin",
    "model.safetensors",
    "tf_model.h5",
)


def _resolve_device(force_cpu: bool) -> str:
    if force_cpu:
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def validate_model_directory(model_dir: str) -> None:
    """Raise ModelNotAvailableError if the directory does not look like a
    usable Hugging Face model directory."""
    path = Path(model_dir)
    if not path.exists() or not path.is_dir():
        raise ModelNotAvailableError(
            f"Model directory '{model_dir}' does not exist. Place the trained "
            "model artifacts there (see model_artifacts/*/README.md)."
        )

    missing_config = [f for f in _REQUIRED_CONFIG_FILES if not (path / f).exists()]
    if missing_config:
        raise ModelNotAvailableError(
            f"Model directory '{model_dir}' is missing required file(s): "
            f"{', '.join(missing_config)}. This does not look like a valid "
            "Hugging Face model directory."
        )

    has_weights = any((path / f).exists() for f in _WEIGHT_FILE_CANDIDATES)
    if not has_weights:
        raise ModelNotAvailableError(
            f"Model directory '{model_dir}' has a config.json but no recognized "
            f"weight file ({', '.join(_WEIGHT_FILE_CANDIDATES)}). The trained "
            "model artifacts appear incomplete."
        )


def resolve_label_map(id2label_from_config: dict | None, explicit_label_map: dict | None) -> dict[int, str]:
    """Determine the final {label_id: label_name} mapping.

    Priority: explicit_label_map (from env, if provided) overrides the
    config's id2label, since the user may need to correct an ambiguous or
    placeholder mapping (e.g. "LABEL_0", "LABEL_1"). If neither source gives
    usable names, raise rather than guessing.
    """
    if explicit_label_map:
        return {int(k): v for k, v in explicit_label_map.items()}

    if id2label_from_config:
        candidate = {int(k): v for k, v in id2label_from_config.items()}
        placeholder_like = all(
            str(v).upper().startswith("LABEL_") for v in candidate.values()
        )
        if not placeholder_like:
            return candidate
        logger.warning(
            "Model config.json id2label looks like placeholder labels (%s). "
            "Set an explicit label map via environment variable if this is incorrect.",
            candidate,
        )
        return candidate

    raise ModelNotAvailableError(
        "Could not determine label mapping from model config.json and no "
        "explicit label map was configured. Set SPAM_LABEL_MAP or "
        "SENTIMENT_LABEL_MAP in your environment to disambiguate."
    )


class HuggingFaceTextClassifier(TextClassifier):
    """Generic Hugging Face sequence-classification model wrapper.

    Loads lazily on first use (or eagerly via `load()`), caches the model in
    memory, and reuses it across calls/batches. Thread-safe loading.
    """

    def __init__(
        self,
        model_dir: str,
        batch_size: int = 16,
        force_cpu: bool = False,
        explicit_label_map: dict | None = None,
        model_name: str = "model",
    ) -> None:
        self._model_dir = model_dir
        self._batch_size = max(1, batch_size)
        self._force_cpu = force_cpu
        self._explicit_label_map = explicit_label_map
        self._model_name = model_name

        self._lock = Lock()
        self._tokenizer = None
        self._model = None
        self._device = "cpu"
        self._id2label: dict[int, str] = {}
        self._load_error: str | None = None

    def is_ready(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        with self._lock:
            if self.is_ready():
                return
            try:
                validate_model_directory(self._model_dir)

                import torch
                from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

                config = AutoConfig.from_pretrained(self._model_dir)
                tokenizer = AutoTokenizer.from_pretrained(self._model_dir)
                model = AutoModelForSequenceClassification.from_pretrained(self._model_dir)

                self._id2label = resolve_label_map(
                    getattr(config, "id2label", None), self._explicit_label_map
                )

                device = _resolve_device(self._force_cpu)
                model.to(device)
                model.eval()

                self._tokenizer = tokenizer
                self._model = model
                self._device = device
                self._torch = torch
                logger.info(
                    "Loaded %s from '%s' on device '%s' with labels %s",
                    self._model_name,
                    self._model_dir,
                    device,
                    self._id2label,
                )
            except ModelNotAvailableError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                raise ModelNotAvailableError(
                    f"Failed to load {self._model_name} from '{self._model_dir}': {exc}"
                ) from exc

    def predict_batch(self, texts: list[str]) -> list[ClassificationPrediction]:
        if not texts:
            return []

        if not self.is_ready():
            self.load()

        if not self.is_ready():
            raise ModelNotAvailableError(
                f"{self._model_name} is not loaded; cannot run inference."
            )

        try:
            torch = self._torch
            results: list[ClassificationPrediction] = []
            with torch.no_grad():
                for start in range(0, len(texts), self._batch_size):
                    batch = texts[start : start + self._batch_size]
                    encoded = self._tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt",
                    ).to(self._device)

                    outputs = self._model(**encoded)
                    probs = torch.softmax(outputs.logits, dim=-1)
                    confidences, predicted_ids = torch.max(probs, dim=-1)

                    for pred_id, confidence in zip(
                        predicted_ids.tolist(), confidences.tolist()
                    ):
                        label = self._id2label.get(pred_id, str(pred_id))
                        results.append(
                            ClassificationPrediction(
                                label=label,
                                confidence=float(confidence),
                                raw_label_id=pred_id,
                            )
                        )
            return results
        except ModelNotAvailableError:
            raise
        except Exception as exc:
            raise ModelInferenceError(
                f"{self._model_name} inference failed: {exc}"
            ) from exc
