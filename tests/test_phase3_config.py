"""Stage 1 verification tests: Phase 3 dependencies and configuration defaults."""
from __future__ import annotations

import importlib

import pytest

from app.config import Settings


def test_phase3_configuration_defaults():
    settings = Settings(_env_file=None)

    # Embeddings
    assert settings.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_model_revision == "main"
    assert settings.embedding_dimensions == 384
    assert settings.embedding_max_seq_length == 256
    assert settings.embedding_batch_size == 32
    assert settings.embedding_local_files_only is False

    # Topic extraction & clustering
    assert settings.topic_bertopic_min_segments == 15
    assert settings.topic_clustering_algorithm_version == "v1.0"
    assert settings.topic_random_state == 42
    assert settings.topic_min_cluster_size == 3
    assert settings.topic_multi_assign_min_similarity == pytest.approx(0.48)
    assert settings.topic_multi_assign_ratio_threshold == pytest.approx(0.85)
    assert settings.topic_multi_assign_max_per_segment == 2
    assert settings.topic_outlier_recovery_min_similarity == pytest.approx(0.45)
    assert settings.topic_span_merge_gap_seconds == pytest.approx(90.0)
    assert settings.topic_max_keywords == 8
    assert settings.topic_llm_refine_labels is True

    # Summarization & Groq TPM pacing
    assert settings.summary_model is None
    assert settings.resolved_summary_model() == "gpt-4o-mini"
    assert settings.summary_prompt_version == "v2"
    assert settings.summary_short_transcript_max_tokens == 3200
    assert settings.summary_chunk_max_input_tokens == 3000
    assert settings.summary_chunk_max_output_tokens == 900
    assert settings.summary_reduce_max_output_tokens == 1400
    assert settings.summary_reasoning_effort == "low"
    assert settings.summary_tpm_budget == 6800
    assert settings.summary_timeout_seconds == pytest.approx(45.0)
    assert settings.summary_max_retries == 3


def test_phase3_configuration_overrides(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MAX_SEQ_LENGTH", "128")
    monkeypatch.setenv("TOPIC_SPAN_MERGE_GAP_SECONDS", "60.5")
    monkeypatch.setenv("SUMMARY_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("SUMMARY_REASONING_EFFORT", "MEDIUM")
    monkeypatch.setenv("SUMMARY_TPM_BUDGET", "7200")
    monkeypatch.setenv("TOPIC_LLM_REFINE_LABELS", "false")

    settings = Settings(_env_file=None)
    assert settings.embedding_max_seq_length == 128
    assert settings.topic_span_merge_gap_seconds == pytest.approx(60.5)
    assert settings.resolved_summary_model() == "openai/gpt-oss-120b"
    assert settings.summary_reasoning_effort == "medium"
    assert settings.summary_tpm_budget == 7200
    assert settings.topic_llm_refine_labels is False

    # Empty string normalizes to None; invalid values fail validation
    monkeypatch.setenv("SUMMARY_REASONING_EFFORT", "  ")
    assert Settings(_env_file=None).summary_reasoning_effort is None

    monkeypatch.setenv("SUMMARY_REASONING_EFFORT", "ultra")
    with pytest.raises(Exception, match="summary_reasoning_effort"):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    "module_name",
    [
        "torch",
        "transformers",
        "bertopic",
        "umap",
        "hdbscan",
        "sklearn",
        "scipy",
        "tiktoken",
    ],
)
def test_phase3_dependencies_importable(module_name: str):
    mod = importlib.import_module(module_name)
    assert mod is not None
