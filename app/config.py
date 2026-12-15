"""Application configuration loaded from environment variables / .env file."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Optional

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # YouTube
    youtube_api_key: Optional[str] = None
    youtube_oauth_token_file: Optional[str] = None
    max_comments_per_video: int = 200
    enable_youtube_transcript_api: bool = False
    youtube_transcript_languages: list[str] = ["en", "en-US", "en-GB"]
    youtube_transcript_timeout_seconds: float = 15.0

    # LLM — audience summary + future topic suggestions
    llm_provider: str = "openai"
    llm_api_key: Optional[str] = None
    llm_model: str = "gpt-4o-mini"
    llm_api_base: Optional[str] = None

    # Podcast classifier LLM — separate key/model used ONLY for content classification
    classifier_api_key: Optional[str] = None
    classifier_model: str = "openai/gpt-oss-120b"
    classifier_api_base: Optional[str] = "https://api.groq.com/openai/v1"

    # Module A — Transcript acquisition, upload, FFmpeg & Groq Whisper
    groq_api_key: Optional[str] = None
    whisper_api_key: Optional[str] = None
    whisper_model: str = "whisper-large-v3-turbo"
    whisper_api_base: str = "https://api.groq.com/openai/v1"
    whisper_max_file_bytes: int = 25 * 1024 * 1024  # 25 MB Groq free-tier limit
    max_audio_upload_bytes: int = 100 * 1024 * 1024  # 100 MB raw upload limit
    whisper_audio_chunk_seconds: int = 600  # 10-minute target chunks for long audio
    whisper_chunk_overlap_seconds: float = 2.0
    whisper_timeout_seconds: float = 120.0
    whisper_max_retries: int = 2
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"
    max_transcript_file_bytes: int = 10 * 1024 * 1024  # 10 MB for TXT/SRT/VTT
    transcript_segment_max_seconds: float = 45.0
    transcript_segment_max_chars: int = 500

    # Module A — Embeddings, Topic Clustering & Summarization (Phase 3)
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model_revision: str = "main"
    embedding_dimensions: int = 384
    embedding_max_seq_length: int = 256
    embedding_batch_size: int = 32
    embedding_local_files_only: bool = False

    topic_bertopic_min_segments: int = 15
    topic_clustering_algorithm_version: str = "v1.0"
    topic_random_state: int = 42
    topic_min_cluster_size: int = 3
    topic_multi_assign_min_similarity: float = 0.48
    topic_multi_assign_ratio_threshold: float = 0.85
    topic_multi_assign_max_per_segment: int = 2
    topic_outlier_recovery_min_similarity: float = 0.45
    topic_span_merge_gap_seconds: float = 90.0
    topic_max_keywords: int = 8
    topic_llm_refine_labels: bool = True

    summary_model: Optional[str] = None
    summary_prompt_version: str = "v2"
    summary_short_transcript_max_tokens: int = 3200
    summary_chunk_max_input_tokens: int = 3000
    summary_chunk_max_output_tokens: int = 900
    summary_reduce_max_output_tokens: int = 1400
    summary_reasoning_effort: Optional[str] = "low"
    summary_tpm_budget: int = 6800
    summary_timeout_seconds: float = 45.0
    summary_max_retries: int = 3

    # Module A — Phase 4 Stage 2: Comment Alignment Preparation
    alignment_preprocessing_version: str = "prep-v1.0"
    alignment_filter_spam: bool = True
    alignment_max_timestamp_hours: int = 24
    alignment_timestamp_duration_tolerance_seconds: float = 2.0

    # Module A — Phase 4 Stage 3: Semantic Matching, Ranking & Reconciliation
    # (Provisional experimental starting values pending Stage 7 empirical calibration.)
    alignment_algorithm_version: str = "align-v1.0"
    alignment_min_similarity: float = 0.38
    alignment_secondary_min_similarity: float = 0.35
    alignment_secondary_ratio_threshold: float = 0.85
    alignment_max_matches_per_comment: int = 3
    alignment_min_background_margin: float = 0.08
    alignment_ambiguity_margin: float = 0.03
    alignment_neighbor_window_weight: float = 0.0
    alignment_explicit_ts_gap_tolerance_seconds: float = 10.0
    alignment_explicit_ts_semantic_floor: float = 0.15
    alignment_explicit_ts_disagree_margin: float = 0.25
    alignment_similarity_batch_size: int = 64

    # Part 7B revision (Step R2): rule-based pre-alignment relevance gate.
    # Additive, defaults to False (identical behavior to pre-R2 pipeline).
    alignment_relevance_gate_enabled: bool = False

    # Module A Phase 4 Stage 5: Alignment Orchestration & Recovery
    alignment_stale_snapshot_max_retries: int = 1
    alignment_busy_max_retries: int = 3
    alignment_busy_retry_delay_seconds: float = 0.25
    alignment_stale_run_recovery_seconds: float = 900.0
    alignment_recover_stale_runs: bool = True

    # Module A Phase 4 Stage 6: Alignment API & Job Manager
    alignment_job_max_concurrent: int = 2
    alignment_job_max_active: int = 64
    alignment_job_max_recent: int = 256
    alignment_shutdown_wait_seconds: float = 5.0

    # Module A Phase 5: Audience Sentiment Timeline (read-only aggregation).
    # These never participate in the alignment compatibility fingerprint: they only
    # affect presentation of already-persisted Phase 4 results.
    sentiment_timeline_min_sample: int = 3
    sentiment_timeline_default_bucket_seconds: float = 60.0
    sentiment_timeline_default_bucket_count: int = 20
    sentiment_timeline_max_buckets: int = 200
    sentiment_timeline_verify_currentness_default: bool = False

    # Database
    database_url: str = "sqlite:///./podlens.db"

    # Model artifacts
    sentiment_model_dir: str = "./model_artifacts/sentiment_roberta"
    spam_model_dir: str = "./model_artifacts/spam_bert_tiny"
    spam_label_map: Optional[str] = None
    sentiment_label_map: Optional[str] = None
    spam_confidence_threshold: float = 0.5
    model_inference_batch_size: int = 16
    force_cpu: bool = False

    # App
    # Loopback by default: PodLens has no authentication layer, so binding 0.0.0.0 would
    # expose every endpoint to the reachable network. Override with APP_HOST when a
    # deployment genuinely needs a non-loopback bind.
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    log_level: str = "INFO"

    @field_validator("spam_label_map", "sentiment_label_map")
    @classmethod
    def _validate_label_map_json(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v.strip() == "":
            return None
        try:
            json.loads(v)
        except json.JSONDecodeError as exc:
            raise ValueError(f"label map must be valid JSON: {exc}") from exc
        return v

    @field_validator("summary_reasoning_effort")
    @classmethod
    def _validate_summary_reasoning_effort(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v.strip() == "":
            return None
        cleaned = v.strip().lower()
        if cleaned not in {"low", "medium", "high"}:
            raise ValueError(
                f"summary_reasoning_effort must be one of 'low', 'medium', 'high', or empty; got {v!r}."
            )
        return cleaned

    @field_validator("alignment_preprocessing_version")
    @classmethod
    def _validate_alignment_preprocessing_version(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("alignment_preprocessing_version must not be empty.")
        return cleaned

    @field_validator("alignment_max_timestamp_hours")
    @classmethod
    def _validate_alignment_max_timestamp_hours(cls, v: int) -> int:
        val = int(v)
        if val < 1 or val > 168:
            raise ValueError(
                f"alignment_max_timestamp_hours must be between 1 and 168; got {v!r}."
            )
        return val

    @field_validator("alignment_timestamp_duration_tolerance_seconds")
    @classmethod
    def _validate_alignment_duration_tolerance(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val) or val < 0.0 or val > 60.0:
            raise ValueError(
                "alignment_timestamp_duration_tolerance_seconds must be between 0.0 and 60.0; "
                f"got {v!r}."
            )
        return val

    @field_validator("alignment_algorithm_version")
    @classmethod
    def _validate_alignment_algorithm_version(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("alignment_algorithm_version must not be empty.")
        return cleaned

    @field_validator("alignment_min_similarity", "alignment_secondary_min_similarity")
    @classmethod
    def _validate_alignment_similarity_cutoff(cls, v: float, info) -> float:
        val = float(v)
        if not math.isfinite(val) or val <= 0.0 or val > 1.0:
            raise ValueError(
                f"{info.field_name} must be a finite cosine cutoff in (0.0, 1.0]; got {v!r}."
            )
        return val

    @field_validator("alignment_secondary_ratio_threshold")
    @classmethod
    def _validate_alignment_secondary_ratio(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val) or val <= 0.0 or val > 1.0:
            raise ValueError(
                f"alignment_secondary_ratio_threshold must be finite in (0.0, 1.0]; got {v!r}."
            )
        return val

    @field_validator("alignment_max_matches_per_comment")
    @classmethod
    def _validate_alignment_max_matches(cls, v: int) -> int:
        if isinstance(v, bool):
            raise ValueError(f"alignment_max_matches_per_comment must be an integer; got {v!r}.")
        val = int(v)
        if val < 1 or val > 10:
            raise ValueError(
                f"alignment_max_matches_per_comment must be between 1 and 10; got {v!r}."
            )
        return val

    @field_validator("alignment_min_background_margin", "alignment_ambiguity_margin")
    @classmethod
    def _validate_alignment_non_negative_margin(cls, v: float, info) -> float:
        val = float(v)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(
                f"{info.field_name} must be finite and between 0.0 and 1.0; got {v!r}."
            )
        return val

    @field_validator("alignment_neighbor_window_weight")
    @classmethod
    def _validate_alignment_neighbor_weight(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(
                f"alignment_neighbor_window_weight must be finite and between 0.0 and 1.0; got {v!r}."
            )
        return val

    @field_validator("alignment_explicit_ts_gap_tolerance_seconds")
    @classmethod
    def _validate_alignment_ts_gap_tolerance(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val) or val < 0.0 or val > 300.0:
            raise ValueError(
                f"alignment_explicit_ts_gap_tolerance_seconds must be finite and between 0.0 and 300.0; got {v!r}."
            )
        return val

    @field_validator("alignment_explicit_ts_semantic_floor")
    @classmethod
    def _validate_alignment_ts_semantic_floor(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(
                f"alignment_explicit_ts_semantic_floor must be finite and between 0.0 and 1.0; got {v!r}."
            )
        return val

    @field_validator("alignment_explicit_ts_disagree_margin")
    @classmethod
    def _validate_alignment_ts_disagree_margin(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val) or val < 0.0 or val > 2.0:
            raise ValueError(
                f"alignment_explicit_ts_disagree_margin must be finite and between 0.0 and 2.0; got {v!r}."
            )
        return val

    @field_validator("alignment_similarity_batch_size")
    @classmethod
    def _validate_alignment_batch_size(cls, v: int) -> int:
        if isinstance(v, bool):
            raise ValueError(f"alignment_similarity_batch_size must be an integer; got {v!r}.")
        val = int(v)
        if val < 1 or val > 4096:
            raise ValueError(
                f"alignment_similarity_batch_size must be between 1 and 4096; got {v!r}."
            )
        return val

    @field_validator(
        "alignment_stale_snapshot_max_retries",
        "alignment_busy_max_retries",
    )
    @classmethod
    def _validate_alignment_non_negative_retries(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"alignment retry count must be >= 0, got {v}")
        return v

    @field_validator(
        "alignment_busy_retry_delay_seconds",
        "alignment_stale_run_recovery_seconds",
        "alignment_shutdown_wait_seconds",
    )
    @classmethod
    def _validate_alignment_positive_finite_seconds(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(
                f"alignment orchestration timing must be finite and > 0.0, got {v}"
            )
        return val

    @field_validator(
        "alignment_job_max_concurrent",
        "alignment_job_max_active",
        "alignment_job_max_recent",
    )
    @classmethod
    def _validate_alignment_positive_int_bounds(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"alignment job capacity must be >= 1, got {v}")
        return v

    @field_validator(
        "sentiment_timeline_min_sample",
        "sentiment_timeline_default_bucket_count",
        "sentiment_timeline_max_buckets",
    )
    @classmethod
    def _validate_sentiment_timeline_positive_int_bounds(cls, v: int, info) -> int:
        # Same lower bound as the matching API Query() constraints, validated at startup
        # so a bad .env fails fast instead of at the first request.
        if v < 1:
            raise ValueError(f"{info.field_name} must be >= 1, got {v}")
        return v

    @field_validator("sentiment_timeline_default_bucket_seconds")
    @classmethod
    def _validate_sentiment_timeline_bucket_seconds(cls, v: float) -> float:
        if not (v > 0.0):
            raise ValueError(
                f"sentiment_timeline_default_bucket_seconds must be > 0, got {v}"
            )
        return v

    @model_validator(mode="after")
    def _validate_alignment_threshold_relationships(self) -> "Settings":
        if self.alignment_secondary_min_similarity > self.alignment_min_similarity:
            raise ValueError(
                "alignment_secondary_min_similarity "
                f"({self.alignment_secondary_min_similarity}) must not exceed "
                f"alignment_min_similarity ({self.alignment_min_similarity})."
            )
        if self.alignment_relevance_gate_enabled and self.alignment_algorithm_version == "align-v1.0":
            raise ValueError(
                "alignment_relevance_gate_enabled=True requires alignment_algorithm_version "
                "!= 'align-v1.0' (e.g. 'align-v1.1'), so gated and non-gated runs never share "
                "a compatibility fingerprint."
            )
        return self

    def parsed_spam_label_map(self) -> Optional[dict]:
        return json.loads(self.spam_label_map) if self.spam_label_map else None

    def parsed_sentiment_label_map(self) -> Optional[dict]:
        return json.loads(self.sentiment_label_map) if self.sentiment_label_map else None

    @property
    def youtube_configured(self) -> bool:
        return bool(self.youtube_api_key and self.youtube_api_key.strip())

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key and self.llm_api_key.strip())

    @property
    def classifier_configured(self) -> bool:
        return bool(self.classifier_api_key and self.classifier_api_key.strip())

    def resolved_whisper_api_key(self) -> Optional[str]:
        if self.whisper_api_key and self.whisper_api_key.strip():
            return self.whisper_api_key.strip()
        if self.groq_api_key and self.groq_api_key.strip():
            return self.groq_api_key.strip()
        if self.llm_api_key and self.llm_api_key.strip() and self.llm_api_base and "groq.com" in self.llm_api_base.lower():
            return self.llm_api_key.strip()
        if self.classifier_api_key and self.classifier_api_key.strip() and self.classifier_api_base and "groq.com" in self.classifier_api_base.lower():
            return self.classifier_api_key.strip()
        return None

    @property
    def whisper_configured(self) -> bool:
        return self.resolved_whisper_api_key() is not None

    @property
    def youtube_oauth_configured(self) -> bool:
        return bool(self.youtube_oauth_token_file and self.youtube_oauth_token_file.strip())

    def resolved_summary_model(self) -> str:
        """Return the model used for transcript summarization (defaults to llm_model)."""
        if self.summary_model and self.summary_model.strip():
            return self.summary_model.strip()
        return (self.llm_model or "").strip()


@lru_cache
def get_settings() -> Settings:
    return Settings()
