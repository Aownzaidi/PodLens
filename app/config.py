"""Application configuration loaded from environment variables / .env file."""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Optional

from pydantic import field_validator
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
    app_host: str = "0.0.0.0"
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
