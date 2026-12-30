"""Application configuration loaded from environment variables / .env file."""
from __future__ import annotations

import json
import math
import secrets
from functools import lru_cache
from typing import Optional

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Lazily created fallback signing key, shared by every Settings instance in the
# process so that two calls to resolved_secret_key() never invalidate each other's
# cookies. Only used when SECRET_KEY is unset; see Settings.resolved_secret_key.
_EPHEMERAL_SECRET_KEY: Optional[str] = None


def normalize_database_url(raw_url: str) -> str:
    """Normalize a configured database URL while preserving SQLite and secrets safely.

    - Rejects empty strings.
    - Leaves ``sqlite:`` URLs unchanged.
    - Normalizes legacy ``postgres://`` scheme to ``postgresql://``.
    - Escapes unencoded ``@`` in password if multiple ``@`` appear in authority.
    """
    cleaned = (raw_url or "").strip()
    if not cleaned:
        raise ValueError("database_url must not be empty.")
    if cleaned.startswith("sqlite"):
        return cleaned
    if cleaned.startswith("postgres://"):
        cleaned = "postgresql://" + cleaned[len("postgres://") :]
    if "://" in cleaned:
        scheme, rest = cleaned.split("://", 1)
        if "/" in rest:
            authority, tail = rest.split("/", 1)
            suffix = "/" + tail
        else:
            authority, suffix = rest, ""
        if authority.count("@") > 1:
            userinfo, hostport = authority.rsplit("@", 1)
            if ":" in userinfo:
                user, password = userinfo.split(":", 1)
                if "@" in password:
                    authority = f"{user}:{password.replace('@', '%40')}@{hostport}"
        cleaned = f"{scheme}://{authority}{suffix}"
    return cleaned


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # YouTube
    youtube_api_key: Optional[str] = None
    youtube_oauth_token_file: Optional[str] = None
    max_comments_per_video: int = 200
    enable_youtube_transcript_api: bool = True
    youtube_transcript_languages: list[str] = ["en", "en-US", "en-GB"]
    youtube_transcript_timeout_seconds: float = 15.0
    transcript_api_key: Optional[str] = None
    transcript_api_base: str = "https://transcriptapi.com/api/v2"
    transcript_api_timeout_seconds: float = 20.0
    # Prepare the transcript in the background as soon as a URL is analyzed, so
    # Align comments has one ready. An empty TRANSCRIPT_API_KEY stays the off
    # switch for the paid provider; this only governs the automatic start.
    auto_transcript_on_analyze: bool = True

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

    # Pod Discovery & Whole-Video Summary Portal
    discovery_feed_cache_ttl_seconds: int = 21600
    discovery_search_cache_ttl_seconds: int = 21600
    discovery_video_cache_ttl_seconds: int = 86400
    # The home page aims for at least 20 episodes behind its first cards (4 per
    # channel across 8 channels is the ceiling). 25 = the one wide feature card
    # plus 24, which divides into whole rows of 4, 3 and 2 columns alike, so the
    # last row is full once "See more" has been pressed.
    discovery_max_feed_results: int = 25
    discovery_max_search_results: int = 12
    discovery_use_rss_feeds: bool = True
    discovery_use_public_captions: bool = True
    discovery_job_max_concurrent: int = 2
    discovery_job_max_active: int = 32
    discovery_job_max_recent: int = 128
    discovery_shutdown_wait_seconds: float = 5.0

    # Database
    # Local default remains SQLite; set DATABASE_URL to a PostgreSQL/Supabase URI
    # in deployment environments (supplied via environment variables or .env).
    database_url: str = "sqlite:///./podlens.db"
    db_pool_pre_ping: bool = True
    # The Timeline & alignment page starts six reads at the same moment
    # (transcript, alignment status, overview, sentiment timeline, matches and
    # comments), so a pool of 5 forced the sixth to queue. 6 + 9 keeps the same
    # ceiling of 15 connections per process as the previous 5 + 10.
    db_pool_size: int = 6
    db_max_overflow: int = 9
    # 1800s, raised from 300s. At 300s an idle pooled connection was discarded
    # every 5 minutes, and re-establishing one to eu-west-1 costs ~3.4s on the
    # next request that needs it. pool_pre_ping stays on, so a connection the
    # server closed is still detected and replaced rather than handed out dead.
    db_pool_recycle: int = 1800
    db_connection_mode: str = "auto"

    # Model artifacts
    sentiment_model_dir: str = "./model_artifacts/sentiment_roberta"
    spam_model_dir: str = "./model_artifacts/spam_bert_tiny"
    spam_label_map: Optional[str] = None
    sentiment_label_map: Optional[str] = None
    spam_confidence_threshold: float = 0.5
    model_inference_batch_size: int = 16
    force_cpu: bool = False

    # Second opinion on suspected spam. The local classifier mostly reacts to
    # comment length, so its "spam" is only a suspicion; with this off, a comment
    # is spam only when the classifier suspects it AND it carries a clear spam
    # sign (link, contact details, money offer).
    spam_ai_review_enabled: bool = True

    # ---------------------------------------------------------------------
    # Authentication (session cookie, password login, Google OpenID)
    # ---------------------------------------------------------------------
    # Signing key for the session cookie. Leave unset in development: the app then
    # generates a random per-process key (see resolved_secret_key), which is safe but
    # logs every user out on restart. Set it in .env for anything long-lived.
    secret_key: Optional[str] = None

    # Google OpenID Connect client. Both halves must be set for /auth/google/* to work;
    # with either missing those two routes report 503 and email+password still works.
    google_client_id: Optional[str] = None
    google_client_secret: Optional[str] = None
    oauth_redirect_url: str = "http://127.0.0.1:8000/auth/google/callback"

    # Comma-separated emails that are auto-approved admins on sign-up or first sign-in.
    # Everyone else starts unapproved and waits for the project team.
    admin_emails: str = ""

    # Send the session cookie only over HTTPS. Keep false for local http development;
    # set true in any deployment that terminates TLS (required when cookie_same_site="none").
    cookie_secure: bool = False
    cookie_same_site: str = "lax"

    # Comma-separated allowed frontend origins for cross-origin cookie requests
    # (e.g. "https://podlens.vercel.app"). When empty, CORS allows "*" without credentials.
    cors_origins: str = ""

    # Session lifetime, seconds. 15 days default + sliding renewal interval (24 hours).
    session_max_age_seconds: int = 15 * 24 * 60 * 60
    session_sliding_renewal_interval_seconds: int = 24 * 60 * 60

    # Password login throttling.
    auth_max_failed_attempts: int = 5
    auth_lockout_minutes: int = 15
    auth_min_password_length: int = 8

    # App
    # Loopback by default. Every /api/* route now requires an approved session, but the
    # default stays on loopback: a wildcard bind would also expose the sign-in and
    # sign-up routes themselves to the reachable network. Override with APP_HOST when a
    # deployment genuinely needs a non-loopback bind.
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    log_level: str = "INFO"

    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, v: str) -> str:
        return normalize_database_url(v)

    @field_validator("db_pool_size")
    @classmethod
    def _validate_db_pool_size(cls, v: int) -> int:
        if isinstance(v, bool):
            raise ValueError(f"db_pool_size must be an integer; got {v!r}.")
        val = int(v)
        if val < 1 or val > 100:
            raise ValueError(f"db_pool_size must be between 1 and 100; got {v!r}.")
        return val

    @field_validator("db_max_overflow")
    @classmethod
    def _validate_db_max_overflow(cls, v: int) -> int:
        if isinstance(v, bool):
            raise ValueError(f"db_max_overflow must be an integer; got {v!r}.")
        val = int(v)
        if val < 0 or val > 100:
            raise ValueError(f"db_max_overflow must be between 0 and 100; got {v!r}.")
        return val

    @field_validator("db_pool_recycle")
    @classmethod
    def _validate_db_pool_recycle(cls, v: int) -> int:
        if isinstance(v, bool):
            raise ValueError(f"db_pool_recycle must be an integer; got {v!r}.")
        val = int(v)
        if val < -1 or val > 86400:
            raise ValueError(f"db_pool_recycle must be between -1 and 86400; got {v!r}.")
        return val

    @field_validator("db_connection_mode")
    @classmethod
    def _validate_db_connection_mode(cls, v: str) -> str:
        cleaned = (v or "").strip().lower()
        if cleaned not in {"auto", "direct", "session", "transaction"}:
            raise ValueError(
                "db_connection_mode must be one of 'auto', 'direct', 'session', or 'transaction'; "
                f"got {v!r}."
            )
        return cleaned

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

    @field_validator(
        "session_max_age_seconds",
        "session_sliding_renewal_interval_seconds",
        "auth_max_failed_attempts",
        "auth_lockout_minutes",
    )
    @classmethod
    def _validate_auth_positive_int_bounds(cls, v: int, info) -> int:
        # A bad .env must fail at startup, not silently disable the lockout.
        if v < 1:
            raise ValueError(f"{info.field_name} must be >= 1, got {v}")
        return v

    @field_validator("cookie_same_site")
    @classmethod
    def _validate_cookie_same_site(cls, v: str) -> str:
        norm = (v or "").strip().lower()
        if norm not in ("lax", "strict", "none"):
            raise ValueError(
                f"cookie_same_site must be one of 'lax', 'strict', or 'none', got {v!r}"
            )
        return norm

    @field_validator("auth_min_password_length")
    @classmethod
    def _validate_auth_min_password_length(cls, v: int) -> int:
        if v < 8:
            raise ValueError(
                f"auth_min_password_length must be at least 8, got {v}; shortening the "
                "minimum below 8 characters is not a supported configuration."
            )
        return v

    @model_validator(mode="after")
    def _validate_alignment_threshold_relationships(self) -> "Settings":
        if self.cookie_same_site == "none" and not self.cookie_secure:
            raise ValueError(
                "cookie_same_site='none' requires cookie_secure=True (HTTPS) so browsers do not reject the session cookie."
            )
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

    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS_ORIGINS into clean origin strings."""
        return [
            origin.strip().rstrip("/")
            for origin in (self.cors_origins or "").split(",")
            if origin.strip()
        ]

    def resolved_secret_key(self) -> str:
        """Session-cookie signing key, falling back to a random per-process key.

        A missing SECRET_KEY must not be a startup crash (tests and a fresh clone
        both run without one) and must not be a weak constant either, so the
        fallback is generated per process: sessions simply do not survive a
        restart. app.main logs a warning when this path is taken.
        """
        if self.secret_key and self.secret_key.strip():
            return self.secret_key.strip()
        global _EPHEMERAL_SECRET_KEY
        if _EPHEMERAL_SECRET_KEY is None:
            _EPHEMERAL_SECRET_KEY = secrets.token_urlsafe(48)
        return _EPHEMERAL_SECRET_KEY

    @property
    def secret_key_configured(self) -> bool:
        return bool(self.secret_key and self.secret_key.strip())

    @property
    def google_oauth_configured(self) -> bool:
        return bool(
            self.google_client_id
            and self.google_client_id.strip()
            and self.google_client_secret
            and self.google_client_secret.strip()
        )

    def admin_email_set(self) -> frozenset[str]:
        """ADMIN_EMAILS parsed into a set of lowercased addresses."""
        return frozenset(
            part.strip().lower()
            for part in (self.admin_emails or "").split(",")
            if part.strip()
        )

    def is_admin_email(self, email: Optional[str]) -> bool:
        if not email:
            return False
        return email.strip().lower() in self.admin_email_set()

    def resolved_summary_model(self) -> str:
        """Return the model used for transcript summarization (defaults to llm_model)."""
        if self.summary_model and self.summary_model.strip():
            return self.summary_model.strip()
        return (self.llm_model or "").strip()

    def resolved_discovery_summary_config(self) -> tuple[Optional[str], Optional[str], str]:
        """Resolve (api_key, api_base, model) preferring Groq for whole-video summaries."""
        if (
            self.llm_api_key
            and self.llm_api_key.strip()
            and self.llm_api_base
            and "groq.com" in self.llm_api_base.lower()
        ):
            return (
                self.llm_api_key.strip(),
                self.llm_api_base,
                self.resolved_summary_model() or self.classifier_model,
            )
        if self.groq_api_key and self.groq_api_key.strip():
            model = (
                self.summary_model.strip()
                if self.summary_model and self.summary_model.strip()
                else self.classifier_model
            )
            return (
                self.groq_api_key.strip(),
                "https://api.groq.com/openai/v1",
                model,
            )
        if (
            self.classifier_api_key
            and self.classifier_api_key.strip()
            and self.classifier_api_base
            and "groq.com" in self.classifier_api_base.lower()
        ):
            model = (
                self.summary_model.strip()
                if self.summary_model and self.summary_model.strip()
                else self.classifier_model
            )
            return (
                self.classifier_api_key.strip(),
                self.classifier_api_base,
                model,
            )
        return (
            self.llm_api_key.strip() if self.llm_api_key and self.llm_api_key.strip() else None,
            self.llm_api_base,
            self.resolved_summary_model(),
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
