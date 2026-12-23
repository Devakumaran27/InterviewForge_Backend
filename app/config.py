from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: SecretStr
    db_pool_min_size: int = 1
    db_pool_max_size: int = 3
    db_connect_timeout: float = 10.0
    db_pool_init_timeout: float = Field(default=25.0, ge=5.0, le=60.0)

    # Optional embedding configuration (validated on invocation, not at startup)
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    groq_llm_model: str | None = None
    groq_enabled: bool = False
    groq_free_tier_confirmed: bool = False
    groq_no_paid_billing_confirmed: bool = False
    groq_account_verified: bool = False
    groq_quota_verified: bool = False
    groq_quota_scope: str = Field(default="groq:org:default", min_length=1)
    groq_rpm_limit: int | None = Field(default=None, ge=1)
    groq_tpm_limit: int | None = Field(default=None, ge=1)
    groq_rpd_limit: int | None = Field(default=None, ge=1)
    groq_tpd_limit: int | None = Field(default=None, ge=1)
    groq_daily_reset_timezone: str = Field(default="UTC", min_length=1)
    groq_strict_schema_verified: bool = False
    groq_tool_calling_verified: bool = False
    nvidia_api_key: SecretStr | None = None
    nvidia_llm_model: str | None = None
    nvidia_enabled: bool = False
    nvidia_free_tier_confirmed: bool = False
    nvidia_no_paid_billing_confirmed: bool = False
    nvidia_account_verified: bool = False
    nvidia_quota_verified: bool = False
    nvidia_local_quota_caps_enabled: bool = False
    nvidia_local_quota_caps_approved: bool = False
    nvidia_quota_scope: str = Field(default="nvidia:account:default", min_length=1)
    nvidia_rpm_limit: int | None = Field(default=None, ge=1)
    nvidia_tpm_limit: int | None = Field(default=None, ge=1)
    nvidia_rpd_limit: int | None = Field(default=None, ge=1)
    nvidia_tpd_limit: int | None = Field(default=None, ge=1)
    nvidia_daily_reset_timezone: str = Field(default="UTC", min_length=1)
    nvidia_strict_schema_verified: bool = False
    nvidia_tool_calling_verified: bool = False
    embedding_provider: str = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0.0)

    # Batch embedding & retry configuration
    embedding_batch_size: int = Field(default=16, ge=1, le=100)
    embedding_max_concurrency: int = Field(default=2, ge=1, le=10)
    embedding_max_retries: int = Field(default=3, ge=0, le=10)
    embedding_initial_retry_delay: float = Field(default=2.0, gt=0.0, le=60.0)
    embedding_max_retry_delay: float = Field(default=30.0, gt=0.0, le=300.0)

    # Conservative application-level quota & persistence settings
    embedding_rpm_limit: int = Field(default=10, ge=1)
    embedding_tpm_limit: int = Field(default=10000, ge=1)
    embedding_rpd_limit: int = Field(default=100, ge=1)
    embedding_quota_safety_margin: float = Field(default=0.20, ge=0.0, lt=1.0)
    embedding_quota_verified: bool = False
    embedding_live_max_requests: int = Field(default=0, ge=0, le=100)
    embedding_max_quota_wait_seconds: float = Field(default=120.0, ge=0.0)
    embedding_checkpoint_enabled: bool = True
    embedding_cache_enabled: bool = True
    embedding_checkpoint_dir: str = "data/embeddings/checkpoints"
    embedding_cache_dir: str = "data/embeddings/cache"
    embedding_quarantine_dir: str = "data/embeddings/quarantine"
    embedding_quota_dir: str = "data/embeddings/quota"
    retrieval_top_k: int = Field(default=5, ge=1, le=100)
    retrieval_max_top_k: int = Field(default=20, ge=1, le=100)
    retrieval_query_cache_enabled: bool = True
    retrieval_query_cache_max_entries: int = Field(default=256, ge=1, le=10000)
    retrieval_query_cache_ttl_seconds: int = Field(default=3600, ge=1, le=86400)
    retrieval_context_token_budget: int = Field(default=2048, ge=128, le=32768)
    retrieval_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    retrieval_min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    llm_provider: str = Field(default="gemini", min_length=1)
    llm_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=2048, ge=1, le=65536)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    llm_max_concurrency: int = Field(default=2, ge=1, le=32)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_initial_retry_delay: float = Field(default=2.0, gt=0.0, le=60.0)
    llm_max_retry_delay: float = Field(default=30.0, gt=0.0, le=300.0)
    llm_auto_fallback_enabled: bool = False
    llm_live_enabled: bool = False
    llm_live_explicit_authorized: bool = False
    llm_free_tier_only: bool = True
    llm_free_tier_confirmed: bool = False
    llm_no_paid_billing_confirmed: bool = False
    llm_generation_quota_verified: bool = False
    llm_live_max_requests: int = Field(default=0, ge=0, le=100)
    llm_generation_rpm_limit: int | None = Field(default=None, ge=1)
    llm_generation_tpm_limit: int | None = Field(default=None, ge=1)
    llm_generation_rpd_limit: int | None = Field(default=None, ge=1)
    llm_generation_tpd_limit: int | None = Field(default=None, ge=1)
    llm_quota_safety_margin: float = Field(default=0.20, ge=0.0, lt=1.0)
    llm_token_estimation_margin: float = Field(default=0.15, ge=0.0, lt=1.0)
    llm_max_input_tokens: int = Field(default=16384, ge=64, le=128000)
    llm_max_quota_wait_seconds: float = Field(default=30.0, ge=0.0, le=300.0)
    llm_total_execution_timeout_seconds: float = Field(default=120.0, gt=0.0, le=600.0)
    llm_usage_ledger_enabled: bool = True
    llm_usage_ledger_path: str = Field(default="data/llm/usage", min_length=1)
    multi_llm_enabled: bool = False
    multi_llm_live_max_requests: int = Field(default=0, ge=0, le=100)
    multi_llm_budget_filename: str = Field(default="multi_llm_acceptance_budget.json", min_length=1)
    llm_circuit_failure_threshold: int = Field(default=3, ge=1, le=20)
    llm_circuit_cooldown_seconds: float = Field(default=60.0, gt=0.0, le=600.0)

    # RAG-grounded generation (Phase 5.7+ — reuses retrieval_top_k & llm_* settings)
    rag_generation_enabled: bool = True
    rag_generation_require_sources: bool = True
    rag_generation_max_source_references: int = Field(default=10, ge=1, le=20)
    rag_generation_allow_ungrounded_fallback: bool = False
    rag_generation_timeout_seconds: float = Field(default=90.0, gt=0.0, le=300.0)
    rag_generation_candidate_resource_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    rag_generation_candidate_question_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    rag_generation_internal_assessment_max_output_tokens: int = Field(default=1024, ge=64, le=8192)

    # LLM security & prompt injection defense (Phase 5.8+)
    llm_security_enabled: bool = True
    llm_security_max_query_length: int = Field(default=1500, ge=50, le=8000)
    llm_security_max_filter_length: int = Field(default=100, ge=16, le=500)
    llm_security_max_context_block_chars: int = Field(default=4000, ge=256, le=20000)
    llm_security_block_threshold: float = Field(default=0.70, ge=0.10, le=1.00)
    llm_security_warn_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    llm_security_scan_retrieved_context: bool = True
    llm_security_exclude_suspicious_context_blocks: bool = True
    llm_security_validate_output: bool = True
    llm_security_require_https_resource_urls: bool = True
    llm_security_reject_private_network_urls: bool = True
    llm_security_log_sanitized_events: bool = True

    # LLM evaluation framework (Phase 5.9+ — Stage A offline by default)
    llm_evaluation_enabled: bool = True
    llm_evaluation_default_mode: str = Field(default="offline", min_length=1)
    llm_evaluation_max_cases: int = Field(default=100, ge=1, le=500)
    llm_evaluation_max_concurrency: int = Field(default=1, ge=1, le=5)
    llm_evaluation_case_timeout_seconds: float = Field(default=90.0, gt=0.0, le=300.0)
    llm_evaluation_allow_external_judge: bool = False
    llm_evaluation_store_raw_responses: bool = False
    llm_evaluation_live_enabled: bool = False

    # Interview REST API & Session Authorization (Phase 10+)
    interview_api_key: SecretStr | None = None
    interview_token_secret: SecretStr | None = None
    interview_token_ttl_seconds: int = Field(default=7200, ge=60, le=86400)
    interview_max_scored_rounds: int = Field(default=15, ge=8, le=30)
    interview_cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])

    # Multimodal Voice Streaming Configuration (Phase 13A — Fail-Closed Defaults)
    voice_provider: str = Field(default="gemini")
    voice_stt_model: str = Field(default="gemini-transcribe-live-1")
    voice_tts_model: str = Field(default="gemini-3.8-flash-lite-tts")
    voice_tts_voice_name: str = Field(default="Kore")
    voice_api_version: str = Field(default="v1beta")
    voice_max_audio_seconds: int = Field(default=180, ge=10, le=600)
    voice_max_audio_frame_bytes: int = Field(default=65536, ge=1024, le=262144)
    voice_max_concurrent_sessions: int = Field(default=1, ge=1, le=20)
    voice_connect_timeout_seconds: int = Field(default=15, ge=3, le=60)
    voice_auth_timeout_seconds: int = Field(default=5, ge=1, le=30)
    voice_idle_timeout_seconds: int = Field(default=120, ge=10, le=600)
    voice_audio_queue_maxsize: int = Field(default=32, ge=4, le=256)
    voice_stt_rpm_limit: int | None = Field(default=None, ge=1, le=10000)
    voice_stt_rpd_limit: int | None = Field(default=None, ge=1, le=100000)
    voice_tts_rpm_limit: int | None = Field(default=None, ge=1, le=10000)
    voice_tts_rpd_limit: int | None = Field(default=None, ge=1, le=100000)
    voice_tts_max_input_chars: int = Field(default=2000, ge=50, le=8192)
    voice_tts_max_output_bytes: int = Field(default=2_500_000, ge=8192, le=10_000_000)
    voice_tts_timeout_seconds: int = Field(default=20, ge=3, le=60)
    voice_tts_max_concurrency: int = Field(default=1, ge=1, le=5)
    voice_tts_cache_max_bytes: int = Field(default=10_000_000, ge=65536, le=50_000_000)
    voice_tts_cache_ttl_seconds: int = Field(default=900, ge=30, le=86400)
    voice_usage_ledger_path: str = Field(default="data/llm/voice_usage")
    voice_stt_max_audio_seconds_per_day: int = Field(default=1800, ge=60, le=86400)
    voice_tts_max_input_chars_per_day: int = Field(default=20000, ge=100, le=500000)
    voice_quota_timezone: str = Field(default="America/Los_Angeles")
    voice_quota_verified: bool = Field(default=False)
    voice_live_enabled: bool = Field(default=False)

    # Isolated Supabase Google OAuth Foundation (Phase 17A.1/17A.2 — Disabled by Default)
    auth_oauth_enabled: bool = Field(default=False)
    supabase_url: str | None = Field(default=None)
    supabase_publishable_key: SecretStr | None = Field(default=None)
    supabase_jwt_issuer: str | None = Field(default=None)
    supabase_jwt_audience: str = Field(default="authenticated", min_length=1)
    supabase_jwks_url: str | None = Field(default=None)
    supabase_jwt_algorithms: list[str] = Field(default_factory=lambda: ["ES256", "RS256"])
    supabase_jwks_timeout_seconds: float = Field(default=5.0, gt=0.0, le=30.0)
    supabase_user_timeout_seconds: float = Field(default=5.0, gt=0.0, le=30.0)
    supabase_jwks_cache_ttl_seconds: int = Field(default=3600, ge=60, le=86400)
    supabase_require_verified_email: bool = Field(default=True)
    invitation_ttl_seconds: int = Field(default=86400, ge=300, le=604800)
    n8n_authorized_manager_email: str | None = Field(default=None)

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: SecretStr) -> SecretStr:
        """Ensure DATABASE_URL is non-empty and uses a PostgreSQL scheme."""
        raw_url = value.get_secret_value().strip()
        if not raw_url:
            raise ValueError("DATABASE_URL must not be empty.")
        if not raw_url.startswith(("postgresql://", "postgres://")):
            raise ValueError(
                "DATABASE_URL must start with 'postgresql://' or 'postgres://'."
            )
        return SecretStr(raw_url)

    @model_validator(mode="after")
    def validate_retry_delays(self) -> "Settings":
        if self.embedding_max_retry_delay < self.embedding_initial_retry_delay:
            raise ValueError(
                "EMBEDDING_MAX_RETRY_DELAY must be >= EMBEDDING_INITIAL_RETRY_DELAY."
            )
        if self.retrieval_top_k > self.retrieval_max_top_k:
            raise ValueError(
                "RETRIEVAL_TOP_K must be <= RETRIEVAL_MAX_TOP_K."
            )
        if self.llm_max_retry_delay < self.llm_initial_retry_delay:
            raise ValueError(
                "LLM_MAX_RETRY_DELAY must be >= LLM_INITIAL_RETRY_DELAY."
            )
        if self.llm_total_execution_timeout_seconds < self.llm_timeout_seconds:
            raise ValueError(
                "LLM_TOTAL_EXECUTION_TIMEOUT_SECONDS must be >= LLM_TIMEOUT_SECONDS."
            )
        if self.llm_security_warn_threshold >= self.llm_security_block_threshold:
            raise ValueError(
                "LLM_SECURITY_WARN_THRESHOLD must be < LLM_SECURITY_BLOCK_THRESHOLD."
            )
        self.llm_provider = self.llm_provider.strip().lower()
        self.llm_model = self.llm_model.strip()
        if not self.llm_provider:
            raise ValueError("LLM_PROVIDER must not be blank.")
        if not self.llm_model:
            raise ValueError("LLM_MODEL must not be blank.")
        return self

    @model_validator(mode="after")
    def validate_voice_settings(self) -> "Settings":
        """Validate voice streaming bounds and fail-closed live execution requirements."""
        self.voice_provider = self.voice_provider.strip().lower()
        self.voice_stt_model = self.voice_stt_model.strip()
        self.voice_tts_model = self.voice_tts_model.strip()
        self.voice_tts_voice_name = self.voice_tts_voice_name.strip()
        self.voice_api_version = self.voice_api_version.strip()
        for name, val in (
            ("VOICE_PROVIDER", self.voice_provider),
            ("VOICE_STT_MODEL", self.voice_stt_model),
            ("VOICE_TTS_MODEL", self.voice_tts_model),
            ("VOICE_TTS_VOICE_NAME", self.voice_tts_voice_name),
            ("VOICE_API_VERSION", self.voice_api_version),
        ):
            if not val:
                raise ValueError(f"{name} must not be blank.")
        if self.voice_auth_timeout_seconds > self.voice_connect_timeout_seconds:
            raise ValueError("VOICE_AUTH_TIMEOUT_SECONDS must be <= VOICE_CONNECT_TIMEOUT_SECONDS.")
        if self.voice_connect_timeout_seconds > self.voice_idle_timeout_seconds:
            raise ValueError("VOICE_CONNECT_TIMEOUT_SECONDS must be <= VOICE_IDLE_TIMEOUT_SECONDS.")
        if self.voice_live_enabled:
            if self.voice_provider != "gemini":
                raise ValueError("VOICE_LIVE_ENABLED requires VOICE_PROVIDER='gemini'.")
            if not self.voice_quota_verified or self.voice_stt_rpd_limit is None or self.voice_tts_rpd_limit is None:
                raise ValueError("VOICE_LIVE_ENABLED requires VOICE_QUOTA_VERIFIED=true and confirmed RPD limits.")
            self.require_gemini_api_key()
        return self

    @model_validator(mode="after")
    def validate_provider_timezones(self) -> "Settings":
        """Validate provider daily reset timezone identifiers using zoneinfo."""
        for env_name, attr in (
            ("GROQ_DAILY_RESET_TIMEZONE", "groq_daily_reset_timezone"),
            ("NVIDIA_DAILY_RESET_TIMEZONE", "nvidia_daily_reset_timezone"),
        ):
            tz_name = getattr(self, attr).strip()
            if not tz_name:
                raise ValueError(f"{env_name} must not be blank.")
            try:
                ZoneInfo(tz_name)
            except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
                raise ValueError(f"{env_name} is not a valid IANA timezone: {tz_name!r}") from exc
            setattr(self, attr, tz_name)
        return self

    @model_validator(mode="after")
    def validate_oauth_settings(self) -> "Settings":
        """Fail closed on invalid OAuth configuration when AUTH_OAUTH_ENABLED=true."""
        allowed = {"ES256", "RS256"}
        algs = [a.strip().upper() for a in self.supabase_jwt_algorithms if a.strip()]
        if not algs or any(a not in allowed for a in algs):
            raise ValueError("SUPABASE_JWT_ALGORITHMS must contain only ES256 or RS256.")
        self.supabase_jwt_algorithms = algs
        if not self.auth_oauth_enabled:
            return self
        base = (self.supabase_url or "").strip().rstrip("/")
        if not base.startswith("https://"):
            raise ValueError("SUPABASE_URL must use https:// when AUTH_OAUTH_ENABLED=true.")
        self.supabase_url = base
        self.supabase_jwt_issuer = (self.supabase_jwt_issuer or f"{base}/auth/v1").strip().rstrip("/")
        self.supabase_jwks_url = (self.supabase_jwks_url or f"{base}/auth/v1/.well-known/jwks.json").strip()
        if not self.supabase_jwks_url.startswith("https://"):
            raise ValueError("SUPABASE_JWKS_URL must use https://.")
        return self

    def require_gemini_api_key(self) -> str:
        """Return GEMINI_API_KEY secret value or raise ValueError if unconfigured."""
        if self.gemini_api_key is None or not self.gemini_api_key.get_secret_value().strip():
            raise ValueError("GEMINI_API_KEY is required when invoking the Gemini embedding provider.")
        return self.gemini_api_key.get_secret_value().strip()


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
