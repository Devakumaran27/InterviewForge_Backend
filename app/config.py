from functools import lru_cache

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

    # Optional embedding configuration (validated on invocation, not at startup)
    gemini_api_key: SecretStr | None = None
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
