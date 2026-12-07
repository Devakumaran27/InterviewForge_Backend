from functools import lru_cache

from pydantic import SecretStr, field_validator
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


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
