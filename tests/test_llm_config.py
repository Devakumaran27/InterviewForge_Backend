"""Unit tests for Phase 5.2 LLM configuration settings."""

import pytest
from pydantic import ValidationError

from app.config import Settings

TEST_DB_URL = "postgresql://user:pass@localhost:5432/interviewforge_test"


def _make_settings(**kwargs) -> Settings:
    return Settings(_env_file=None, database_url=TEST_DB_URL, **kwargs)


def test_llm_settings_defaults() -> None:
    settings = _make_settings()
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.llm_temperature == 0.2
    assert settings.llm_max_output_tokens == 2048
    assert settings.llm_timeout_seconds == 60.0
    assert settings.llm_max_concurrency == 2
    assert settings.llm_max_retries == 2
    assert settings.llm_initial_retry_delay == 2.0
    assert settings.llm_max_retry_delay == 30.0
    assert settings.llm_auto_fallback_enabled is False
    assert settings.llm_live_enabled is False


def test_llm_settings_normalizes_provider_and_model() -> None:
    settings = _make_settings(
        llm_provider="  GeMiNi  ",
        llm_model="  gemini-3.5-flash-lite  ",
    )
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-3.5-flash-lite"


def test_llm_settings_rejects_invalid_retry_delay_relationship() -> None:
    with pytest.raises(ValidationError, match="LLM_MAX_RETRY_DELAY"):
        _make_settings(
            llm_initial_retry_delay=15.0,
            llm_max_retry_delay=10.0,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"llm_temperature": -0.1},
        {"llm_temperature": 2.1},
        {"llm_max_output_tokens": 0},
        {"llm_timeout_seconds": 0},
        {"llm_max_concurrency": 0},
        {"llm_max_retries": -1},
        {"llm_initial_retry_delay": 0},
        {"llm_max_retry_delay": 0},
        {"llm_provider": "   "},
        {"llm_model": "   "},
    ],
)
def test_llm_settings_range_and_blank_validation(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        _make_settings(**overrides)


def test_llm_reuses_gemini_api_key_without_touching_embedding_settings() -> None:
    settings = _make_settings(
        gemini_api_key="AIzaSyDummyKeyForUnitTestOnly1234567890",
        embedding_rpm_limit=10,
    )
    assert settings.require_gemini_api_key() == "AIzaSyDummyKeyForUnitTestOnly1234567890"
    assert settings.embedding_rpm_limit == 10
    assert settings.llm_live_enabled is False
