"""Unit tests for LLM exceptions, factory, and OfflineMockLLMProvider."""

import asyncio
import sys

import pytest
from pydantic import BaseModel

from app.ai.llm import (
    BaseLLMProvider,
    GeminiLLMProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMContentFilteredError,
    LLMDailyQuotaExhaustedError,
    LLMLiveDisabledError,
    LLMProviderFactory,
    LLMProviderNotImplementedError,
    LLMRateLimitError,
    LLMResponseValidationError,
    LLMServiceError,
    LLMTimeoutError,
    LLMTransientError,
    LLMUnsupportedProviderError,
    OfflineMockLLMProvider,
)
from app.config import Settings

TEST_DB_URL = "postgresql://user:pass@localhost:5432/interviewforge_test"


def _make_settings(**kwargs) -> Settings:
    return Settings(_env_file=None, database_url=TEST_DB_URL, **kwargs)
from app.schemas.llm import (
    LLMFinishReason,
    LLMGenerationPurpose,
    LLMMessage,
    LLMMessageRole,
    LLMProviderName,
    LLMRequest,
    LLMStructuredRequest,
    LLMUsage,
)


class _CompetencyPayload(BaseModel):
    skill: str
    level: int


def test_importing_llm_package_does_not_initialize_network_clients(monkeypatch) -> None:
    import google.genai

    def _forbid(*args, **kwargs):
        raise AssertionError("Network client must not be constructed during import/factory init.")

    monkeypatch.setattr(google.genai, "Client", _forbid)

    assert "app.ai.llm" in sys.modules
    factory = LLMProviderFactory()
    provider = factory.create_provider(_make_settings(llm_provider="mock"))
    assert isinstance(provider, OfflineMockLLMProvider)


def test_exception_retryable_flags_and_secret_sanitization() -> None:
    retryable_classes = (LLMTransientError, LLMRateLimitError, LLMTimeoutError)
    non_retryable_classes = (
        LLMServiceError,
        LLMConfigurationError,
        LLMUnsupportedProviderError,
        LLMProviderNotImplementedError,
        LLMAuthenticationError,
        LLMDailyQuotaExhaustedError,
        LLMResponseValidationError,
        LLMContentFilteredError,
        LLMLiveDisabledError,
    )

    for exc_cls in retryable_classes:
        assert exc_cls("temp failure").retryable is True
    for exc_cls in non_retryable_classes:
        assert exc_cls("fatal failure").retryable is False

    raw_msg = (
        "Failed with key " + "AIza" + "SySecretKeyValue123456789012345 "
        "and db postgresql://user:pass@localhost:5432/db "
        "and token sk-abc1234567890abcdef"
    )
    err = LLMAuthenticationError(raw_msg, provider="gemini", status_code=401)
    assert "AIzaSySecretKeyValue" not in str(err)
    assert "user:pass@localhost" not in str(err)
    assert "sk-abc1234567890abcdef" not in str(err)
    assert err.provider == "gemini"
    assert err.status_code == 401


def test_factory_rejects_unsupported_and_unimplemented_providers() -> None:
    factory = LLMProviderFactory()

    with pytest.raises(LLMUnsupportedProviderError):
        factory.create_provider(_make_settings(llm_provider="unknown-llm"))

    gemini_provider = factory.create_provider(_make_settings(llm_provider="gemini"))
    assert isinstance(gemini_provider, GeminiLLMProvider)
    with pytest.raises(LLMLiveDisabledError):
        asyncio.run(
            gemini_provider.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")])
            )
        )

    for deferred in ("openai", "anthropic"):
        with pytest.raises(LLMProviderNotImplementedError):
            factory.create_provider(_make_settings(llm_provider=deferred))


def test_factory_empty_registry_raises_configuration_error() -> None:
    factory = LLMProviderFactory(register_defaults=False)
    with pytest.raises(LLMConfigurationError):
        factory.create_provider(_make_settings(llm_provider="mock"))


def test_factory_supports_dependency_injection_and_override() -> None:
    factory = LLMProviderFactory()
    custom = OfflineMockLLMProvider(model="injected-gemini-mock", canned_text="injected")
    factory.register_provider(LLMProviderName.GEMINI, lambda _settings: custom)

    provider = factory.create_provider(
        _make_settings(llm_provider="mock"),
        provider_override="gemini",
    )
    assert provider is custom
    assert isinstance(provider, BaseLLMProvider)


def test_offline_mock_provider_text_structured_and_lifecycle() -> None:
    async def _run() -> None:
        mock = OfflineMockLLMProvider(
            model="mock-v1",
            usage=LLMUsage(prompt_tokens=12, completion_tokens=None, total_tokens=None),
        )
        req = LLMRequest(
            messages=[LLMMessage(role=LLMMessageRole.USER, content="Design an API")],
            purpose=LLMGenerationPurpose.QUESTION_GENERATION,
        )
        text_resp = await mock.generate_text(req)
        assert text_resp.provider == LLMProviderName.MOCK
        assert text_resp.finish_reason == LLMFinishReason.STOP
        assert "[mock:question_generation]" in text_resp.content
        assert text_resp.usage.prompt_tokens == 12
        assert text_resp.usage.completion_tokens is None

        struct_req = LLMStructuredRequest(
            messages=[LLMMessage(role=LLMMessageRole.USER, content="Extract competency")],
            response_schema=_CompetencyPayload,
        )
        struct_resp = await mock.generate_structured(struct_req)
        assert isinstance(struct_resp.parsed, _CompetencyPayload)
        assert struct_resp.parsed.skill == "mock_skill"
        assert struct_resp.parsed.level == 1

        dict_struct_req = LLMStructuredRequest(
            messages=[LLMMessage(role=LLMMessageRole.USER, content="Extract dict")],
            response_schema={"type": "object", "properties": {"topic": {"type": "string"}}},
        )
        dict_resp = await mock.generate_structured(dict_struct_req)
        assert dict_resp.parsed == {"topic": "mock_topic"}

        info = mock.get_model_info()
        assert info.provider == LLMProviderName.MOCK
        assert info.is_live_capable is False

        async with mock as entered:
            assert entered is mock
        assert mock.is_closed is True
        await mock.close()
        assert mock.is_closed is True

    asyncio.run(_run())


def test_offline_mock_provider_structured_validation_error() -> None:
    async def _run() -> None:
        mock = OfflineMockLLMProvider(canned_structured={"skill": "SQL", "level": "bad-int"})
        req = LLMStructuredRequest(
            messages=[LLMMessage(role=LLMMessageRole.USER, content="Extract competency")],
            response_schema=_CompetencyPayload,
        )
        with pytest.raises(LLMResponseValidationError):
            await mock.generate_structured(req)

    asyncio.run(_run())
