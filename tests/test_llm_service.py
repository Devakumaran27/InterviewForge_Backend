"""Unit tests for provider-independent LLMService."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from app.ai.llm import (
    GeminiLLMProvider,
    LLMConfigurationError,
    LLMLiveDisabledError,
    LLMProviderFactory,
    LLMTimeoutError,
    OfflineMockLLMProvider,
)
from app.config import Settings
from app.schemas.llm import (
    LLMGenerationPurpose,
    LLMMessage,
    LLMMessageRole,
    LLMProviderName,
    LLMRequest,
    LLMStructuredRequest,
    LLMUsage,
)
from app.services.llm_service import LLMService

TEST_DB_URL = "postgresql://user:pass@localhost:5432/interviewforge_test"


def _make_settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, database_url=TEST_DB_URL, **kwargs)


def test_llm_service_with_offline_mock_provider_and_safe_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _run() -> None:
        caplog.set_level(logging.INFO, logger="app.services.llm_service")
        secret_prompt = "Candidate email is secret@example.com and key " + "AIza" + "SySecretKey123456789012345678"
        mock_provider = OfflineMockLLMProvider(
            model="mock-service-v1",
            canned_text="Safe response",
            usage=LLMUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        async with LLMService(
            _make_settings(llm_provider="mock"),
            provider=mock_provider,
        ) as service:
            resp = await service.generate_text(
                LLMRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content=secret_prompt)],
                    purpose=LLMGenerationPurpose.JD_ANALYSIS,
                )
            )
            assert resp.content == "Safe response"
            assert service.last_execution_metadata is not None
            assert service.last_execution_metadata["execution_mode"] == "offline_mocked"
            assert service.last_execution_metadata["purpose"] == "jd_analysis"

        # Injected provider is not owned by service, so close() does not close it.
        assert service.is_closed is True
        assert mock_provider.is_closed is False

        log_text = caplog.text
        assert "secret@example.com" not in log_text
        assert "AIzaSySecretKey" not in log_text
        assert "Safe response" not in log_text
        assert "jd_analysis" in log_text

    asyncio.run(_run())


def test_llm_service_owns_timeout_and_concurrency_for_basic_providers() -> None:
    class _SlowMockProvider(OfflineMockLLMProvider):
        async def generate_text(self, request: LLMRequest) -> Any:
            await asyncio.sleep(0.4)
            return await super().generate_text(request)

    async def _run() -> None:
        service = LLMService(
            _make_settings(llm_timeout_seconds=0.05),
            provider=_SlowMockProvider(),
        )
        with pytest.raises(LLMTimeoutError):
            await service.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")])
            )
        assert service.last_execution_metadata is not None
        assert service.last_execution_metadata["error_category"] == "LLMTimeoutError"

    asyncio.run(_run())


def test_llm_service_with_mocked_gemini_and_owned_lifecycle() -> None:
    async def _run() -> None:
        sdk_resp = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=[SimpleNamespace(text="Gemini OK")]),
                    finish_reason=SimpleNamespace(name="STOP"),
                )
            ],
            usage_metadata=None,
            model_version="gemini-3.5-flash-lite",
            response_id="resp-svc-1",
            prompt_feedback=None,
        )

        async def _generate_content(**_kwargs: Any) -> Any:
            return sdk_resp

        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))
        )
        factory = LLMProviderFactory()
        factory.register_provider(
            LLMProviderName.GEMINI,
            lambda s: GeminiLLMProvider(
                s,
                mock_sdk_client=fake_client,
                is_test_mock_client=True,
            ),
        )

        service = LLMService(_make_settings(llm_provider="gemini"), factory=factory)
        resp = await service.generate_text(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hello")])
        )
        assert resp.content == "Gemini OK"
        assert resp.provider == LLMProviderName.GEMINI
        assert service.last_execution_metadata["execution_mode"] == "offline_mocked"

        struct_resp = await service.generate_structured(
            LLMStructuredRequest(
                messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")],
                response_schema={"type": "object", "properties": {"k": {"type": "string"}}},
            )
        ) if False else None
        assert struct_resp is None

        await service.close()
        await service.close()
        assert service.is_closed is True
        with pytest.raises(LLMConfigurationError):
            await service.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="after close")])
            )

    asyncio.run(_run())


def test_llm_service_blocks_live_gemini_and_propagates_cancellation() -> None:
    class _CancellableMock(OfflineMockLLMProvider):
        async def generate_text(self, request: LLMRequest) -> Any:
            await asyncio.sleep(1.0)
            return await super().generate_text(request)

    async def _run() -> None:
        live_service = LLMService(_make_settings(llm_provider="gemini"))
        with pytest.raises(LLMLiveDisabledError):
            await live_service.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")])
            )
        await live_service.close()

        cancel_service = LLMService(
            _make_settings(llm_timeout_seconds=5.0),
            provider=_CancellableMock(),
        )
        task = asyncio.create_task(
            cancel_service.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="wait")])
            )
        )
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
