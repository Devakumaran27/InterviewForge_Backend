"""Offline unit tests for GeminiLLMProvider with mocked google-genai SDK clients."""

from __future__ import annotations

import asyncio
import socket
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors
from google.genai import types

from app.ai.llm import (
    GeminiLLMProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMContentFilteredError,
    LLMDailyQuotaExhaustedError,
    LLMLiveDisabledError,
    LLMProviderFactory,
    LLMRateLimitError,
    LLMResponseValidationError,
    LLMSchemaUnsupportedError,
    LLMTimeoutError,
    LLMTransientError,
)
from app.config import Settings
from app.schemas.llm import (
    LLMFinishReason,
    LLMMessage,
    LLMMessageRole,
    LLMProviderName,
    LLMRequest,
    LLMStructuredRequest,
)

TEST_DB_URL = "postgresql://user:pass@localhost:5432/interviewforge_test"


def _make_settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, database_url=TEST_DB_URL, **kwargs)


def _make_sdk_response(
    *,
    parts_text: list[str] | None = None,
    finish_reason: str | None = "STOP",
    prompt_tokens: int | None = 15,
    output_tokens: int | None = 25,
    total_tokens: int | None = 40,
    cached_tokens: int | None = 5,
    reasoning_tokens: int | None = 3,
    model_version: str | None = "gemini-3.5-flash-lite",
    response_id: str | None = "resp-123",
    block_reason: str | None = None,
    no_candidates: bool = False,
) -> Any:
    usage_metadata = None
    if any(
        val is not None
        for val in (
            prompt_tokens,
            output_tokens,
            total_tokens,
            cached_tokens,
            reasoning_tokens,
        )
    ):
        usage_metadata = SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            total_token_count=total_tokens,
            cached_content_token_count=cached_tokens,
            thoughts_token_count=reasoning_tokens,
        )

    candidates = []
    if not no_candidates:
        parts = [SimpleNamespace(text=t) for t in (parts_text if parts_text is not None else ["Hello!"])]
        candidates.append(
            SimpleNamespace(
                content=SimpleNamespace(parts=parts),
                finish_reason=SimpleNamespace(name=finish_reason)
                if finish_reason is not None
                else None,
            )
        )

    prompt_feedback = (
        SimpleNamespace(block_reason=SimpleNamespace(name=block_reason))
        if block_reason is not None
        else None
    )
    return SimpleNamespace(
        candidates=candidates,
        usage_metadata=usage_metadata,
        model_version=model_version,
        response_id=response_id,
        prompt_feedback=prompt_feedback,
    )


class _RecordingMockClient:
    def __init__(self, handler: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self._handler = handler
        self.aio = SimpleNamespace(
            models=SimpleNamespace(generate_content=self._generate_content)
        )

    async def _generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._handler(kwargs)
        if asyncio.iscoroutine(result):
            return await result
        return result

    def close(self) -> None:
        self.closed = True


def test_gemini_provider_successful_generation_and_mapping() -> None:
    async def _run() -> None:
        sdk_resp = _make_sdk_response(parts_text=["Part 1 ", "Part 2"])
        client = _RecordingMockClient(lambda _kw: sdk_resp)
        provider = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=client,
            is_test_mock_client=True,
        )
        req = LLMRequest(
            system_instruction="Be concise.",
            messages=[
                LLMMessage(role=LLMMessageRole.USER, content="Hi"),
                LLMMessage(role=LLMMessageRole.ASSISTANT, content="Hello!"),
                LLMMessage(role=LLMMessageRole.USER, content="Explain indexes."),
            ],
            model="gemini-3.5-flash-lite",
            temperature=0.1,
            max_output_tokens=512,
        )
        resp = await provider.generate_text(req)

        assert resp.content == "Part 1 Part 2"
        assert resp.provider == LLMProviderName.GEMINI
        assert resp.requested_model == "gemini-3.5-flash-lite"
        assert resp.model == "gemini-3.5-flash-lite"
        assert resp.finish_reason == LLMFinishReason.STOP
        assert resp.usage.prompt_tokens == 15
        assert resp.usage.completion_tokens == 25
        assert resp.usage.total_tokens == 40
        assert resp.usage.cached_input_tokens == 5
        assert resp.usage.reasoning_tokens == 3
        assert resp.request_id == "resp-123"
        assert resp.latency_ms is not None and resp.latency_ms >= 0.0

        call = client.calls[0]
        assert call["model"] == "gemini-3.5-flash-lite"
        assert [c.role for c in call["contents"]] == ["user", "model", "user"]
        assert [c.parts[0].text for c in call["contents"]] == [
            "Hi",
            "Hello!",
            "Explain indexes.",
        ]
        assert call["config"].system_instruction == "Be concise."
        assert call["config"].temperature == 0.1
        assert call["config"].max_output_tokens == 512

    asyncio.run(_run())


def test_gemini_provider_rejects_system_role_in_messages_and_tools() -> None:
    async def _run() -> None:
        client = _RecordingMockClient(lambda _kw: _make_sdk_response())
        provider = GeminiLLMProvider(
            _make_settings(), mock_sdk_client=client, is_test_mock_client=True
        )

        with pytest.raises(LLMConfigurationError, match="system_instruction"):
            await provider.generate_text(
                LLMRequest(
                    messages=[LLMMessage(role=LLMMessageRole.SYSTEM, content="override")]
                )
            )

        with pytest.raises(LLMConfigurationError, match="Tool calling"):
            await provider.generate_text(
                LLMRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="hello")],
                    metadata={"tools": ["search"]},
                )
            )

    asyncio.run(_run())


def test_gemini_provider_missing_usage_and_finish_reasons() -> None:
    async def _run() -> None:
        no_usage_resp = _make_sdk_response(
            prompt_tokens=None,
            output_tokens=None,
            total_tokens=None,
            cached_tokens=None,
            reasoning_tokens=None,
            finish_reason="MAX_TOKENS",
        )
        client = _RecordingMockClient(lambda _kw: no_usage_resp)
        provider = GeminiLLMProvider(
            _make_settings(), mock_sdk_client=client, is_test_mock_client=True
        )
        resp = await provider.generate_text(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Long text")])
        )
        assert resp.finish_reason == LLMFinishReason.MAX_TOKENS
        assert resp.raw_metadata["truncated"] is True
        assert resp.usage.prompt_tokens is None
        assert resp.usage.completion_tokens is None
        assert resp.usage.total_tokens is None

        unknown_finish_client = _RecordingMockClient(
            lambda _kw: _make_sdk_response(finish_reason="FUTURE_REASON")
        )
        provider2 = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=unknown_finish_client,
            is_test_mock_client=True,
        )
        resp2 = await provider2.generate_text(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")])
        )
        assert resp2.finish_reason == LLMFinishReason.UNKNOWN

    asyncio.run(_run())


def test_gemini_provider_empty_and_safety_responses_fail() -> None:
    async def _run() -> None:
        for bad_resp, expected_exc in [
            (_make_sdk_response(no_candidates=True), LLMResponseValidationError),
            (_make_sdk_response(parts_text=["   "]), LLMResponseValidationError),
            (_make_sdk_response(finish_reason="SAFETY"), LLMContentFilteredError),
            (_make_sdk_response(block_reason="SAFETY"), LLMContentFilteredError),
        ]:
            client = _RecordingMockClient(lambda _kw, r=bad_resp: r)
            provider = GeminiLLMProvider(
                _make_settings(), mock_sdk_client=client, is_test_mock_client=True
            )
            with pytest.raises(expected_exc):
                await provider.generate_text(
                    LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="test")])
                )

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("code", "message", "expected_exc"),
    [
        (400, "Invalid argument", LLMConfigurationError),
        (401, "Invalid API key " + "AIza" + "SySecretKey123456789012345678", LLMAuthenticationError),
        (403, "Permission denied", LLMAuthenticationError),
        (404, "Model not found", LLMConfigurationError),
        (429, "Rate limit exceeded", LLMRateLimitError),
        (429, "Quota exceeded per day (RPD)", LLMDailyQuotaExhaustedError),
        (503, "Service unavailable", LLMTransientError),
    ],
)
def test_gemini_provider_api_error_classification_and_sanitization(
    code: int, message: str, expected_exc: type[Exception]
) -> None:
    async def _run() -> None:
        def _raise(_kw: Any) -> None:
            raise genai_errors.APIError(
                code=code,
                response_json={"error": {"message": message, "status": "ERROR"}},
            )

        client = _RecordingMockClient(_raise)
        provider = GeminiLLMProvider(
            _make_settings(), mock_sdk_client=client, is_test_mock_client=True
        )
        with pytest.raises(expected_exc) as exc_info:
            await provider.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="test")])
            )
        assert "AIzaSySecretKey" not in str(exc_info.value)

    asyncio.run(_run())


def test_gemini_provider_network_timeout_and_cancellation() -> None:
    async def _run() -> None:
        def _raise_dns(_kw: Any) -> None:
            raise socket.gaierror("DNS resolution failed")

        dns_provider = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_RecordingMockClient(_raise_dns),
            is_test_mock_client=True,
        )
        with pytest.raises(LLMTransientError):
            await dns_provider.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="test")])
            )

        async def _slow(_kw: Any) -> Any:
            await asyncio.sleep(0.5)
            return _make_sdk_response()

        timeout_provider = GeminiLLMProvider(
            _make_settings(llm_timeout_seconds=0.05),
            mock_sdk_client=_RecordingMockClient(_slow),
            is_test_mock_client=True,
        )
        with pytest.raises(LLMTimeoutError):
            await timeout_provider.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="test")])
            )

        cancel_provider = GeminiLLMProvider(
            _make_settings(llm_timeout_seconds=5.0),
            mock_sdk_client=_RecordingMockClient(_slow),
            is_test_mock_client=True,
        )
        task = asyncio.create_task(
            cancel_provider.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="test")])
            )
        )
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())


def test_gemini_provider_concurrency_enforcement() -> None:
    async def _run() -> None:
        in_flight = 0
        max_in_flight = 0

        async def _handler(_kw: Any) -> Any:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.03)
            in_flight -= 1
            return _make_sdk_response()

        client = _RecordingMockClient(_handler)
        provider = GeminiLLMProvider(
            _make_settings(llm_max_concurrency=2),
            mock_sdk_client=client,
            is_test_mock_client=True,
        )
        req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="test")])
        await asyncio.gather(*(provider.generate_text(req) for _ in range(5)))
        assert max_in_flight <= 2

    asyncio.run(_run())


def test_gemini_provider_fail_closed_gates_lifecycle_and_structured_deferred(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import google.genai

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Real genai.Client must not be constructed when live is blocked.")

    monkeypatch.setattr(google.genai, "Client", _forbid)

    async def _run() -> None:
        # 1. Default LLM_LIVE_ENABLED=false blocks real execution
        factory = LLMProviderFactory()
        provider = factory.create_provider(_make_settings(llm_provider="gemini"))
        req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")])
        with pytest.raises(LLMLiveDisabledError):
            await provider.generate_text(req)

        # 2. Even LLM_LIVE_ENABLED=true alone does not bypass Phase 5.6 quota gate
        live_only_provider = GeminiLLMProvider(_make_settings(llm_live_enabled=True))
        with pytest.raises(LLMLiveDisabledError):
            await live_only_provider.generate_text(req)

        # 3. Arbitrary injected client without is_test_mock_client=True is not trusted
        untrusted = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_RecordingMockClient(lambda _kw: _make_sdk_response()),
            is_test_mock_client=False,
        )
        with pytest.raises(LLMLiveDisabledError):
            await untrusted.generate_text(req)

        # 4. Arbitrary dict schema is rejected with LLMSchemaUnsupportedError
        with pytest.raises(LLMSchemaUnsupportedError):
            await provider.generate_structured(
                LLMStructuredRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")],
                    response_schema={"type": "object", "properties": {"a": {"type": "string"}}},
                )
            )

        # 5. Idempotent close and post-close rejection
        await provider.close()
        await provider.close()
        assert provider.is_closed is True
        with pytest.raises(LLMConfigurationError, match="closed"):
            await provider.generate_text(req)

    asyncio.run(_run())
