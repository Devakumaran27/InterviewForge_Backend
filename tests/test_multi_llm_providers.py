"""Phase 13D.2 Batch 1 — Three essential offline test functions for multi-LLM providers."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from app.ai.llm.capabilities import ProviderCapabilityRegistry
from app.ai.llm.exceptions import (
    LLMAuthenticationError,
    LLMEmptyResponseError,
    LLMLiveDisabledError,
    LLMPermissionError,
    LLMRateLimitError,
    LLMResponseValidationError,
    LLMSchemaUnsupportedError,
    LLMTimeoutError,
    LLMTransientError,
)
from app.ai.llm.factory import LLMProviderFactory, OfflineMockLLMProvider
from app.ai.llm.providers.gemini import GeminiLLMProvider
from app.ai.llm.providers.groq import GroqLLMProvider
from app.ai.llm.providers.nvidia import NvidiaLLMProvider
from app.config import Settings
from app.schemas.llm import (
    LLMFinishReason,
    LLMMessage,
    LLMMessageRole,
    LLMProviderName,
    LLMRequest,
    LLMStructuredRequest,
    LLMToolDefinition,
    LLMToolRequest,
)


class _SampleOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    score: int


def _make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": "postgresql://user:pass@localhost:5432/db",
        "groq_api_key": "offline-groq-test-key-not-real",
        "groq_llm_model": "openai/gpt-oss-20b",
        "nvidia_api_key": "offline-nvidia-test-key-not-real",
        "nvidia_llm_model": "meta/llama-3.3-70b-instruct",
    }
    base.update(overrides)
    return Settings(**base)


def _mock_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    ("provider_name", "model", "strict_schema"),
    [
        (LLMProviderName.GROQ, "openai/gpt-oss-20b", True),
        (LLMProviderName.NVIDIA, "meta/llama-3.3-70b-instruct", False),
    ],
)
def test_provider_successful_contract(
    provider_name: LLMProviderName, model: str, strict_schema: bool
) -> None:
    """Test 1: Groq & NVIDIA async text, structured JSON, tool calls, auth, and usage."""
    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append({"url": str(request.url), "auth": request.headers.get("authorization"), "body": body})
        if "tools" in body:
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_rubric", "arguments": '{"id": "r1"}'}}]}
            finish = "tool_calls"
        elif "response_format" in body:
            msg = {"role": "assistant", "content": json.dumps({"answer": "ok", "score": 90})}
            finish = "stop"
        else:
            msg = {"role": "assistant", "content": "Normalized text response."}
            finish = "stop"
        return httpx.Response(
            200,
            json={"id": "chatcmpl_1", "model": model, "choices": [{"message": msg, "finish_reason": finish}], "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}},
        )

    settings = _make_settings()
    factory = LLMProviderFactory()

    async def _run() -> None:
        async with _mock_client(_handler) as client:
            prov = factory.create_provider(settings, provider_override=provider_name, http_client=client)
            txt = await prov.generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")], system_instruction="Be concise."))
            assert txt.provider == provider_name and txt.model == model and txt.usage.total_tokens == 20
            st = await prov.generate_structured(LLMStructuredRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Score")], response_schema=_SampleOut, require_strict_schema=strict_schema))
            assert st.parsed.score == 90 and st.finish_reason == LLMFinishReason.STOP
            tl = await prov.generate_with_tools(LLMToolRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Rubric")], tools=[LLMToolDefinition(name="get_rubric")]))
            assert len(tl.tool_calls) == 1 and tl.tool_calls[0].name == "get_rubric" and tl.tool_calls[0].arguments == {"id": "r1"}

    asyncio.run(_run())
    assert len(captured) == 3
    assert all(str(item["auth"]).startswith("Bearer ") for item in captured)


@pytest.mark.parametrize(
    ("case_name", "exc_type"),
    [
        ("http_401", LLMAuthenticationError),
        ("http_403", LLMPermissionError),
        ("http_429", LLMRateLimitError),
        ("http_503", LLMTransientError),
        ("connect_err", LLMTransientError),
        ("timeout_err", LLMTimeoutError),
        ("empty_choices", LLMEmptyResponseError),
        ("bad_json", LLMResponseValidationError),
        ("nvidia_strict_schema", LLMSchemaUnsupportedError),
        ("unknown_model_tools", LLMSchemaUnsupportedError),
    ],
)
def test_provider_failure_and_security_contract(case_name: str, exc_type: type[Exception]) -> None:
    """Test 2: Error mapping, Retry-After, capability fail-closed, zero retries, and no secret leak."""
    calls = [0]

    def _handler(_request: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if case_name == "http_401":
            return httpx.Response(401, text="invalid Bearer offline-groq-test-key-not-real")
        if case_name == "http_403":
            return httpx.Response(403, text="forbidden")
        if case_name == "http_429":
            return httpx.Response(429, headers={"Retry-After": "12"}, text="rate limited")
        if case_name == "http_503":
            return httpx.Response(503, text="upstream unavailable")
        if case_name == "connect_err":
            raise httpx.ConnectError("connection reset")
        if case_name == "timeout_err":
            raise httpx.ReadTimeout("read timed out")
        if case_name == "empty_choices":
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(200, text="not-json-body")

    settings = _make_settings()

    async def _run() -> None:
        async with _mock_client(_handler) as client:
            if case_name == "nvidia_strict_schema":
                prov = NvidiaLLMProvider(settings=settings, http_client=client)
                req: Any = LLMStructuredRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="x")], response_schema=_SampleOut, require_strict_schema=True)
                await prov.generate_structured(req)
            elif case_name == "unknown_model_tools":
                prov = GroqLLMProvider(settings=settings, model="unverified-model-x", http_client=client)
                await prov.generate_with_tools(LLMToolRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="x")], tools=[LLMToolDefinition(name="fn")]))
            else:
                prov = GroqLLMProvider(settings=settings, http_client=client)
                await prov.generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="x")]))

    with pytest.raises(exc_type) as exc_info:
        asyncio.run(_run())
    msg = str(exc_info.value)
    assert "offline-groq-test-key-not-real" not in msg and "offline-nvidia-test-key-not-real" not in msg
    if case_name == "http_429":
        assert getattr(exc_info.value, "retry_after_seconds", None) == 12.0
    assert calls[0] <= 1


def test_factory_lifecycle_and_compatibility() -> None:
    """Test 3: Factory registration, optional credentials, live disablement, client ownership, and cancel."""
    gemini_only = Settings(database_url="postgresql://user:pass@localhost:5432/db")
    factory = LLMProviderFactory()
    assert isinstance(factory.create_provider(gemini_only, provider_override=LLMProviderName.GEMINI), GeminiLLMProvider)
    assert isinstance(factory.create_provider(gemini_only, provider_override=LLMProviderName.MOCK), OfflineMockLLMProvider)

    with_keys = _make_settings()
    groq = factory.create_provider(with_keys, provider_override="groq")
    nvidia = factory.create_provider(with_keys, provider_override="nvidia")
    assert isinstance(groq, GroqLLMProvider) and isinstance(nvidia, NvidiaLLMProvider)
    assert ProviderCapabilityRegistry().resolve(LLMProviderName.GROQ, "unknown").supports_strict_json_schema is False

    with pytest.raises(LLMLiveDisabledError):
        factory.create_provider(with_keys, provider_override="groq", live_quota_authorized=True)
    with pytest.raises(LLMLiveDisabledError):
        factory.create_provider(with_keys, provider_override="nvidia", live_quota_authorized=True)

    async def _lifecycle() -> None:
        with pytest.raises(LLMLiveDisabledError):
            await groq.generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")]))
        await groq.close()
        await nvidia.close()

        async def _cancel_handler(_req: httpx.Request) -> httpx.Response:
            raise asyncio.CancelledError

        injected = _mock_client(_cancel_handler)
        prov = GroqLLMProvider(settings=with_keys, http_client=injected)
        with pytest.raises(asyncio.CancelledError):
            await prov.generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="cancel")]))
        await prov.close()
        assert not injected.is_closed
        await injected.aclose()

    asyncio.run(_lifecycle())
