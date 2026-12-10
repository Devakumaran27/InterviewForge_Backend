"""Phase B.2: Provider dispatch-boundary and SDK retry verification tests."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.ai.llm.combined_budget import CombinedBudgetError
from app.ai.llm.exceptions import (
    LLMLiveDisabledError,
    LLMRateLimitError,
    LLMResponseValidationError,
    LLMTimeoutError,
    LLMTransientError,
)
from app.ai.llm.providers.gemini import GeminiLLMProvider
from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.embeddings.models import RateLimitError, TransientServerError
from app.config import Settings
from app.schemas.llm import LLMGenerationPurpose, LLMMessage, LLMMessageRole, LLMRequest, LLMStructuredRequest
from pydantic import BaseModel, ConfigDict


class _SimpleOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str


def _make_settings(*, live_enabled: bool = False) -> Settings:
    return Settings(
        database_url="postgresql://user:pass@localhost:5432/interviewforge",
        gemini_api_key="AIzaSyFakeTestKeyForUnitTestsOnly1234567890",
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        llm_live_enabled=live_enabled,
        llm_max_retries=0,
    )


def test_direct_provider_invocation_blocked_without_authorization() -> None:
    calls = 0

    def _guard(_model: str) -> None:
        nonlocal calls
        calls += 1
        raise CombinedBudgetError("Unauthorized or exhausted budget")

    # Embedding service blocks before SDK dispatch
    fake_emb_client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(embed_content=AsyncMock())))
    emb_svc = GeminiEmbeddingService(settings=_make_settings(), client=fake_emb_client, dispatch_guard=_guard)
    with pytest.raises(CombinedBudgetError):
        asyncio.run(emb_svc.embed_query("test query"))
    assert fake_emb_client.aio.models.embed_content.await_count == 0
    assert calls == 1

    # Generation provider blocks when live disabled or unbudgeted
    gen_prov = GeminiLLMProvider(settings=_make_settings(live_enabled=False))
    req = LLMRequest(
        messages=[LLMMessage(role=LLMMessageRole.USER, content="Hello")],
        purpose=LLMGenerationPurpose.GENERAL,
    )
    with pytest.raises(LLMLiveDisabledError):
        asyncio.run(gen_prov.generate_text(req))


def test_fake_transport_errors_and_invalid_json_trigger_zero_retries_or_repairs() -> None:
    from google.genai import errors as genai_errors

    # 1. Embedding HTTP 429 -> 1 dispatch, 0 retries
    fake_429_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                embed_content=AsyncMock(side_effect=genai_errors.APIError(429, {"error": {"message": "rate limit"}}, None))
            )
        )
    )
    emb_429 = GeminiEmbeddingService(settings=_make_settings(), client=fake_429_client)
    with pytest.raises(RateLimitError):
        asyncio.run(emb_429.embed_query("test"))
    assert fake_429_client.aio.models.embed_content.await_count == 1

    # 2. Embedding HTTP 503 -> 1 dispatch, 0 retries
    fake_503_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                embed_content=AsyncMock(side_effect=genai_errors.APIError(503, {"error": {"message": "unavailable"}}, None))
            )
        )
    )
    emb_503 = GeminiEmbeddingService(settings=_make_settings(), client=fake_503_client)
    with pytest.raises(TransientServerError):
        asyncio.run(emb_503.embed_query("test"))
    assert fake_503_client.aio.models.embed_content.await_count == 1

    # 3. Generation timeout -> 1 dispatch, 0 retries
    async def _slow_gen(*_a, **_kw):  # type: ignore[no-untyped-def]
        await asyncio.sleep(0.2)
        return SimpleNamespace(text="late", candidates=[])

    fake_timeout_gen = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=AsyncMock(side_effect=_slow_gen)))
    )
    prov_to = GeminiLLMProvider(
        settings=_make_settings(live_enabled=False),
        mock_sdk_client=fake_timeout_gen,
        is_test_mock_client=True,
    )
    with pytest.raises(LLMTimeoutError):
        asyncio.run(
            prov_to.generate_text(
                LLMRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")],
                    purpose=LLMGenerationPurpose.GENERAL,
                    timeout_seconds=0.05,
                )
            )
        )
    assert fake_timeout_gen.aio.models.generate_content.await_count == 1

    # 4. Malformed structured JSON -> 1 dispatch, 0 repair calls
    bad_json_resp = SimpleNamespace(
        text="{not valid json",
        candidates=[SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(parts=[SimpleNamespace(text="{not valid json")]))],
        usage_metadata=None,
    )
    fake_bad_json = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=AsyncMock(return_value=bad_json_resp)))
    )
    prov_bad = GeminiLLMProvider(
        settings=_make_settings(live_enabled=False),
        mock_sdk_client=fake_bad_json,
        is_test_mock_client=True,
    )
    with pytest.raises(LLMResponseValidationError):
        asyncio.run(
            prov_bad.generate_structured(
                LLMStructuredRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")],
                    purpose=LLMGenerationPurpose.GENERAL,
                    response_schema=_SimpleOut,
                    schema_name="SimpleOut",
                )
            )
        )
    assert fake_bad_json.aio.models.generate_content.await_count == 1

    # 5. Generation HTTP 429 & 500 -> 1 dispatch each
    for code, exc_cls in ((429, LLMRateLimitError), (500, LLMTransientError)):
        err_client = SimpleNamespace(
            aio=SimpleNamespace(
                models=SimpleNamespace(
                    generate_content=AsyncMock(side_effect=genai_errors.APIError(code, {"error": {"message": "err"}}, None))
                )
            )
        )
        p = GeminiLLMProvider(settings=_make_settings(live_enabled=False), mock_sdk_client=err_client, is_test_mock_client=True)
        with pytest.raises(exc_cls):
            asyncio.run(p.generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")], purpose=LLMGenerationPurpose.GENERAL)))
        assert err_client.aio.models.generate_content.await_count == 1
