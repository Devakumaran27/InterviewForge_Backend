"""Phase 13D.5.6.1 — Three essential offline tests for live provider compatibility."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.circuit_breaker import CircuitBreakerConfig, CircuitBreakerRegistry
from app.ai.llm.exceptions import (
    LLMConfigurationError,
    LLMResponseValidationError,
    LLMSchemaUnsupportedError,
    LLMServiceError,
    LLMTimeoutError,
)
from app.ai.llm.providers.groq import GroqLLMProvider
from app.ai.llm.providers.openai_compat import _normalize_strict_json_schema
from app.ai.llm.retry_manager import RequestBudgetController
from app.ai.llm.router import MultiLLMRouter, RoutingPolicyConfig
from app.schemas.core_ai import LLMAnswerAnalysisOutput, LLMQuestionFormulationOutput
from app.schemas.llm import (
    LLMFinishReason,
    LLMMessage,
    LLMMessageRole,
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMTaskType,
    LLMUsage,
)
from app.schemas.llm_quota import GenerationRequestBudget


class _DictSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    purpose: str = Field(..., min_length=5, max_length=400)
    note: str | None = None


class _RecursiveNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str
    child: _RecursiveNode | None = None


class _SlowOrFailingStub(BaseLLMProvider):
    def __init__(self, provider: LLMProviderName, model: str, *, delay_s: float = 0.0, fail: bool = False) -> None:
        self._provider, self._model, self._delay_s, self._fail = provider, model, delay_s, fail
        self.calls = 0

    @property
    def provider_name(self) -> LLMProviderName:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    def get_model_info(self, model: str | None = None) -> LLMModelInfo:
        return LLMModelInfo(provider=self._provider, model=model or self._model)

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        if self._fail:
            raise LLMTimeoutError("Simulated failure", provider=self._provider.value)
        return LLMResponse(content="ok", provider=self._provider, model=self._model, finish_reason=LLMFinishReason.STOP, usage=LLMUsage(total_tokens=10))

    async def generate_structured(self, request: LLMStructuredRequest[Any]) -> LLMStructuredResponse[Any]:
        raise NotImplementedError


def test_provider_compatible_structured_output() -> None:
    """Test 1: Normalize synthetic & production schemas while keeping original Pydantic authority."""
    orig_before = json.dumps(LLMAnswerAnalysisOutput.model_json_schema(), sort_keys=True)
    for model_cls in (_DictSummary, LLMAnswerAnalysisOutput, LLMQuestionFormulationOutput):
        norm = _normalize_strict_json_schema(model_cls, provider_val="groq")
        assert "$defs" not in norm and norm["additionalProperties"] is False
        assert set(norm["required"]) == set(norm["properties"].keys())
    assert json.dumps(LLMAnswerAnalysisOutput.model_json_schema(), sort_keys=True) == orig_before

    captured: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        captured.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(200, json={"id": "c1", "model": "openai/gpt-oss-20b", "choices": [{"finish_reason": "stop", "message": {"content": '{"purpose":"Maps keys to values.","note":null}'}}], "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}})

    async def _run() -> None:
        prov = GroqLLMProvider(api_key="offline-key", model="openai/gpt-oss-20b", http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)))
        try:
            res = await prov.generate_structured(LLMStructuredRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")], response_schema=_DictSummary))
            assert res.parsed.purpose == "Maps keys to values." and res.parsed.note is None
            rf = captured[0]["response_format"]["json_schema"]
            assert rf["strict"] is True and "minLength" not in rf["schema"]["properties"]["purpose"]
        finally:
            await prov.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("status_code", "content", "schema_cls", "exc_type"),
    [
        (200, "{not-json", _DictSummary, LLMResponseValidationError),
        (200, '{"purpose":"hi","note":null}', _DictSummary, LLMResponseValidationError),
        (200, '{"concept_assessments":[],"strengths":[],"misconceptions":[],"missing_concepts":[],"answer_relevance":"on_topic","assessment_summary":"valid summary"}', LLMAnswerAnalysisOutput, LLMResponseValidationError),
        (200, '{"question_text":"Explain Python dicts clearly.","preserves_original_scope":true,"target_concepts":["dicts"],"extra":1}', LLMQuestionFormulationOutput, LLMResponseValidationError),
        (200, "{}", _RecursiveNode, LLMSchemaUnsupportedError),
        (400, '{"error":"bad_schema"}', _DictSummary, LLMConfigurationError),
    ],
)
def test_invalid_output_and_provider_rejection_safety(
    status_code: int, content: str, schema_cls: type[BaseModel], exc_type: type[Exception]
) -> None:
    """Test 2: Malformed JSON, Pydantic violations, extra fields, recursive schemas, and HTTP 400 fail safely."""

    def _handler(_: httpx.Request) -> httpx.Response:
        if status_code >= 400:
            return httpx.Response(status_code, json={"error": "rejected"})
        return httpx.Response(200, json={"id": "c2", "model": "openai/gpt-oss-20b", "choices": [{"finish_reason": "stop", "message": {"content": content}}]})

    async def _run() -> None:
        prov = GroqLLMProvider(api_key="offline-key", model="openai/gpt-oss-20b", http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)))
        try:
            with pytest.raises(exc_type):
                await prov.generate_structured(LLMStructuredRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")], response_schema=schema_cls))
        finally:
            await prov.close()

    asyncio.run(_run())


def test_slow_primary_timeout_preserves_bounded_fallback_and_observability() -> None:
    """Test 3: Slow primary times out early, preserves fallback deadline, and retains failure trail."""
    policy = RoutingPolicyConfig(total_deadline_seconds=0.6, fallback_attempt_cap_seconds=0.18, fallback_reserve_seconds=0.22, initial_backoff_seconds=0.01)

    async def _run() -> None:
        slow_gem = _SlowOrFailingStub(LLMProviderName.GEMINI, "gemini-3.5-flash-lite", delay_s=1.0)
        fast_groq = _SlowOrFailingStub(LLMProviderName.GROQ, "openai/gpt-oss-20b")
        router = MultiLLMRouter(
            providers={LLMProviderName.GEMINI: slow_gem, LLMProviderName.GROQ: fast_groq},
            budget_controller=RequestBudgetController(GenerationRequestBudget(scope_id="t", max_requests=5)),
            circuit_breakers=CircuitBreakerRegistry(CircuitBreakerConfig()),
            policy=policy,
        )
        res = await router.execute(
            request_id="req-slow", request=LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")], task_type=LLMTaskType.GENERAL),
            estimated_tokens=20, attempt_timeout_seconds=1.0, operation_fn=lambda p, t: _call_text(p),
        )
        assert res.provider == LLMProviderName.GROQ and 1 <= slow_gem.calls <= 2 and fast_groq.calls == 1

        fail_gem = _SlowOrFailingStub(LLMProviderName.GEMINI, "gemini-3.5-flash-lite", fail=True)
        fail_groq = _SlowOrFailingStub(LLMProviderName.GROQ, "openai/gpt-oss-20b", fail=True)
        router2 = MultiLLMRouter(
            providers={LLMProviderName.GEMINI: fail_gem, LLMProviderName.GROQ: fail_groq},
            budget_controller=RequestBudgetController(GenerationRequestBudget(scope_id="t2", max_requests=6)),
            circuit_breakers=CircuitBreakerRegistry(CircuitBreakerConfig()),
            policy=policy,
        )
        with pytest.raises(LLMServiceError) as exc_info:
            await router2.execute(
                request_id="req-all-fail", request=LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")], task_type=LLMTaskType.GENERAL),
                estimated_tokens=20, attempt_timeout_seconds=0.5, operation_fn=lambda p, t: _call_text(p),
            )
        trail = getattr(exc_info.value, "provider_failures", ())
        assert any(e["provider"] == "gemini" and e["error_category"] == "LLMTimeoutError" for e in trail)

    asyncio.run(_run())


async def _call_text(provider: BaseLLMProvider) -> tuple[LLMResponse, LLMUsage | None]:
    resp = await provider.generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")]))
    return resp, resp.usage
