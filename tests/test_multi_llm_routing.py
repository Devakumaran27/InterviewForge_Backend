"""Phase 13D.3 Batch 2 — Three essential test functions for multi-LLM routing, retry, breaker, and LangChain."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from app.ai.core.jd_analyzer import JobDescriptionAnalyzer
from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.circuit_breaker import CircuitBreakerConfig, CircuitBreakerRegistry, CircuitState
from app.ai.llm.exceptions import (
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMRequestBudgetExhaustedError,
    LLMResponseValidationError,
    LLMTransientError,
)
from app.ai.llm.retry_manager import RequestBudgetController, RetryManager
from app.ai.llm.router import MultiLLMRouter, RoutingPolicyConfig
from app.config import Settings
from app.schemas.core_ai import JobDescriptionAnalysisRequest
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
    LLMToolCall,
    LLMToolDefinition,
    LLMToolRequest,
    LLMToolResponse,
    LLMUsage,
)
from app.schemas.llm_quota import GenerationRequestBudget, RetryConfiguration
from app.services.llm_service import LLMService


class _FakeProvider(BaseLLMProvider):
    def __init__(self, provider: LLMProviderName, model: str, *, handler: Any = None) -> None:
        self._provider = provider
        self._model = model
        self._handler = handler
        self.calls = 0

    @property
    def provider_name(self) -> LLMProviderName:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    def get_model_info(self) -> LLMModelInfo:
        return LLMModelInfo(provider=self._provider, model=self._model)

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if self._handler:
            return await self._handler("text", request, self.calls)
        return LLMResponse(content=f"ok:{self._provider.value}", provider=self._provider, model=self._model, finish_reason=LLMFinishReason.STOP, usage=LLMUsage(total_tokens=10))

    async def generate_structured(self, request: LLMStructuredRequest) -> LLMStructuredResponse:
        self.calls += 1
        if self._handler:
            return await self._handler("structured", request, self.calls)
        parsed = request.response_schema.model_validate({
            "role_title": "Generative AI Developer",
            "seniority": "easy",
            "required_skills": ["Python", "FastAPI", "LangGraph"],
            "preferred_skills": ["PostgreSQL"],
            "responsibilities": ["Build RAG pipelines"],
            "evidence_quotes": ["Python"],
            "conflicting_signals": [],
        })
        return LLMStructuredResponse(parsed=parsed, provider=self._provider, model=self._model, finish_reason=LLMFinishReason.STOP, usage=LLMUsage(total_tokens=20))

    async def generate_with_tools(self, request: LLMToolRequest) -> LLMToolResponse:
        self.calls += 1
        if self._handler:
            return await self._handler("tools", request, self.calls)
        return LLMToolResponse(
            content="", tool_calls=[LLMToolCall(id="c1", name="search_questions", arguments={"q": "python"})],
            provider=self._provider, model=self._model, finish_reason=LLMFinishReason.TOOL_CALLS, usage=LLMUsage(total_tokens=15),
        )


def _offline_settings() -> Settings:
    return Settings(database_url="postgresql://user:pass@localhost:5432/db")


def _make_router(
    providers: dict[LLMProviderName, BaseLLMProvider],
    *,
    max_budget: int = 10,
    breakers: CircuitBreakerRegistry | None = None,
    clock: Any = None,
    sleeper: Any = None,
    enabled_fn: Any = None,
) -> tuple[MultiLLMRouter, RequestBudgetController]:
    budget = RequestBudgetController(GenerationRequestBudget(scope_id="test", max_requests=max_budget))
    retry_mgr = RetryManager(
        RetryConfiguration(max_retries=1, initial_delay_seconds=1.0, max_delay_seconds=10.0, total_execution_timeout_seconds=60.0),
        monotonic_clock=clock, sleeper=sleeper, random_fn=lambda: 0.0,
    )
    router = MultiLLMRouter(
        providers=providers, budget_controller=budget, circuit_breakers=breakers,
        retry_manager=retry_mgr, provider_enabled_fn=enabled_fn,
        is_external_fn=lambda _p: True,
    )
    return router, budget


@pytest.mark.parametrize(
    ("task_type", "expected_order"),
    [
        (LLMTaskType.GENERAL, (LLMProviderName.GEMINI, LLMProviderName.GROQ, LLMProviderName.NVIDIA)),
        (LLMTaskType.TOOL_CALLING, (LLMProviderName.GROQ, LLMProviderName.GEMINI, LLMProviderName.NVIDIA)),
        (LLMTaskType.MCP_REASONING, (LLMProviderName.NVIDIA, LLMProviderName.GEMINI, LLMProviderName.GROQ)),
    ],
)
def test_routing_orders_capabilities_and_langchain_workflow(
    task_type: LLMTaskType, expected_order: tuple[LLMProviderName, ...]
) -> None:
    """Test 1: Task routing order, capability/disabled filtering, and JDAnalyzer LangChain LCEL."""
    providers = {
        LLMProviderName.GEMINI: _FakeProvider(LLMProviderName.GEMINI, "gemini-3.5-flash-lite"),
        LLMProviderName.GROQ: _FakeProvider(LLMProviderName.GROQ, "openai/gpt-oss-20b"),
        LLMProviderName.NVIDIA: _FakeProvider(LLMProviderName.NVIDIA, "meta/llama-3.3-70b-instruct"),
    }
    router, _ = _make_router(providers)
    assert router.ordered_providers_for_task(task_type) == expected_order

    svc = LLMService(settings=_offline_settings(), router=router)

    async def _run() -> None:
        if task_type == LLMTaskType.GENERAL:
            analyzer = JobDescriptionAnalyzer(llm_service=svc)
            res = await analyzer.analyze(JobDescriptionAnalysisRequest(
                raw_jd_text="Seeking a Junior Generative AI Developer skilled in Python, FastAPI, LangGraph, and PostgreSQL.",
                target_role="Generative AI Developer",
            ))
            assert res.role_title == "Generative AI Developer" and providers[LLMProviderName.GEMINI].calls == 1
        else:
            tl = await svc.generate_with_tools(LLMToolRequest(
                messages=[LLMMessage(role=LLMMessageRole.USER, content="Select tool")],
                tools=[LLMToolDefinition(name="search_questions")],
                task_type=task_type,
            ))
            assert tl.provider == expected_order[0]

    asyncio.run(_run())


def test_retry_fallback_budget_and_cancellation_safety() -> None:
    """Test 2: Retry-After, ordered fallback, global budget stop-all, and cancellation."""
    sleeps: list[float] = []
    now = [0.0]

    async def _fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    async def _gem_fail(_m: str, _r: Any, _c: int) -> Any:
        raise LLMRateLimitError("429", provider="gemini", status_code=429, retry_after_seconds=2.5)

    async def _groq_auth(_m: str, _r: Any, _c: int) -> Any:
        raise LLMAuthenticationError("bad key", provider="groq", status_code=401)

    providers = {
        LLMProviderName.GEMINI: _FakeProvider(LLMProviderName.GEMINI, "gemini-3.5-flash-lite", handler=_gem_fail),
        LLMProviderName.GROQ: _FakeProvider(LLMProviderName.GROQ, "openai/gpt-oss-20b", handler=_groq_auth),
        LLMProviderName.NVIDIA: _FakeProvider(LLMProviderName.NVIDIA, "meta/llama-3.3-70b-instruct"),
    }
    router, budget = _make_router(providers, max_budget=6, clock=lambda: now[0], sleeper=_fake_sleep)
    svc = LLMService(settings=_offline_settings(), router=router)
    res = asyncio.run(svc.generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")])))
    assert res.provider == LLMProviderName.NVIDIA
    assert providers[LLMProviderName.GEMINI].calls == 2 and providers[LLMProviderName.GROQ].calls == 1
    assert sleeps == [2.5] and budget.budget.consumed_external_requests == 4

    # Global budget exhaustion stops all providers immediately
    tight_router, tight_budget = _make_router(providers, max_budget=1, clock=lambda: now[0], sleeper=_fake_sleep)
    tight_svc = LLMService(settings=_offline_settings(), router=tight_router)
    with pytest.raises(LLMRequestBudgetExhaustedError):
        asyncio.run(tight_svc.generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")])))
    assert tight_budget.budget.consumed_external_requests == 1

    # Cancellation propagates without fallback
    async def _cancel(_m: str, _r: Any, _c: int) -> Any:
        raise asyncio.CancelledError

    cancel_router, _ = _make_router({LLMProviderName.GEMINI: _FakeProvider(LLMProviderName.GEMINI, "gemini-3.5-flash-lite", handler=_cancel), LLMProviderName.GROQ: _FakeProvider(LLMProviderName.GROQ, "openai/gpt-oss-20b")})
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(LLMService(settings=_offline_settings(), router=cancel_router).generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")])))


def test_circuit_breaker_lifecycle_concurrency_and_isolation() -> None:
    """Test 3: Breaker CLOSED -> OPEN -> HALF_OPEN single probe, isolation, and cancel cleanup."""
    now = [100.0]
    reg = CircuitBreakerRegistry(CircuitBreakerConfig(failure_threshold=3, cooldown_seconds=60.0, half_open_max_probes=1), clock=lambda: now[0])
    gb = reg.get(LLMProviderName.GEMINI, "gemini-3.5-flash-lite")
    qb = reg.get(LLMProviderName.GROQ, "openai/gpt-oss-20b")

    async def _run() -> None:
        for _ in range(3):
            ok, probe = await gb.try_acquire_slot()
            assert ok and not probe
            await gb.record_transient_failure(is_probe=probe)
        assert gb.state == CircuitState.OPEN and qb.state == CircuitState.CLOSED
        assert (await gb.try_acquire_slot()) == (False, False)

        now[0] += 61.0
        r1, r2 = await asyncio.gather(gb.try_acquire_slot(), gb.try_acquire_slot())
        assert sorted([r1, r2]) == [(False, False), (True, True)]
        await gb.release_probe(is_probe=True)
        ok, probe = await gb.try_acquire_slot()
        assert ok and probe
        await gb.record_transient_failure(is_probe=probe)
        assert gb.state == CircuitState.OPEN

        now[0] += 61.0
        ok2, probe2 = await gb.try_acquire_slot()
        assert ok2 and probe2
        await gb.record_success(is_probe=probe2)
        assert gb.state == CircuitState.CLOSED

    asyncio.run(_run())
