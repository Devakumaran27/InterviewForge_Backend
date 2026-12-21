"""Phase 13D.4 Batch 3 — Three essential offline tests for multi-LLM runtime, persistent budget, and recovery."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from app.ai.core.jd_analyzer import JobDescriptionAnalyzer
from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.exceptions import (
    LLMLiveDisabledError,
    LLMRequestBudgetExhaustedError,
    LLMTransientError,
    LLMUsageLedgerError,
)
from app.api.runtime import (
    PersistentRequestBudgetController,
    _PersistentAcceptanceBudget,
    build_authorized_live_llm_service,
    build_authorized_multi_llm_service,
)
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
    LLMUsage,
)


class _StubProvider(BaseLLMProvider):
    def __init__(self, provider: LLMProviderName, model: str, *, fail_transient: bool = False) -> None:
        self._provider = provider
        self._model = model
        self._fail_transient = fail_transient
        self.calls = 0
        self.closed = False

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
        if self._fail_transient:
            raise LLMTransientError("503", provider=self._provider.value, status_code=503)
        return LLMResponse(content=f"ok:{self._provider.value}", provider=self._provider, model=self._model, finish_reason=LLMFinishReason.STOP, usage=LLMUsage(total_tokens=10))

    async def generate_structured(self, request: LLMStructuredRequest) -> LLMStructuredResponse:
        self.calls += 1
        if self._fail_transient:
            raise LLMTransientError("503", provider=self._provider.value, status_code=503)
        parsed = request.response_schema.model_validate({
            "role_title": "Generative AI Developer",
            "seniority": "easy",
            "required_skills": ["Python", "FastAPI"],
            "preferred_skills": [],
            "responsibilities": ["Build backend"],
            "evidence_quotes": ["Python"],
            "conflicting_signals": [],
        })
        return LLMStructuredResponse(parsed=parsed, provider=self._provider, model=self._model, finish_reason=LLMFinishReason.STOP, usage=LLMUsage(total_tokens=20))

    async def close(self) -> None:
        self.closed = True


def _multi_settings(ledger_dir: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": "postgresql://user:pass@localhost:5432/db",
        "llm_usage_ledger_path": str(ledger_dir),
        "llm_live_enabled": True,
        "llm_live_explicit_authorized": True,
        "llm_free_tier_only": True,
        "llm_free_tier_confirmed": True,
        "llm_no_paid_billing_confirmed": True,
        "llm_generation_quota_verified": True,
        "llm_generation_rpm_limit": 15,
        "llm_generation_rpd_limit": 500,
        "gemini_api_key": "offline-gemini-key",
        "multi_llm_enabled": True,
        "multi_llm_live_max_requests": 5,
        "groq_enabled": True,
        "groq_api_key": "offline-groq-key",
        "groq_llm_model": "openai/gpt-oss-20b",
        "groq_account_verified": True,
        "groq_free_tier_confirmed": True,
        "groq_no_paid_billing_confirmed": True,
        "groq_quota_verified": True,
        "groq_rpm_limit": 30,
        "groq_strict_schema_verified": True,
        "groq_tool_calling_verified": True,
    }
    base.update(overrides)
    return Settings(**base)


@pytest.mark.parametrize(
    ("override", "expected_exc"),
    [
        ({"multi_llm_enabled": False}, LLMLiveDisabledError),
        ({"llm_live_explicit_authorized": False}, LLMLiveDisabledError),
        ({"multi_llm_live_max_requests": 0}, LLMRequestBudgetExhaustedError),
        ({"gemini_api_key": None, "groq_enabled": False}, LLMLiveDisabledError),
        ({"gemini_api_key": None, "groq_account_verified": False}, LLMLiveDisabledError),
        ({"gemini_api_key": None, "groq_quota_verified": False}, LLMLiveDisabledError),
    ],
)
def test_runtime_wiring_disabled_defaults_and_authorization_gates(
    tmp_path: Path, override: dict[str, Any], expected_exc: type[Exception]
) -> None:
    """Test 1: Offline defaults, authorization rejections, and clean startup/shutdown."""
    offline = Settings(database_url="postgresql://user:pass@localhost:5432/db", llm_usage_ledger_path=str(tmp_path))
    off_svc = build_authorized_live_llm_service(offline)
    assert off_svc._router is None
    asyncio.run(off_svc.close())

    bad_cfg = _multi_settings(tmp_path, **override)
    with pytest.raises(expected_exc):
        build_authorized_multi_llm_service(bad_cfg)

    ok_cfg = _multi_settings(tmp_path)
    p_gem = _StubProvider(LLMProviderName.GEMINI, ok_cfg.llm_model)
    p_groq = _StubProvider(LLMProviderName.GROQ, "openai/gpt-oss-20b")
    svc = build_authorized_multi_llm_service(ok_cfg, providers={LLMProviderName.GEMINI: p_gem, LLMProviderName.GROQ: p_groq})
    assert svc._router is not None and p_gem.calls == 0 and p_groq.calls == 0
    asyncio.run(svc.close())
    assert p_gem.closed and p_groq.closed


def test_persistent_quota_scopes_shared_budget_and_restart_safety(tmp_path: Path) -> None:
    """Test 2: Persistent shared budget across restarts, atomic consumption, and corrupt ledger."""
    cfg = _multi_settings(tmp_path, multi_llm_live_max_requests=2)
    p_gem = _StubProvider(LLMProviderName.GEMINI, cfg.llm_model, fail_transient=True)
    p_groq = _StubProvider(LLMProviderName.GROQ, "openai/gpt-oss-20b")

    svc1 = build_authorized_multi_llm_service(cfg, providers={LLMProviderName.GEMINI: p_gem, LLMProviderName.GROQ: p_groq})
    with pytest.raises(LLMRequestBudgetExhaustedError):
        asyncio.run(svc1.generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")])))
    asyncio.run(svc1.close())
    assert p_gem.calls == 2 and p_groq.calls == 0

    budget_path = tmp_path / cfg.multi_llm_budget_filename
    assert json.loads(budget_path.read_text(encoding="utf-8"))["generation_consumed"] == 2

    svc2 = build_authorized_multi_llm_service(cfg, providers={LLMProviderName.GEMINI: _StubProvider(LLMProviderName.GEMINI, cfg.llm_model), LLMProviderName.GROQ: p_groq})
    with pytest.raises(LLMRequestBudgetExhaustedError):
        asyncio.run(svc2.generate_text(LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="restart")])))
    asyncio.run(svc2.close())

    budget_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        _PersistentAcceptanceBudget(budget_path)


def test_routed_langchain_workflow_fallback_and_no_score_corruption(tmp_path: Path) -> None:
    """Test 3: JDAnalyzer LangChain LCEL executes through routed LLMService with fallback."""
    cfg = _multi_settings(tmp_path, multi_llm_live_max_requests=5)
    p_gem = _StubProvider(LLMProviderName.GEMINI, cfg.llm_model, fail_transient=True)
    p_groq = _StubProvider(LLMProviderName.GROQ, "openai/gpt-oss-20b")
    svc = build_authorized_multi_llm_service(cfg, providers={LLMProviderName.GEMINI: p_gem, LLMProviderName.GROQ: p_groq})
    analyzer = JobDescriptionAnalyzer(llm_service=svc)

    async def _run() -> None:
        res = await analyzer.analyze(JobDescriptionAnalysisRequest(
            raw_jd_text="Seeking a Generative AI Developer with Python and FastAPI skills.",
            target_role="Generative AI Developer",
        ))
        assert res.role_title == "Generative AI Developer"
        assert p_gem.calls == 2 and p_groq.calls == 1
        assert svc.request_budget.consumed_external_requests == 3
        await svc.close()

    asyncio.run(_run())
