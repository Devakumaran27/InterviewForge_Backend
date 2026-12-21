"""Phase 13D.5.3 — Three essential offline tests for TPD enforcement, reset isolation, and runtime integration."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.capabilities import ProviderCapabilityRegistry
from app.ai.llm.circuit_breaker import CircuitBreakerConfig, CircuitBreakerRegistry
from app.ai.llm.exceptions import LLMQuotaWaitExceededError
from app.ai.llm.quota_manager import GenerationQuotaManager
from app.ai.llm.router import MultiLLMRouter
from app.api.runtime import (
    PersistentRequestBudgetController,
    _PersistentAcceptanceBudget,
    _build_provider_quota_cfg,
)
from app.config import Settings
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
from app.services.llm_service import LLMService
from app.schemas.llm_quota import GenerationQuotaConfiguration, GenerationRequestBudget


class _MockProvider(BaseLLMProvider):
    def __init__(self, provider: LLMProviderName, model: str) -> None:
        self._provider, self._model = provider, model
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
        return LLMResponse(
            content="ok",
            model=self._model,
            provider=self._provider,
            finish_reason=LLMFinishReason.STOP,
            usage=LLMUsage(total_tokens=15),
        )

    async def generate_structured(self, request: LLMStructuredRequest[Any]) -> LLMStructuredResponse[Any]:
        raise NotImplementedError


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": "postgresql://postgres:offline@localhost:5432/testdb",
        "gemini_api_key": "offline-gemini-key",
        "groq_api_key": "offline-groq-key",
        "nvidia_api_key": "offline-nvidia-key",
        "groq_llm_model": "openai/gpt-oss-20b",
        "nvidia_llm_model": "nvidia/nemotron-3.5-bolt-e4b",
        "groq_enabled": True,
        "groq_account_verified": True,
        "groq_free_tier_confirmed": True,
        "groq_no_paid_billing_confirmed": True,
        "groq_quota_verified": True,
        "groq_rpm_limit": 10,
        "groq_tpm_limit": 8000,
        "groq_rpd_limit": 100,
        "groq_tpd_limit": 200000,
        "groq_daily_reset_timezone": "UTC",
        "groq_tool_calling_verified": True,
        "nvidia_enabled": True,
        "nvidia_account_verified": True,
        "nvidia_free_tier_confirmed": True,
        "nvidia_no_paid_billing_confirmed": True,
        "nvidia_quota_verified": True,
        "nvidia_rpm_limit": 10,
        "nvidia_daily_reset_timezone": "UTC",
        "nvidia_tool_calling_verified": True,
        "llm_generation_quota_verified": True,
        "llm_generation_rpm_limit": 15,
        "llm_generation_rpd_limit": 100,
        "llm_usage_ledger_path": str(tmp_path),
    }
    base.update(overrides)
    return Settings(**base)


def test_tpd_enforcement_and_conservative_reconciliation(tmp_path: Path) -> None:
    """Verify TPD reservation, actual/uncertain reconciliation, and dispatch blocking."""
    cfg = GenerationQuotaConfiguration(
        provider="groq", model="openai/gpt-oss-20b", quota_bucket_id="groq:org:default",
        tpd_limit=1000, safety_margin=0.20, daily_reset_timezone="UTC", quota_verified=True,
    )
    qm = GenerationQuotaManager(cfg, ledger_dir=tmp_path, execution_mode="offline_mocked")

    async def _run() -> None:
        try:
            r1 = await qm.reserve(request_id="req-1", estimated_tokens=400)
            await qm.mark_dispatched(r1.reservation_id)
            await qm.reconcile(r1.reservation_id, LLMUsage(total_tokens=450), reached_provider=True)
            r2 = await qm.reserve(request_id="req-2", estimated_tokens=300)
            await qm.mark_dispatched(r2.reservation_id)
            await qm.reconcile(r2.reservation_id, None, reached_provider=True)
            snap = await qm.snapshot()
            assert snap.tpd_used == 750 and snap.effective_tpd_limit == 800 and snap.uncertain_reservations_count == 1
            with pytest.raises(LLMQuotaWaitExceededError) as exc:
                await qm.reserve(request_id="req-3", estimated_tokens=100)
            assert exc.value.status_code == 429
        finally:
            qm.close()

    asyncio.run(_run())


@pytest.mark.parametrize("bad_tz", ["Invalid/Zone", "   ", "Mars/Olympus"])
def test_provider_reset_isolation_and_timezone_validation(tmp_path: Path, bad_tz: str) -> None:
    """Verify invalid timezones fail closed and UTC vs PT buckets isolate & preserve resets."""
    with pytest.raises(ValueError):
        _make_settings(tmp_path, groq_daily_reset_timezone=bad_tz)
    with pytest.raises(ValueError):
        GenerationQuotaConfiguration(provider="nvidia", model="m", quota_bucket_id="b", daily_reset_timezone=bad_tz)
    clock = [datetime(2026, 12, 21, 23, 30, tzinfo=timezone.utc)]
    groq_cfg = GenerationQuotaConfiguration(provider="groq", model="openai/gpt-oss-20b", quota_bucket_id="groq:org:default", tpd_limit=1000, daily_reset_timezone="UTC")
    gem_cfg = GenerationQuotaConfiguration(provider="gemini", model="gemini-3.5-flash-lite", quota_bucket_id="gemini:default:m", rpd_limit=10, daily_reset_timezone="America/Los_Angeles")
    g_qm = GenerationQuotaManager(groq_cfg, ledger_dir=tmp_path, utc_clock=lambda: clock[0])
    m_qm = GenerationQuotaManager(gem_cfg, ledger_dir=tmp_path, utc_clock=lambda: clock[0])

    async def _run() -> None:
        try:
            r_g = await g_qm.reserve(request_id="g1", estimated_tokens=200)
            await g_qm.reconcile(r_g.reservation_id, LLMUsage(total_tokens=200), reached_provider=True)
            r_m = await m_qm.reserve(request_id="m1", estimated_tokens=50)
            await m_qm.reconcile(r_m.reservation_id, LLMUsage(total_tokens=50), reached_provider=True)
            clock[0] = datetime(2026, 12, 22, 1, 0, tzinfo=timezone.utc)
            assert (await g_qm.snapshot()).daily_window_date == "2026-12-22" and (await g_qm.snapshot()).tpd_used == 0
            assert (await m_qm.snapshot()).daily_window_date == "2026-12-21" and (await m_qm.snapshot()).rpd_used == 1
        finally:
            g_qm.close(); m_qm.close()
        g_reopened = GenerationQuotaManager(groq_cfg, ledger_dir=tmp_path, utc_clock=lambda: clock[0])
        try:
            assert (await g_reopened.snapshot()).daily_window_date == "2026-12-22"
        finally:
            g_reopened.close()

    asyncio.run(_run())


def test_runtime_tpd_reset_and_bounded_fallback_integration(tmp_path: Path) -> None:
    """Verify config propagation, zero-dispatch TPD fallback, and shared attempt accounting."""
    settings = _make_settings(tmp_path, groq_tpd_limit=100)
    groq_cfg = _build_provider_quota_cfg(settings, LLMProviderName.GROQ)
    nvidia_cfg = _build_provider_quota_cfg(settings, LLMProviderName.NVIDIA)
    gem_cfg = _build_provider_quota_cfg(settings, LLMProviderName.GEMINI)
    assert groq_cfg.tpd_limit == 100 and groq_cfg.daily_reset_timezone == "UTC"
    assert nvidia_cfg.tpd_limit is None and nvidia_cfg.daily_reset_timezone == "UTC"
    assert gem_cfg.daily_reset_timezone == "America/Los_Angeles"
    groq_qm = GenerationQuotaManager(groq_cfg, ledger_dir=tmp_path)
    gem_qm = GenerationQuotaManager(gem_cfg, ledger_dir=tmp_path)
    groq_prov, gem_prov = _MockProvider(LLMProviderName.GROQ, "openai/gpt-oss-20b"), _MockProvider(LLMProviderName.GEMINI, "gemini-3.5-flash-lite")

    async def _run() -> None:
        try:
            r0 = await groq_qm.reserve(request_id="seed", estimated_tokens=70)
            await groq_qm.reconcile(r0.reservation_id, LLMUsage(total_tokens=70), reached_provider=True)
            store = _PersistentAcceptanceBudget(tmp_path / "multi_test_budget.json")
            budget = GenerationRequestBudget(scope_id="test", max_requests=5, consumed_external_requests=0)
            router = MultiLLMRouter(
                providers={LLMProviderName.GROQ: groq_prov, LLMProviderName.GEMINI: gem_prov},
                budget_controller=PersistentRequestBudgetController(budget, store=store),
                capability_registry=ProviderCapabilityRegistry(),
                circuit_breakers=CircuitBreakerRegistry(CircuitBreakerConfig()),
                quota_managers={LLMProviderName.GROQ: groq_qm, LLMProviderName.GEMINI: gem_qm},
            )
            svc = LLMService(settings=settings, router=router)
            res = await svc.generate_text(
                LLMRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="hello")],
                    max_output_tokens=50,
                    task_type=LLMTaskType.TOOL_CALLING,
                ),
            )
            assert res.provider == LLMProviderName.GEMINI and groq_prov.calls == 0 and gem_prov.calls == 1 and store.generation_consumed == 2
        finally:
            groq_qm.close(); gem_qm.close()

    asyncio.run(_run())
