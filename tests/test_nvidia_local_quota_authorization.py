"""Phase 13D.5.4.1 — Three essential offline tests for NVIDIA local-cap authorization."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.exceptions import (
    LLMLiveDisabledError,
    LLMRequestBudgetExhaustedError,
)
from app.ai.llm.execution_guard import LiveExecutionGuard
from app.ai.llm.factory import LLMProviderFactory
from app.api.runtime import build_authorized_multi_llm_service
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
from pydantic import BaseModel


class _SampleSchema(BaseModel):
    answer: str


class _StubProvider(BaseLLMProvider):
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
            usage=LLMUsage(total_tokens=20),
        )

    async def generate_structured(self, request: LLMStructuredRequest[Any]) -> LLMStructuredResponse[Any]:
        self.calls += 1
        return LLMStructuredResponse(
            parsed=_SampleSchema(answer="ok"),
            raw_text='{"answer":"ok"}',
            model=self._model,
            provider=self._provider,
            finish_reason=LLMFinishReason.STOP,
            usage=LLMUsage(total_tokens=20),
        )


def _nvidia_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": "postgresql://postgres:offline@localhost:5432/testdb",
        "multi_llm_enabled": True,
        "llm_live_enabled": True,
        "llm_live_explicit_authorized": True,
        "llm_free_tier_only": True,
        "llm_free_tier_confirmed": True,
        "llm_no_paid_billing_confirmed": True,
        "multi_llm_live_max_requests": 5,
        "nvidia_api_key": "offline-nvidia-key",
        "nvidia_llm_model": "nvidia/nemotron-3.5-bolt-e4b",
        "nvidia_enabled": True,
        "nvidia_account_verified": True,
        "nvidia_free_tier_confirmed": True,
        "nvidia_no_paid_billing_confirmed": True,
        "nvidia_quota_verified": False,
        "nvidia_local_quota_caps_enabled": True,
        "nvidia_local_quota_caps_approved": True,
        "nvidia_rpm_limit": 10,
        "nvidia_tpm_limit": 8000,
        "nvidia_rpd_limit": 50,
        "nvidia_tpd_limit": 100000,
        "nvidia_daily_reset_timezone": "UTC",
        "nvidia_strict_schema_verified": False,
        "nvidia_tool_calling_verified": True,
        "llm_usage_ledger_path": str(tmp_path),
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def test_nvidia_authorized_local_caps_with_quota_verified_false(tmp_path: Path) -> None:
    """Test 1: NVIDIA is eligible via approved local caps while nvidia_quota_verified stays false."""
    settings = _nvidia_settings(tmp_path)
    guard = LiveExecutionGuard(
        explicit_live_authorized=True,
        phase_5_6_live_activation_unlocked=True,
        no_paid_billing_confirmed=True,
    )
    eligible = guard.authorize_multi_provider(settings)
    assert eligible == [LLMProviderName.NVIDIA]
    assert settings.nvidia_quota_verified is False


@pytest.mark.parametrize(
    ("overrides", "exc_type"),
    [
        ({"nvidia_local_quota_caps_approved": False}, LLMLiveDisabledError),
        ({"nvidia_local_quota_caps_enabled": False}, LLMLiveDisabledError),
        ({"nvidia_rpm_limit": None}, LLMLiveDisabledError),
        ({"nvidia_tpm_limit": None}, LLMLiveDisabledError),
        ({"nvidia_rpd_limit": None}, LLMLiveDisabledError),
        ({"nvidia_tpd_limit": None}, LLMLiveDisabledError),
        ({"nvidia_free_tier_confirmed": False}, LLMLiveDisabledError),
        ({"nvidia_no_paid_billing_confirmed": False}, LLMLiveDisabledError),
        ({"nvidia_api_key": None}, LLMLiveDisabledError),
        ({"multi_llm_live_max_requests": 0}, LLMRequestBudgetExhaustedError),
    ],
)
def test_nvidia_local_caps_fail_closed_matrix(
    tmp_path: Path, overrides: dict[str, Any], exc_type: type[Exception]
) -> None:
    """Test 2: Missing local-cap approval, limits, safety confirmations, key, or budget fail closed."""
    settings = _nvidia_settings(tmp_path, **overrides)
    guard = LiveExecutionGuard(
        explicit_live_authorized=True,
        phase_5_6_live_activation_unlocked=True,
        no_paid_billing_confirmed=True,
    )
    with pytest.raises(exc_type):
        guard.authorize_multi_provider(settings)


def test_nvidia_local_caps_runtime_routing_and_budget_integration(tmp_path: Path) -> None:
    """Test 3: Runtime propagates local caps, enforces capabilities/budget, and keeps Gemini/Groq intact."""
    settings = _nvidia_settings(
        tmp_path,
        gemini_api_key="offline-gemini-key",
        llm_generation_quota_verified=True,
        llm_generation_rpm_limit=15,
        llm_generation_rpd_limit=100,
        groq_api_key="offline-groq-key",
        groq_llm_model="openai/gpt-oss-20b",
        groq_enabled=True,
        groq_account_verified=True,
        groq_free_tier_confirmed=True,
        groq_no_paid_billing_confirmed=True,
        groq_quota_verified=True,
        groq_rpm_limit=10,
        groq_rpd_limit=100,
        groq_strict_schema_verified=True,
        groq_tool_calling_verified=True,
        multi_llm_live_max_requests=2,
    )
    nv_stub = _StubProvider(LLMProviderName.NVIDIA, "nvidia/nemotron-3.5-bolt-e4b")
    gem_stub = _StubProvider(LLMProviderName.GEMINI, "gemini-3.5-flash-lite")
    groq_stub = _StubProvider(LLMProviderName.GROQ, "openai/gpt-oss-20b")
    svc = build_authorized_multi_llm_service(
        settings,
        providers={LLMProviderName.NVIDIA: nv_stub, LLMProviderName.GEMINI: gem_stub, LLMProviderName.GROQ: groq_stub},
    )

    async def _run() -> None:
        nv_qm = svc._router._quota_managers[LLMProviderName.NVIDIA]
        assert nv_qm.config.tpd_limit == 100000 and nv_qm.config.quota_verified is False
        res = await svc.generate_text(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="mcp step")], task_type=LLMTaskType.MCP_REASONING)
        )
        assert res.provider == LLMProviderName.NVIDIA and nv_stub.calls == 1
        res_strict = await svc.generate_structured(
            LLMStructuredRequest(
                messages=[LLMMessage(role=LLMMessageRole.USER, content="strict")],
                response_schema=_SampleSchema,
                task_type=LLMTaskType.MCP_REASONING,
            )
        )
        assert res_strict.provider == LLMProviderName.GEMINI and nv_stub.calls == 1 and gem_stub.calls == 1
        with pytest.raises(LLMRequestBudgetExhaustedError):
            await svc.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="over")], task_type=LLMTaskType.MCP_REASONING)
            )

    asyncio.run(_run())
