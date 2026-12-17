"""Phase 13B.4 — Three essential tests for authorized live LLM runtime wiring."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from pydantic import SecretStr
import pytest

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.exceptions import (
    LLMConfigurationError,
    LLMLiveDisabledError,
    LLMRequestBudgetExhaustedError,
)
from app.api.runtime import (
    _BoundedEmbeddingProvider,
    _PersistentAcceptanceBudget,
    build_authorized_live_llm_service,
    validate_live_runtime_authorization,
)
from app.config import Settings
from app.schemas.llm import (
    LLMFinishReason,
    LLMMessage,
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMUsage,
)


class _MockLiveGeminiProvider(BaseLLMProvider):
    provider_name = LLMProviderName.GEMINI

    def __init__(self, model: str = "gemini-3.5-flash-lite") -> None:
        self._model = model
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._model

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            provider=LLMProviderName.GEMINI,
            model=self._model,
            requested_model=self._model,
            content="Mocked response.",
            usage=LLMUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            finish_reason=LLMFinishReason.STOP,
            latency_ms=1.0,
        )

    async def generate_structured(self, request: LLMStructuredRequest[Any]) -> LLMStructuredResponse[Any]:
        raise NotImplementedError

    def get_model_info(self, model: str | None = None) -> LLMModelInfo:
        return LLMModelInfo(provider=LLMProviderName.GEMINI, model=model or self._model, supports_structured_output=True)

    async def close(self) -> None:
        return None


def _live_settings(ledger_dir: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "database_url": SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        "gemini_api_key": SecretStr("test-gemini-placeholder-key"),
        "llm_provider": "gemini",
        "llm_model": "gemini-3.5-flash-lite",
        "llm_live_enabled": True,
        "llm_live_explicit_authorized": True,
        "llm_free_tier_only": True,
        "llm_free_tier_confirmed": True,
        "llm_no_paid_billing_confirmed": True,
        "llm_auto_fallback_enabled": False,
        "llm_generation_quota_verified": True,
        "llm_generation_rpm_limit": 15,
        "llm_generation_rpd_limit": 500,
        "llm_live_max_requests": 5,
        "llm_usage_ledger_path": str(ledger_dir),
        "embedding_quota_verified": True,
        "embedding_live_max_requests": 2,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def test_valid_explicit_authorization_wires_bounded_live_runtime(tmp_path: Path) -> None:
    """Test 1: Explicit authorization wires live guard, ledger, and embedding cap."""
    async def _run() -> None:
        cfg = _live_settings(tmp_path)
        provider = _MockLiveGeminiProvider()
        svc = build_authorized_live_llm_service(cfg, provider=provider)
        res = await svc.generate_text(LLMRequest(messages=[LLMMessage(role="user", content="Hello")]))
        assert res.content == "Mocked response." and provider.calls == 1
        assert svc._quota_manager is not None and svc._quota_manager._ledger.state.consumed_requests == 1
        await svc.close()

        class _FakeEmb:
            async def embed_query(self, text: str) -> list[float]:
                return [0.1] * 768

        emb = _BoundedEmbeddingProvider(_FakeEmb(), max_requests=2)
        await emb.embed_query("one")
        await emb.embed_query("two")
        with pytest.raises(LLMRequestBudgetExhaustedError):
            await emb.embed_query("three")

    asyncio.run(_run())


def test_missing_or_invalid_authorization_blocks_execution(tmp_path: Path) -> None:
    """Test 2: Missing auth flags, unverified quotas, or zero budgets fail closed."""
    cases = [
        ({"llm_live_explicit_authorized": False}, LLMLiveDisabledError),
        ({"llm_free_tier_confirmed": False}, LLMLiveDisabledError),
        ({"llm_no_paid_billing_confirmed": False}, LLMLiveDisabledError),
        ({"llm_auto_fallback_enabled": True}, LLMConfigurationError),
        ({"llm_generation_quota_verified": False}, LLMLiveDisabledError),
        ({"llm_live_max_requests": 0}, LLMRequestBudgetExhaustedError),
        ({"embedding_quota_verified": False}, LLMLiveDisabledError),
        ({"embedding_live_max_requests": 0}, LLMLiveDisabledError),
    ]
    for overrides, exc_type in cases:
        cfg = _live_settings(tmp_path, **overrides)
        with pytest.raises(exc_type):
            validate_live_runtime_authorization(cfg)


def test_budget_exhaustion_and_restart_preserve_quota_accounting(tmp_path: Path) -> None:
    """Test 3: Budget exhaustion blocks calls and restart preserves ledger counts."""
    async def _run() -> None:
        cfg = _live_settings(tmp_path, llm_live_max_requests=2)
        p1 = _MockLiveGeminiProvider()
        svc1 = build_authorized_live_llm_service(cfg, provider=p1)
        req = LLMRequest(messages=[LLMMessage(role="user", content="Ping")])
        await svc1.generate_text(req)
        await svc1.generate_text(req)
        with pytest.raises(LLMRequestBudgetExhaustedError):
            await svc1.generate_text(req)
        assert p1.calls == 2
        await svc1.close()

        p2 = _MockLiveGeminiProvider()
        svc2 = build_authorized_live_llm_service(cfg, provider=p2)
        assert svc2._quota_manager is not None
        assert svc2._quota_manager._ledger.state.consumed_requests == 2
        with pytest.raises(LLMRequestBudgetExhaustedError):
            await svc2.generate_text(req)
        assert p2.calls == 0
        await svc2.close()

        class _FakeEmb:
            async def embed_query(self, text: str) -> list[float]:
                return [0.1] * 768

        store1 = _PersistentAcceptanceBudget(tmp_path / "live_acceptance_budget.json")
        emb1 = _BoundedEmbeddingProvider(_FakeEmb(), max_requests=1, store=store1)
        await emb1.embed_query("one")
        store2 = _PersistentAcceptanceBudget(tmp_path / "live_acceptance_budget.json")
        emb2 = _BoundedEmbeddingProvider(_FakeEmb(), max_requests=1, store=store2)
        with pytest.raises(LLMRequestBudgetExhaustedError):
            await emb2.embed_query("two")

    asyncio.run(_run())
