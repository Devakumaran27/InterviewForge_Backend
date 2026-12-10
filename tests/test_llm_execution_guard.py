"""Automated tests for LiveExecutionGuard, offline isolation, and concurrent LLMService (Task 26 part 2)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from app.ai.llm import (
    GeminiLLMProvider,
    GenerationQuotaManager,
    LLMLiveDisabledError,
    LLMProviderFactory,
    LLMRequestBudgetExhaustedError,
    LiveExecutionGuard,
)
from app.config import Settings
from app.schemas.llm import (
    LLMMessage,
    LLMMessageRole,
    LLMProviderName,
    LLMRequest,
    LLMStructuredRequest,
)
from app.schemas.llm_quota import (
    GenerationQuotaConfiguration,
    GenerationRequestBudget,
)
from app.services.llm_service import LLMService

TEST_DB_URL = "postgresql://user:pass@localhost:5432/interviewforge_test"


def _make_settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, database_url=TEST_DB_URL, **kwargs)


class _ConcurrentStruct(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool


def test_live_execution_guard_fail_closed_matrix(tmp_path: Path) -> None:
    provider = GeminiLLMProvider(_make_settings())
    quota_cfg = GenerationQuotaConfiguration(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        quota_bucket_id="gemini:guard:test",
        rpm_limit=10,
        quota_verified=True,
    )
    quota_mgr = GenerationQuotaManager(
        quota_cfg, ledger_dir=tmp_path, execution_mode="live"
    )
    budget = GenerationRequestBudget(scope_id="live-scope", max_requests=2)

    try:
        # 1. LLM_LIVE_ENABLED=false
        with pytest.raises(LLMLiveDisabledError):
            LiveExecutionGuard().authorize(
                settings=_make_settings(llm_live_enabled=False),
                provider=provider,
                quota_config=quota_cfg,
                quota_manager=quota_mgr,
                request_budget=budget,
            )

        # 2. Even with LLM_LIVE_ENABLED=true + explicit_live_authorized=True, Phase 5.6 lock blocks
        with pytest.raises(LLMLiveDisabledError, match="Phase 5.6"):
            LiveExecutionGuard(explicit_live_authorized=True).authorize(
                settings=_make_settings(
                    llm_live_enabled=True,
                    llm_free_tier_confirmed=True,
                    llm_generation_quota_verified=True,
                ),
                provider=provider,
                quota_config=quota_cfg,
                quota_manager=quota_mgr,
                request_budget=budget,
            )

        # 3. Unlocked guard still requires free-tier confirmation, verified quota, and >0 budget
        unlocked = LiveExecutionGuard(
            explicit_live_authorized=True,
            phase_5_6_live_activation_unlocked=True,
            no_paid_billing_confirmed=True,
        )
        with pytest.raises(LLMLiveDisabledError, match="free-tier"):
            unlocked.authorize(
                settings=_make_settings(
                    llm_live_enabled=True,
                    llm_free_tier_confirmed=False,
                ),
                provider=provider,
                quota_config=quota_cfg,
                quota_manager=quota_mgr,
                request_budget=budget,
            )

        with pytest.raises(LLMLiveDisabledError, match="quota limits"):
            unlocked.authorize(
                settings=_make_settings(
                    llm_live_enabled=True,
                    llm_free_tier_confirmed=True,
                ),
                provider=provider,
                quota_config=quota_cfg.model_copy(update={"quota_verified": False}),
                quota_manager=quota_mgr,
                request_budget=budget,
            )

        with pytest.raises(LLMRequestBudgetExhaustedError):
            unlocked.authorize(
                settings=_make_settings(
                    llm_live_enabled=True,
                    llm_free_tier_confirmed=True,
                ),
                provider=provider,
                quota_config=quota_cfg,
                quota_manager=quota_mgr,
                request_budget=GenerationRequestBudget(scope_id="zero", max_requests=0),
            )
    finally:
        quota_mgr.close()


def test_llm_service_concurrent_text_and_structured_isolation_and_no_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import google.genai

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("No real google.genai.Client may be initialized in offline tests.")

    monkeypatch.setattr(google.genai, "Client", _forbid)

    async def _generate_content(**kwargs: Any) -> Any:
        cfg = kwargs["config"]
        is_json = getattr(cfg, "response_mime_type", None) == "application/json"
        text = '{"ok": true}' if is_json else "Concurrent text ok"
        return SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=[SimpleNamespace(text=text)]),
                    finish_reason=SimpleNamespace(name="STOP"),
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
                total_token_count=15,
                cached_content_token_count=None,
                thoughts_token_count=None,
            ),
            model_version="gemini-3.5-flash-lite",
            response_id="resp-conc",
            prompt_feedback=None,
        )

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))
    )
    factory = LLMProviderFactory()
    factory.register_provider(
        LLMProviderName.GEMINI,
        lambda s: GeminiLLMProvider(
            s, mock_sdk_client=fake_client, is_test_mock_client=True
        ),
    )

    quota_cfg = GenerationQuotaConfiguration(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        quota_bucket_id="gemini:conc:test",
        rpm_limit=20,
        tpm_limit=10000,
        rpd_limit=50,
        safety_margin=0.0,
    )
    quota_mgr = GenerationQuotaManager(
        quota_cfg, ledger_dir=tmp_path, execution_mode="offline_mocked"
    )
    budget = GenerationRequestBudget(scope_id="offline-conc", max_requests=0)

    async def _run() -> None:
        async with LLMService(
            _make_settings(llm_provider="gemini", llm_max_concurrency=2),
            factory=factory,
            quota_config=quota_cfg,
            quota_manager=quota_mgr,
            request_budget=budget,
        ) as svc:
            t_req = LLMRequest(
                messages=[LLMMessage(role=LLMMessageRole.USER, content="Hello")]
            )
            s_req = LLMStructuredRequest(
                messages=[LLMMessage(role=LLMMessageRole.USER, content="Check")],
                response_schema=_ConcurrentStruct,
            )
            r1, r2, r3, r4 = await asyncio.gather(
                svc.generate_text(t_req),
                svc.generate_structured(s_req),
                svc.generate_text(t_req),
                svc.generate_structured(s_req),
            )
            assert r1.content == "Concurrent text ok"
            assert r2.parsed.ok is True
            assert r3.content == "Concurrent text ok"
            assert r4.parsed.ok is True
            # Offline mock calls must not consume external request budget
            assert svc.request_budget.consumed_external_requests == 0
            assert svc.request_budget.mocked_invocations == 4
            snap = await quota_mgr.snapshot()
            assert snap.rpd_used == 4

    try:
        asyncio.run(_run())
    finally:
        quota_mgr.close()
