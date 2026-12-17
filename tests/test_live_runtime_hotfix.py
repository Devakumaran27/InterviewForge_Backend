"""Phase 13B.5.1 — Three essential tests for live runtime factory init, cleanup, and readiness."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from pydantic import SecretStr
import pytest

from app.ai.llm.factory import LLMProviderFactory
from app.api.runtime import (
    _PersistentBudgetLLMProvider,
    build_authorized_live_llm_service,
    verify_interview_runtime_readiness,
)
from app.config import Settings
from app.schemas.llm import LLMProviderName


def _hotfix_settings(ledger_dir: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        gemini_api_key=SecretStr("test-gemini-placeholder-key"),
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        llm_live_enabled=True,
        llm_live_explicit_authorized=True,
        llm_free_tier_only=True,
        llm_free_tier_confirmed=True,
        llm_no_paid_billing_confirmed=True,
        llm_auto_fallback_enabled=False,
        llm_generation_quota_verified=True,
        llm_generation_rpm_limit=15,
        llm_generation_rpd_limit=500,
        llm_live_max_requests=20,
        llm_usage_ledger_path=str(ledger_dir),
        embedding_quota_verified=True,
        embedding_live_max_requests=12,
    )


def test_provider_factory_initialization_without_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test 1: Actual LLMProviderFactory.create_provider path succeeds without provider override."""
    monkeypatch.setattr("app.ai.llm.providers.gemini.genai.Client", lambda **kwargs: SimpleNamespace(aio=SimpleNamespace()))
    cfg = _hotfix_settings(tmp_path)
    svc = build_authorized_live_llm_service(cfg)
    try:
        assert isinstance(svc._provider, _PersistentBudgetLLMProvider)
        assert svc._provider.provider_name == LLMProviderName.GEMINI
        assert svc._provider.model_name == "gemini-3.5-flash-lite"
        assert svc._request_budget.max_requests == 20
    finally:
        asyncio.run(svc.close())
    assert not list(tmp_path.glob("*.lock"))


def test_provider_init_failure_releases_ledger_lock_and_preserves_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test 2: Factory failure releases exclusive ledger lock and preserves budget."""
    def _boom(self: LLMProviderFactory, settings: Settings, **kwargs: object) -> object:
        raise RuntimeError("simulated provider init failure")

    monkeypatch.setattr(LLMProviderFactory, "create_provider", _boom)
    cfg = _hotfix_settings(tmp_path)
    with pytest.raises(RuntimeError, match="simulated provider init failure"):
        build_authorized_live_llm_service(cfg)
    assert not list(tmp_path.glob("*.lock"))
    assert not (tmp_path / "live_acceptance_budget.json").exists()


def test_runtime_readiness_verifies_workflow_and_fails_when_incomplete() -> None:
    """Test 3: verify_interview_runtime_readiness rejects missing workflow and accepts complete state."""
    incomplete = SimpleNamespace(state=SimpleNamespace(interview_workflow_service=None))
    with pytest.raises(RuntimeError, match="interview_workflow_service"):
        verify_interview_runtime_readiness(incomplete)

    complete = SimpleNamespace(
        state=SimpleNamespace(
            interview_workflow_service=object(),
            checkpoint_manager=object(),
            persistence_repos=object(),
            interview_access_service=object(),
            voice_session_manager=object(),
        )
    )
    res = verify_interview_runtime_readiness(complete)
    assert all(res.values())
