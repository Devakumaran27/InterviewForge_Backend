"""Offline network isolation and live-gate tests for Phase 5.6.1 (Task 13)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.ai.llm import (
    GeminiLLMProvider,
    GenerationQuotaManager,
    GenerationUsageLedger,
    LLMConfigurationError,
    LLMLiveDisabledError,
    LLMRequestBudgetExhaustedError,
    LLMUsageLedgerError,
    LiveExecutionGuard,
    RequestBudgetController,
    parse_retry_after_header,
)
from app.config import Settings
from app.schemas.llm import LLMMessage, LLMMessageRole, LLMRequest
from app.schemas.llm_quota import GenerationQuotaConfiguration, GenerationRequestBudget
from scripts.verify_llm_live import (
    _load_or_create_run_budget,
    _persist_run_budget,
    run_preflight,
    validate_live_cli_gate,
)

TEST_DB_URL = "postgresql://user:pass@localhost:5432/interviewforge_test"


def _make_settings(**kwargs: Any) -> Settings:
    defaults = dict(
        _env_file=None,
        database_url=TEST_DB_URL,
        gemini_api_key="AIzaSyDummyKeyForOfflineTests1234567890",
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        llm_max_retries=0,
        llm_auto_fallback_enabled=False,
    )
    defaults.update(kwargs)
    return Settings(**defaults)


def _valid_live_args(**overrides: Any) -> argparse.Namespace:
    defaults = dict(
        preflight=False,
        live=True,
        max_requests=3,
        rpm_limit=15,
        tpm_limit=250000,
        rpd_limit=500,
        confirm_free_tier=True,
        confirm_project_quotas=True,
        confirm_no_paid_billing=True,
        confirm_live_execution=True,
        confirm_initial_usage=True,
        resume_reviewed=False,
        run_id="test-run",
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_preflight_makes_zero_external_calls_and_blocks_missing_confirmations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import google.genai

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("No real google.genai.Client may be created during offline tests.")

    monkeypatch.setattr(google.genai, "Client", _forbid)

    report_file = tmp_path / "preflight.json"
    report = run_preflight(_make_settings(), report_file)
    assert report["execution_mode"] == "offline_preflight"
    assert report["external_generation_requests"] == 0
    assert report["external_embedding_requests"] == 0
    assert report["provider_count_tokens_requests"] == 0
    assert report_file.exists()

    live_settings = _make_settings(
        llm_live_enabled=True,
        llm_free_tier_confirmed=True,
        llm_generation_quota_verified=True,
    )
    for missing_flag in (
        "confirm_free_tier",
        "confirm_project_quotas",
        "confirm_no_paid_billing",
        "confirm_live_execution",
    ):
        with pytest.raises(LLMLiveDisabledError):
            validate_live_cli_gate(_valid_live_args(**{missing_flag: False}), live_settings)

    # Invalid model / fallback / retries != 0 rejected
    with pytest.raises(LLMConfigurationError):
        validate_live_cli_gate(
            _valid_live_args(), _make_settings(llm_model="gemini-2.0-flash")
        )
    with pytest.raises(LLMConfigurationError):
        validate_live_cli_gate(
            _valid_live_args(), _make_settings(llm_auto_fallback_enabled=True)
        )
    with pytest.raises(LLMConfigurationError):
        validate_live_cli_gate(
            _valid_live_args(), _make_settings(llm_max_retries=1)
        )


def test_direct_provider_bypass_mock_isolation_and_ledger_fail_closed(
    tmp_path: Path,
) -> None:
    # Direct GeminiLLMProvider cannot bypass live_quota_authorized gate
    direct = GeminiLLMProvider(_make_settings(llm_live_enabled=True))
    req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")])
    with pytest.raises(LLMLiveDisabledError):
        asyncio.run(direct.generate_text(req))

    # Offline mock attribute cannot authorize live execution
    mock_with_live = GeminiLLMProvider(
        _make_settings(llm_live_enabled=True),
        mock_sdk_client=SimpleNamespace(aio=SimpleNamespace()),
        is_test_mock_client=True,
    )
    assert mock_with_live._is_offline_mock_execution() is False
    with pytest.raises(LLMLiveDisabledError):
        asyncio.run(mock_with_live.generate_text(req))

    # Unconfirmed initial live ledger fails closed (via Ledger and via GenerationQuotaManager forwarding)
    with pytest.raises(LLMUsageLedgerError, match="operator confirmation"):
        GenerationUsageLedger(
            ledger_dir=tmp_path,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            quota_bucket_id="gemini:unconfirmed:init",
            execution_mode="live",
            daily_window_date="2026-12-10",
            require_confirmed_initial_live_ledger=True,
            initial_live_usage_confirmed=False,
        )

    with pytest.raises(LLMUsageLedgerError, match="operator confirmation"):
        GenerationQuotaManager(
            GenerationQuotaConfiguration(
                provider="gemini",
                model="gemini-3.5-flash-lite",
                quota_bucket_id="gemini:unconfirmed:qm_forward",
                rpm_limit=15,
                quota_verified=True,
            ),
            ledger_dir=tmp_path,
            execution_mode="live",
            require_confirmed_initial_live_ledger=True,
            initial_live_usage_confirmed=False,
        )

    confirmed_qm = GenerationQuotaManager(
        GenerationQuotaConfiguration(
            provider="gemini",
            model="gemini-3.5-flash-lite",
            quota_bucket_id="gemini:confirmed:qm_forward",
            rpm_limit=15,
            quota_verified=True,
        ),
        ledger_dir=tmp_path,
        execution_mode="live",
        require_confirmed_initial_live_ledger=True,
        initial_live_usage_confirmed=True,
    )
    try:
        assert confirmed_qm._ledger.ledger_file.exists()
    finally:
        confirmed_qm.close()


def test_shared_budget_cap_fourth_attempt_restart_and_cancellation(
    tmp_path: Path,
) -> None:
    # Fourth attempt rejected (>3)
    with pytest.raises(LLMRequestBudgetExhaustedError):
        validate_live_cli_gate(
            _valid_live_args(max_requests=4), _make_settings()
        )

    async def _run_budget() -> None:
        ctrl = RequestBudgetController(
            GenerationRequestBudget(scope_id="smoke-3", max_requests=3)
        )
        for _ in range(3):
            await ctrl.consume_attempt(is_external=True)
        with pytest.raises(LLMRequestBudgetExhaustedError):
            await ctrl.consume_attempt(is_external=True)

    asyncio.run(_run_budget())

    # Restarting cannot silently reset an existing run's budget
    state, run_file = _load_or_create_run_budget(
        ledger_dir=tmp_path,
        run_id="smoke-restart-1",
        max_requests=3,
    )
    state.consumed_attempts = 2
    state.status = "aborted"
    _persist_run_budget(state, run_file)

    with pytest.raises(LLMRequestBudgetExhaustedError, match="operator review"):
        _load_or_create_run_budget(
            ledger_dir=tmp_path,
            run_id="smoke-restart-1",
            max_requests=3,
            allow_resume_reviewed=False,
        )

    # Even with --resume-reviewed, consumed_attempts stays 2 (not reset to 0)
    resumed, _ = _load_or_create_run_budget(
        ledger_dir=tmp_path,
        run_id="smoke-restart-1",
        max_requests=3,
        allow_resume_reviewed=True,
    )
    assert resumed.consumed_attempts == 2

    # Cancellation after dispatch preserves conservative accounting
    q = GenerationQuotaManager(
        GenerationQuotaConfiguration(
            provider="gemini",
            model="gemini-3.5-flash-lite",
            quota_bucket_id="gemini:cancel:live",
            rpd_limit=10,
            safety_margin=0.0,
        ),
        ledger_dir=tmp_path / "q",
        execution_mode="offline_mocked",
    )

    async def _run_cancel_reconcile() -> None:
        r = await q.reserve(request_id="c-1", estimated_tokens=50)
        await q.mark_dispatched(r.reservation_id)
        await q.reconcile(r.reservation_id, None, reached_provider=True)
        snap = await q.snapshot()
        assert snap.rpd_used == 1
        assert snap.uncertain_reservations_count == 1

    try:
        asyncio.run(_run_cancel_reconcile())
    finally:
        q.close()

    # Large valid Retry-After preserved (not silently dropped)
    assert parse_retry_after_header("600") == 600.0
    # Guard enforces no_paid_billing_confirmed and zero retries
    with pytest.raises(LLMLiveDisabledError, match="paid billing"):
        LiveExecutionGuard(
            explicit_live_authorized=True,
            phase_5_6_live_activation_unlocked=True,
            no_paid_billing_confirmed=False,
        ).authorize(
            settings=_make_settings(llm_live_enabled=True, llm_free_tier_confirmed=True),
            provider=GeminiLLMProvider(_make_settings()),
            quota_config=GenerationQuotaConfiguration(
                provider="gemini",
                model="gemini-3.5-flash-lite",
                quota_bucket_id="g:b",
                rpm_limit=15,
                quota_verified=True,
            ),
            quota_manager=q,
            request_budget=GenerationRequestBudget(scope_id="s", max_requests=3),
        )
