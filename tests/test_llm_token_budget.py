"""Automated tests for TokenBudgetManager and usage reconciliation (Task 23)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict

from app.ai.llm import LLMTokenBudgetExceededError, TokenBudgetManager
from app.schemas.llm import (
    LLMMessage,
    LLMMessageRole,
    LLMRequest,
    LLMStructuredRequest,
    LLMUsage,
)
from app.schemas.llm_quota import QuotaReservation, QuotaReservationStatus


class _SmallSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    score: int


def test_token_budget_estimation_margins_and_schema_overhead() -> None:
    mgr = TokenBudgetManager(
        max_input_tokens=500,
        max_output_tokens=200,
        context_window_tokens=700,
        estimation_margin=0.20,
    )
    req = LLMStructuredRequest(
        system_instruction="Be concise and factual.",
        messages=[
            LLMMessage(role=LLMMessageRole.USER, content="Hi"),
            LLMMessage(role=LLMMessageRole.ASSISTANT, content="Hello!"),
            LLMMessage(role=LLMMessageRole.USER, content="Classify this."),
        ],
        max_output_tokens=100,
        response_schema=_SmallSchema,
    )
    budget = mgr.estimate_budget(req)
    assert budget.is_exact_api_count is False
    assert budget.estimated_system_tokens > 0
    assert budget.estimated_messages_tokens > 0
    assert budget.estimated_schema_tokens > 0
    assert budget.estimated_input_tokens == (
        budget.estimated_system_tokens
        + budget.estimated_messages_tokens
        + budget.estimated_schema_tokens
        + budget.estimated_overhead_tokens
    )
    assert budget.reserved_tokens >= budget.estimated_input_tokens + 100


def test_token_budget_rejects_oversized_input_output_and_context_window() -> None:
    mgr = TokenBudgetManager(
        max_input_tokens=50,
        max_output_tokens=100,
        context_window_tokens=120,
    )
    with pytest.raises(LLMTokenBudgetExceededError, match="max_input_tokens"):
        mgr.estimate_budget(
            LLMRequest(
                messages=[LLMMessage(role=LLMMessageRole.USER, content="word " * 100)]
            )
        )

    with pytest.raises(LLMTokenBudgetExceededError, match="max_output_tokens"):
        mgr.estimate_budget(
            LLMRequest(
                messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")],
                max_output_tokens=150,
            )
        )

    with pytest.raises(LLMTokenBudgetExceededError, match="context window"):
        mgr.estimate_budget(
            LLMRequest(
                messages=[LLMMessage(role=LLMMessageRole.USER, content="word " * 15)],
                max_output_tokens=95,
            )
        )


def test_usage_reconciliation_missing_exact_and_excess() -> None:
    res = QuotaReservation(
        reservation_id="qres-1",
        request_id="req-1",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        quota_bucket_id="gemini:default:gemini-3.5-flash-lite",
        execution_mode="offline_mocked",
        estimated_tokens=100,
        request_units=1,
        reserved_at_monotonic=1.0,
        reserved_at_utc="2026-12-08T00:00:00+00:00",
    )

    # Not reached provider -> released
    rel = TokenBudgetManager.reconcile_usage(res, None, reached_provider=False)
    assert rel.final_status == QuotaReservationStatus.RELEASED
    assert rel.accounted_tokens == 0
    assert rel.request_units_consumed == 0

    # Reached provider, missing usage -> conservative retention
    unc = TokenBudgetManager.reconcile_usage(res, None, reached_provider=True)
    assert unc.final_status == QuotaReservationStatus.UNCERTAIN_CONSUMPTION
    assert unc.accounted_tokens == 100
    assert unc.request_units_consumed == 1

    # Actual usage exceeds reservation (and cached/reasoning not double-counted when total present)
    exc_rec = TokenBudgetManager.reconcile_usage(
        res,
        LLMUsage(
            prompt_tokens=90,
            completion_tokens=40,
            total_tokens=130,
            cached_input_tokens=20,
            reasoning_tokens=10,
        ),
        reached_provider=True,
    )
    assert exc_rec.final_status == QuotaReservationStatus.RECONCILED
    assert exc_rec.accounted_tokens == 130
    assert exc_rec.token_delta == 30
