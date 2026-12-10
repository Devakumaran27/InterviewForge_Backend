"""Automated tests for RetryManager and Retry-After parsing (Task 25)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.ai.llm import (
    GenerationQuotaManager,
    LLMAuthenticationError,
    LLMContentFilteredError,
    LLMDailyQuotaExhaustedError,
    LLMPydanticValidationError,
    LLMQuotaWaitExceededError,
    LLMRateLimitError,
    LLMRequestBudgetExhaustedError,
    LLMTimeoutError,
    LLMTransientError,
    RequestBudgetController,
    RetryManager,
    parse_retry_after_header,
)
from app.schemas.llm import LLMUsage
from app.schemas.llm_quota import (
    GenerationQuotaConfiguration,
    GenerationRequestBudget,
    RetryConfiguration,
)


class _FakeClock:
    def __init__(self) -> None:
        self.mono = 10.0
        self.utc = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
        self.sleeps: list[float] = []

    def get_mono(self) -> float:
        return self.mono

    def get_utc(self) -> datetime:
        return self.utc

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.mono += seconds
        self.utc += timedelta(seconds=seconds)


def test_retry_after_parsing_numeric_http_date_and_invalid() -> None:
    now = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    assert parse_retry_after_header("5", now_utc=now) == 5.0
    assert parse_retry_after_header("Tue, 08 Dec 2026 12:00:10 GMT", now_utc=now) == 10.0
    assert parse_retry_after_header("-3", now_utc=now) is None
    assert parse_retry_after_header("invalid-date", now_utc=now) is None
    assert parse_retry_after_header("600", now_utc=now) == 600.0
    assert parse_retry_after_header("999999", now_utc=now, max_reasonable_seconds=300.0) is None


def test_retry_manager_transient_recovery_quota_and_backoff(tmp_path: Path) -> None:
    clock = _FakeClock()
    quota = GenerationQuotaManager(
        GenerationQuotaConfiguration(
            provider="gemini",
            model="gemini-3.5-flash-lite",
            quota_bucket_id="gemini:retry:test",
            rpd_limit=10,
            safety_margin=0.0,
        ),
        ledger_dir=tmp_path,
        monotonic_clock=clock.get_mono,
        utc_clock=clock.get_utc,
        sleeper=clock.sleep,
    )
    retry_mgr = RetryManager(
        RetryConfiguration(
            max_retries=2,
            initial_delay_seconds=1.0,
            max_delay_seconds=10.0,
            jitter_ratio=0.0,
            total_execution_timeout_seconds=30.0,
        ),
        monotonic_clock=clock.get_mono,
        utc_clock=clock.get_utc,
        sleeper=clock.sleep,
        random_fn=lambda: 0.0,
    )
    budget_ctrl = RequestBudgetController(
        GenerationRequestBudget(scope_id="retry-test", max_requests=5)
    )

    calls = {"count": 0}

    async def _op(_timeout: float) -> tuple[str, LLMUsage]:
        calls["count"] += 1
        if calls["count"] == 1:
            raise LLMRateLimitError("Rate limit; retry_after=3s", status_code=429)
        if calls["count"] == 2:
            raise LLMTransientError("HTTP 503", status_code=503)
        return "ok", LLMUsage(total_tokens=25)

    async def _run() -> None:
        result, summary = await retry_mgr.execute(
            request_id="req-retry-1",
            estimated_tokens=30,
            attempt_timeout_seconds=10.0,
            operation=_op,
            quota_manager=quota,
            budget_controller=budget_ctrl,
            is_external=True,
        )
        assert result == "ok"
        assert summary.attempts_used == 3
        assert summary.retries_performed == 2
        assert clock.sleeps == [3.0, 2.0]  # Retry-After=3s respected, then 2s backoff
        assert budget_ctrl.budget.consumed_external_requests == 3
        snap = await quota.snapshot()
        assert snap.rpd_used == 3  # Quota reserved for every attempt

    try:
        asyncio.run(_run())
    finally:
        quota.close()


@pytest.mark.parametrize(
    "fatal_exc",
    [
        LLMAuthenticationError("Invalid key", status_code=401),
        LLMDailyQuotaExhaustedError("RPD exhausted", status_code=429),
        LLMContentFilteredError("Safety"),
        LLMPydanticValidationError("Invalid schema"),
    ],
)
def test_retry_manager_never_retries_non_retryable_failures(fatal_exc: Exception) -> None:
    clock = _FakeClock()
    retry_mgr = RetryManager(
        RetryConfiguration(max_retries=3, initial_delay_seconds=1.0),
        monotonic_clock=clock.get_mono,
        utc_clock=clock.get_utc,
        sleeper=clock.sleep,
    )
    attempts = {"n": 0}

    async def _op(_t: float) -> tuple[str, LLMUsage | None]:
        attempts["n"] += 1
        raise fatal_exc

    async def _run() -> None:
        with pytest.raises(type(fatal_exc)):
            await retry_mgr.execute(
                request_id="fatal",
                estimated_tokens=10,
                attempt_timeout_seconds=5.0,
                operation=_op,
            )
        assert attempts["n"] == 1
        assert clock.sleeps == []

    asyncio.run(_run())


def test_retry_manager_budget_deadline_and_cancellation() -> None:
    clock = _FakeClock()
    retry_mgr = RetryManager(
        RetryConfiguration(
            max_retries=3,
            initial_delay_seconds=1.0,
            total_execution_timeout_seconds=5.0,
        ),
        monotonic_clock=clock.get_mono,
        utc_clock=clock.get_utc,
        sleeper=clock.sleep,
        random_fn=lambda: 0.0,
    )

    # Budget exhaustion
    budget_ctrl = RequestBudgetController(
        GenerationRequestBudget(scope_id="tight", max_requests=1)
    )

    async def _always_503(_t: float) -> tuple[str, LLMUsage | None]:
        raise LLMTransientError("503", status_code=503)

    async def _run_budget() -> None:
        with pytest.raises(LLMRequestBudgetExhaustedError):
            await retry_mgr.execute(
                request_id="b1",
                estimated_tokens=10,
                attempt_timeout_seconds=2.0,
                operation=_always_503,
                budget_controller=budget_ctrl,
                is_external=True,
            )

    asyncio.run(_run_budget())

    # Retry-After exceeding remaining deadline
    async def _long_retry_after(_t: float) -> tuple[str, LLMUsage | None]:
        raise LLMRateLimitError("429; retry_after=20s", status_code=429)

    async def _run_deadline() -> None:
        with pytest.raises(LLMQuotaWaitExceededError, match="deadline"):
            await retry_mgr.execute(
                request_id="d1",
                estimated_tokens=10,
                attempt_timeout_seconds=2.0,
                operation=_long_retry_after,
            )

    asyncio.run(_run_deadline())

    # Cancellation during backoff
    async def _real_sleep(_s: float) -> None:
        await asyncio.sleep(1.0)

    cancel_mgr = RetryManager(
        RetryConfiguration(max_retries=2, initial_delay_seconds=1.0),
        sleeper=_real_sleep,
    )

    async def _run_cancel() -> None:
        task = asyncio.create_task(
            cancel_mgr.execute(
                request_id="c1",
                estimated_tokens=10,
                attempt_timeout_seconds=5.0,
                operation=_always_503,
            )
        )
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_cancel())
