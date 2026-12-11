"""Centralized bounded RetryManager with Retry-After, deadline, budget, and quota support."""

from __future__ import annotations

import asyncio
import math
import random
import re
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

from app.ai.llm.exceptions import (
    LLMQuotaWaitExceededError,
    LLMRequestBudgetExhaustedError,
    LLMServiceError,
    LLMTimeoutError,
)
from app.ai.llm.quota_manager import GenerationQuotaManager
from app.schemas.llm import LLMUsage
from app.schemas.llm_quota import (
    GenerationRequestBudget,
    RetryAttempt,
    RetryConfiguration,
    RetryExecutionResult,
)

T = TypeVar("T")
_RETRY_AFTER_MSG_RE = re.compile(r"retry_after=([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)


def parse_retry_after_header(
    raw_value: str | int | float | None,
    *,
    now_utc: datetime | None = None,
    max_reasonable_seconds: float | None = None,
) -> float | None:
    """Parse numeric or HTTP-date Retry-After values safely without dropping valid large delays."""
    if raw_value is None:
        return None
    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
        if not math.isfinite(val) or val < 0.0:
            return None
        if max_reasonable_seconds is not None and val > max_reasonable_seconds:
            return None
        return val

    text = str(raw_value).strip()
    if not text:
        return None
    try:
        numeric = float(text)
        if not math.isfinite(numeric) or numeric < 0.0:
            return None
        if max_reasonable_seconds is not None and numeric > max_reasonable_seconds:
            return None
        return numeric
    except ValueError:
        pass

    try:
        target_dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None

    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=timezone.utc)
    ref = now_utc or datetime.now(timezone.utc)
    delta = (target_dt - ref).total_seconds()
    if not math.isfinite(delta) or delta < 0.0:
        return None
    if max_reasonable_seconds is not None and delta > max_reasonable_seconds:
        return None
    return delta


def extract_retry_after_from_exception(
    exc: Exception, *, now_utc: datetime | None = None
) -> float | None:
    explicit = getattr(exc, "retry_after_seconds", None)
    if explicit is not None:
        parsed = parse_retry_after_header(explicit, now_utc=now_utc)
        if parsed is not None:
            return parsed
    match = _RETRY_AFTER_MSG_RE.search(str(exc))
    if match:
        return parse_retry_after_header(match.group(1), now_utc=now_utc)
    return None


class RequestBudgetController:
    """Concurrency-safe execution-scope external request budget tracker."""

    def __init__(self, budget: GenerationRequestBudget) -> None:
        self.budget = budget
        self._lock = asyncio.Lock()

    async def consume_attempt(self, *, is_external: bool) -> None:
        async with self._lock:
            if not is_external:
                self.budget.mocked_invocations += 1
                return
            if self.budget.consumed_external_requests >= self.budget.max_requests:
                raise LLMRequestBudgetExhaustedError(
                    f"External request budget exhausted ({self.budget.consumed_external_requests}/{self.budget.max_requests}) for scope '{self.budget.scope_id}'."
                )
            self.budget.consumed_external_requests += 1


class RetryManager:
    """Centralized bounded retry orchestrator with quota reservation per attempt."""

    def __init__(
        self,
        config: RetryConfiguration | None = None,
        *,
        monotonic_clock: Callable[[], float] | None = None,
        utc_clock: Callable[[], datetime] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
        random_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or RetryConfiguration()
        self._monotonic = monotonic_clock or time.monotonic
        self._utc_now = utc_clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleeper or asyncio.sleep
        self._random = random_fn or random.random

    @staticmethod
    def is_retryable_exception(exc: Exception) -> bool:
        if isinstance(exc, asyncio.CancelledError):
            return False
        if isinstance(exc, LLMServiceError):
            return bool(exc.retryable)
        return False

    def _compute_retry_delay(
        self, attempt_idx: int, retry_after: float | None, deadline: float
    ) -> float:
        base_delay = min(
            self.config.max_delay_seconds,
            self.config.initial_delay_seconds * (2 ** (attempt_idx - 1)),
        )
        jitter_factor = 1.0 + (self._random() * self.config.jitter_ratio)
        computed_delay = min(self.config.max_delay_seconds, base_delay * jitter_factor)
        delay = max(computed_delay, retry_after) if retry_after is not None else computed_delay
        remaining = deadline - self._monotonic()
        if delay > remaining:
            raise LLMQuotaWaitExceededError(
                f"Required retry delay ({delay:.2f}s) exceeds remaining execution deadline ({remaining:.2f}s)."
            )
        return delay

    async def _run_attempt(
        self,
        *,
        attempt_idx: int,
        request_id: str,
        estimated_tokens: int,
        attempt_timeout_seconds: float,
        deadline: float,
        operation: Callable[[float], Awaitable[tuple[T, LLMUsage | None]]],
        quota_manager: GenerationQuotaManager | None,
        budget_controller: RequestBudgetController | None,
        is_external: bool,
    ) -> tuple[T, LLMUsage | None, float]:
        now_mono = self._monotonic()
        remaining_deadline = deadline - now_mono
        if remaining_deadline <= 0.0:
            raise LLMTimeoutError(
                f"Overall execution deadline ({self.config.total_execution_timeout_seconds:.1f}s) exceeded."
            )
        if budget_controller is not None:
            await budget_controller.consume_attempt(is_external=is_external)

        reservation = None
        wait_added = 0.0
        if quota_manager is not None:
            reservation = await quota_manager.reserve(
                request_id=request_id,
                estimated_tokens=estimated_tokens,
                request_units=1,
                max_wait_override=remaining_deadline,
            )
            wait_added = reservation.wait_seconds

        remaining_after_quota = deadline - self._monotonic()
        if remaining_after_quota <= 0.0:
            if quota_manager is not None and reservation is not None:
                await quota_manager.release(reservation.reservation_id)
            raise LLMTimeoutError(
                f"Overall execution deadline ({self.config.total_execution_timeout_seconds:.1f}s) exceeded during quota wait."
            )

        effective_timeout = min(attempt_timeout_seconds, remaining_after_quota)
        reached_provider = False
        try:
            if quota_manager is not None and reservation is not None:
                await quota_manager.mark_dispatched(reservation.reservation_id)
            reached_provider = True
            result, reported_usage = await operation(effective_timeout)
        except asyncio.CancelledError:
            if quota_manager is not None and reservation is not None:
                await quota_manager.reconcile(
                    reservation.reservation_id, None, reached_provider=reached_provider
                )
            raise
        except Exception as exc:
            if quota_manager is not None and reservation is not None:
                exc_usage = getattr(exc, "usage", None)
                await quota_manager.reconcile(
                    reservation.reservation_id,
                    exc_usage if isinstance(exc_usage, LLMUsage) else None,
                    reached_provider=reached_provider,
                )
            raise

        if quota_manager is not None and reservation is not None:
            await quota_manager.reconcile(
                reservation.reservation_id, reported_usage, reached_provider=True
            )
        return result, reported_usage, wait_added

    async def execute(
        self,
        *,
        request_id: str,
        estimated_tokens: int,
        attempt_timeout_seconds: float,
        operation: Callable[[float], Awaitable[tuple[T, LLMUsage | None]]],
        quota_manager: GenerationQuotaManager | None = None,
        budget_controller: RequestBudgetController | None = None,
        is_external: bool = False,
    ) -> tuple[T, RetryExecutionResult]:
        """Execute operation with bounded retries, deadline, budget, and quota reservation."""
        overall_start = self._monotonic()
        deadline = overall_start + self.config.total_execution_timeout_seconds
        attempts: list[RetryAttempt] = []
        total_wait = 0.0

        for attempt_idx in range(1, self.config.max_retries + 2):
            now_mono = self._monotonic()
            try:
                result, _usage, wait_added = await self._run_attempt(
                    attempt_idx=attempt_idx,
                    request_id=request_id,
                    estimated_tokens=estimated_tokens,
                    attempt_timeout_seconds=attempt_timeout_seconds,
                    deadline=deadline,
                    operation=operation,
                    quota_manager=quota_manager,
                    budget_controller=budget_controller,
                    is_external=is_external,
                )
                total_wait += wait_added
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                retryable = self.is_retryable_exception(exc)
                retry_after = extract_retry_after_from_exception(exc, now_utc=self._utc_now())
                attempts.append(
                    RetryAttempt(
                        attempt_number=attempt_idx,
                        started_at_monotonic=now_mono,
                        delay_before_seconds=0.0,
                        retry_after_seconds=retry_after,
                        succeeded=False,
                        error_category=type(exc).__name__,
                        retryable=retryable,
                    )
                )
                if not retryable or attempt_idx > self.config.max_retries:
                    raise
                delay = self._compute_retry_delay(attempt_idx, retry_after, deadline)
                await self._sleep(delay)
                total_wait += delay
                continue

            attempts.append(
                RetryAttempt(
                    attempt_number=attempt_idx,
                    started_at_monotonic=now_mono,
                    delay_before_seconds=0.0,
                    retry_after_seconds=None,
                    succeeded=True,
                    error_category=None,
                    retryable=False,
                )
            )
            elapsed_ms = round((self._monotonic() - overall_start) * 1000.0, 3)
            return result, RetryExecutionResult(
                succeeded=True,
                attempts_used=attempt_idx,
                retries_performed=attempt_idx - 1,
                total_wait_seconds=round(total_wait, 4),
                total_elapsed_ms=elapsed_ms,
                attempts=tuple(attempts),
            )

        raise LLMServiceError("Retry loop exited unexpectedly.")  # pragma: no cover
