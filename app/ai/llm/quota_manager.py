"""Asynchronous generation quota manager with atomic reservations and reconciliation."""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from app.ai.llm.exceptions import LLMQuotaWaitExceededError
from app.ai.llm.token_budget import TokenBudgetManager
from app.ai.llm.usage_ledger import GenerationUsageLedger
from app.schemas.llm import LLMUsage
from app.schemas.llm_quota import (
    GenerationQuotaConfiguration,
    GenerationQuotaSnapshot,
    QuotaReservation,
    QuotaReservationStatus,
    UsageReconciliation,
)


class GenerationQuotaManager:
    """Asynchronous RPM/TPM sliding-window and persistent RPD/TPD quota manager.

    Note: Local quota accounting tracks only requests dispatched through this
    application process and cannot observe requests made by other applications
    sharing the same provider project.
    """

    def __init__(
        self,
        config: GenerationQuotaConfiguration,
        *,
        ledger_dir: Path | str = Path("data/llm/usage"),
        execution_mode: Literal["offline_mocked", "live"] = "offline_mocked",
        monotonic_clock: Callable[[], float] | None = None,
        utc_clock: Callable[[], datetime] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
        expect_existing_live_ledger: bool = False,
        require_confirmed_initial_live_ledger: bool = False,
        initial_live_usage_confirmed: bool = False,
    ) -> None:
        self.config = config
        self.execution_mode: Literal["offline_mocked", "live"] = execution_mode
        self._monotonic = monotonic_clock or time.monotonic
        self._utc_now = utc_clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleeper or asyncio.sleep
        self._lock = asyncio.Lock()

        self._rpm_window: deque[tuple[float, int]] = deque()
        self._tpm_window: deque[tuple[float, int]] = deque()
        self._active_reservations: dict[str, QuotaReservation] = {}
        self.total_wait_seconds: float = 0.0

        self._ledger = GenerationUsageLedger(
            ledger_dir=ledger_dir,
            provider=config.provider,
            model=config.model,
            quota_bucket_id=config.quota_bucket_id,
            execution_mode=execution_mode,
            daily_window_date=self._current_daily_window(),
            expect_existing_live_ledger=expect_existing_live_ledger,
            require_confirmed_initial_live_ledger=require_confirmed_initial_live_ledger,
            initial_live_usage_confirmed=initial_live_usage_confirmed,
        )

    def _current_daily_window(self) -> str:
        tz = ZoneInfo(self.config.daily_reset_timezone)
        return self._utc_now().astimezone(tz).strftime("%Y-%m-%d")

    def _effective_limit(self, limit: int | None) -> int | None:
        if limit is None:
            return None
        return max(1, math.floor(limit * (1.0 - self.config.safety_margin)))

    def _prune_windows(self, now_mono: float) -> None:
        cutoff = now_mono - 60.0
        while self._rpm_window and self._rpm_window[0][0] <= cutoff:
            self._rpm_window.popleft()
        while self._tpm_window and self._tpm_window[0][0] <= cutoff:
            self._tpm_window.popleft()

    def _active_reserved_totals(self) -> tuple[int, int]:
        req_total = sum(r.request_units for r in self._active_reservations.values())
        tok_total = sum(r.estimated_tokens for r in self._active_reservations.values())
        return req_total, tok_total

    def _window_totals(self) -> tuple[int, int]:
        rpm_used = sum(u for _, u in self._rpm_window)
        tpm_used = sum(t for _, t in self._tpm_window)
        return rpm_used, tpm_used

    def _try_reserve_locked(
        self,
        *,
        request_id: str,
        estimated_tokens: int,
        request_units: int,
        eff_rpm: int | None,
        eff_tpm: int | None,
        eff_rpd: int | None,
        eff_tpd: int | None,
        wait_started: float,
        accumulated_wait: float,
        max_wait: float,
    ) -> tuple[QuotaReservation | None, float]:
        now_mono = self._monotonic()
        now_utc = self._utc_now().isoformat()
        self._ledger.roll_daily_window_if_needed(self._current_daily_window(), now_utc)
        self._prune_windows(now_mono)

        active_reqs, active_toks = self._active_reserved_totals()
        daily_reqs = self._ledger.state.consumed_requests + active_reqs
        daily_toks = self._ledger.state.consumed_tokens + active_toks
        if eff_rpd is not None and (daily_reqs + request_units) > eff_rpd:
            raise LLMQuotaWaitExceededError(
                f"Daily generation request limit (RPD={eff_rpd}) exhausted.",
                provider=self.config.provider,
                status_code=429,
            )
        if eff_tpd is not None and (daily_toks + estimated_tokens) > eff_tpd:
            raise LLMQuotaWaitExceededError(
                f"Daily generation token limit (TPD={eff_tpd}) exhausted.",
                provider=self.config.provider,
                status_code=429,
            )

        rpm_used, tpm_used = self._window_totals()
        rpm_wait = (
            max(0.01, (self._rpm_window[0][0] + 60.0) - now_mono)
            if eff_rpm is not None and (rpm_used + request_units) > eff_rpm
            else 0.0
        )
        tpm_wait = (
            max(0.01, (self._tpm_window[0][0] + 60.0) - now_mono)
            if eff_tpm is not None and (tpm_used + estimated_tokens) > eff_tpm
            else 0.0
        )
        sleep_for = max(rpm_wait, tpm_wait)
        if sleep_for <= 0.0:
            reservation = QuotaReservation(
                reservation_id=f"qres-{uuid.uuid4().hex[:12]}",
                request_id=request_id,
                provider=self.config.provider,
                model=self.config.model,
                quota_bucket_id=self.config.quota_bucket_id,
                execution_mode=self.execution_mode,
                estimated_tokens=estimated_tokens,
                request_units=request_units,
                reserved_at_monotonic=now_mono,
                reserved_at_utc=now_utc,
                status=QuotaReservationStatus.RESERVED,
                wait_seconds=round(accumulated_wait, 4),
            )
            self._rpm_window.append((now_mono, request_units))
            self._tpm_window.append((now_mono, estimated_tokens))
            self._active_reservations[reservation.reservation_id] = reservation
            self._ledger.record_reservation(reservation, now_utc)
            self.total_wait_seconds += accumulated_wait
            return reservation, 0.0

        elapsed_wait = now_mono - wait_started
        if (elapsed_wait + sleep_for) > max_wait:
            raise LLMQuotaWaitExceededError(
                f"Required quota wait ({elapsed_wait + sleep_for:.2f}s) exceeds max_wait ({max_wait:.2f}s).",
                provider=self.config.provider,
                status_code=429,
            )
        return None, sleep_for

    async def reserve(
        self,
        *,
        request_id: str,
        estimated_tokens: int,
        request_units: int = 1,
        max_wait_override: float | None = None,
    ) -> QuotaReservation:
        """Atomically reserve quota units before dispatch without holding lock while sleeping."""
        if estimated_tokens < 1 or request_units < 1:
            raise ValueError("estimated_tokens and request_units must be >= 1.")

        eff_rpm = self._effective_limit(self.config.rpm_limit)
        eff_tpm = self._effective_limit(self.config.tpm_limit)
        eff_rpd = self._effective_limit(self.config.rpd_limit)
        eff_tpd = self._effective_limit(self.config.tpd_limit)

        if eff_rpm is not None and request_units > eff_rpm:
            raise LLMQuotaWaitExceededError(
                f"Request units ({request_units}) exceed effective RPM limit ({eff_rpm}).",
                provider=self.config.provider,
            )
        if eff_tpm is not None and estimated_tokens > eff_tpm:
            raise LLMQuotaWaitExceededError(
                f"Estimated tokens ({estimated_tokens}) exceed effective TPM limit ({eff_tpm}).",
                provider=self.config.provider,
            )

        max_wait = (
            min(self.config.max_wait_seconds, max_wait_override)
            if max_wait_override is not None
            else self.config.max_wait_seconds
        )
        wait_started = self._monotonic()
        accumulated_wait = 0.0

        while True:
            async with self._lock:
                reservation, sleep_for = self._try_reserve_locked(
                    request_id=request_id,
                    estimated_tokens=estimated_tokens,
                    request_units=request_units,
                    eff_rpm=eff_rpm,
                    eff_tpm=eff_tpm,
                    eff_rpd=eff_rpd,
                    eff_tpd=eff_tpd,
                    wait_started=wait_started,
                    accumulated_wait=accumulated_wait,
                    max_wait=max_wait,
                )
                if reservation is not None:
                    return reservation
            # Never hold asyncio.Lock while sleeping.
            await self._sleep(sleep_for)
            accumulated_wait += sleep_for

    async def mark_dispatched(self, reservation_id: str) -> None:
        async with self._lock:
            res = self._active_reservations.get(reservation_id)
            if res is not None:
                res.status = QuotaReservationStatus.DISPATCHED
                self._ledger.mark_dispatched(reservation_id, self._utc_now().isoformat())

    async def reconcile(
        self,
        reservation_id: str,
        usage: LLMUsage | None,
        *,
        reached_provider: bool,
    ) -> UsageReconciliation:
        async with self._lock:
            res = self._active_reservations.pop(reservation_id, None)
            if res is None:
                raise LLMQuotaWaitExceededError(
                    f"Unknown or already reconciled reservation '{reservation_id}'.",
                    provider=self.config.provider,
                )

            reconciliation = TokenBudgetManager.reconcile_usage(
                res, usage, reached_provider=reached_provider
            )
            now_mono = self._monotonic()
            now_utc = self._utc_now().isoformat()

            if not reached_provider:
                # Refund RPM/TPM window entries that did not reach provider.
                self._rpm_window.append((now_mono, -res.request_units))
                self._tpm_window.append((now_mono, -res.estimated_tokens))
            elif reconciliation.token_delta != 0:
                self._tpm_window.append((now_mono, reconciliation.token_delta))

            self._ledger.record_reconciliation(res, reconciliation, now_utc)
            return reconciliation

    async def release(self, reservation_id: str) -> UsageReconciliation:
        """Release a reservation known not to have reached the provider."""
        return await self.reconcile(reservation_id, None, reached_provider=False)

    async def snapshot(self) -> GenerationQuotaSnapshot:
        async with self._lock:
            now_mono = self._monotonic()
            now_utc = self._utc_now().isoformat()
            self._ledger.roll_daily_window_if_needed(
                self._current_daily_window(), now_utc
            )
            self._prune_windows(now_mono)
            rpm_used, tpm_used = self._window_totals()
            active_reqs, active_toks = self._active_reserved_totals()
            return GenerationQuotaSnapshot(
                provider=self.config.provider,
                model=self.config.model,
                quota_bucket_id=self.config.quota_bucket_id,
                execution_mode=self.execution_mode,
                daily_window_date=self._ledger.state.daily_window_date,
                rpm_used=max(0, rpm_used),
                rpm_limit=self.config.rpm_limit,
                effective_rpm_limit=self._effective_limit(self.config.rpm_limit),
                tpm_used=max(0, tpm_used),
                tpm_limit=self.config.tpm_limit,
                effective_tpm_limit=self._effective_limit(self.config.tpm_limit),
                rpd_used=self._ledger.state.consumed_requests + active_reqs,
                rpd_limit=self.config.rpd_limit,
                effective_rpd_limit=self._effective_limit(self.config.rpd_limit),
                tpd_used=self._ledger.state.consumed_tokens + active_toks,
                tpd_limit=self.config.tpd_limit,
                effective_tpd_limit=self._effective_limit(self.config.tpd_limit),
                total_wait_seconds=round(self.total_wait_seconds, 4),
                uncertain_reservations_count=self._ledger.state.uncertain_reservations_count,
            )

    def close(self) -> None:
        self._ledger.close()
