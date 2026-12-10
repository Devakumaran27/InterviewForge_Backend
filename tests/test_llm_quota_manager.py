"""Automated tests for GenerationQuotaManager (Task 24)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.ai.llm import GenerationQuotaManager, LLMQuotaWaitExceededError
from app.schemas.llm import LLMUsage
from app.schemas.llm_quota import GenerationQuotaConfiguration, QuotaReservationStatus


class _FakeClock:
    def __init__(self) -> None:
        self.mono = 100.0
        self.utc = datetime(2026, 12, 8, 10, 0, 0, tzinfo=timezone.utc)

    def get_mono(self) -> float:
        return self.mono

    def get_utc(self) -> datetime:
        return self.utc

    async def sleep(self, seconds: float) -> None:
        self.mono += seconds
        self.utc += timedelta(seconds=seconds)


def _cfg(**kwargs) -> GenerationQuotaConfiguration:
    defaults = dict(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        quota_bucket_id="gemini:test:gemini-3.5-flash-lite",
        rpm_limit=10,
        tpm_limit=1000,
        rpd_limit=20,
        tpd_limit=5000,
        safety_margin=0.20,
        max_wait_seconds=5.0,
        daily_reset_timezone="UTC",
    )
    defaults.update(kwargs)
    return GenerationQuotaConfiguration(**defaults)


def test_quota_rpm_tpm_sliding_window_and_safety_margin(tmp_path: Path) -> None:
    clock = _FakeClock()
    # Effective RPM = floor(5 * 0.8) = 4, Effective TPM = floor(500 * 0.8) = 400
    mgr = GenerationQuotaManager(
        _cfg(rpm_limit=5, tpm_limit=500, max_wait_seconds=70.0),
        ledger_dir=tmp_path,
        monotonic_clock=clock.get_mono,
        utc_clock=clock.get_utc,
        sleeper=clock.sleep,
    )

    async def _run() -> None:
        for i in range(4):
            res = await mgr.reserve(request_id=f"r-{i}", estimated_tokens=50)
            await mgr.reconcile(
                res.reservation_id, LLMUsage(total_tokens=50), reached_provider=True
            )

        # 5th request in same minute must wait ~60s and then succeed after window expires
        res5 = await mgr.reserve(request_id="r-4", estimated_tokens=50)
        assert res5.wait_seconds >= 59.0
        await mgr.reconcile(
            res5.reservation_id, LLMUsage(total_tokens=50), reached_provider=True
        )

        # Oversized single request > effective TPM (400) rejected immediately
        with pytest.raises(LLMQuotaWaitExceededError, match="TPM"):
            await mgr.reserve(request_id="r-big", estimated_tokens=450)

    try:
        asyncio.run(_run())
    finally:
        mgr.close()


def test_quota_rpd_tpd_daily_reset_and_release(tmp_path: Path) -> None:
    clock = _FakeClock()
    # Effective RPD = floor(3 * 0.8) = 2 (or with safety_margin=0.0 -> 2)
    mgr = GenerationQuotaManager(
        _cfg(rpd_limit=2, tpd_limit=200, safety_margin=0.0),
        ledger_dir=tmp_path,
        monotonic_clock=clock.get_mono,
        utc_clock=clock.get_utc,
        sleeper=clock.sleep,
    )

    async def _run() -> None:
        r1 = await mgr.reserve(request_id="r1", estimated_tokens=80)
        await mgr.release(r1.reservation_id)  # Not dispatched -> refunded

        r2 = await mgr.reserve(request_id="r2", estimated_tokens=100)
        rec2 = await mgr.reconcile(r2.reservation_id, None, reached_provider=True)
        assert rec2.final_status == QuotaReservationStatus.UNCERTAIN_CONSUMPTION

        # Duplicate reconciliation rejected
        with pytest.raises(LLMQuotaWaitExceededError):
            await mgr.reconcile(r2.reservation_id, None, reached_provider=True)

        # Exceeds TPD (100 + 120 > 200)
        with pytest.raises(LLMQuotaWaitExceededError, match="TPD"):
            await mgr.reserve(request_id="r3", estimated_tokens=120)

        r4 = await mgr.reserve(request_id="r4", estimated_tokens=50)
        await mgr.reconcile(
            r4.reservation_id, LLMUsage(total_tokens=50), reached_provider=True
        )

        # Exceeds RPD (2/2 used)
        with pytest.raises(LLMQuotaWaitExceededError, match="RPD"):
            await mgr.reserve(request_id="r5", estimated_tokens=10)

        # Advance 1 day -> resets daily window
        clock.utc += timedelta(days=1)
        clock.mono += 120.0
        r6 = await mgr.reserve(request_id="r6", estimated_tokens=50)
        assert r6.request_id == "r6"
        await mgr.reconcile(
            r6.reservation_id, LLMUsage(total_tokens=50), reached_provider=True
        )

    try:
        asyncio.run(_run())
    finally:
        mgr.close()


def test_quota_concurrent_reservations_wait_timeout_and_cancellation(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    mgr = GenerationQuotaManager(
        _cfg(rpm_limit=3, tpm_limit=1000, rpd_limit=10, safety_margin=0.0, max_wait_seconds=1.0),
        ledger_dir=tmp_path,
        monotonic_clock=clock.get_mono,
        utc_clock=clock.get_utc,
        sleeper=clock.sleep,
    )

    async def _run() -> None:
        results = await asyncio.gather(
            mgr.reserve(request_id="c1", estimated_tokens=50),
            mgr.reserve(request_id="c2", estimated_tokens=50),
            mgr.reserve(request_id="c3", estimated_tokens=50),
        )
        assert len(results) == 3

        # 4th exceeds max_wait_seconds=1.0
        with pytest.raises(LLMQuotaWaitExceededError, match="max_wait"):
            await mgr.reserve(request_id="c4", estimated_tokens=50)

    try:
        asyncio.run(_run())
    finally:
        mgr.close()

    # Cancellation while waiting
    async def _slow_sleep(seconds: float) -> None:
        await asyncio.sleep(1.0)

    cancel_mgr = GenerationQuotaManager(
        _cfg(
            quota_bucket_id="gemini:cancel:test",
            rpm_limit=1,
            safety_margin=0.0,
            max_wait_seconds=120.0,
        ),
        ledger_dir=tmp_path,
        sleeper=_slow_sleep,
    )

    async def _run_cancel() -> None:
        r1 = await cancel_mgr.reserve(request_id="k1", estimated_tokens=10)
        task = asyncio.create_task(
            cancel_mgr.reserve(request_id="k2", estimated_tokens=10)
        )
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await cancel_mgr.reconcile(
            r1.reservation_id, LLMUsage(total_tokens=10), reached_provider=True
        )

    try:
        asyncio.run(_run_cancel())
    finally:
        cancel_mgr.close()


def test_offline_and_live_ledger_isolation(tmp_path: Path) -> None:
    off = GenerationQuotaManager(_cfg(), ledger_dir=tmp_path, execution_mode="offline_mocked")
    live = GenerationQuotaManager(_cfg(), ledger_dir=tmp_path, execution_mode="live")

    async def _run() -> None:
        r = await off.reserve(request_id="off-1", estimated_tokens=50)
        await off.reconcile(r.reservation_id, LLMUsage(total_tokens=50), reached_provider=True)
        snap_off = await off.snapshot()
        snap_live = await live.snapshot()
        assert snap_off.rpd_used == 1
        assert snap_live.rpd_used == 0

    try:
        asyncio.run(_run())
    finally:
        off.close()
        live.close()
