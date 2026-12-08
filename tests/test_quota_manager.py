import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.ai.rag.embeddings.models import InvalidRequestError
from app.ai.rag.embeddings.quota_manager import QuotaManager, QuotaWaitExceededError
from app.schemas.quota import QuotaConfiguration


class _FakeClock:
    def __init__(self, mono: float = 1000.0, utc: datetime | None = None) -> None:
        self.mono = mono
        self.utc = utc or datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc)
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.mono

    def utc_now(self) -> datetime:
        return self.utc

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.mono += seconds


def test_safety_margin_and_oversized_rejection(tmp_path: Path) -> None:
    clock = _FakeClock()
    cfg = QuotaConfiguration(rpm_limit=10, tpm_limit=1000, rpd_limit=50, safety_margin=0.20)
    qm = QuotaManager(cfg, quota_dir=tmp_path, monotonic_clock=clock.monotonic, utc_clock=clock.utc_now, sleeper=clock.sleep)

    snap = asyncio.run(qm.get_snapshot())
    assert snap.effective_rpm_limit == 8
    assert snap.effective_tpm_limit == 800
    assert snap.effective_rpd_limit == 40

    with pytest.raises(InvalidRequestError):
        asyncio.run(qm.acquire(request_units=1, estimated_tokens=801))


def test_rpm_tpm_sliding_window_and_max_wait(tmp_path: Path) -> None:
    clock = _FakeClock()
    cfg = QuotaConfiguration(rpm_limit=2, tpm_limit=500, rpd_limit=50, safety_margin=0.0, max_wait_seconds=70.0)
    qm = QuotaManager(cfg, quota_dir=tmp_path, monotonic_clock=clock.monotonic, utc_clock=clock.utc_now, sleeper=clock.sleep)

    asyncio.run(qm.acquire(request_units=1, estimated_tokens=200))
    asyncio.run(qm.acquire(request_units=1, estimated_tokens=200))
    # 3rd request hits RPM=2 -> sleeps 60s via fake clock, then succeeds
    asyncio.run(qm.acquire(request_units=1, estimated_tokens=100))
    assert clock.sleeps == [60.0]

    # Max wait enforcement
    cfg_short = QuotaConfiguration(rpm_limit=1, tpm_limit=500, rpd_limit=50, safety_margin=0.0, max_wait_seconds=10.0)
    qm_short = QuotaManager(cfg_short, quota_dir=tmp_path / "short", monotonic_clock=clock.monotonic, utc_clock=clock.utc_now, sleeper=clock.sleep)
    asyncio.run(qm_short.acquire(request_units=1, estimated_tokens=100))
    with pytest.raises(QuotaWaitExceededError):
        asyncio.run(qm_short.acquire(request_units=1, estimated_tokens=100))


def test_rpd_persistence_and_daily_reset(tmp_path: Path) -> None:
    clock = _FakeClock(utc=datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc))
    cfg = QuotaConfiguration(rpm_limit=100, tpm_limit=100000, rpd_limit=2, safety_margin=0.0)
    qm1 = QuotaManager(cfg, quota_dir=tmp_path, monotonic_clock=clock.monotonic, utc_clock=clock.utc_now, sleeper=clock.sleep)

    res = asyncio.run(qm1.acquire(request_units=1, estimated_tokens=50))
    asyncio.run(qm1.record_outcome(res, provider_reported_tokens=48))
    res2 = asyncio.run(qm1.acquire(request_units=1, estimated_tokens=50))
    asyncio.run(qm1.record_outcome(res2, uncertain=True))
    assert res2.status == "uncertain"

    # Restart -> persisted RPD=2 blocks 3rd request
    qm2 = QuotaManager(cfg, quota_dir=tmp_path, monotonic_clock=clock.monotonic, utc_clock=clock.utc_now, sleeper=clock.sleep)
    with pytest.raises(QuotaWaitExceededError):
        asyncio.run(qm2.acquire(request_units=1, estimated_tokens=50))

    # Advance to next Pacific day -> resets RPD
    clock.utc = clock.utc + timedelta(days=1)
    res3 = asyncio.run(qm2.acquire(request_units=1, estimated_tokens=50))
    assert res3.status == "reserved"


def test_concurrent_quota_reservations_race_safe(tmp_path: Path) -> None:
    clock = _FakeClock()
    cfg = QuotaConfiguration(rpm_limit=5, tpm_limit=10000, rpd_limit=3, safety_margin=0.0, max_wait_seconds=1.0)
    qm = QuotaManager(cfg, quota_dir=tmp_path, monotonic_clock=clock.monotonic, utc_clock=clock.utc_now, sleeper=clock.sleep)

    async def run_concurrent() -> list[str]:
        tasks = [qm.acquire(request_units=1, estimated_tokens=10) for _ in range(5)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [type(r).__name__ for r in results]

    outcomes = asyncio.run(run_concurrent())
    assert outcomes.count("QuotaReservation") == 3
    assert outcomes.count("QuotaWaitExceededError") == 2


def test_offline_and_live_quota_state_isolated(tmp_path: Path) -> None:
    clock = _FakeClock()
    cfg = QuotaConfiguration(rpm_limit=10, tpm_limit=10000, rpd_limit=2, safety_margin=0.0)
    qm_off = QuotaManager(cfg, quota_dir=tmp_path, monotonic_clock=clock.monotonic, utc_clock=clock.utc_now, sleeper=clock.sleep, execution_mode="offline_mocked")
    qm_live = QuotaManager(cfg, quota_dir=tmp_path, monotonic_clock=clock.monotonic, utc_clock=clock.utc_now, sleeper=clock.sleep, execution_mode="live")

    asyncio.run(qm_off.acquire(request_units=1, estimated_tokens=10))
    asyncio.run(qm_off.acquire(request_units=1, estimated_tokens=10))
    snap_live = asyncio.run(qm_live.get_snapshot())
    assert snap_live.current_rpd_used == 0
    assert snap_live.remaining_rpd == 2
