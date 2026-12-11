import asyncio
import json
import os
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from app.ai.rag.embeddings.models import DailyQuotaExhaustedError, InvalidRequestError
from app.schemas.quota import (
    QuotaConfiguration,
    QuotaDecision,
    QuotaReservation,
    QuotaSnapshot,
    QuotaUsage,
)


class QuotaWaitExceededError(DailyQuotaExhaustedError):
    """Raised when required quota wait exceeds max_wait_seconds or daily RPD is exhausted."""


class QuotaManager:
    """Asynchronous sliding-window RPM/TPM and persistent RPD quota manager."""

    def __init__(
        self,
        config: QuotaConfiguration | None = None,
        quota_dir: Path | str = Path("data/embeddings/quota"),
        monotonic_clock: Callable[[], float] | None = None,
        utc_clock: Callable[[], datetime] | None = None,
        sleeper: Callable[[float], Awaitable[None]] | None = None,
        execution_mode: str = "live",
    ) -> None:
        self.config = config or QuotaConfiguration()
        self.quota_dir = Path(quota_dir)
        self.quota_dir.mkdir(parents=True, exist_ok=True)
        self._monotonic = monotonic_clock or time.monotonic
        self._utc_now = utc_clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleeper or asyncio.sleep
        self.execution_mode = execution_mode
        self._lock = asyncio.Lock()

        self._rpm_window: deque[tuple[float, int]] = deque()
        self._tpm_window: deque[tuple[float, int]] = deque()
        self.total_wait_seconds: float = 0.0
        self._usage = self._load_or_init_usage()

    @property
    def _usage_file(self) -> Path:
        safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.config.project_label)
        return self.quota_dir / f"quota_{safe_label}_{self.execution_mode}.json"

    def _current_daily_window(self) -> str:
        tz = ZoneInfo(self.config.daily_reset_timezone)
        return self._utc_now().astimezone(tz).strftime("%Y-%m-%d")

    def _load_or_init_usage(self) -> QuotaUsage:
        today = self._current_daily_window()
        now_iso = self._utc_now().isoformat()
        if self._usage_file.exists():
            try:
                loaded = QuotaUsage.model_validate_json(self._usage_file.read_text(encoding="utf-8"))
                if loaded.daily_window_date == today and loaded.model == self.config.model:
                    return loaded
            except Exception:  # noqa: BLE001
                pass
        return QuotaUsage(
            provider=self.config.provider,
            model=self.config.model,
            project_label=self.config.project_label,
            daily_window_date=today,
            consumed_requests=0,
            estimated_tokens_consumed=0,
            provider_reported_tokens=None,
            is_local_estimate_only=True,
            last_updated_utc=now_iso,
        )

    def _persist_usage(self) -> None:
        tmp_path = self._usage_file.with_suffix(".json.tmp")
        payload = self._usage.model_dump_json(indent=2) + "\n"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self._usage_file)

    def _rollover_daily_if_needed(self) -> None:
        today = self._current_daily_window()
        if self._usage.daily_window_date != today:
            self._usage = QuotaUsage(
                provider=self.config.provider,
                model=self.config.model,
                project_label=self.config.project_label,
                daily_window_date=today,
                consumed_requests=0,
                estimated_tokens_consumed=0,
                provider_reported_tokens=None,
                is_local_estimate_only=True,
                last_updated_utc=self._utc_now().isoformat(),
            )
            self._persist_usage()

    def _prune_windows(self, now_mono: float) -> None:
        cutoff = now_mono - 60.0
        while self._rpm_window and self._rpm_window[0][0] <= cutoff:
            self._rpm_window.popleft()
        while self._tpm_window and self._tpm_window[0][0] <= cutoff:
            self._tpm_window.popleft()

    def _build_snapshot(self, now_mono: float) -> QuotaSnapshot:
        self._rollover_daily_if_needed()
        self._prune_windows(now_mono)
        rpm_used = sum(u for _ts, u in self._rpm_window)
        tpm_used = sum(t for _ts, t in self._tpm_window)
        rpd_used = self._usage.consumed_requests
        eff_rpm = self.config.effective_rpm_limit
        eff_tpm = self.config.effective_tpm_limit
        eff_rpd = self.config.effective_rpd_limit
        return QuotaSnapshot(
            provider=self.config.provider,
            model=self.config.model,
            project_label=self.config.project_label,
            effective_rpm_limit=eff_rpm,
            effective_tpm_limit=eff_tpm,
            effective_rpd_limit=eff_rpd,
            current_rpm_used=rpm_used,
            current_tpm_used=tpm_used,
            current_rpd_used=rpd_used,
            remaining_rpm=max(0, eff_rpm - rpm_used),
            remaining_tpm=max(0, eff_tpm - tpm_used),
            remaining_rpd=max(0, eff_rpd - rpd_used),
            daily_window_date=self._usage.daily_window_date,
            is_local_estimate_only=True,
        )

    async def get_snapshot(self) -> QuotaSnapshot:
        async with self._lock:
            return self._build_snapshot(self._monotonic())

    def _compute_wait_seconds(
        self,
        snap: QuotaSnapshot,
        request_units: int,
        estimated_tokens: int,
        now_mono: float,
    ) -> float:
        wait_rpm = 0.0
        if snap.current_rpm_used + request_units > snap.effective_rpm_limit and self._rpm_window:
            wait_rpm = max(0.0, (self._rpm_window[0][0] + 60.0) - now_mono)

        wait_tpm = 0.0
        if snap.current_tpm_used + estimated_tokens > snap.effective_tpm_limit and self._tpm_window:
            needed = (snap.current_tpm_used + estimated_tokens) - snap.effective_tpm_limit
            freed = 0
            for ts, toks in self._tpm_window:
                freed += toks
                if freed >= needed:
                    wait_tpm = max(0.0, (ts + 60.0) - now_mono)
                    break
        return max(wait_rpm, wait_tpm)

    def _commit_reservation(
        self,
        request_units: int,
        estimated_tokens: int,
        now_mono: float,
    ) -> QuotaDecision:
        self._rpm_window.append((now_mono, request_units))
        self._tpm_window.append((now_mono, estimated_tokens))
        self._usage.consumed_requests += request_units
        self._usage.estimated_tokens_consumed += estimated_tokens
        self._usage.last_updated_utc = self._utc_now().isoformat()
        self._persist_usage()
        reservation = QuotaReservation(
            reservation_id=f"qres_{uuid.uuid4().hex[:12]}",
            provider=self.config.provider,
            model=self.config.model,
            project_label=self.config.project_label,
            reserved_requests=request_units,
            estimated_input_tokens=estimated_tokens,
            reserved_at_utc=self._usage.last_updated_utc,
            monotonic_ts=now_mono,
            status="reserved",
        )
        return QuotaDecision(
            status="allowed",
            allowed=True,
            wait_seconds=0.0,
            reason="Quota reserved.",
            snapshot=self._build_snapshot(now_mono),
            reservation=reservation,
        )

    async def check_and_reserve(
        self,
        request_units: int = 1,
        estimated_tokens: int = 1,
    ) -> QuotaDecision:
        """Atomically check budgets and reserve quota if immediately available."""
        async with self._lock:
            now_mono = self._monotonic()
            snap = self._build_snapshot(now_mono)

            if estimated_tokens > snap.effective_tpm_limit:
                return QuotaDecision(
                    status="oversized_rejected",
                    allowed=False,
                    wait_seconds=0.0,
                    reason=(
                        f"Estimated tokens ({estimated_tokens}) exceed effective TPM limit "
                        f"({snap.effective_tpm_limit})."
                    ),
                    snapshot=snap,
                )
            if request_units > snap.effective_rpm_limit:
                return QuotaDecision(
                    status="oversized_rejected",
                    allowed=False,
                    wait_seconds=0.0,
                    reason=f"Request units ({request_units}) exceed effective RPM limit ({snap.effective_rpm_limit}).",
                    snapshot=snap,
                )
            if snap.current_rpd_used + request_units > snap.effective_rpd_limit:
                return QuotaDecision(
                    status="budget_exceeded",
                    allowed=False,
                    wait_seconds=0.0,
                    reason=(
                        f"Daily RPD budget exhausted ({snap.current_rpd_used}/{snap.effective_rpd_limit})."
                    ),
                    snapshot=snap,
                )

            wait_needed = self._compute_wait_seconds(snap, request_units, estimated_tokens, now_mono)
            if wait_needed > 0.0:
                if wait_needed > self.config.max_wait_seconds:
                    return QuotaDecision(
                        status="budget_exceeded",
                        allowed=False,
                        wait_seconds=round(wait_needed, 3),
                        reason=(
                            f"Required quota wait ({wait_needed:.2f}s) exceeds max_wait_seconds "
                            f"({self.config.max_wait_seconds:.2f}s)."
                        ),
                        snapshot=snap,
                    )
                return QuotaDecision(
                    status="wait_required",
                    allowed=False,
                    wait_seconds=round(wait_needed, 3),
                    reason="Sliding-window RPM/TPM limit reached; wait required.",
                    snapshot=snap,
                )

            return self._commit_reservation(request_units, estimated_tokens, now_mono)

    async def acquire(
        self,
        request_units: int = 1,
        estimated_tokens: int = 1,
    ) -> QuotaReservation:
        """Reserve quota, sleeping outside the lock when temporary RPM/TPM wait is needed."""
        total_waited = 0.0
        while True:
            decision = await self.check_and_reserve(
                request_units=request_units,
                estimated_tokens=estimated_tokens,
            )
            if decision.allowed and decision.reservation is not None:
                return decision.reservation
            if decision.status == "oversized_rejected":
                raise InvalidRequestError(decision.reason)
            if decision.status == "budget_exceeded":
                raise QuotaWaitExceededError(decision.reason)

            sleep_for = max(0.01, decision.wait_seconds)
            if total_waited + sleep_for > self.config.max_wait_seconds:
                raise QuotaWaitExceededError(
                    f"Cumulative quota wait ({total_waited + sleep_for:.2f}s) exceeds max_wait_seconds."
                )
            await self._sleep(sleep_for)
            self.total_wait_seconds += sleep_for
            total_waited += sleep_for

    async def record_outcome(
        self,
        reservation: QuotaReservation,
        provider_reported_tokens: int | None = None,
        uncertain: bool = False,
    ) -> QuotaReservation:
        """Finalize reservation status conservatively (uncertain outcomes stay counted)."""
        async with self._lock:
            if uncertain:
                reservation.status = "uncertain"
                return reservation
            reservation.status = "committed"
            if provider_reported_tokens is not None:
                prev = self._usage.provider_reported_tokens or 0
                self._usage.provider_reported_tokens = prev + provider_reported_tokens
                self._usage.last_updated_utc = self._utc_now().isoformat()
                self._persist_usage()
            return reservation
