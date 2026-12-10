"""Atomic, single-process persistent usage ledger for generation quota tracking."""

from __future__ import annotations

import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.ai.llm.exceptions import LLMUsageLedgerError
from app.schemas.llm_quota import (
    GenerationUsageRecord,
    QuotaReservation,
    QuotaReservationStatus,
    UsageReconciliation,
)

LEDGER_SCHEMA_VERSION = "1.0.0"


class PersistedLedgerState(BaseModel):
    """Schema-versioned JSON state persisted to disk per bucket and execution mode."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = LEDGER_SCHEMA_VERSION
    provider: str
    model: str
    quota_bucket_id: str
    execution_mode: Literal["offline_mocked", "live"]
    daily_window_date: str
    consumed_requests: int = Field(default=0, ge=0)
    consumed_tokens: int = Field(default=0, ge=0)
    uncertain_reservations_count: int = Field(default=0, ge=0)
    active_reservations: dict[str, QuotaReservation] = Field(default_factory=dict)
    reconciled_reservation_ids: list[str] = Field(default_factory=list)
    recent_records: list[GenerationUsageRecord] = Field(default_factory=list)
    last_updated_utc: str


class GenerationUsageLedger:
    """Atomic, fail-closed local usage ledger with single-process writer lock."""

    def __init__(
        self,
        *,
        ledger_dir: Path | str = Path("data/llm/usage"),
        provider: str,
        model: str,
        quota_bucket_id: str,
        execution_mode: Literal["offline_mocked", "live"] = "offline_mocked",
        daily_window_date: str,
        expect_existing_live_ledger: bool = False,
        require_confirmed_initial_live_ledger: bool = False,
        initial_live_usage_confirmed: bool = False,
    ) -> None:
        self.ledger_dir = Path(ledger_dir)
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.model = model
        self.quota_bucket_id = quota_bucket_id
        self.execution_mode: Literal["offline_mocked", "live"] = execution_mode

        safe_bucket = "".join(
            c if c.isalnum() or c in "-_" else "_" for c in quota_bucket_id
        )
        self.ledger_file = self.ledger_dir / f"ledger_{safe_bucket}_{execution_mode}.json"
        self.lock_file = self.ledger_dir / f"ledger_{safe_bucket}_{execution_mode}.lock"
        self._lock_acquired = False

        self._acquire_lock()
        try:
            self.state = self._load_and_recover(
                daily_window_date=daily_window_date,
                expect_existing_live_ledger=expect_existing_live_ledger,
                require_confirmed_initial_live_ledger=require_confirmed_initial_live_ledger,
                initial_live_usage_confirmed=initial_live_usage_confirmed,
            )
        except Exception:
            self.close()
            raise

    @staticmethod
    def _is_pid_running(pid: int) -> bool:
        if pid <= 0:
            return False
        if sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259  # STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def _acquire_lock(self) -> None:
        """Acquire exclusive single-process writer lock, reclaiming only dead PID locks."""
        for _ in range(2):
            try:
                fd = os.open(
                    str(self.lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY
                )
                try:
                    os.write(fd, f"{os.getpid()}".encode("ascii"))
                finally:
                    os.close(fd)
                self._lock_acquired = True
                return
            except FileExistsError:
                try:
                    raw_pid = self.lock_file.read_text(encoding="ascii").strip()
                    other_pid = int(raw_pid) if raw_pid.isdigit() else -1
                except OSError:
                    other_pid = -1

                if other_pid > 0 and self._is_pid_running(other_pid):
                    raise LLMUsageLedgerError(
                        f"Usage ledger '{self.ledger_file.name}' is locked by active process {other_pid}."
                    )
                # Stale lock from dead process: remove safely and retry once.
                try:
                    self.lock_file.unlink(missing_ok=True)
                except OSError as exc:
                    raise LLMUsageLedgerError(
                        "Failed to clear stale usage ledger lock."
                    ) from exc

        raise LLMUsageLedgerError(
            f"Unable to acquire exclusive writer lock for '{self.ledger_file.name}'."
        )

    def _load_and_recover(
        self,
        *,
        daily_window_date: str,
        expect_existing_live_ledger: bool,
        require_confirmed_initial_live_ledger: bool = False,
        initial_live_usage_confirmed: bool = False,
    ) -> PersistedLedgerState:
        now_utc = datetime.now(timezone.utc).isoformat()
        if not self.ledger_file.exists():
            if expect_existing_live_ledger and self.execution_mode == "live":
                raise LLMUsageLedgerError(
                    f"Expected live usage ledger '{self.ledger_file.name}' is missing; fail-closed."
                )
            if (
                self.execution_mode == "live"
                and require_confirmed_initial_live_ledger
                and not initial_live_usage_confirmed
            ):
                raise LLMUsageLedgerError(
                    f"Initial live usage ledger '{self.ledger_file.name}' cannot be created without explicit operator confirmation."
                )
            state = PersistedLedgerState(
                provider=self.provider,
                model=self.model,
                quota_bucket_id=self.quota_bucket_id,
                execution_mode=self.execution_mode,
                daily_window_date=daily_window_date,
                last_updated_utc=now_utc,
            )
            self._persist(state)
            return state

        try:
            raw_text = self.ledger_file.read_text(encoding="utf-8")
            loaded = PersistedLedgerState.model_validate_json(raw_text)
        except (OSError, ValidationError, ValueError) as exc:
            raise LLMUsageLedgerError(
                f"Usage ledger '{self.ledger_file.name}' is corrupted or unreadable; fail-closed."
            ) from exc

        if loaded.schema_version != LEDGER_SCHEMA_VERSION:
            raise LLMUsageLedgerError(
                f"Unsupported usage ledger schema version '{loaded.schema_version}'."
            )
        if loaded.quota_bucket_id != self.quota_bucket_id:
            raise LLMUsageLedgerError(
                "Usage ledger bucket identity mismatch; fail-closed."
            )
        if loaded.execution_mode != self.execution_mode:
            raise LLMUsageLedgerError(
                "Usage ledger execution mode mismatch; fail-closed."
            )

        # Recover interrupted reservations conservatively before rolling daily window.
        if loaded.active_reservations:
            for res_id, res in list(loaded.active_reservations.items()):
                if res.status in (
                    QuotaReservationStatus.RESERVED,
                    QuotaReservationStatus.DISPATCHED,
                ):
                    loaded.consumed_requests += res.request_units
                    loaded.consumed_tokens += res.estimated_tokens
                    loaded.uncertain_reservations_count += 1
                    loaded.reconciled_reservation_ids.append(res_id)
                    loaded.recent_records.append(
                        GenerationUsageRecord(
                            record_id=f"rec-{res_id}",
                            request_id=res.request_id,
                            provider=res.provider,
                            model=res.model,
                            quota_bucket_id=res.quota_bucket_id,
                            execution_mode=res.execution_mode,
                            status=QuotaReservationStatus.UNCERTAIN_CONSUMPTION,
                            reserved_tokens=res.estimated_tokens,
                            actual_total_tokens=None,
                            accounted_tokens=res.estimated_tokens,
                            request_units=res.request_units,
                            daily_window_date=loaded.daily_window_date,
                            recorded_at_utc=now_utc,
                        )
                    )
            loaded.active_reservations.clear()

        if loaded.daily_window_date != daily_window_date:
            loaded.daily_window_date = daily_window_date
            loaded.consumed_requests = 0
            loaded.consumed_tokens = 0
            loaded.uncertain_reservations_count = 0
            loaded.reconciled_reservation_ids = []

        loaded.recent_records = loaded.recent_records[-200:]
        loaded.last_updated_utc = now_utc
        self._persist(loaded)
        return loaded

    def roll_daily_window_if_needed(self, daily_window_date: str, now_utc: str) -> None:
        if self.state.daily_window_date != daily_window_date:
            self.state.daily_window_date = daily_window_date
            self.state.consumed_requests = 0
            self.state.consumed_tokens = 0
            self.state.uncertain_reservations_count = 0
            self.state.reconciled_reservation_ids = []
            self.state.last_updated_utc = now_utc
            self._persist(self.state)

    def record_reservation(self, reservation: QuotaReservation, now_utc: str) -> None:
        if reservation.reservation_id in self.state.reconciled_reservation_ids:
            raise LLMUsageLedgerError(
                f"Duplicate reservation_id '{reservation.reservation_id}'."
            )
        self.state.active_reservations[reservation.reservation_id] = reservation
        self.state.last_updated_utc = now_utc
        self._persist(self.state)

    def mark_dispatched(self, reservation_id: str, now_utc: str) -> None:
        res = self.state.active_reservations.get(reservation_id)
        if res is None:
            raise LLMUsageLedgerError(
                f"Cannot mark unknown reservation '{reservation_id}' as dispatched."
            )
        res.status = QuotaReservationStatus.DISPATCHED
        self.state.last_updated_utc = now_utc
        self._persist(self.state)

    def record_reconciliation(
        self,
        reservation: QuotaReservation,
        reconciliation: UsageReconciliation,
        now_utc: str,
    ) -> None:
        if reservation.reservation_id in self.state.reconciled_reservation_ids:
            raise LLMUsageLedgerError(
                f"Duplicate reconciliation attempted for reservation '{reservation.reservation_id}'."
            )

        self.state.active_reservations.pop(reservation.reservation_id, None)
        self.state.reconciled_reservation_ids.append(reservation.reservation_id)
        self.state.reconciled_reservation_ids = self.state.reconciled_reservation_ids[-500:]

        self.state.consumed_requests += reconciliation.request_units_consumed
        self.state.consumed_tokens += reconciliation.accounted_tokens
        if reconciliation.final_status == QuotaReservationStatus.UNCERTAIN_CONSUMPTION:
            self.state.uncertain_reservations_count += 1

        self.state.recent_records.append(
            GenerationUsageRecord(
                record_id=f"rec-{reservation.reservation_id}",
                request_id=reservation.request_id,
                provider=reservation.provider,
                model=reservation.model,
                quota_bucket_id=reservation.quota_bucket_id,
                execution_mode=reservation.execution_mode,
                status=reconciliation.final_status,
                reserved_tokens=reconciliation.reserved_tokens,
                actual_total_tokens=reconciliation.actual_total_tokens,
                accounted_tokens=reconciliation.accounted_tokens,
                request_units=reconciliation.request_units_consumed,
                daily_window_date=self.state.daily_window_date,
                recorded_at_utc=now_utc,
            )
        )
        self.state.recent_records = self.state.recent_records[-200:]
        self.state.last_updated_utc = now_utc
        self._persist(self.state)

    def _persist(self, state: PersistedLedgerState) -> None:
        tmp_path = self.ledger_file.with_suffix(".json.tmp")
        payload = state.model_dump_json(indent=2) + "\n"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.ledger_file)

    @staticmethod
    def quarantine_corrupted_ledger(
        ledger_file: Path, *, quarantine_dir: Path | None = None
    ) -> Path:
        """Explicit operator recovery helper: move corrupted ledger aside safely."""
        target_dir = quarantine_dir or (ledger_file.parent / "quarantine")
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = target_dir / f"{ledger_file.stem}.{stamp}.corrupt.json"
        shutil.move(str(ledger_file), str(dest))
        return dest

    def close(self) -> None:
        if self._lock_acquired:
            self.lock_file.unlink(missing_ok=True)
            self._lock_acquired = False
