"""Atomic, fail-closed persistent voice quota ledger (Phase 13A.10)."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.ai.speech.exceptions import VoiceQuotaStoreError

VOICE_LEDGER_SCHEMA_VERSION = "1.0.0"


class PersistedVoiceQuotaState(BaseModel):
    """Schema-versioned persistent daily voice quota accounting."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = VOICE_LEDGER_SCHEMA_VERSION
    provider: str
    stt_model: str
    tts_model: str
    execution_mode: Literal["offline_mocked", "live"]
    daily_window_date: str
    stt_connection_attempts: int = Field(default=0, ge=0)
    stt_sessions_started: int = Field(default=0, ge=0)
    stt_audio_seconds_reserved: float = Field(default=0.0, ge=0.0)
    stt_audio_seconds_confirmed: float = Field(default=0.0, ge=0.0)
    stt_failed_or_uncertain_attempts: int = Field(default=0, ge=0)
    tts_requests_reserved: int = Field(default=0, ge=0)
    tts_requests_confirmed: int = Field(default=0, ge=0)
    tts_failed_or_uncertain_requests: int = Field(default=0, ge=0)
    tts_input_chars_total: int = Field(default=0, ge=0)
    tts_reported_tokens_confirmed: int = Field(default=0, ge=0)
    active_stt_reservations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    active_tts_reservations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    last_updated_utc: str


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
                return exit_code.value == 259
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class VoiceQuotaLedger:
    """Atomic, exclusive-locked JSON ledger for STT and TTS quota tracking."""

    def __init__(
        self,
        *,
        ledger_dir: Path | str,
        provider: str,
        stt_model: str,
        tts_model: str,
        daily_window_date: str,
        execution_mode: Literal["offline_mocked", "live"] = "live",
    ) -> None:
        self.ledger_dir = Path(ledger_dir)
        try:
            self.ledger_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise VoiceQuotaStoreError("Unable to initialize voice quota directory.") from exc
        safe_prov = "".join(c if c.isalnum() or c in "-_" else "_" for c in provider)
        self.ledger_file = self.ledger_dir / f"voice_ledger_{safe_prov}_{execution_mode}.json"
        self.lock_file = self.ledger_dir / f"voice_ledger_{safe_prov}_{execution_mode}.lock"
        self._lock_acquired = False
        self._acquire_lock()
        try:
            self.state = self._load_or_init(
                provider=provider,
                stt_model=stt_model,
                tts_model=tts_model,
                execution_mode=execution_mode,
                daily_window_date=daily_window_date,
            )
        except Exception:
            self.close()
            raise

    def _acquire_lock(self) -> None:
        for _ in range(2):
            try:
                fd = os.open(str(self.lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, f"{os.getpid()}".encode("ascii"))
                finally:
                    os.close(fd)
                self._lock_acquired = True
                return
            except FileExistsError:
                self._handle_existing_lock()
            except OSError as exc:
                raise VoiceQuotaStoreError("Unable to acquire voice quota lock.") from exc
        raise VoiceQuotaStoreError("Unable to acquire exclusive voice quota lock.")

    def _handle_existing_lock(self) -> None:
        try:
            raw_pid = self.lock_file.read_text(encoding="ascii").strip()
            other_pid = int(raw_pid) if raw_pid.isdigit() else -1
        except OSError:
            other_pid = -1
        if other_pid > 0 and _is_pid_running(other_pid):
            raise VoiceQuotaStoreError("Voice quota ledger is locked by another active process.")
        try:
            self.lock_file.unlink(missing_ok=True)
        except OSError as exc:
            raise VoiceQuotaStoreError("Failed to clear stale voice quota lock.") from exc

    def _load_or_init(
        self,
        *,
        provider: str,
        stt_model: str,
        tts_model: str,
        execution_mode: Literal["offline_mocked", "live"],
        daily_window_date: str,
    ) -> PersistedVoiceQuotaState:
        now_iso = datetime.now(timezone.utc).isoformat()
        if not self.ledger_file.exists():
            state = PersistedVoiceQuotaState(
                provider=provider,
                stt_model=stt_model,
                tts_model=tts_model,
                execution_mode=execution_mode,
                daily_window_date=daily_window_date,
                last_updated_utc=now_iso,
            )
            self._write_state(state)
            return state
        try:
            raw_text = self.ledger_file.read_text(encoding="utf-8")
            state = PersistedVoiceQuotaState.model_validate_json(raw_text)
        except (OSError, ValidationError, ValueError) as exc:
            raise VoiceQuotaStoreError("Voice quota ledger is unreadable or corrupted.") from exc
        recovered = False
        if state.active_stt_reservations:
            state.stt_failed_or_uncertain_attempts += len(state.active_stt_reservations)
            state.active_stt_reservations.clear()
            recovered = True
        if state.active_tts_reservations:
            state.tts_failed_or_uncertain_requests += len(state.active_tts_reservations)
            state.active_tts_reservations.clear()
            recovered = True
        if recovered:
            state.last_updated_utc = now_iso
            self._write_state(state)
        return state

    def roll_daily_window_if_needed(self, current_window_date: str, now_utc: str) -> None:
        """Reset daily counters when the provider daily reset window advances."""
        if self.state.daily_window_date == current_window_date:
            return
        self.state = PersistedVoiceQuotaState(
            provider=self.state.provider,
            stt_model=self.state.stt_model,
            tts_model=self.state.tts_model,
            execution_mode=self.state.execution_mode,
            daily_window_date=current_window_date,
            last_updated_utc=now_utc,
        )
        self._write_state(self.state)

    def save(self) -> None:
        """Persist current ledger state atomically."""
        self.state.last_updated_utc = datetime.now(timezone.utc).isoformat()
        self._write_state(self.state)

    def _write_state(self, state: PersistedVoiceQuotaState) -> None:
        tmp_file = self.ledger_file.with_suffix(".json.tmp")
        bak_file = self.ledger_file.with_suffix(".json.bak")
        try:
            payload = state.model_dump_json(indent=2)
            with open(tmp_file, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            if self.ledger_file.exists():
                shutil.copy2(self.ledger_file, bak_file)
            os.replace(tmp_file, self.ledger_file)
        except OSError as exc:
            raise VoiceQuotaStoreError("Failed to persist voice quota ledger.") from exc

    def close(self) -> None:
        """Release exclusive lock file if owned by this process."""
        if self._lock_acquired:
            try:
                self.lock_file.unlink(missing_ok=True)
            except OSError:
                pass
            self._lock_acquired = False
