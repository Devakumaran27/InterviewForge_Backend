"""Fail-closed persistent voice execution guard for Gemini STT and TTS (Phase 13A.10)."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

from app.ai.speech.exceptions import (
    VoiceConfigurationError,
    VoiceQuotaExhaustedError,
    VoiceQuotaStoreError,
)
from app.ai.speech.quota_ledger import PersistedVoiceQuotaState, VoiceQuotaLedger
from app.config import Settings


class VoiceExecutionGuard:
    """Fail-closed pre-connection guard with persistent STT/TTS quota accounting."""

    def __init__(
        self,
        settings: Settings,
        *,
        ledger_dir: Path | str | None = None,
        require_persistent_ledger: bool = False,
        execution_mode: Literal["offline_mocked", "live"] | None = None,
        utc_clock: Callable[[], datetime] | None = None,
        monotonic_clock: Callable[[], float] | None = None,
    ) -> None:
        self._settings = settings
        self._utc_now = utc_clock or (lambda: datetime.now(timezone.utc))
        self._monotonic = monotonic_clock or time.monotonic
        self._stt_rpm_window: deque[float] = deque()
        self._tts_rpm_window: deque[float] = deque()
        self._tts_semaphore = asyncio.Semaphore(settings.voice_tts_max_concurrency)
        self._lock = asyncio.Lock()
        mode: Literal["offline_mocked", "live"] = execution_mode or (
            "live" if settings.voice_live_enabled else "offline_mocked"
        )
        if require_persistent_ledger and ledger_dir is None:
            raise VoiceQuotaStoreError("Persistent voice quota ledger directory is required.")
        self._ledger: VoiceQuotaLedger | None = None
        if ledger_dir is not None:
            self._ledger = VoiceQuotaLedger(
                ledger_dir=ledger_dir,
                provider=settings.voice_provider,
                stt_model=settings.voice_stt_model,
                tts_model=settings.voice_tts_model,
                daily_window_date=self._current_daily_window(),
                execution_mode=mode,
            )
            self._state = self._ledger.state
        else:
            self._state = PersistedVoiceQuotaState(
                provider=settings.voice_provider,
                stt_model=settings.voice_stt_model,
                tts_model=settings.voice_tts_model,
                execution_mode=mode,
                daily_window_date=self._current_daily_window(),
                last_updated_utc=self._utc_now().isoformat(),
            )

    @property
    def stt_sessions_used(self) -> int:
        return self._state.stt_sessions_started

    @property
    def stt_connection_attempts(self) -> int:
        return self._state.stt_connection_attempts

    @property
    def stt_audio_seconds_reserved(self) -> float:
        return self._state.stt_audio_seconds_reserved

    @property
    def stt_audio_seconds_confirmed(self) -> float:
        return self._state.stt_audio_seconds_confirmed

    @property
    def stt_failed_or_uncertain_attempts(self) -> int:
        return self._state.stt_failed_or_uncertain_attempts

    @property
    def tts_requests_used(self) -> int:
        return self._state.tts_requests_reserved

    @property
    def tts_requests_confirmed(self) -> int:
        return self._state.tts_requests_confirmed

    @property
    def tts_failed_or_uncertain_requests(self) -> int:
        return self._state.tts_failed_or_uncertain_requests

    @property
    def tts_input_chars_used(self) -> int:
        return self._state.tts_input_chars_total

    @property
    def tts_tokens_used(self) -> int:
        return self._state.tts_reported_tokens_confirmed

    @property
    def tts_semaphore(self) -> asyncio.Semaphore:
        return self._tts_semaphore

    def _current_daily_window(self) -> str:
        tz = ZoneInfo(self._settings.voice_quota_timezone)
        return self._utc_now().astimezone(tz).strftime("%Y-%m-%d")

    def _roll_window_if_needed(self) -> None:
        win = self._current_daily_window()
        now_iso = self._utc_now().isoformat()
        if self._ledger is not None:
            self._ledger.roll_daily_window_if_needed(win, now_iso)
            self._state = self._ledger.state
        elif self._state.daily_window_date != win:
            self._state = PersistedVoiceQuotaState(
                provider=self._state.provider,
                stt_model=self._state.stt_model,
                tts_model=self._state.tts_model,
                execution_mode=self._state.execution_mode,
                daily_window_date=win,
                last_updated_utc=now_iso,
            )

    def _persist(self) -> None:
        if self._ledger is not None:
            self._ledger.save()

    def _check_rpm(self, window: deque[float], limit: int | None, label: str) -> None:
        if limit is None:
            return
        now = self._monotonic()
        while window and window[0] <= now - 60.0:
            window.popleft()
        if len(window) >= limit:
            raise VoiceQuotaExhaustedError(f"Configured per-minute {label} RPM ceiling reached.")
        window.append(now)

    async def check_and_reserve_stt_session(self, *, estimated_audio_seconds: float | None = None) -> str:
        """Verify live enablement, verified free-tier limits, and reserve one STT session."""
        self._validate_common_live_flags()
        if self._settings.voice_stt_rpd_limit is None:
            raise VoiceConfigurationError("Voice STT RPD limit must be configured.")
        est_sec = float(estimated_audio_seconds if estimated_audio_seconds is not None else self._settings.voice_max_audio_seconds)
        async with self._lock:
            self._roll_window_if_needed()
            if self._state.stt_sessions_started >= self._settings.voice_stt_rpd_limit:
                raise VoiceQuotaExhaustedError("Configured daily voice STT session ceiling reached.")
            if (self._state.stt_audio_seconds_reserved + est_sec) > self._settings.voice_stt_max_audio_seconds_per_day:
                raise VoiceQuotaExhaustedError("Configured daily voice STT audio duration ceiling reached.")
            self._check_rpm(self._stt_rpm_window, self._settings.voice_stt_rpm_limit, "voice STT")
            res_id = f"stt_{uuid4().hex[:12]}"
            self._state.stt_connection_attempts += 1
            self._state.stt_sessions_started += 1
            self._state.stt_audio_seconds_reserved += est_sec
            self._state.active_stt_reservations[res_id] = {"estimated_seconds": est_sec, "reserved_at": self._utc_now().isoformat()}
            self._persist()
            return res_id

    async def record_stt_outcome(
        self, reservation_id: str | None, *, succeeded: bool, confirmed_audio_seconds: float | None = None
    ) -> None:
        """Finalize STT reservation without refunding dispatched or failed attempts."""
        async with self._lock:
            if reservation_id:
                self._state.active_stt_reservations.pop(reservation_id, None)
            if succeeded:
                if confirmed_audio_seconds is not None and confirmed_audio_seconds > 0:
                    self._state.stt_audio_seconds_confirmed += float(confirmed_audio_seconds)
            else:
                self._state.stt_failed_or_uncertain_attempts += 1
            self._persist()

    async def check_and_reserve_tts_request(self, *, input_chars: int = 0) -> str:
        """Verify live enablement, TTS RPD/RPM/char limits, and reserve one TTS slot."""
        self._validate_common_live_flags()
        if self._settings.voice_tts_rpd_limit is None:
            raise VoiceConfigurationError("Voice TTS RPD limit must be configured.")
        chars = max(0, int(input_chars))
        async with self._lock:
            self._roll_window_if_needed()
            if self._state.tts_requests_reserved >= self._settings.voice_tts_rpd_limit:
                raise VoiceQuotaExhaustedError("Configured daily voice TTS request ceiling reached.")
            if (self._state.tts_input_chars_total + chars) > self._settings.voice_tts_max_input_chars_per_day:
                raise VoiceQuotaExhaustedError("Configured daily voice TTS input character ceiling reached.")
            self._check_rpm(self._tts_rpm_window, self._settings.voice_tts_rpm_limit, "voice TTS")
            res_id = f"tts_{uuid4().hex[:12]}"
            self._state.tts_requests_reserved += 1
            self._state.tts_input_chars_total += chars
            self._state.active_tts_reservations[res_id] = {"input_chars": chars, "reserved_at": self._utc_now().isoformat()}
            self._persist()
            return res_id

    def reconcile_tts_usage(
        self, token_count: int = 0, *, reservation_id: str | None = None, succeeded: bool = True
    ) -> None:
        """Record provider-reported TTS outcome and tokens without inventing usage."""
        if reservation_id:
            self._state.active_tts_reservations.pop(reservation_id, None)
        if succeeded:
            self._state.tts_requests_confirmed += 1
            if isinstance(token_count, int) and token_count > 0:
                self._state.tts_reported_tokens_confirmed += token_count
        else:
            self._state.tts_failed_or_uncertain_requests += 1
        self._persist()

    def _validate_common_live_flags(self) -> None:
        if not self._settings.voice_live_enabled:
            raise VoiceConfigurationError("VOICE_LIVE_ENABLED is false; live voice is disabled.")
        if self._settings.voice_provider != "gemini":
            raise VoiceConfigurationError("Unsupported voice provider.")
        if not self._settings.voice_quota_verified:
            raise VoiceConfigurationError("Voice free-tier quota must be verified and configured.")
        if not self._settings.llm_free_tier_only or (
            self._settings.llm_auto_fallback_enabled and not self._settings.multi_llm_enabled
        ):
            raise VoiceConfigurationError("Free-tier-only guardrails must remain active.")
        self._settings.require_gemini_api_key()

    def snapshot(self) -> dict[str, Any]:
        """Return a sanitized snapshot of current daily voice quota accounting."""
        return self._state.model_dump(mode="json")

    def close(self) -> None:
        """Release persistent quota ledger lock if held."""
        if self._ledger is not None:
            self._ledger.close()
