"""End-of-speech detection and bounded transcript finalization controller."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Literal

from app.ai.speech.audio_buffer import BoundedAudioBuffer
from app.ai.speech.exceptions import VoiceError
from app.ai.speech.providers import StreamingSTTProvider
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.ai.speech.transcript_accumulator import TranscriptAccumulator

FinalizationStatus = Literal["finalized", "needs_confirmation", "empty_speech", "failed", "cancelled"]


@dataclass(frozen=True, slots=True)
class FinalizationResult:
    """Outcome of turn finalization; never auto-submits unconfirmed partials."""

    status: FinalizationStatus
    transcript_text: str = ""
    was_manual_completion: bool = False
    reason_code: str = ""


class TranscriptFinalizationController:
    """Coordinates VAD end-of-speech, queue drain, single stream-end, and settling."""

    def __init__(
        self,
        *,
        accumulator: TranscriptAccumulator,
        buffer: BoundedAudioBuffer,
        provider: StreamingSTTProvider,
        drain_timeout_seconds: float = 5.0,
        settle_timeout_seconds: float = 1.5,
    ) -> None:
        self._acc = accumulator
        self._buffer = buffer
        self._provider = provider
        self._drain_timeout = drain_timeout_seconds
        self._settle_timeout = settle_timeout_seconds
        self._end_of_speech = asyncio.Event()
        self._settled = asyncio.Event()
        self._lock = asyncio.Lock()
        self._stream_end_sent = False
        self._completed_result: FinalizationResult | None = None

    @property
    def end_of_speech_detected(self) -> bool:
        return self._end_of_speech.is_set()

    def observe_event(self, event: ProviderEvent, *, recording_id: str | None = None) -> None:
        """Update accumulator and signal VAD / finalization milestones."""
        self._acc.apply_event(event, recording_id=recording_id)
        if event.event_type == ProviderEventType.ACTIVITY_END:
            self._end_of_speech.set()
        elif event.event_type in (ProviderEventType.FINAL_TRANSCRIPT, ProviderEventType.TURN_COMPLETE):
            self._end_of_speech.set()
            self._settled.set()

    async def finalize(self, *, was_manual: bool = False, explicit_confirmation: bool = False) -> FinalizationResult:
        """Drain accepted audio, send audio_stream_end once, and settle safely."""
        async with self._lock:
            if self._completed_result is not None:
                return self._completed_result
            self._buffer.close_input()
            try:
                await self._buffer.join(timeout=self._drain_timeout)
            except asyncio.TimeoutError as exc:
                self._acc.lock_final()
                raise VoiceError("Timed out draining audio queue before finalization.", error_code="drain_timeout") from exc
            if not self._stream_end_sent:
                self._stream_end_sent = True
                await asyncio.wait_for(self._provider.finalize_turn(was_manual=was_manual), timeout=self._drain_timeout)
            if not self._settled.is_set():
                try:
                    await asyncio.wait_for(self._settled.wait(), timeout=self._settle_timeout)
                except asyncio.TimeoutError:
                    pass
            self._acc.lock_final()
            result = self._build_result(was_manual=was_manual, explicit_confirmation=explicit_confirmation)
            self._completed_result = result
            return result

    def _build_result(self, *, was_manual: bool, explicit_confirmation: bool) -> FinalizationResult:
        text = self._acc.current_text.strip()
        if not text:
            return FinalizationResult(status="empty_speech", was_manual_completion=was_manual, reason_code="empty_speech")
        if self._acc.is_provider_finalized or explicit_confirmation:
            return FinalizationResult(status="finalized", transcript_text=text, was_manual_completion=was_manual)
        return FinalizationResult(
            status="needs_confirmation",
            transcript_text=text,
            was_manual_completion=was_manual,
            reason_code="finalization_unavailable",
        )
