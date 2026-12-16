"""Throttled, coalescing WebSocket transcript publisher for Phase 13A.6."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import time
from typing import Any
from uuid import uuid4

from app.ai.speech.exceptions import VoiceBackpressureError
from app.ai.speech.finalization_controller import FinalizationResult
from app.schemas.voice import (
    ServerErrorEvent,
    ServerFinalTranscriptEvent,
    ServerPartialTranscriptEvent,
    ServerTranscriptConfirmationRequiredEvent,
)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TranscriptPublisher:
    """Publishes monotonic, throttled partial and critical final transcript events."""

    def __init__(
        self,
        *,
        interview_id: str,
        recording_id: str,
        outbound_queue: asyncio.Queue[dict[str, Any] | None],
        throttle_interval_seconds: float = 0.2,
        critical_put_timeout_seconds: float = 1.0,
    ) -> None:
        self._interview_id = interview_id
        self._recording_id = recording_id
        self._outbound = outbound_queue
        self._throttle_interval = max(0.0, throttle_interval_seconds)
        self._critical_timeout = critical_put_timeout_seconds
        self._sequence = 0
        self._last_emitted_revision = 0
        self._last_emit_ts = 0.0
        self._pending_partial: tuple[str, int] | None = None
        self._flush_task: asyncio.Task[None] | None = None
        self._final_emitted = False

    @property
    def recording_id(self) -> str:
        return self._recording_id

    @property
    def final_emitted(self) -> bool:
        return self._final_emitted

    async def publish_partial(self, *, transcript: str, revision: int) -> None:
        """Emit or coalesce a non-final transcript snapshot without blocking audio."""
        if self._final_emitted or not transcript or revision <= self._last_emitted_revision:
            return
        now = time.monotonic()
        elapsed = now - self._last_emit_ts
        if self._throttle_interval > 0 and elapsed < self._throttle_interval:
            self._pending_partial = (transcript, revision)
            self._ensure_flush_task(self._throttle_interval - elapsed)
            return
        self._emit_partial_nowait(transcript=transcript, revision=revision, now=now)

    def _emit_partial_nowait(self, *, transcript: str, revision: int, now: float) -> None:
        if self._final_emitted or revision <= self._last_emitted_revision:
            return
        payload = ServerPartialTranscriptEvent(
            interview_id=self._interview_id,
            recording_id=self._recording_id,
            event_id=f"evt_{uuid4().hex[:16]}",
            sequence_number=self._sequence,
            transcript=transcript,
            revision=revision,
            timestamp=_utc_iso(),
        ).model_dump()
        try:
            self._outbound.put_nowait(payload)
            self._sequence += 1
            self._last_emitted_revision = revision
            self._last_emit_ts = now
            self._pending_partial = None
        except asyncio.QueueFull:
            self._pending_partial = (transcript, revision)
            self._ensure_flush_task(max(0.05, self._throttle_interval))

    def _ensure_flush_task(self, delay: float) -> None:
        if self._flush_task is not None and not self._flush_task.done():
            return
        self._flush_task = asyncio.create_task(self._delayed_flush(delay), name="transcript-throttle-flush")

    async def _delayed_flush(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
            if self._pending_partial is not None and not self._final_emitted:
                text, rev = self._pending_partial
                self._emit_partial_nowait(transcript=text, revision=rev, now=time.monotonic())
        except asyncio.CancelledError:
            raise

    async def publish_final(
        self, result: FinalizationResult, *, completion_reason: str = "manual_complete", revision: int | None = None
    ) -> None:
        """Emit exactly one final_transcript, confirmation_required, or empty_speech event."""
        if self._final_emitted:
            return
        self._final_emitted = True
        await self.close()
        rev = max(1, revision if revision is not None else self._last_emitted_revision)
        if result.status == "finalized":
            payload = ServerFinalTranscriptEvent(
                interview_id=self._interview_id,
                recording_id=self._recording_id,
                event_id=f"evt_{uuid4().hex[:16]}",
                sequence_number=self._sequence,
                transcript=result.transcript_text,
                revision=rev,
                timestamp=_utc_iso(),
                finalization_source="provider_final",
                completion_reason=completion_reason,
            ).model_dump()
        elif result.status == "needs_confirmation":
            payload = ServerTranscriptConfirmationRequiredEvent(
                interview_id=self._interview_id,
                recording_id=self._recording_id,
                event_id=f"evt_{uuid4().hex[:16]}",
                sequence_number=self._sequence,
                transcript=result.transcript_text,
                revision=rev,
                timestamp=_utc_iso(),
                finalization_source="provider_unconfirmed",
                completion_reason=result.reason_code or "finalization_unavailable",
            ).model_dump()
        else:
            payload = ServerErrorEvent(
                error_code=result.reason_code or "empty_speech",
                message="No finalized speech detected.",
                recoverable=True,
            ).model_dump()
        self._sequence += 1
        await self._put_critical(payload)

    async def _put_critical(self, payload: dict[str, Any]) -> None:
        try:
            await asyncio.wait_for(self._outbound.put(payload), timeout=self._critical_timeout)
        except asyncio.TimeoutError as exc:
            raise VoiceBackpressureError("Slow WebSocket client blocked critical transcript delivery.") from exc

    async def close(self) -> None:
        """Cancel any pending throttled partial flush task."""
        self._pending_partial = None
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
            await asyncio.gather(self._flush_task, return_exceptions=True)
        self._flush_task = None
