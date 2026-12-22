"""Concurrent audio ingestion, provider send/receive, and serialized WS sender."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
from typing import Any
from uuid import uuid4

from fastapi import WebSocket

from app.ai.speech.audio_buffer import BoundedAudioBuffer
from app.ai.speech.concept_tracker import PreliminaryConceptTracker, TrustedConceptContext
from app.ai.speech.concept_tracking_worker import ConceptTrackingWorker
from app.ai.speech.exceptions import VoiceError
from app.ai.speech.finalization_controller import FinalizationResult, TranscriptFinalizationController
from app.ai.speech.providers import StreamingSTTProvider
from app.ai.speech.streaming_events import (
    ProviderEvent,
    ProviderEventType,
    RecordingState,
    validate_recording_transition,
)
from app.ai.speech.transcript_accumulator import TranscriptAccumulator
from app.ai.speech.transcript_publisher import TranscriptPublisher
from app.schemas.voice import ServerErrorEvent, ServerVoiceFallbackEvent

logger = logging.getLogger(__name__)


class ParallelAudioPipeline:
    """Supervises concurrent audio streaming tasks for a single recording turn."""

    def __init__(
        self,
        *,
        websocket: WebSocket,
        buffer: BoundedAudioBuffer,
        stt_provider: StreamingSTTProvider,
        send_timeout_seconds: float,
        cleanup_timeout_seconds: float = 2.0,
        settle_timeout_seconds: float = 0.25,
        emit_transcript_events: bool = False,
        throttle_interval_seconds: float = 0.2,
        outbound_maxsize: int = 64,
        concept_context: TrustedConceptContext | None = None,
        concept_process_delay_seconds: float = 0.0,
        on_fatal_error: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._ws = websocket
        self._buffer = buffer
        self._provider = stt_provider
        self._send_timeout = send_timeout_seconds
        self._cleanup_timeout = cleanup_timeout_seconds
        self._emit_transcript_events = emit_transcript_events
        self._throttle_interval = throttle_interval_seconds
        self._concept_context = concept_context
        self._concept_delay = concept_process_delay_seconds
        self._on_fatal_error = on_fatal_error
        self._state = RecordingState.IDLE
        self._outbound: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=outbound_maxsize)
        self._tasks: list[asyncio.Task[Any]] = []
        self._received_events: list[ProviderEvent] = []
        self._finalizing_lock = asyncio.Lock()
        self._recording_id = "default"
        self._question_id = ""
        self._accumulator = TranscriptAccumulator()
        self._publisher: TranscriptPublisher | None = None
        self._concept_worker: ConceptTrackingWorker | None = None
        self._finalizer = TranscriptFinalizationController(
            accumulator=self._accumulator,
            buffer=self._buffer,
            provider=self._provider,
            drain_timeout_seconds=self._send_timeout,
            settle_timeout_seconds=settle_timeout_seconds,
        )
        self._finalization_result: FinalizationResult | None = None

    @property
    def state(self) -> RecordingState:
        return self._state

    @property
    def concept_worker(self) -> ConceptTrackingWorker | None:
        return self._concept_worker

    @property
    def accumulator(self) -> TranscriptAccumulator:
        return self._accumulator

    @property
    def finalization_result(self) -> FinalizationResult | None:
        return self._finalization_result

    @property
    def received_events(self) -> list[ProviderEvent]:
        return list(self._received_events)

    @property
    def has_active_tasks(self) -> bool:
        return any(not t.done() for t in self._tasks)

    async def start(self, *, interview_id: str, question_id: str) -> None:
        """Open provider session and spawn serialized WS sender + provider workers."""
        self._recording_id = f"rec_{uuid4().hex[:16]}"
        self._question_id = question_id
        self._accumulator.reset(self._recording_id)
        self._publisher = TranscriptPublisher(
            interview_id=interview_id,
            recording_id=self._recording_id,
            outbound_queue=self._outbound,
            throttle_interval_seconds=self._throttle_interval,
        )
        self._start_concept_worker(interview_id=interview_id, question_id=question_id)
        self._finalization_result = None
        self._state = validate_recording_transition(self._state, RecordingState.INITIALIZING)
        try:
            await asyncio.wait_for(
                self._provider.open_session(interview_id=interview_id, question_id=question_id),
                timeout=self._send_timeout,
            )
        except VoiceError:
            self._state = validate_recording_transition(self._state, RecordingState.FAILED)
            raise
        except Exception as exc:  # noqa: BLE001
            self._state = validate_recording_transition(self._state, RecordingState.FAILED)
            logger.warning("Speech provider open_session failed: %s", type(exc).__name__)
            raise VoiceError("Speech provider failed to initialize.", error_code="provider_init_failed") from exc
        self._state = validate_recording_transition(self._state, RecordingState.STREAMING)
        self._tasks = [
            asyncio.create_task(self._ws_sender_loop(), name="voice-ws-sender"),
            asyncio.create_task(self._provider_sender_loop(), name="voice-provider-sender"),
            asyncio.create_task(self._provider_receiver_loop(), name="voice-provider-receiver"),
        ]

    def _start_concept_worker(self, *, interview_id: str, question_id: str) -> None:
        ctx = self._concept_context
        valid_ctx = ctx is not None and ctx.interview_id == interview_id and ctx.question_id == question_id
        tracker = PreliminaryConceptTracker(ctx) if valid_ctx and ctx is not None else None
        self._concept_worker = ConceptTrackingWorker(tracker, process_delay_seconds=self._concept_delay)
        self._concept_worker.start()

    async def send_ws_event(self, payload: dict[str, Any]) -> None:
        """Enqueue a JSON frame for serialized WebSocket delivery."""
        await self._outbound.put(payload)

    async def enqueue_audio(self, pcm_bytes: bytes, *, sequence: int, sample_rate: int = 16000) -> dict[str, Any]:
        """Validate recording state and push PCM16 frame into bounded queue."""
        if self._state != RecordingState.STREAMING:
            raise VoiceError("Recording is not accepting audio in current state.", error_code="invalid_voice_payload")
        frame = self._buffer.push_frame(pcm_bytes, sequence=sequence, sample_rate=sample_rate)
        return {
            "type": "audio_ack",
            "sequence": frame.sequence,
            "queued_chunks": self._buffer.queued_count,
            "total_bytes": self._buffer.total_bytes,
        }

    async def manual_complete(self, *, explicit_confirmation: bool = False) -> FinalizationResult:
        """Drain all accepted chunks to provider before settling and finalizing turn."""
        async with self._finalizing_lock:
            if self._finalization_result is not None:
                return self._finalization_result
            self._state = validate_recording_transition(self._state, RecordingState.DRAINING)
            try:
                result = await self._finalizer.finalize(
                    was_manual=True,
                    explicit_confirmation=explicit_confirmation,
                )
            except VoiceError:
                self._state = validate_recording_transition(self._state, RecordingState.FAILED)
                raise
            self._state = validate_recording_transition(self._state, RecordingState.FINALIZING)
            self._state = validate_recording_transition(self._state, RecordingState.COMPLETED)
            self._finalization_result = result
            if self._concept_worker is not None:
                await self._concept_worker.stop(freeze=True)
            if self._emit_transcript_events and self._publisher is not None:
                await self._publisher.publish_final(
                    result, completion_reason="manual_complete", revision=max(1, self._accumulator.revision)
                )
            return result

    async def flush_outbound(self, *, timeout: float = 2.0) -> None:
        """Wait for queued outbound WebSocket frames to be sent."""
        try:
            await asyncio.wait_for(self._outbound.join(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.debug("Timed out flushing outbound WebSocket queue.")

    async def stop_and_cancel(self) -> None:
        """Cancel recording immediately, discarding undelivered buffered frames."""
        if self._state in {RecordingState.IDLE, RecordingState.INITIALIZING, RecordingState.STREAMING, RecordingState.DRAINING, RecordingState.FINALIZING}:
            self._state = validate_recording_transition(self._state, RecordingState.CANCELLED)
        self._buffer.clear()
        await self.close()

    async def close(self) -> None:
        """Cancel worker tasks with bounded timeout and close provider cleanly."""
        if self._concept_worker is not None:
            await self._concept_worker.stop(freeze=False)
        if self._publisher is not None:
            await self._publisher.close()
        tasks = list(self._tasks)
        self._tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=self._cleanup_timeout)
            for task in tasks:
                if not task.cancelled() and task.done():
                    _ = task.exception()
        self._buffer.clear()
        self._accumulator.clear()
        self._received_events.clear()
        self._concept_worker = None
        await self._provider.close()

    async def _ws_sender_loop(self) -> None:
        try:
            while True:
                item = await self._outbound.get()
                try:
                    if item is None:
                        break
                    await self._ws.send_json(item)
                finally:
                    self._outbound.task_done()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.debug("WebSocket sender loop exited on transport error.")

    async def _provider_sender_loop(self) -> None:
        try:
            while True:
                frame = await self._buffer.pop_frame()
                try:
                    await asyncio.wait_for(
                        self._provider.send_audio_chunk(frame.pcm16_bytes, sample_rate=16000),
                        timeout=self._send_timeout,
                    )
                    self._buffer.mark_delivered(frame)
                except asyncio.TimeoutError:
                    self._buffer.mark_task_done()
                    await self._handle_worker_failure("provider_send_timeout", "Speech provider audio send timed out.")
                    break
                except Exception:  # noqa: BLE001
                    self._buffer.mark_task_done()
                    await self._handle_worker_failure("provider_send_failed", "Speech provider audio delivery failed.")
                    break
        except asyncio.CancelledError:
            raise

    async def _provider_receiver_loop(self) -> None:
        try:
            async for event in self._provider.receive_events():
                if not isinstance(event, ProviderEvent):
                    continue
                self._received_events.append(event)
                prev_rev = self._accumulator.revision
                self._finalizer.observe_event(event, recording_id=self._recording_id)
                if self._accumulator.revision > prev_rev:
                    if self._concept_worker is not None:
                        self._concept_worker.submit_revision(
                            recording_id=self._recording_id,
                            question_id=self._question_id,
                            transcript=self._accumulator.current_text,
                            revision=self._accumulator.revision,
                        )
                    if self._emit_transcript_events and self._publisher is not None:
                        await self._publisher.publish_partial(
                            transcript=self._accumulator.current_text,
                            revision=self._accumulator.revision,
                        )
                if event.event_type == ProviderEventType.PROVIDER_ERROR:
                    await self._handle_worker_failure(
                        event.error_code or "provider_receive_error",
                        event.message or "Speech provider reported an error.",
                    )
                    break
                if event.event_type == ProviderEventType.SESSION_CLOSED:
                    break
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            await self._handle_worker_failure("provider_receive_failed", "Speech provider event stream failed.")

    async def _handle_worker_failure(self, reason_code: str, message: str) -> None:
        if self._state in {RecordingState.INITIALIZING, RecordingState.STREAMING, RecordingState.DRAINING, RecordingState.FINALIZING}:
            self._state = RecordingState.FAILED
        fb = ServerVoiceFallbackEvent(degraded_to="text_to_text", reason_code=reason_code, message=message)
        err = ServerErrorEvent(error_code=reason_code, message=message, recoverable=True)
        try:
            self._outbound.put_nowait(fb.model_dump())
            self._outbound.put_nowait(err.model_dump())
        except asyncio.QueueFull:
            pass
        if self._on_fatal_error is not None:
            await self._on_fatal_error(reason_code)
