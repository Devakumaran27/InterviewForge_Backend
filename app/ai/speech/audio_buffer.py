"""Bounded PCM16 audio buffering with backpressure, sequence, and delivery tracking."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from app.ai.speech.exceptions import VoiceBackpressureError, VoicePayloadError

PCM16_SAMPLE_RATE = 16000
PCM16_BYTES_PER_SAMPLE = 2


@dataclass(frozen=True, slots=True)
class QueuedAudioFrame:
    """Validated 16 kHz mono signed 16-bit little-endian PCM frame."""

    sequence: int
    pcm16_bytes: bytes


class BoundedAudioBuffer:
    """Enforces queue capacity, cumulative byte limits, and FIFO delivery tracking."""

    def __init__(self, *, max_queue_items: int, max_frame_bytes: int, max_audio_seconds: int) -> None:
        self._queue: asyncio.Queue[QueuedAudioFrame] = asyncio.Queue(maxsize=max_queue_items)
        self._max_frame_bytes = max_frame_bytes
        self._max_total_bytes = max_audio_seconds * PCM16_SAMPLE_RATE * PCM16_BYTES_PER_SAMPLE
        self._expected_sequence = 0
        self._total_bytes = 0
        self._delivered_chunks = 0
        self._delivered_bytes = 0
        self._input_closed = False

    @property
    def queued_count(self) -> int:
        return self._queue.qsize()

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def delivered_chunks(self) -> int:
        return self._delivered_chunks

    @property
    def delivered_bytes(self) -> int:
        return self._delivered_bytes

    def close_input(self) -> None:
        """Prevent additional audio frames from being enqueued during draining."""
        self._input_closed = True

    def validate_pcm16(self, pcm16_bytes: bytes, *, sample_rate: int = PCM16_SAMPLE_RATE) -> None:
        """Validate 16 kHz mono PCM16 frame format and size bounds."""
        if sample_rate != PCM16_SAMPLE_RATE:
            raise VoicePayloadError("Only 16000 Hz PCM16 audio is supported.")
        size = len(pcm16_bytes)
        if size < PCM16_BYTES_PER_SAMPLE or size % PCM16_BYTES_PER_SAMPLE != 0:
            raise VoicePayloadError("Audio frame must be non-empty 16-bit aligned PCM.")
        if size > self._max_frame_bytes:
            raise VoicePayloadError("Audio frame exceeds maximum allowed frame size.")

    def push_frame(self, pcm16_bytes: bytes, *, sequence: int, sample_rate: int = PCM16_SAMPLE_RATE) -> QueuedAudioFrame:
        """Validate, check backpressure/byte limits, and enqueue without silent drops."""
        if self._input_closed:
            raise VoicePayloadError("Recording is finalizing; no new audio accepted.")
        self.validate_pcm16(pcm16_bytes, sample_rate=sample_rate)
        if sequence != self._expected_sequence:
            raise VoicePayloadError(f"Out-of-order audio sequence: expected {self._expected_sequence}.")
        if self._total_bytes + len(pcm16_bytes) > self._max_total_bytes:
            raise VoiceBackpressureError("Maximum recording byte duration exceeded.")
        frame = QueuedAudioFrame(sequence=sequence, pcm16_bytes=pcm16_bytes)
        try:
            self._queue.put_nowait(frame)
        except asyncio.QueueFull as exc:
            raise VoiceBackpressureError("Audio queue is saturated; slow down.") from exc
        self._expected_sequence += 1
        self._total_bytes += len(pcm16_bytes)
        return frame

    async def pop_frame(self) -> QueuedAudioFrame:
        return await self._queue.get()

    def mark_delivered(self, frame: QueuedAudioFrame) -> None:
        """Record confirmed provider delivery and complete queue task."""
        self._delivered_chunks += 1
        self._delivered_bytes += len(frame.pcm16_bytes)
        self._queue.task_done()

    def mark_task_done(self) -> None:
        self._queue.task_done()

    async def join(self, *, timeout: float | None = None) -> None:
        if timeout is None:
            await self._queue.join()
            return
        await asyncio.wait_for(self._queue.join(), timeout=timeout)

    def clear(self) -> None:
        """Discard all buffered frames and reset sequence/delivery counters."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except asyncio.QueueEmpty:
                break
        self._expected_sequence = 0
        self._total_bytes = 0
        self._delivered_chunks = 0
        self._delivered_bytes = 0
        self._input_closed = False
