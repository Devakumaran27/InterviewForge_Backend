"""Typed streaming STT and TTS provider protocols and offline mocks."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol


from app.ai.speech.audio_codec import SynthesizedAudio, process_synthesized_audio
from app.ai.speech.streaming_events import ProviderEvent


@dataclass(frozen=True, slots=True)
class TranscriptChunk:
    """Placeholder chunk contract for future Phase 13A.3+ streaming transcription."""

    text: str
    is_final: bool = False
    sequence: int = 0


class StreamingSTTProvider(Protocol):
    """Provider-independent asynchronous streaming STT interface."""

    async def open_session(self, *, interview_id: str, question_id: str) -> None: ...
    async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None: ...
    async def receive_events(self) -> AsyncIterator[ProviderEvent | TranscriptChunk]: ...
    async def finalize_turn(self, *, was_manual: bool = False) -> str: ...
    async def close(self) -> None: ...


class TTSProvider(Protocol):
    """Provider-independent asynchronous TTS interface."""

    async def synthesize(self, text: str, *, voice_name: str = "Kore") -> SynthesizedAudio: ...
    async def health_check(self) -> bool: ...
    async def close(self) -> None: ...


class MockStreamingSTTProvider:
    """Offline Phase 13A.2 STT stub that records chunk counts without fabricating transcripts."""

    def __init__(self) -> None:
        self.opened: bool = False
        self.closed: bool = False
        self.received_chunks: int = 0
        self.received_bytes: int = 0

    async def open_session(self, *, interview_id: str, question_id: str) -> None:
        self.opened = True
        self.closed = False

    async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None:
        if not self.opened or self.closed:
            raise RuntimeError("STT session is not open.")
        self.received_chunks += 1
        self.received_bytes += len(pcm16_bytes)

    async def receive_events(self) -> AsyncIterator[TranscriptChunk]:
        if False:  # pragma: no cover
            yield TranscriptChunk(text="")

    async def finalize_turn(self, *, was_manual: bool = False) -> str:
        return ""

    async def close(self) -> None:
        self.closed = True


class MockTTSProvider:
    """Offline Phase 13A TTS stub returning deterministic 24 kHz synthetic WAV without API calls."""

    def __init__(self) -> None:
        self.calls: int = 0
        self.closed: bool = False

    async def synthesize(self, text: str, *, voice_name: str = "Kore") -> SynthesizedAudio:
        self.calls += 1
        pcm = b"\x00\x00" * 240
        return process_synthesized_audio(pcm, mime_type="audio/l16;rate=24000", max_bytes=65536)

    async def health_check(self) -> bool:
        return not self.closed

    async def close(self) -> None:
        self.closed = True
