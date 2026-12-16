"""Candidate-safe text-to-speech orchestration service (Phase 13A.8 / 13A.8.1)."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import logging
import time
from uuid import uuid4

from app.ai.speech.exceptions import VoiceError, VoicePayloadError
from app.ai.speech.providers import TTSProvider
from app.config import Settings
from app.schemas.voice import (
    ApprovedInterviewerResponse,
    ServerAudioResponseEvent,
    ServerVoiceFallbackEvent,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VoiceSynthesisOutcome:
    """Result of synthesizing an approved interviewer response."""

    audio_event: ServerAudioResponseEvent | None
    fallback_event: ServerVoiceFallbackEvent | None = None


class VoiceSynthesisService:
    """Synthesizes approved interviewer text with single-flight dedup and safe fallback."""

    def __init__(
        self,
        *,
        settings: Settings,
        tts_provider: TTSProvider,
        max_cache_entries: int = 32,
        max_cache_bytes: int | None = None,
        cache_ttl_seconds: float | None = None,
        monotonic_clock: Callable[[], float] | None = None,
    ) -> None:
        self._settings = settings
        self._provider = tts_provider
        self._max_cache_entries = max(1, max_cache_entries)
        self._max_cache_bytes = max(1024, max_cache_bytes if max_cache_bytes is not None else settings.voice_tts_cache_max_bytes)
        self._cache_ttl_seconds = max(1.0, float(cache_ttl_seconds if cache_ttl_seconds is not None else settings.voice_tts_cache_ttl_seconds))
        self._monotonic = monotonic_clock or time.monotonic
        self._cache: OrderedDict[tuple[str, str], tuple[str, ServerAudioResponseEvent, float, int]] = OrderedDict()
        self._cache_bytes = 0
        self._in_flight: dict[tuple[str, str], asyncio.Future[VoiceSynthesisOutcome]] = {}
        self._sequence = 0
        self._lock = asyncio.Lock()

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def cache_bytes(self) -> int:
        return self._cache_bytes

    async def synthesize_response(
        self,
        approved_response: ApprovedInterviewerResponse,
    ) -> VoiceSynthesisOutcome:
        """Synthesize an ApprovedInterviewerResponse with single-flight dedup."""
        validated = (
            approved_response
            if isinstance(approved_response, ApprovedInterviewerResponse)
            else ApprovedInterviewerResponse.model_validate(approved_response)
        )
        cache_key = (validated.interview_id, validated.response_id)
        text_hash = hashlib.sha256(validated.text.encode("utf-8")).hexdigest()
        leader_future: asyncio.Future[VoiceSynthesisOutcome] | None = None
        async with self._lock:
            self._prune_expired_locked()
            cached = self._cache.get(cache_key)
            if cached is not None:
                cached_hash, cached_event, _, _ = cached
                if cached_hash != text_hash:
                    raise VoicePayloadError("Conflicting response text for cached response_id.")
                self._cache.move_to_end(cache_key)
                return VoiceSynthesisOutcome(audio_event=cached_event)
            existing_flight = self._in_flight.get(cache_key)
            if existing_flight is None:
                leader_future = asyncio.get_running_loop().create_future()
                self._in_flight[cache_key] = leader_future
        if existing_flight is not None:
            return await asyncio.shield(existing_flight)
        assert leader_future is not None
        return await self._execute_single_flight(cache_key, text_hash, validated, leader_future)

    async def _execute_single_flight(
        self,
        cache_key: tuple[str, str],
        text_hash: str,
        validated: ApprovedInterviewerResponse,
        leader_future: asyncio.Future[VoiceSynthesisOutcome],
    ) -> VoiceSynthesisOutcome:
        try:
            outcome = await self._synthesize_uncached(cache_key, text_hash, validated)
            if not leader_future.done():
                leader_future.set_result(outcome)
            return outcome
        except BaseException as exc:
            if not leader_future.done():
                leader_future.set_exception(exc)
            raise
        finally:
            async with self._lock:
                self._in_flight.pop(cache_key, None)

    async def _synthesize_uncached(
        self,
        cache_key: tuple[str, str],
        text_hash: str,
        validated: ApprovedInterviewerResponse,
    ) -> VoiceSynthesisOutcome:
        try:
            audio = await self._provider.synthesize(
                validated.text,
                voice_name=self._settings.voice_tts_voice_name,
            )
            encoded = base64.b64encode(audio.wav_bytes).decode("ascii")
            max_b64_len = ((self._settings.voice_tts_max_output_bytes * 4) // 3) + 16
            if len(encoded) > max_b64_len:
                raise VoiceError("Encoded audio exceeds WebSocket payload cap.", error_code="audio_payload_too_large")
            event = self._build_audio_event(validated, audio, encoded)
            async with self._lock:
                self._store_cache(cache_key, text_hash, event)
            return VoiceSynthesisOutcome(audio_event=event)
        except asyncio.CancelledError:
            raise
        except VoiceError as exc:
            logger.info("TTS synthesis degraded safely", extra={"interview_id": validated.interview_id, "reason": exc.error_code})
            return VoiceSynthesisOutcome(
                audio_event=None,
                fallback_event=ServerVoiceFallbackEvent(
                    degraded_to="voice_to_text",
                    reason_code=exc.error_code,
                    message="Voice playback unavailable; continuing with interviewer text.",
                ),
            )
        except Exception:  # noqa: BLE001
            logger.info("TTS synthesis encountered unexpected error", extra={"interview_id": validated.interview_id})
            return VoiceSynthesisOutcome(
                audio_event=None,
                fallback_event=ServerVoiceFallbackEvent(
                    degraded_to="voice_to_text",
                    reason_code="tts_unavailable",
                    message="Voice playback unavailable; continuing with interviewer text.",
                ),
            )

    def _build_audio_event(
        self,
        validated: ApprovedInterviewerResponse,
        audio: object,
        encoded: str,
    ) -> ServerAudioResponseEvent:
        seq = self._sequence
        self._sequence += 1
        return ServerAudioResponseEvent(
            interview_id=validated.interview_id,
            recording_id=validated.recording_id,
            response_id=validated.response_id,
            event_id=f"evt_{uuid4().hex[:16]}",
            sequence_number=seq,
            audio_content=encoded,
            mime_type="audio/wav",
            sample_rate_hz=getattr(audio, "sample_rate_hz"),
            channels=getattr(audio, "channels"),
            sample_width_bytes=getattr(audio, "sample_width_bytes"),
            duration_ms=getattr(audio, "duration_ms"),
            audio_size_bytes=getattr(audio, "audio_size_bytes"),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def _prune_expired_locked(self) -> None:
        now = self._monotonic()
        expired = [k for k, (_, _, exp, _) in self._cache.items() if now >= exp]
        for key in expired:
            _, _, _, size_bytes = self._cache.pop(key)
            self._cache_bytes = max(0, self._cache_bytes - size_bytes)

    def _store_cache(self, key: tuple[str, str], text_hash: str, event: ServerAudioResponseEvent) -> None:
        self._prune_expired_locked()
        entry_bytes = len(event.audio_content.encode("ascii")) + int(event.audio_size_bytes)
        if entry_bytes > self._max_cache_bytes:
            return
        if key in self._cache:
            _, _, _, old_bytes = self._cache.pop(key)
            self._cache_bytes = max(0, self._cache_bytes - old_bytes)
        while self._cache and (len(self._cache) >= self._max_cache_entries or (self._cache_bytes + entry_bytes) > self._max_cache_bytes):
            _, (_, _, _, evicted_bytes) = self._cache.popitem(last=False)
            self._cache_bytes = max(0, self._cache_bytes - evicted_bytes)
        expires_at = self._monotonic() + self._cache_ttl_seconds
        self._cache[key] = (text_hash, event, expires_at, entry_bytes)
        self._cache_bytes += entry_bytes
        self._cache.move_to_end(key)

    async def evict_interview(self, interview_id: str) -> int:
        """Remove all cached audio entries belonging to a completed or closed interview."""
        async with self._lock:
            keys = [k for k in self._cache if k[0] == interview_id]
            for key in keys:
                _, _, _, size_bytes = self._cache.pop(key)
                self._cache_bytes = max(0, self._cache_bytes - size_bytes)
            return len(keys)

    async def close(self) -> None:
        """Release cached audio buffers and close provider."""
        self._cache.clear()
        self._cache_bytes = 0
        await self._provider.close()
