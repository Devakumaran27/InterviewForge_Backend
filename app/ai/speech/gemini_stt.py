"""Gemini Live streaming STT adapter and pre-connection free-tier guard."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
import logging
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.ai.speech.exceptions import (
    VoiceAuthenticationError,
    VoiceConfigurationError,
    VoicePayloadError,
    VoiceProviderError,
    VoiceQuotaExhaustedError,
    VoiceTimeoutError,
)
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.ai.speech.transcript_accumulator import merge_transcript_text
from app.ai.speech.voice_quota import VoiceExecutionGuard
from app.config import Settings

logger = logging.getLogger(__name__)


def _map_sdk_error(exc: Exception) -> VoiceProviderError | VoiceAuthenticationError | VoiceConfigurationError:
    """Map Google GenAI SDK errors to sanitized domain exceptions without leaking keys."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (401, 403):
            return VoiceAuthenticationError("Gemini API authentication or permission denied.")
        if code == 429:
            return VoiceQuotaExhaustedError("Gemini voice rate or quota limit exhausted.")
        if code in (400, 404):
            return VoiceConfigurationError("Unsupported Gemini Live voice model or configuration.")
        return VoiceProviderError(f"Gemini Live API error (status={code}).")
    return VoiceProviderError("Unexpected Gemini Live provider error.")


class GeminiStreamingSTTProvider:
    """Gemini Live streaming STT adapter behind StreamingSTTProvider."""

    def __init__(
        self,
        settings: Settings,
        *,
        guard: VoiceExecutionGuard | None = None,
        client_factory: Callable[[Settings], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._guard = guard or VoiceExecutionGuard(settings)
        self._client_factory = client_factory or self._default_client_factory
        self._client: Any | None = None
        self._ctx_mgr: Any | None = None
        self._session: Any | None = None
        self._closed = False
        self._cumulative_text = ""
        self._reservation_id: str | None = None
        self._delivered_audio_bytes: int = 0
        self._sample_rate: int = 16000

    @staticmethod
    def _default_client_factory(settings: Settings) -> Any:
        api_key = settings.require_gemini_api_key()
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                api_version=settings.voice_api_version,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def build_live_config(self) -> types.LiveConnectConfig:
        """Build verified LiveConnectConfig for transcription-only streaming."""
        return types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=False)
            ),
        )

    async def open_session(
        self,
        *,
        interview_id: str,
        question_id: str,
        estimated_audio_seconds: float | None = None,
    ) -> None:
        """Validate guardrails and open a bounded Gemini Live connection."""
        est_sec = estimated_audio_seconds if estimated_audio_seconds is not None else self._settings.voice_max_audio_seconds
        res_id = await self._guard.check_and_reserve_stt_session(estimated_audio_seconds=est_sec)
        self._reservation_id = res_id
        self._delivered_audio_bytes = 0
        self._closed = False
        self._cumulative_text = ""
        try:
            self._client = self._client_factory(self._settings)
            self._ctx_mgr = self._client.aio.live.connect(
                model=self._settings.voice_stt_model,
                config=self.build_live_config(),
            )
            self._session = await asyncio.wait_for(
                self._ctx_mgr.__aenter__(),
                timeout=self._settings.voice_connect_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            await self._finalize_guard(succeeded=False)
            await self.close()
            raise VoiceTimeoutError("Timed out connecting to Gemini Live STT.", error_code="provider_connect_timeout") from exc
        except (VoiceConfigurationError, VoiceAuthenticationError, VoiceQuotaExhaustedError):
            await self._finalize_guard(succeeded=False)
            await self.close()
            raise
        except Exception as exc:  # noqa: BLE001
            await self._finalize_guard(succeeded=False)
            await self.close()
            raise _map_sdk_error(exc) from exc

    async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None:
        """Send 16 kHz mono PCM16 audio chunk to the active Gemini Live session."""
        if self._session is None or self._closed:
            raise VoiceProviderError("Gemini Live STT session is not open.")
        if sample_rate != 16000:
            raise VoicePayloadError("Gemini Live STT requires 16000 Hz PCM16 audio.")
        self._sample_rate = sample_rate
        blob = types.Blob(data=pcm16_bytes, mime_type="audio/pcm;rate=16000")
        try:
            await self._session.send_realtime_input(audio=blob)
            self._delivered_audio_bytes += len(pcm16_bytes)
        except Exception as exc:  # noqa: BLE001
            raise _map_sdk_error(exc) from exc

    async def receive_events(self) -> AsyncIterator[ProviderEvent]:
        """Consume LiveServerMessage events across turns until closed or terminal."""
        if self._session is None or self._closed:
            return
        try:
            while not self._closed and self._session is not None:
                had_message = False
                async for msg in self._session.receive():
                    had_message = True
                    for event in self._normalize_message(msg):
                        yield event
                        if event.event_type == ProviderEventType.GO_AWAY:
                            return
                if not had_message:
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            mapped = _map_sdk_error(exc)
            yield ProviderEvent(
                event_type=ProviderEventType.PROVIDER_ERROR,
                error_code=mapped.error_code,
                message=str(mapped),
                recoverable=True,
            )

    def _normalize_message(self, msg: Any) -> list[ProviderEvent]:
        events: list[ProviderEvent] = []
        vad_ev = self._normalize_vad_signal(msg)
        if vad_ev is not None:
            events.append(vad_ev)
        sc = getattr(msg, "server_content", None)
        if sc is not None:
            events.extend(self._normalize_server_content(sc))
        if getattr(msg, "go_away", None) is not None:
            events.append(ProviderEvent(event_type=ProviderEventType.GO_AWAY, time_left=str(getattr(msg.go_away, "time_left", ""))))
        return events

    def _normalize_vad_signal(self, msg: Any) -> ProviderEvent | None:
        vad_sig = getattr(msg, "voice_activity_detection_signal", None)
        if vad_sig is not None:
            sig_name = str(getattr(vad_sig, "vad_signal_type", vad_sig))
            if "EOS" in sig_name:
                return ProviderEvent(event_type=ProviderEventType.ACTIVITY_END)
            return ProviderEvent(event_type=ProviderEventType.ACTIVITY_START)
        va = getattr(msg, "voice_activity", None)
        if va is not None:
            va_name = str(getattr(va, "voice_activity_type", va))
            if "ACTIVITY_END" in va_name:
                return ProviderEvent(event_type=ProviderEventType.ACTIVITY_END)
            return ProviderEvent(event_type=ProviderEventType.ACTIVITY_START)
        return None

    def _normalize_server_content(self, sc: Any) -> list[ProviderEvent]:
        events: list[ProviderEvent] = []
        interim = getattr(sc, "interim_input_transcription", None)
        if interim is not None and getattr(interim, "text", None):
            events.append(ProviderEvent(event_type=ProviderEventType.TRANSCRIPT_FRAGMENT, text=str(interim.text), is_final=False))
        tx = getattr(sc, "input_transcription", None)
        if tx is not None and getattr(tx, "text", None) is not None:
            fragment = str(tx.text)
            if fragment:
                self._cumulative_text = merge_transcript_text(self._cumulative_text, fragment)
            is_final = getattr(tx, "finished", None) is True
            ev_type = ProviderEventType.FINAL_TRANSCRIPT if is_final else ProviderEventType.PARTIAL_TRANSCRIPT
            events.append(ProviderEvent(event_type=ev_type, text=fragment, cumulative_text=self._cumulative_text, is_final=is_final))
            if is_final:
                self._cumulative_text = ""
        if getattr(sc, "turn_complete", None) is True:
            self._cumulative_text = ""
            events.append(ProviderEvent(event_type=ProviderEventType.TURN_COMPLETE))
        if getattr(sc, "interrupted", None) is True:
            events.append(ProviderEvent(event_type=ProviderEventType.INTERRUPTED))
        return events

    async def finalize_turn(self, *, was_manual: bool = False) -> str:
        """Flush audio stream with audio_stream_end=True (compatible with automatic VAD)."""
        if self._session is None or self._closed:
            return ""
        try:
            # Never send activity_end when automaticActivityDetection is enabled.
            await self._session.send_realtime_input(audio_stream_end=True)
        except Exception as exc:  # noqa: BLE001
            raise _map_sdk_error(exc) from exc
        return ""

    async def _finalize_guard(self, *, succeeded: bool) -> None:
        if self._reservation_id is not None:
            res_id = self._reservation_id
            self._reservation_id = None
            delivered_sec = round(self._delivered_audio_bytes / float(self._sample_rate * 2), 3) if succeeded else None
            await self._guard.record_stt_outcome(res_id, succeeded=succeeded, confirmed_audio_seconds=delivered_sec)

    async def close(self) -> None:
        """Idempotently close the Gemini Live async context manager."""
        self._closed = True
        await self._finalize_guard(succeeded=self._session is not None)
        ctx_mgr = self._ctx_mgr
        self._ctx_mgr = None
        self._session = None
        if ctx_mgr is not None:
            try:
                await ctx_mgr.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001
                logger.debug("Ignoring error while closing Gemini Live STT session.")
