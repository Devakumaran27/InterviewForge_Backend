"""Gemini Text-to-Speech provider adapter behind TTSProvider (Phase 13A.8)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import logging
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.ai.speech.audio_codec import SynthesizedAudio, process_synthesized_audio
from app.ai.speech.exceptions import (
    VoiceAuthenticationError,
    VoiceConfigurationError,
    VoicePayloadError,
    VoiceQuotaExhaustedError,
    VoiceSynthesisError,
    VoiceTimeoutError,
)
from app.ai.speech.gemini_stt import VoiceExecutionGuard
from app.config import Settings

logger = logging.getLogger(__name__)


def _map_tts_error(exc: Exception) -> VoiceSynthesisError | VoiceAuthenticationError | VoiceConfigurationError | VoiceQuotaExhaustedError:
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (401, 403):
            return VoiceAuthenticationError("Gemini TTS authentication or permission denied.")
        if code == 429:
            return VoiceQuotaExhaustedError("Gemini TTS rate or quota limit exhausted.")
        if code in (400, 404):
            return VoiceConfigurationError("Unsupported Gemini TTS model, voice, or configuration.")
        return VoiceSynthesisError(f"Gemini TTS API error (status={code}).")
    return VoiceSynthesisError("Unexpected Gemini TTS provider error.")


class GeminiTTSProvider:
    """Asynchronous Gemini TTS adapter using google-genai v1beta."""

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
        self._closed = False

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

    def build_tts_config(self, *, voice_name: str | None = None) -> types.GenerateContentConfig:
        """Build GenerateContentConfig requesting audio-only output."""
        selected_voice = (voice_name or self._settings.voice_tts_voice_name).strip()
        if not selected_voice:
            raise VoiceConfigurationError("TTS voice_name must not be blank.")
        return types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=selected_voice)
                )
            ),
        )

    async def synthesize(self, text: str, *, voice_name: str = "Kore") -> SynthesizedAudio:
        """Synthesize approved interviewer text into validated WAV audio."""
        if self._closed:
            raise VoiceSynthesisError("TTS provider is closed.")
        cleaned = text.strip()
        if not cleaned or len(cleaned) > self._settings.voice_tts_max_input_chars:
            raise VoicePayloadError("TTS input text is blank or exceeds maximum allowed length.")
        res_id = await self._guard.check_and_reserve_tts_request(input_chars=len(cleaned))
        try:
            async with self._guard.tts_semaphore:
                response = await self._call_gemini_tts(cleaned, voice_name=voice_name)
        except BaseException:
            self._guard.reconcile_tts_usage(0, reservation_id=res_id, succeeded=False)
            raise
        usage = getattr(response, "usage_metadata", None)
        total_tokens = getattr(usage, "total_token_count", 0) if usage is not None else 0
        self._guard.reconcile_tts_usage(
            total_tokens if isinstance(total_tokens, int) else 0,
            reservation_id=res_id,
            succeeded=True,
        )
        raw_bytes, mime_type = self._extract_audio_part(response)
        return process_synthesized_audio(
            raw_bytes,
            mime_type=mime_type,
            max_bytes=self._settings.voice_tts_max_output_bytes,
        )

    async def _call_gemini_tts(self, text: str, *, voice_name: str) -> Any:
        try:
            client = self._client_factory(self._settings)
            return await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=self._settings.voice_tts_model,
                    contents=text,
                    config=self.build_tts_config(voice_name=voice_name),
                ),
                timeout=self._settings.voice_tts_timeout_seconds,
            )
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError as exc:
            raise VoiceTimeoutError("Gemini TTS synthesis timed out.", error_code="tts_timeout") from exc
        except (VoiceConfigurationError, VoiceAuthenticationError, VoiceQuotaExhaustedError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise _map_tts_error(exc) from exc

    @staticmethod
    def _extract_audio_part(response: Any) -> tuple[bytes, str]:
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                inline = getattr(part, "inline_data", None)
                if inline is not None and getattr(inline, "data", None):
                    data = inline.data
                    if isinstance(data, bytes):
                        return data, str(getattr(inline, "mime_type", "audio/wav") or "audio/wav")
        raise VoiceSynthesisError("Gemini TTS response contained no audio payload.", error_code="empty_tts_audio")

    async def health_check(self) -> bool:
        return not self._closed

    async def close(self) -> None:
        self._closed = True
