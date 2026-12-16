"""Fail-closed speech provider factory."""

from __future__ import annotations

from app.ai.speech.exceptions import VoiceConfigurationError
from app.ai.speech.gemini_stt import GeminiStreamingSTTProvider, VoiceExecutionGuard
from app.ai.speech.gemini_tts import GeminiTTSProvider
from app.ai.speech.providers import MockStreamingSTTProvider, MockTTSProvider, StreamingSTTProvider, TTSProvider
from app.config import Settings


def create_stt_provider(
    settings: Settings,
    *,
    use_mock: bool = False,
    guard: VoiceExecutionGuard | None = None,
) -> StreamingSTTProvider:
    """Create the configured StreamingSTTProvider without silent fallbacks."""
    if use_mock:
        return MockStreamingSTTProvider()
    if not settings.voice_live_enabled:
        raise VoiceConfigurationError("VOICE_LIVE_ENABLED is false; live Gemini STT is disabled.")
    if settings.voice_provider != "gemini":
        raise VoiceConfigurationError(f"Unsupported voice provider '{settings.voice_provider}'.")
    return GeminiStreamingSTTProvider(settings=settings, guard=guard)


def create_tts_provider(
    settings: Settings,
    *,
    use_mock: bool = False,
    guard: VoiceExecutionGuard | None = None,
) -> TTSProvider:
    """Create the configured TTSProvider without silent fallbacks."""
    if use_mock:
        return MockTTSProvider()
    if not settings.voice_live_enabled:
        raise VoiceConfigurationError("VOICE_LIVE_ENABLED is false; live Gemini TTS is disabled.")
    if settings.voice_provider != "gemini":
        raise VoiceConfigurationError(f"Unsupported voice provider '{settings.voice_provider}'.")
    return GeminiTTSProvider(settings=settings, guard=guard)
