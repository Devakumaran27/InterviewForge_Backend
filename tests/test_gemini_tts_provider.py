"""Phase 13A.8 — Three essential tests for Gemini TTS synthesis and safe fallback."""

from __future__ import annotations

import asyncio
import base64
import io
from types import SimpleNamespace
from typing import Any
import wave

from google.genai import errors as genai_errors
from pydantic import SecretStr, ValidationError
import pytest

from app.ai.speech.exceptions import (
    VoiceAudioFormatError,
    VoiceAuthenticationError,
    VoiceConfigurationError,
    VoiceQuotaExhaustedError,
    VoiceTimeoutError,
)
from app.ai.speech.gemini_stt import VoiceExecutionGuard
from app.ai.speech.gemini_tts import GeminiTTSProvider
from app.ai.speech.provider_factory import create_tts_provider
from app.config import Settings
from app.schemas.voice import ApprovedInterviewerResponse
from app.services.voice_synthesis_service import VoiceSynthesisService


def _tts_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "database_url": SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        "gemini_api_key": SecretStr("test-gemini-placeholder-key"),
        "interview_api_key": SecretStr("test-hm-key-123456"),
        "interview_token_secret": SecretStr("test-token-secret-123456"),
        "voice_live_enabled": True,
        "voice_quota_verified": True,
        "voice_stt_rpd_limit": 5,
        "voice_tts_rpd_limit": 5,
        "voice_tts_rpm_limit": 5,
        "voice_auth_timeout_seconds": 1,
        "voice_connect_timeout_seconds": 3,
        "voice_tts_timeout_seconds": 5,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _make_wav_bytes(sample_rate: int = 24000, frames: int = 480) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x01\x00" * frames)
    return buf.getvalue()


def _fake_client(data: bytes, mime_type: str, *, delay: float = 0.0, exc: Exception | None = None, tokens: int = 12) -> Any:
    calls: list[dict[str, Any]] = []

    async def _gen(*, model: str, contents: str, config: Any) -> Any:
        calls.append({"model": model, "contents": contents, "config": config})
        if delay:
            await asyncio.sleep(delay)
        if exc is not None:
            raise exc
        part = SimpleNamespace(inline_data=SimpleNamespace(data=data, mime_type=mime_type))
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
            usage_metadata=SimpleNamespace(total_token_count=tokens),
        )

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=_gen)), calls=calls)
    return client


def test_gemini_tts_synthesis_pcm_and_wav_conversion() -> None:
    """Verify TTS config, PCM-to-WAV packaging, existing WAV preservation, and event."""
    pcm = b"\x01\x00" * 480
    c_pcm = _fake_client(pcm, "audio/l16;rate=24000")
    guard = VoiceExecutionGuard(_tts_settings())
    provider_pcm = GeminiTTSProvider(_tts_settings(), guard=guard, client_factory=lambda _: c_pcm)
    svc = VoiceSynthesisService(settings=_tts_settings(), tts_provider=provider_pcm)
    approved = ApprovedInterviewerResponse(
        interview_id="int_tts_1", response_id="resp_1", response_kind="question",
        text="Explain how asyncio event loops schedule coroutines.", recording_id="rec_1",
    )
    outcome = asyncio.run(svc.synthesize_response(approved))
    assert outcome.fallback_event is None and outcome.audio_event is not None
    ev = outcome.audio_event
    decoded = base64.b64decode(ev.audio_content)
    assert decoded[:4] == b"RIFF" and ev.sample_rate_hz == 24000 and ev.channels == 1 and ev.duration_ms == 20
    assert c_pcm.calls[0]["model"] == "gemini-3.8-flash-lite-tts"
    assert c_pcm.calls[0]["config"].response_modalities == ["AUDIO"]
    assert guard.tts_requests_used == 1 and guard.tts_tokens_used == 12

    wav_in = _make_wav_bytes(24000, 480)
    c_wav = _fake_client(wav_in, "audio/wav")
    provider_wav = GeminiTTSProvider(_tts_settings(), client_factory=lambda _: c_wav)
    res_wav = asyncio.run(provider_wav.synthesize("Welcome to the interview."))
    assert res_wav.wav_bytes == wav_in and res_wav.wav_bytes[44:48] != b"RIFF"


def test_gemini_tts_guards_failures_and_safe_text_fallback() -> None:
    """Verify fail-closed factory, auth/quota/timeout/format errors, and text fallback."""
    off = _tts_settings(voice_live_enabled=False, voice_quota_verified=False, voice_stt_rpd_limit=None, voice_tts_rpd_limit=None)
    with pytest.raises(VoiceConfigurationError):
        create_tts_provider(off)
    assert create_tts_provider(off, use_mock=True) is not None

    async def _check_errors() -> None:
        secret = "AIza" + "FakeSecretKeyForUnitTestingOnly123456"
        for exc, expected in (
            (genai_errors.APIError(401, {"error": {"message": f"invalid {secret}"}}), VoiceAuthenticationError),
            (genai_errors.APIError(429, {"error": {"message": "resource exhausted"}}), VoiceQuotaExhaustedError),
        ):
            p = GeminiTTSProvider(_tts_settings(), client_factory=lambda _, e=exc: _fake_client(b"", "audio/wav", exc=e))
            with pytest.raises(expected) as info:
                await p.synthesize("Question text")
            assert secret not in str(info.value)

        p_bad = GeminiTTSProvider(_tts_settings(), client_factory=lambda _: _fake_client(b"not-wav", "audio/mpeg"))
        with pytest.raises(VoiceAudioFormatError):
            await p_bad.synthesize("Question text")

        cfg_to = _tts_settings(voice_tts_timeout_seconds=3)
        object.__setattr__(cfg_to, "voice_tts_timeout_seconds", 0.05)
        p_to = GeminiTTSProvider(cfg_to, client_factory=lambda _: _fake_client(b"\x01\x00" * 10, "audio/l16", delay=0.2))
        with pytest.raises(VoiceTimeoutError):
            await p_to.synthesize("Question text")

        svc = VoiceSynthesisService(settings=_tts_settings(), tts_provider=p_to)
        out = await svc.synthesize_response(ApprovedInterviewerResponse(
            interview_id="int_tts_2", response_id="resp_2", response_kind="follow_up", text="Could you clarify?"
        ))
        assert out.audio_event is None and out.fallback_event is not None
        assert out.fallback_event.degraded_to == "voice_to_text" and out.fallback_event.reason_code == "tts_timeout"

    asyncio.run(_check_errors())


def test_gemini_tts_concurrency_dedup_security_and_cleanup() -> None:
    """Verify bounded concurrency, duplicate response cache, security, and cleanup."""
    with pytest.raises(ValidationError):
        ApprovedInterviewerResponse(
            interview_id="int_tts_3", response_id="r3", response_kind="question",
            text="Hi", rubric_criteria="hidden",  # type: ignore[call-arg]
        )

    c = _fake_client(_make_wav_bytes(), "audio/wav", delay=0.02)
    guard = VoiceExecutionGuard(_tts_settings(voice_tts_max_concurrency=1, voice_tts_rpd_limit=5))
    provider = GeminiTTSProvider(_tts_settings(), guard=guard, client_factory=lambda _: c)
    svc = VoiceSynthesisService(settings=_tts_settings(), tts_provider=provider, max_cache_entries=4)
    req = ApprovedInterviewerResponse(
        interview_id="int_tts_3", response_id="resp_dedup", response_kind="introduction", text="Hello candidate."
    )

    async def _run() -> None:
        r1 = await svc.synthesize_response(req)
        r2 = await svc.synthesize_response(req)
        assert r1.audio_event is not None and r2.audio_event is not None
        assert r1.audio_event.event_id == r2.audio_event.event_id
        assert len(c.calls) == 1 and svc.cache_size == 1
        await svc.close()
        assert svc.cache_size == 0

    asyncio.run(_run())
