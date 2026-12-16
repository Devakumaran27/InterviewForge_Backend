"""Phase 13A.8.1 — Three essential offline tests for bounded Gemini TTS verification."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
from pydantic import SecretStr
import pytest

from app.ai.speech.exceptions import VoiceConfigurationError, VoicePayloadError
from app.ai.speech.gemini_stt import VoiceExecutionGuard
from app.ai.speech.gemini_tts import GeminiTTSProvider
from app.config import Settings
from app.schemas.voice import ApprovedInterviewerResponse
from app.services.voice_synthesis_service import VoiceSynthesisService
from scripts.verify_gemini_live_tts import (
    SYNTHETIC_INTERVIEWER_TEXT,
    build_tts_smoke_settings,
    run_bounded_live_tts_smoke,
)


def _base_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        gemini_api_key=SecretStr("test-gemini-placeholder-key"),
        interview_api_key=SecretStr("test-hm-key-123456"),
        interview_token_secret=SecretStr("test-token-secret-123456"),
        voice_auth_timeout_seconds=1,
        voice_connect_timeout_seconds=3,
    )


def _auth_env() -> dict[str, str]:
    return {"INTERVIEWFORGE_LIVE_TTS_AUTHORIZED": "1", "INTERVIEWFORGE_FREE_TIER_CONFIRMED": "1"}


def _fake_tts_client(data: bytes, mime: str, *, delay: float = 0.0, exc: Exception | None = None) -> Any:
    calls: list[dict[str, Any]] = []

    async def _gen(*, model: str, contents: str, config: Any) -> Any:
        calls.append({"model": model, "contents": contents, "config": config})
        if delay:
            await asyncio.sleep(delay)
        if exc is not None:
            raise exc
        part = SimpleNamespace(inline_data=SimpleNamespace(data=data, mime_type=mime))
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
            usage_metadata=SimpleNamespace(total_token_count=18),
        )

    return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=_gen)), calls=calls)


def test_tts_smoke_success_with_mocked_gemini_sdk() -> None:
    """Validate authorized single-request execution, WAV metadata, and usage cleanup."""
    client = _fake_tts_client(b"\x01\x00" * 480, "audio/l16;rate=24000")
    smoke_cfg = build_tts_smoke_settings(_base_settings(), tts_rpd_limit=1)
    report = asyncio.run(run_bounded_live_tts_smoke(
        settings=smoke_cfg, cli_authorized=True, env=_auth_env(),
        provider_factory=lambda s, g: GeminiTTSProvider(s, guard=g, client_factory=lambda _: client),
    ))
    assert report.request_count == 1 and report.retry_count == 0
    assert report.synthesis_succeeded is True and report.audio_validation_succeeded is True
    assert report.provider_mime_type == "audio/l16;rate=24000"
    assert report.wav_metadata == {"channels": 1, "sample_width_bytes": 2, "sample_rate_hz": 24000, "frame_count": 480}
    assert report.usage_metadata == {"tts_requests_used": 1, "tts_tokens_used": 18}
    assert report.cleanup_completed is True and client.calls[0]["contents"] == SYNTHETIC_INTERVIEWER_TEXT


def test_tts_smoke_guard_authorization_and_single_flight_dedup() -> None:
    """Reject missing auth/quota, block 2nd attempt, and enforce single-flight dedup."""
    smoke_cfg = build_tts_smoke_settings(_base_settings(), tts_rpd_limit=1)
    with pytest.raises(VoiceConfigurationError):
        asyncio.run(run_bounded_live_tts_smoke(settings=smoke_cfg, cli_authorized=False, env=_auth_env()))
    with pytest.raises(VoiceConfigurationError):
        asyncio.run(run_bounded_live_tts_smoke(settings=smoke_cfg, cli_authorized=True, env={}))

    async def _check_budget_and_single_flight() -> None:
        guard = VoiceExecutionGuard(smoke_cfg)
        c1 = _fake_tts_client(b"\x01\x00" * 240, "audio/l16;rate=24000")
        r1 = await run_bounded_live_tts_smoke(
            settings=smoke_cfg, cli_authorized=True, env=_auth_env(), guard=guard,
            provider_factory=lambda s, g: GeminiTTSProvider(s, guard=g, client_factory=lambda _: c1),
        )
        r2 = await run_bounded_live_tts_smoke(
            settings=smoke_cfg, cli_authorized=True, env=_auth_env(), guard=guard,
            provider_factory=lambda s, g: GeminiTTSProvider(s, guard=g, client_factory=lambda _: c1),
        )
        assert r1.synthesis_succeeded is True and r2.request_count == 0 and r2.error_category == "voice_quota_exhausted"

        c_sf = _fake_tts_client(b"\x01\x00" * 240, "audio/l16;rate=24000", delay=0.05)
        cfg_sf = build_tts_smoke_settings(_base_settings(), tts_rpd_limit=5)
        svc = VoiceSynthesisService(settings=cfg_sf, tts_provider=GeminiTTSProvider(cfg_sf, client_factory=lambda _: c_sf))
        req = ApprovedInterviewerResponse(interview_id="int_sf", response_id="resp_sf", response_kind="question", text="Explain RAG.")
        o1, o2 = await asyncio.gather(svc.synthesize_response(req), svc.synthesize_response(req))
        assert len(c_sf.calls) == 1 and o1.audio_event is not None and o2.audio_event is not None
        with pytest.raises(VoicePayloadError):
            await svc.synthesize_response(ApprovedInterviewerResponse(
                interview_id="int_sf", response_id="resp_sf", response_kind="question", text="Different text!"
            ))
        await svc.close()

    asyncio.run(_check_budget_and_single_flight())


def test_tts_smoke_timeout_malformed_audio_cancellation_and_cleanup() -> None:
    """Verify timeout, malformed audio, provider error, cancellation, and cleanup."""
    smoke_cfg = build_tts_smoke_settings(_base_settings(), tts_rpd_limit=5)
    c_to = _fake_tts_client(b"\x01\x00" * 240, "audio/l16", delay=0.5)
    r_to = asyncio.run(run_bounded_live_tts_smoke(
        settings=smoke_cfg, cli_authorized=True, env=_auth_env(),
        provider_factory=lambda s, g: GeminiTTSProvider(s, guard=g, client_factory=lambda _: c_to),
        total_timeout_seconds=0.05,
    ))
    assert r_to.error_category == "tts_smoke_timeout" and r_to.cleanup_completed is True

    c_bad = _fake_tts_client(b"corrupt", "audio/wav")
    r_bad = asyncio.run(run_bounded_live_tts_smoke(
        settings=smoke_cfg, cli_authorized=True, env=_auth_env(),
        provider_factory=lambda s, g: GeminiTTSProvider(s, guard=g, client_factory=lambda _: c_bad),
    ))
    assert r_bad.synthesis_succeeded is True and r_bad.audio_validation_succeeded is False
    assert r_bad.error_category == "invalid_audio_format" and r_bad.cleanup_completed is True

    c_err = _fake_tts_client(b"", "audio/wav", exc=genai_errors.APIError(429, {"error": {"message": "quota"}}))
    r_err = asyncio.run(run_bounded_live_tts_smoke(
        settings=smoke_cfg, cli_authorized=True, env=_auth_env(),
        provider_factory=lambda s, g: GeminiTTSProvider(s, guard=g, client_factory=lambda _: c_err),
    ))
    assert r_err.error_category == "voice_quota_exhausted" and r_err.retry_count == 0 and r_err.cleanup_completed is True
