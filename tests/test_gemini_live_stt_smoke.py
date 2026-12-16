"""Phase 13A.4.1 — Three essential offline tests for bounded Gemini Live STT smoke script."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
from pydantic import SecretStr
import pytest

from app.ai.speech.exceptions import VoiceConfigurationError
from app.ai.speech.gemini_stt import GeminiStreamingSTTProvider, VoiceExecutionGuard
from app.config import Settings
from scripts.verify_gemini_live_stt import (
    EXPECTED_PHRASE,
    MAX_AUDIO_BYTES,
    build_smoke_settings,
    run_bounded_live_stt_smoke,
)


class _SmokeFakeSession:
    def __init__(self, messages: list[Any], *, delay: float = 0.0, receive_exc: Exception | None = None) -> None:
        self._messages = messages
        self._delay = delay
        self._receive_exc = receive_exc
        self.sent_chunks: list[bytes] = []
        self.finalize_calls: list[dict[str, Any]] = []

    async def send_realtime_input(self, **kwargs: Any) -> None:
        if "audio" in kwargs and kwargs["audio"] is not None:
            self.sent_chunks.append(kwargs["audio"].data)
        else:
            self.finalize_calls.append(kwargs)

    async def receive(self) -> AsyncIterator[Any]:
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._receive_exc is not None:
            raise self._receive_exc
        for msg in self._messages:
            yield msg
        self._messages = []


class _SmokeFakeCtx:
    def __init__(self, session: _SmokeFakeSession) -> None:
        self._session = session
        self.exited = False

    async def __aenter__(self) -> _SmokeFakeSession:
        return self._session

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.exited = True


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
    return {"INTERVIEWFORGE_LIVE_STT_AUTHORIZED": "1", "INTERVIEWFORGE_FREE_TIER_CONFIRMED": "1"}


def test_smoke_success_with_mocked_gemini_sdk() -> None:
    """Verify bounded smoke test succeeds with mocked SDK and valid audio_stream_end."""
    msgs = [
        SimpleNamespace(voice_activity_detection_signal=None, voice_activity=None, go_away=None, server_content=SimpleNamespace(
            interim_input_transcription=SimpleNamespace(text="Python supports"), input_transcription=None, turn_complete=None, interrupted=None
        )),
        SimpleNamespace(voice_activity_detection_signal=None, voice_activity=None, go_away=None, server_content=SimpleNamespace(
            interim_input_transcription=None, input_transcription=SimpleNamespace(text=EXPECTED_PHRASE, finished=True), turn_complete=True, interrupted=None
        )),
    ]
    session = _SmokeFakeSession(msgs)
    ctx = _SmokeFakeCtx(session)
    client = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_: ctx)))
    smoke_cfg = build_smoke_settings(_base_settings(), stt_rpd_limit=1)
    report = asyncio.run(run_bounded_live_stt_smoke(
        settings=smoke_cfg,
        cli_authorized=True,
        env=_auth_env(),
        provider_factory=lambda s, g: GeminiStreamingSTTProvider(s, guard=g, client_factory=lambda _: client),
        pcm_synthesizer=lambda _: b"\x01\x00" * 3200,
    ))
    assert report.connection_attempts == 1 and report.connection_succeeded is True
    assert report.transcription_succeeded is True and report.final_transcript_available is True
    assert report.bytes_transmitted == 6400 and report.bytes_transmitted <= MAX_AUDIO_BYTES
    assert report.retry_count == 0 and report.cleanup_completed is True
    assert session.finalize_calls[-1] == {"audio_stream_end": True} and ctx.exited is True


def test_smoke_authorization_quota_and_single_attempt_budget() -> None:
    """Reject missing authorization, invalid quota config, and 2nd connection attempt."""
    smoke_cfg = build_smoke_settings(_base_settings(), stt_rpd_limit=1)
    with pytest.raises(VoiceConfigurationError):
        asyncio.run(run_bounded_live_stt_smoke(settings=smoke_cfg, cli_authorized=False, env=_auth_env()))
    with pytest.raises(VoiceConfigurationError):
        asyncio.run(run_bounded_live_stt_smoke(settings=smoke_cfg, cli_authorized=True, env={}))

    async def _check_budget() -> None:
        guard = VoiceExecutionGuard(smoke_cfg)
        ctx = _SmokeFakeCtx(_SmokeFakeSession([]))
        client = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_: ctx)))
        r1 = await run_bounded_live_stt_smoke(
            settings=smoke_cfg, cli_authorized=True, env=_auth_env(), guard=guard,
            provider_factory=lambda s, g: GeminiStreamingSTTProvider(s, guard=g, client_factory=lambda _: client),
            pcm_synthesizer=lambda _: b"\x01\x00" * 160,
        )
        r2 = await run_bounded_live_stt_smoke(
            settings=smoke_cfg, cli_authorized=True, env=_auth_env(), guard=guard,
            provider_factory=lambda s, g: GeminiStreamingSTTProvider(s, guard=g, client_factory=lambda _: client),
            pcm_synthesizer=lambda _: b"\x01\x00" * 160,
        )
        assert r1.connection_succeeded is True and r1.transcription_succeeded is False
        assert r2.connection_succeeded is False and r2.error_category == "voice_quota_exhausted"

    asyncio.run(_check_budget())


def test_smoke_timeout_provider_failure_incomplete_and_cleanup() -> None:
    """Verify timeout, provider failure, incomplete transcription, and guaranteed cleanup."""
    smoke_cfg = build_smoke_settings(_base_settings(), stt_rpd_limit=2)
    ctx_to = _SmokeFakeCtx(_SmokeFakeSession([], delay=0.5))
    c_to = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_: ctx_to)))
    r_to = asyncio.run(run_bounded_live_stt_smoke(
        settings=smoke_cfg, cli_authorized=True, env=_auth_env(),
        provider_factory=lambda s, g: GeminiStreamingSTTProvider(s, guard=g, client_factory=lambda _: c_to),
        pcm_synthesizer=lambda _: b"\x01\x00" * 160, total_timeout_seconds=0.05,
    ))
    assert r_to.error_category == "smoke_timeout" and r_to.transcription_succeeded is False
    assert r_to.cleanup_completed is True and ctx_to.exited is True

    ctx_err = _SmokeFakeCtx(_SmokeFakeSession([], receive_exc=genai_errors.APIError(429, {"error": {"message": "quota"}})))
    c_err = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_: ctx_err)))
    r_err = asyncio.run(run_bounded_live_stt_smoke(
        settings=smoke_cfg, cli_authorized=True, env=_auth_env(),
        provider_factory=lambda s, g: GeminiStreamingSTTProvider(s, guard=g, client_factory=lambda _: c_err),
        pcm_synthesizer=lambda _: b"\x01\x00" * 160,
    ))
    assert r_err.connection_succeeded is True and r_err.transcription_succeeded is False
    assert r_err.error_category == "voice_quota_exhausted" and ctx_err.exited is True
