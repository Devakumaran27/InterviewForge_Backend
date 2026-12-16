"""Phase 13A.4 — Three essential tests for GeminiStreamingSTTProvider."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import SecretStr
import pytest

from app.ai.speech.exceptions import (
    VoiceAuthenticationError,
    VoiceConfigurationError,
    VoiceQuotaExhaustedError,
    VoiceTimeoutError,
)
from app.ai.speech.gemini_stt import GeminiStreamingSTTProvider, VoiceExecutionGuard
from app.ai.speech.provider_factory import create_stt_provider
from app.ai.speech.streaming_events import ProviderEventType
from app.config import Settings
from app.services.interview_access_service import InterviewAccessService
from app.services.voice_session_service import VoiceSessionManager


class _FakeLiveSession:
    def __init__(self, turns: list[list[Any]], *, receive_exc: Exception | None = None) -> None:
        self._turns = list(turns)
        self._receive_exc = receive_exc
        self.sent_audio: list[types.Blob] = []
        self.finalize_calls: list[dict[str, Any]] = []

    async def send_realtime_input(self, **kwargs: Any) -> None:
        if "audio" in kwargs and kwargs["audio"] is not None:
            self.sent_audio.append(kwargs["audio"])
        else:
            self.finalize_calls.append(kwargs)

    async def receive(self) -> AsyncIterator[Any]:
        if self._receive_exc is not None:
            raise self._receive_exc
        if not self._turns:
            return
        for msg in self._turns.pop(0):
            yield msg


class _FakeConnectCtx:
    def __init__(self, session: _FakeLiveSession | None = None, *, enter_exc: Exception | None = None, delay: float = 0.0) -> None:
        self._session = session
        self._enter_exc = enter_exc
        self._delay = delay
        self.exited = False

    async def __aenter__(self) -> _FakeLiveSession:
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._enter_exc is not None:
            raise self._enter_exc
        assert self._session is not None
        return self._session

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.exited = True


class _FakeGenAIClient:
    def __init__(self, ctx: _FakeConnectCtx) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.aio = SimpleNamespace(live=SimpleNamespace(connect=self._connect))
        self._ctx = ctx

    def _connect(self, *, model: str, config: Any) -> _FakeConnectCtx:
        self.calls.append((model, config))
        return self._ctx


def _live_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "database_url": SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        "gemini_api_key": SecretStr("test-gemini-placeholder-key"),
        "interview_api_key": SecretStr("test-hm-key-123456"),
        "interview_token_secret": SecretStr("test-token-secret-123456"),
        "voice_live_enabled": True,
        "voice_quota_verified": True,
        "voice_stt_rpd_limit": 5,
        "voice_tts_rpd_limit": 5,
        "voice_auth_timeout_seconds": 1,
        "voice_connect_timeout_seconds": 3,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def test_gemini_stt_adapter_contract_and_event_normalization() -> None:
    """Verify LiveConnectConfig, PCM16 Blob send, multi-turn events, and cleanup."""
    turn1 = [
        SimpleNamespace(voice_activity_detection_signal=True, voice_activity=None, go_away=None, server_content=None),
        SimpleNamespace(voice_activity_detection_signal=None, voice_activity=None, go_away=None, server_content=SimpleNamespace(
            interim_input_transcription=SimpleNamespace(text="hel"), input_transcription=None, turn_complete=None, interrupted=None
        )),
        SimpleNamespace(voice_activity_detection_signal=None, voice_activity=None, go_away=None, server_content=SimpleNamespace(
            interim_input_transcription=None, input_transcription=SimpleNamespace(text="hello", finished=False), turn_complete=True, interrupted=None
        )),
    ]
    turn2 = [
        SimpleNamespace(voice_activity_detection_signal=None, voice_activity=None, go_away=SimpleNamespace(time_left="30s"), server_content=SimpleNamespace(
            interim_input_transcription=None, input_transcription=SimpleNamespace(text="world", finished=True), turn_complete=None, interrupted=True
        )),
    ]
    session = _FakeLiveSession([turn1, turn2])
    ctx = _FakeConnectCtx(session)
    client = _FakeGenAIClient(ctx)
    provider = GeminiStreamingSTTProvider(_live_settings(), client_factory=lambda _: client)

    async def _run() -> list[ProviderEventType]:
        await provider.open_session(interview_id="int_1", question_id="q1")
        await provider.send_audio_chunk(b"\x01\x00" * 40, sample_rate=16000)
        events = [ev async for ev in provider.receive_events()]
        await provider.finalize_turn(was_manual=True)
        await provider.close()
        await provider.close()
        return [e.event_type for e in events]

    ev_types = asyncio.run(_run())
    model, cfg = client.calls[0]
    assert model == "gemini-transcribe-live-1" and cfg.response_modalities == ["TEXT"]
    assert session.sent_audio[0].mime_type == "audio/pcm;rate=16000"
    assert ProviderEventType.TRANSCRIPT_FRAGMENT in ev_types and ProviderEventType.FINAL_TRANSCRIPT in ev_types
    assert ProviderEventType.TURN_COMPLETE in ev_types and ProviderEventType.GO_AWAY in ev_types
    assert session.finalize_calls[-1]["audio_stream_end"] is True and ctx.exited is True


def test_gemini_stt_provider_failures_and_quota_guard() -> None:
    """Verify fail-closed factory, auth/quota/timeout/config errors, and zero key leaks."""
    off_settings = _live_settings(voice_live_enabled=False, voice_quota_verified=False, voice_stt_rpd_limit=None, voice_tts_rpd_limit=None)
    with pytest.raises(VoiceConfigurationError):
        create_stt_provider(off_settings)
    assert create_stt_provider(off_settings, use_mock=True) is not None

    async def _check_errors() -> None:
        secret = "AIza" + "FakeSecretKeyForUnitTestingOnly123456"
        for err, expected in (
            (genai_errors.APIError(401, {"error": {"message": f"bad key {secret}"}}), VoiceAuthenticationError),
            (genai_errors.APIError(429, {"error": {"message": "resource exhausted"}}), VoiceQuotaExhaustedError),
            (genai_errors.APIError(400, {"error": {"message": "unsupported model"}}), VoiceConfigurationError),
        ):
            p = GeminiStreamingSTTProvider(_live_settings(), client_factory=lambda _, e=err: _FakeGenAIClient(_FakeConnectCtx(enter_exc=e)))
            with pytest.raises(expected) as exc_info:
                await p.open_session(interview_id="int_1", question_id="q1")
            assert secret not in str(exc_info.value)
        s_to = _live_settings()
        object.__setattr__(s_to, "voice_connect_timeout_seconds", 0.05)
        p_to = GeminiStreamingSTTProvider(s_to, client_factory=lambda _: _FakeGenAIClient(_FakeConnectCtx(_FakeLiveSession([]), delay=0.2)))
        with pytest.raises(VoiceTimeoutError):
            await p_to.open_session(interview_id="int_1", question_id="q1")
        guard = VoiceExecutionGuard(_live_settings(voice_stt_rpd_limit=1))
        await guard.check_and_reserve_stt_session()
        with pytest.raises(VoiceQuotaExhaustedError):
            await guard.check_and_reserve_stt_session()

    asyncio.run(_check_errors())


def test_gemini_stt_pipeline_integration_and_lifecycle_recovery() -> None:
    """Integrate GeminiStreamingSTTProvider with ParallelAudioPipeline and verify cleanup."""
    settings = _live_settings()
    s_ok = _FakeLiveSession([[SimpleNamespace(voice_activity_detection_signal=None, voice_activity=None, go_away=None, server_content=SimpleNamespace(
        interim_input_transcription=SimpleNamespace(text="partial"), input_transcription=None, turn_complete=None, interrupted=None
    ))]])
    ctx_ok = _FakeConnectCtx(s_ok)
    s_err = _FakeLiveSession([], receive_exc=genai_errors.APIError(429, {"error": {"message": "quota"}}))
    ctx_err = _FakeConnectCtx(s_err)
    providers = iter([
        GeminiStreamingSTTProvider(settings, client_factory=lambda _: _FakeGenAIClient(ctx_ok)),
        GeminiStreamingSTTProvider(settings, client_factory=lambda _: _FakeGenAIClient(ctx_err)),
    ])
    app = FastAPI()
    access = InterviewAccessService(settings)
    manager = VoiceSessionManager(settings=settings, access_service=access)
    app.state.interview_workflow_service = SimpleNamespace(submit_calls=0)

    @app.websocket("/interviews/{interview_id}/voice")
    async def _ws(websocket: WebSocket, interview_id: str) -> None:
        await manager.run_session(websocket, interview_id, stt_provider=next(providers))

    tok1, _ = access.issue_session_token("int_gem_01")
    tok2, _ = access.issue_session_token("int_gem_02")
    with TestClient(app) as client:
        with client.websocket_connect("/interviews/int_gem_01/voice", headers={"Authorization": f"Bearer {tok1}"}) as ws1:
            assert ws1.receive_json()["type"] == "session_ready"
            ws1.send_json({"type": "start_recording", "question_id": "q1", "input_mode": "voice_to_text", "consent_accepted": True})
            ws1.send_bytes(b"\x01\x00" * 20)
            assert ws1.receive_json()["type"] == "audio_ack"
            ws1.send_json({"type": "manual_complete", "question_id": "q1"})
            assert ws1.receive_json()["reason"] == "manual_complete_buffered"
        with client.websocket_connect("/interviews/int_gem_02/voice", headers={"Authorization": f"Bearer {tok2}"}) as ws2:
            assert ws2.receive_json()["type"] == "session_ready"
            ws2.send_json({"type": "start_recording", "question_id": "q1", "input_mode": "voice_to_text", "consent_accepted": True})
            fb = ws2.receive_json()
            assert fb["type"] == "voice_fallback" and fb["reason_code"] == "voice_quota_exhausted"
            assert ws2.receive_json()["error_code"] == "voice_quota_exhausted"
            ws2.send_json({"type": "stop_recording", "question_id": "q1"})
            assert ws2.receive_json()["reason"] == "recording_stopped"
    assert s_ok.finalize_calls[-1]["audio_stream_end"] is True and ctx_ok.exited is True and ctx_err.exited is True
    assert manager.active_session_count == 0 and app.state.interview_workflow_service.submit_calls == 0
