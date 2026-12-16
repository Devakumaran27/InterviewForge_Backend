"""Phase 13A.3 — Three essential tests for parallel audio streaming and supervision."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.config import Settings
from app.services.interview_access_service import InterviewAccessService
from app.services.voice_session_service import VoiceSessionManager


class _SlowMockSTTProvider:
    """Deterministic slow STT provider controlled by asyncio.Event primitives."""

    def __init__(self, *, fail_receive: bool = False) -> None:
        self.first_chunk_started = asyncio.Event()
        self.release_first_chunk = asyncio.Event()
        self.delivered_payloads: list[bytes] = []
        self.finalized = False
        self.closed = False
        self._fail_receive = fail_receive

    async def open_session(self, *, interview_id: str, question_id: str) -> None:
        self.closed = False

    async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None:
        if not self.delivered_payloads and not self.release_first_chunk.is_set():
            self.first_chunk_started.set()
            await self.release_first_chunk.wait()
        self.delivered_payloads.append(pcm16_bytes)

    async def receive_events(self) -> AsyncIterator[ProviderEvent]:
        await self.first_chunk_started.wait()
        if self._fail_receive:
            yield ProviderEvent(event_type=ProviderEventType.PROVIDER_ERROR, error_code="stt_down", message="STT failed")
            return
        yield ProviderEvent(event_type=ProviderEventType.ACTIVITY_START)
        yield ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, text="mock partial")

    async def finalize_turn(self, *, was_manual: bool = False) -> str:
        self.finalized = True
        return ""

    async def close(self) -> None:
        self.closed = True


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "database_url": SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        "interview_api_key": SecretStr("test-hm-key-123456"),
        "interview_token_secret": SecretStr("test-token-secret-123456"),
        "interview_cors_origins": ["http://localhost:8501"],
        "voice_audio_queue_maxsize": 4,
        "voice_max_audio_frame_bytes": 4096,
        "voice_max_audio_seconds": 10,
        "voice_max_concurrent_sessions": 1,
        "voice_auth_timeout_seconds": 1,
        "voice_connect_timeout_seconds": 3,
        "voice_idle_timeout_seconds": 10,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _make_app(settings: Settings, provider_factory: object) -> tuple[FastAPI, InterviewAccessService, VoiceSessionManager]:
    app = FastAPI()
    access = InterviewAccessService(settings)
    manager = VoiceSessionManager(settings=settings, access_service=access)
    app.state.interview_access_service = access
    app.state.voice_session_manager = manager
    app.state.interview_workflow_service = SimpleNamespace(submit_calls=0)

    @app.websocket("/interviews/{interview_id}/voice")
    async def _ws(websocket: WebSocket, interview_id: str) -> None:
        await manager.run_session(websocket, interview_id, stt_provider=provider_factory())

    return app, access, manager


def test_parallel_listening_slow_provider_fifo_and_manual_complete() -> None:
    """Ingest additional chunks while slow provider blocks on chunk 0, then drain FIFO."""
    provider = _SlowMockSTTProvider()
    app, access, manager = _make_app(_settings(), lambda: provider)
    token, _ = access.issue_session_token("int_par_01")
    chunks = [b"\x01\x00" * 40, b"\x02\x00" * 40, b"\x03\x00" * 40]
    with TestClient(app) as client:
        with client.websocket_connect("/interviews/int_par_01/voice", headers={"Authorization": f"Bearer {token}"}) as ws:
            assert ws.receive_json()["type"] == "session_ready"
            ws.send_json({"type": "start_recording", "question_id": "q1", "input_mode": "voice_to_text", "consent_accepted": True})
            assert ws.receive_json()["type"] == "voice_fallback"
            for idx, data in enumerate(chunks):
                ws.send_bytes(data)
                ack = ws.receive_json()
                assert ack["type"] == "audio_ack" and ack["sequence"] == idx
            assert len(provider.delivered_payloads) == 0
            provider.release_first_chunk.set()
            ws.send_json({"type": "manual_complete", "question_id": "q1"})
            closed = ws.receive_json()
            assert closed["type"] == "session_closed" and closed["reason"] == "manual_complete_buffered"
    assert provider.delivered_payloads == chunks
    assert provider.finalized is True and provider.closed is True
    assert manager.active_session_count == 0 and app.state.interview_workflow_service.submit_calls == 0


def test_parallel_streaming_backpressure_timeout_and_provider_failure() -> None:
    """Verify bounded queue backpressure, send timeout fallback, and receive error fallback."""
    slow_provider = _SlowMockSTTProvider()
    cfg = _settings(voice_audio_queue_maxsize=4)
    object.__setattr__(cfg, "voice_connect_timeout_seconds", 0.15)
    app, access, _ = _make_app(cfg, lambda: slow_provider)
    tok, _ = access.issue_session_token("int_par_02")
    with TestClient(app) as client:
        with client.websocket_connect("/interviews/int_par_02/voice", headers={"Authorization": f"Bearer {tok}"}) as ws:
            assert ws.receive_json()["type"] == "session_ready"
            ws.send_json({"type": "start_recording", "question_id": "q1", "input_mode": "voice_to_text", "consent_accepted": True})
            assert ws.receive_json()["type"] == "voice_fallback"
            for _ in range(4):
                ws.send_bytes(b"\x01\x00" * 20)
                assert ws.receive_json()["type"] == "audio_ack"
            fb = ws.receive_json()
            assert fb["type"] == "voice_fallback" and fb["reason_code"] == "provider_send_timeout"
            assert ws.receive_json()["error_code"] == "provider_send_timeout"
    fail_provider = _SlowMockSTTProvider(fail_receive=True)
    app2, access2, _ = _make_app(_settings(), lambda: fail_provider)
    tok2, _ = access2.issue_session_token("int_par_03")
    with TestClient(app2) as client2:
        with client2.websocket_connect("/interviews/int_par_03/voice", headers={"Authorization": f"Bearer {tok2}"}) as ws2:
            assert ws2.receive_json()["type"] == "session_ready"
            ws2.send_json({"type": "start_recording", "question_id": "q1", "input_mode": "voice_to_text", "consent_accepted": True})
            assert ws2.receive_json()["type"] == "voice_fallback"
            ws2.send_bytes(b"\x01\x00" * 20)
            assert ws2.receive_json()["type"] == "audio_ack"
            assert ws2.receive_json()["reason_code"] == "stt_down"
            assert ws2.receive_json()["error_code"] == "stt_down"
    assert app.state.interview_workflow_service.submit_calls == 0


def test_parallel_streaming_lifecycle_disconnect_and_slot_reuse() -> None:
    """Verify stop_recording vs manual_complete, disconnect cleanup, and slot reuse."""
    p1 = _SlowMockSTTProvider()
    p2 = _SlowMockSTTProvider()
    providers = iter([p1, _SlowMockSTTProvider(), p2])
    app, access, manager = _make_app(_settings(), lambda: next(providers))
    tok1, _ = access.issue_session_token("int_par_04")
    tok2, _ = access.issue_session_token("int_par_05")
    with TestClient(app) as client:
        with client.websocket_connect("/interviews/int_par_04/voice", headers={"Authorization": f"Bearer {tok1}"}) as ws1:
            assert ws1.receive_json()["type"] == "session_ready"
            ws1.send_json({"type": "start_recording", "question_id": "q1", "input_mode": "voice_to_text", "consent_accepted": True})
            assert ws1.receive_json()["type"] == "voice_fallback"
            ws1.send_bytes(b"\x01\x00" * 20)
            assert ws1.receive_json()["type"] == "audio_ack"
            with client.websocket_connect("/interviews/int_par_05/voice", headers={"Authorization": f"Bearer {tok2}"}) as ws_dup:
                assert ws_dup.receive_json()["error_code"] == "voice_session_limit"
            ws1.send_json({"type": "stop_recording", "question_id": "q1"})
            assert ws1.receive_json()["reason"] == "recording_stopped"
    assert p1.finalized is False and p1.closed is True and manager.active_session_count == 0
    with TestClient(app) as client:
        with client.websocket_connect("/interviews/int_par_05/voice", headers={"Authorization": f"Bearer {tok2}"}) as ws2:
            assert ws2.receive_json()["type"] == "session_ready"
    assert p2.closed is True and manager.active_session_count == 0
    assert app.state.interview_workflow_service.submit_calls == 0
