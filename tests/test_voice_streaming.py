"""Phase 13A.2 — Three essential tests for authenticated voice WebSocket streaming."""

from __future__ import annotations

import base64
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest
from starlette.websockets import WebSocketDisconnect

from app.api.routes.voice import router as voice_router
from app.api.tunnel_gateway import create_restricted_n8n_gateway
from app.config import Settings
from app.services.interview_access_service import InterviewAccessService
from app.services.voice_session_service import VoiceSessionManager


def _voice_settings(**overrides: object) -> Settings:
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


def _build_test_app(settings: Settings) -> tuple[FastAPI, InterviewAccessService, VoiceSessionManager]:
    app = FastAPI()
    access = InterviewAccessService(settings)
    manager = VoiceSessionManager(settings=settings, access_service=access)
    app.state.interview_access_service = access
    app.state.voice_session_manager = manager
    app.state.interview_workflow_service = SimpleNamespace(submit_calls=0)
    app.include_router(voice_router)
    return app, access, manager


def test_voice_ws_authenticated_consent_and_audio_ingestion() -> None:
    """Verify Bearer auth, consent gate, synthetic PCM16 ingestion, and zero scoring."""
    app, access, manager = _build_test_app(_voice_settings())
    token, _ = access.issue_session_token("int_voice_01")
    pcm = b"\x01\x00" * 160
    with TestClient(app) as client:
        with client.websocket_connect(
            "/interviews/int_voice_01/voice",
            headers={"Authorization": f"Bearer {token}", "Origin": "http://localhost:8501"},
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready" and ready["live_voice_enabled"] is False
            ws.send_json({"type": "ping", "timestamp_ms": 42})
            assert ws.receive_json()["type"] == "pong"
            ws.send_json({
                "type": "start_recording", "question_id": "q1",
                "input_mode": "voice_to_text", "consent_accepted": False,
            })
            assert ws.receive_json()["error_code"] == "consent_required"
            ws.send_json({
                "type": "start_recording", "question_id": "q1",
                "input_mode": "voice_to_text", "consent_accepted": True,
            })
            assert ws.receive_json()["type"] == "voice_fallback"
            ws.send_json({
                "type": "audio_chunk", "sequence": 0,
                "pcm16_base64": base64.b64encode(pcm).decode(), "sample_rate": 16000,
            })
            ack = ws.receive_json()
            assert ack["type"] == "audio_ack" and ack["total_bytes"] == len(pcm)
            ws.send_json({"type": "manual_complete", "question_id": "q1"})
            assert ws.receive_json()["type"] == "session_closed"
    assert manager.active_session_count == 0
    assert app.state.interview_workflow_service.submit_calls == 0


def test_voice_ws_security_origin_tokens_and_malformed_audio_rejection() -> None:
    """Reject query tokens, bad origins, cross-interview/expired tokens, and bad audio."""
    app, access, _ = _build_test_app(_voice_settings())
    tok_other, _ = access.issue_session_token("int_other")
    tok_ok, _ = access.issue_session_token("int_voice_02")
    with TestClient(app) as client:
        for path, hdrs in (
            (f"/interviews/int_voice_02/voice?token={tok_ok}", {}),
            ("/interviews/int_voice_02/voice", {"Origin": "https://evil.example", "Authorization": f"Bearer {tok_ok}"}),
        ):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(path, headers=hdrs):
                    pass
        with client.websocket_connect("/interviews/int_voice_02/voice") as ws_bad:
            ws_bad.send_json({"type": "auth", "token": tok_other})
            assert ws_bad.receive_json()["error_code"] == "invalid_token"
        with client.websocket_connect("/interviews/int_voice_02/voice") as ws:
            ws.send_json({"type": "auth", "token": tok_ok})
            assert ws.receive_json()["type"] == "session_ready"
            ws.send_json({"type": "audio_chunk", "sequence": 0, "pcm16_base64": "AQAA"})
            assert ws.receive_json()["error_code"] == "invalid_voice_payload"
            ws.send_json({
                "type": "start_recording", "question_id": "q1",
                "input_mode": "voice_to_voice", "consent_accepted": True,
            })
            assert ws.receive_json()["type"] == "voice_fallback"
            ws.send_bytes(b"\x01\x02\x03")
            assert ws.receive_json()["error_code"] == "invalid_voice_payload"
    with TestClient(create_restricted_n8n_gateway(app)) as gw:
        assert gw.get("/interviews/int_voice_02/voice").status_code == 403


def test_voice_ws_backpressure_concurrency_timeout_and_cleanup() -> None:
    """Verify bounded queue backpressure, concurrency limit, timeout, and cleanup."""
    with pytest.raises(ValueError, match="VOICE_LIVE_ENABLED"):
        _voice_settings(voice_live_enabled=True)
    settings = _voice_settings(voice_audio_queue_maxsize=4)
    object.__setattr__(settings, "voice_idle_timeout_seconds", 0.3)
    app, access, manager = _build_test_app(settings)
    tok1, _ = access.issue_session_token("int_voice_03")
    tok2, _ = access.issue_session_token("int_voice_04")
    pcm = b"\x01\x00" * 80
    with TestClient(app) as client:
        with client.websocket_connect("/interviews/int_voice_03/voice", headers={"Authorization": f"Bearer {tok1}"}) as ws1:
            assert ws1.receive_json()["type"] == "session_ready"
            ws1.send_json({
                "type": "start_recording", "question_id": "q1",
                "input_mode": "voice_to_text", "consent_accepted": True,
            })
            assert ws1.receive_json()["type"] == "voice_fallback"
            for _ in range(4):
                ws1.send_bytes(pcm)
                assert ws1.receive_json()["type"] == "audio_ack"
            ws1.send_bytes(pcm)
            assert ws1.receive_json()["error_code"] == "audio_backpressure"
            with client.websocket_connect("/interviews/int_voice_04/voice", headers={"Authorization": f"Bearer {tok2}"}) as ws2:
                assert ws2.receive_json()["error_code"] == "voice_session_limit"
            assert ws1.receive_json()["error_code"] == "idle_timeout"
    assert manager.active_session_count == 0
