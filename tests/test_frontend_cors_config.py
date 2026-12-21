"""Phase 13C.1 — Three essential offline tests for React localhost CORS and WebSocket origin config."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest

from app.api.routes.voice import router as voice_router
from app.ai.speech.exceptions import VoiceAuthenticationError
from app.config import Settings
from app.services.interview_access_service import InterviewAccessService
from app.services.voice_session_service import VoiceSessionManager


def _cors_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("INTERVIEW_CORS_ORIGINS", '["http://localhost:5173","http://localhost:8501"]')
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        interview_api_key=SecretStr("test-hm-key-123456"),
        interview_token_secret=SecretStr("test-token-secret-123456"),
    )


def _build_cors_app(settings: Settings) -> tuple[FastAPI, InterviewAccessService, VoiceSessionManager]:
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.interview_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
    )

    @app.get("/health")
    def _health() -> dict[str, str]:
        return {"status": "healthy"}

    access = InterviewAccessService(settings)
    manager = VoiceSessionManager(settings=settings, access_service=access)
    app.state.interview_access_service = access
    app.state.voice_session_manager = manager
    app.include_router(voice_router)
    return app, access, manager


def test_rest_cors_accepts_react_localhost_origin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify React dev origin http://localhost:5173 is parsed and allowed by REST CORS."""
    settings = _cors_settings(monkeypatch)
    assert settings.interview_cors_origins == ["http://localhost:5173", "http://localhost:8501"]
    app, _, _ = _build_cors_app(settings)
    with TestClient(app) as client:
        resp = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_websocket_origin_validation_accepts_react_localhost(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify React dev origin http://localhost:5173 is accepted by WebSocket origin validation."""
    settings = _cors_settings(monkeypatch)
    app, access, manager = _build_cors_app(settings)
    manager.validate_origin(SimpleNamespace(headers={"origin": "http://localhost:5173"}))  # type: ignore[arg-type]
    token, _ = access.issue_session_token("int_cors_01")
    with TestClient(app) as client:
        with client.websocket_connect(
            "/interviews/int_cors_01/voice",
            headers={"Authorization": f"Bearer {token}", "Origin": "http://localhost:5173"},
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["interview_id"] == "int_cors_01"


def test_cors_and_websocket_reject_unauthorized_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unauthorized origins are rejected by both REST CORS and WebSocket origin validation."""
    settings = _cors_settings(monkeypatch)
    app, _, manager = _build_cors_app(settings)
    with TestClient(app) as client:
        resp = client.options(
            "/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
    assert "access-control-allow-origin" not in resp.headers
    with pytest.raises(VoiceAuthenticationError) as exc_info:
        manager.validate_origin(SimpleNamespace(headers={"origin": "https://evil.example.com"}))  # type: ignore[arg-type]
    assert exc_info.value.error_code == "origin_forbidden"
