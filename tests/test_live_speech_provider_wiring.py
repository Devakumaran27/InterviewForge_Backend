"""Phase 13B.6.3 — Three essential tests for live STT/TTS provider wiring in app/main.py."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from pydantic import SecretStr
import pytest

from app import main as main_mod
from app.ai.speech.exceptions import VoiceConfigurationError
from app.ai.speech.gemini_stt import GeminiStreamingSTTProvider
from app.ai.speech.gemini_tts import GeminiTTSProvider
from app.ai.speech.providers import MockStreamingSTTProvider
from app.config import Settings


def _voice_settings(ledger_dir: Path, *, voice_live: bool) -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        gemini_api_key=SecretStr("test-gemini-placeholder-key"),
        interview_api_key=SecretStr("hm-secret"),
        interview_token_secret=SecretStr("tok-secret"),
        llm_live_enabled=False,
        voice_live_enabled=voice_live,
        voice_quota_verified=voice_live,
        voice_stt_rpm_limit=1 if voice_live else None,
        voice_stt_rpd_limit=5 if voice_live else None,
        voice_tts_rpm_limit=1 if voice_live else None,
        voice_tts_rpd_limit=5 if voice_live else None,
        voice_usage_ledger_path=str(ledger_dir),
    )


def _patch_runtime_deps(monkeypatch: pytest.MonkeyPatch, cfg: Settings, closed: list[bool]) -> None:
    class _FakeCkpt:
        async def open(self) -> object:
            return object()
        async def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(main_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(main_mod, "PostgresCheckpointManager", _FakeCkpt)
    monkeypatch.setattr(main_mod, "build_runtime_workflow_deps", lambda _s: asyncio.sleep(0, result=SimpleNamespace()))
    monkeypatch.setattr(main_mod.PersistenceRepositories, "default", classmethod(lambda _cls: SimpleNamespace()))
    monkeypatch.setattr(main_mod, "InterviewWorkflowService", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(main_mod, "PDFReportService", lambda: SimpleNamespace())


def test_live_runtime_selects_real_gemini_stt_and_tts_with_shared_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test 1: Live voice mode wires real Gemini STT & TTS providers sharing VoiceExecutionGuard."""
    closed: list[bool] = []
    cfg = _voice_settings(tmp_path, voice_live=True)
    _patch_runtime_deps(monkeypatch, cfg, closed)
    app = FastAPI()
    asyncio.run(main_mod._init_interview_runtime(app))

    guard = app.state.voice_execution_guard
    stt = app.state.voice_session_manager._stt_provider_factory()
    tts = app.state.voice_synthesis_service._provider
    assert isinstance(stt, GeminiStreamingSTTProvider) and stt._guard is guard
    assert isinstance(tts, GeminiTTSProvider) and tts._guard is guard
    assert closed == []


def test_live_voice_init_failure_fails_closed_without_mock_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test 2: Live STT provider init failure fails closed and cleans up checkpoint manager."""
    closed: list[bool] = []
    cfg = _voice_settings(tmp_path, voice_live=True)
    _patch_runtime_deps(monkeypatch, cfg, closed)
    monkeypatch.setattr(main_mod, "create_stt_provider", lambda *_a, **_kw: (_ for _ in ()).throw(VoiceConfigurationError("bad stt")))
    app = FastAPI()
    with pytest.raises(VoiceConfigurationError, match="bad stt"):
        asyncio.run(main_mod._init_interview_runtime(app))
    assert closed == [True]


def test_offline_runtime_retains_mock_providers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test 3: Offline voice mode retains MockStreamingSTTProvider and disables TTS synthesis."""
    closed: list[bool] = []
    cfg = _voice_settings(tmp_path, voice_live=False)
    _patch_runtime_deps(monkeypatch, cfg, closed)
    app = FastAPI()
    asyncio.run(main_mod._init_interview_runtime(app))

    stt = app.state.voice_session_manager._stt_provider_factory()
    assert isinstance(stt, MockStreamingSTTProvider)
    assert app.state.voice_synthesis_service is None
