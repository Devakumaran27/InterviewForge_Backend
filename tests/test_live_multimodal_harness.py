"""Phase 13A.11 — Three essential tests for bounded live multimodal verification harness."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import io
import json
from pathlib import Path
from typing import Any
import wave

from pydantic import SecretStr
import pytest

from app.ai.speech.audio_codec import process_synthesized_audio
from app.ai.speech.exceptions import (
    VoiceConfigurationError,
    VoiceQuotaExhaustedError,
    VoiceSynthesisError,
)
from app.ai.speech.gemini_stt import VoiceExecutionGuard
from app.ai.speech.providers import MockStreamingSTTProvider
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.config import Settings
from app.schemas.core_ai import AnswerInputMode
from app.schemas.interview import StaleQuestionError
from app.services.voice_interview_bridge import (
    VoiceInterviewBridge,
    VoiceSubmissionRequest,
    stable_voice_submission_id,
)
from scripts.demo_interview_workflow import build_offline_workflow_service
from scripts.verify_live_multimodal_interview import (
    STAGE_A_ANSWER,
    build_stage_budget,
    main as harness_main,
    run_stage_a_stt_finalization,
    run_stage_b_multimodal,
    validate_stage_authorization,
)


def _harness_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "database_url": SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        "gemini_api_key": SecretStr("test-gemini-placeholder-key"),
        "interview_api_key": SecretStr("test-hm-key-123456"),
        "interview_token_secret": SecretStr("test-token-secret-123456"),
        "voice_live_enabled": True,
        "voice_quota_verified": True,
        "voice_stt_rpd_limit": 2,
        "voice_tts_rpd_limit": 2,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _make_wav(frames: int = 240, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x01\x00" * frames)
    return buf.getvalue()


class _FakeStageSTT(MockStreamingSTTProvider):
    def __init__(self, events: list[ProviderEvent]) -> None:
        super().__init__()
        self._events = list(events)

    async def receive_events(self) -> AsyncIterator[ProviderEvent]:
        for ev in self._events:
            yield ev


def test_bounded_live_execution_authorization(capsys: pytest.CaptureFixture[str]) -> None:
    """Test 1: Dry-run budget, missing auth rejection, and fail-closed quota checks."""
    assert harness_main(["--stage", "stage_b", "--config", "1", "--dry-run"]) == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["dry_run"] is True and dry_payload["planned_budget"]["tts_requests"] == 1
    assert build_stage_budget("stage_a")["tts_requests"] == 0
    assert build_stage_budget("stage_b", config_mode=2)["text_generation_requests"] == 6

    cfg = _harness_settings()
    for stage in ("stage_a", "stage_b", "stage_c"):
        with pytest.raises(VoiceConfigurationError):
            validate_stage_authorization(
                stage=stage, dry_run=False, authorize_stage_a=False, authorize_stage_b=False,
                authorize_stage_c=False, authorize_live_llm_db=False, config_mode=1, env={}, settings=cfg,
            )
    with pytest.raises(VoiceConfigurationError):
        validate_stage_authorization(
            stage="stage_b", dry_run=False, authorize_stage_a=False, authorize_stage_b=True,
            authorize_stage_c=False, authorize_live_llm_db=False, config_mode=2,
            env={"INTERVIEWFORGE_FREE_TIER_CONFIRMED": "1", "INTERVIEWFORGE_LIVE_STT_AUTHORIZED": "1", "INTERVIEWFORGE_LIVE_TTS_AUTHORIZED": "1"},
            settings=cfg,
        )
    unverified = _harness_settings(voice_live_enabled=False, voice_quota_verified=False, voice_stt_rpd_limit=None, voice_tts_rpd_limit=None)
    with pytest.raises(VoiceConfigurationError):
        validate_stage_authorization(
            stage="stage_a", dry_run=False, authorize_stage_a=True, authorize_stage_b=False,
            authorize_stage_c=False, authorize_live_llm_db=False, config_mode=1,
            env={"INTERVIEWFORGE_FREE_TIER_CONFIRMED": "1", "INTERVIEWFORGE_LIVE_STT_AUTHORIZED": "1"},
            settings=unverified,
        )


def test_multimodal_integration_verification_harness() -> None:
    """Test 2: Stage A finalization/fallback + Stage B offline LangGraph & TTS."""
    async def _run() -> None:
        stt_final = _FakeStageSTT([
            ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, text="Retrieval augmented", cumulative_text="Retrieval augmented"),
            ProviderEvent(event_type=ProviderEventType.FINAL_TRANSCRIPT, text="Strong technical explanation with clear trade-offs.", cumulative_text="Strong technical explanation with clear trade-offs.", is_final=True),
        ])
        rep_a = await run_stage_a_stt_finalization(stt_provider=stt_final, pcm16_bytes=b"\x01\x00" * 3200)
        assert rep_a.provider_confirmed_final is True and rep_a.confirmation_fallback_required is False
        assert rep_a.actual_external_requests["stt_connections"] == 1 and rep_a.metrics.cleanup_completed

        stt_partial_only = _FakeStageSTT([
            ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, text=STAGE_A_ANSWER, cumulative_text=STAGE_A_ANSWER),
        ])
        rep_fb = await run_stage_a_stt_finalization(stt_provider=stt_partial_only, pcm16_bytes=b"\x01\x00" * 3200, finalization_timeout_seconds=0.1)
        assert rep_fb.provider_confirmed_final is False and rep_fb.confirmation_fallback_required is True

        wav = _make_wav()

        class _OkTTS:
            async def synthesize(self, text: str, *, voice_name: str = "Kore") -> Any:
                return process_synthesized_audio(wav, mime_type="audio/wav", max_bytes=100_000)

            async def close(self) -> None:
                return None

        stt_b = _FakeStageSTT([
            ProviderEvent(event_type=ProviderEventType.FINAL_TRANSCRIPT, text="Strong technical explanation with clear trade-offs.", cumulative_text="Strong technical explanation with clear trade-offs.", is_final=True),
        ])
        rep_b = await run_stage_b_multimodal(settings=_harness_settings(), stt_provider=stt_b, tts_provider=_OkTTS(), config_mode=1)
        assert rep_b.completed_scored_rounds == 1 and rep_b.tts_audio_validated is True
        assert rep_b.actual_external_requests["tts_requests"] == 1 and rep_b.metrics.end_to_end_response_latency_ms is not None

    asyncio.run(_run())


def test_multimodal_failure_isolation_and_recovery(tmp_path: Path) -> None:
    """Test 3: Quota exhaustion, TTS failure fallback, stale question, and recovery."""
    async def _run() -> None:
        guard = VoiceExecutionGuard(_harness_settings(voice_stt_rpd_limit=1), ledger_dir=tmp_path, require_persistent_ledger=True)
        await guard.check_and_reserve_stt_session(estimated_audio_seconds=10)
        with pytest.raises(VoiceQuotaExhaustedError):
            await guard.check_and_reserve_stt_session(estimated_audio_seconds=10)
        guard.close()

        class _FailTTS:
            async def synthesize(self, text: str, *, voice_name: str = "Kore") -> Any:
                raise VoiceSynthesisError("TTS unavailable")

            async def close(self) -> None:
                return None

        stt_b = _FakeStageSTT([
            ProviderEvent(event_type=ProviderEventType.FINAL_TRANSCRIPT, text="Strong technical explanation with clear trade-offs.", cumulative_text="Strong technical explanation with clear trade-offs.", is_final=True),
        ])
        rep = await run_stage_b_multimodal(settings=_harness_settings(), stt_provider=stt_b, tts_provider=_FailTTS(), config_mode=1)
        assert rep.completed_scored_rounds == 1 and rep.tts_audio_validated is False and rep.error_category == "tts_unavailable"

        wf = build_offline_workflow_service()
        await wf.start_interview(interview_id="int_rec_11", job_description="Generative AI Developer with pgvector and Python.", target_role="GenAI Developer", total_rounds=8)
        bridge = VoiceInterviewBridge(workflow_service=wf)
        binding = await bridge.resolve_active_turn("int_rec_11")
        with pytest.raises(StaleQuestionError):
            await bridge.submit_finalized_answer(VoiceSubmissionRequest(
                interview_id="int_rec_11", question_id="q_stale", recording_id="rec_s",
                transcript="Strong technical explanation with clear trade-offs.", revision=1,
                input_mode=AnswerInputMode.VOICE_TO_TEXT, finalization_source="provider_final",
                was_manual_completion=True, submission_id=stable_voice_submission_id(interview_id="int_rec_11", question_id="q_stale", recording_id="rec_s"),
            ))
        await wf.close()

    asyncio.run(_run())
