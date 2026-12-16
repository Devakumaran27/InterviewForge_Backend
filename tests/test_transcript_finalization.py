"""Phase 13A.5 — Three essential tests for transcript accumulation and finalization."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

from google.genai import types
from pydantic import SecretStr
import pytest

from app.ai.speech.audio_buffer import BoundedAudioBuffer
from app.ai.speech.exceptions import VoicePayloadError
from app.ai.speech.finalization_controller import TranscriptFinalizationController
from app.ai.speech.gemini_stt import GeminiStreamingSTTProvider
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.ai.speech.transcript_accumulator import TranscriptAccumulator
from app.config import Settings
from scripts.verify_gemini_live_stt import build_smoke_settings, run_bounded_live_stt_smoke


class _FakeSTTProvider:
    def __init__(self) -> None:
        self.finalize_calls = 0

    async def open_session(self, *, interview_id: str, question_id: str) -> None:
        return None

    async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None:
        return None

    async def receive_events(self) -> AsyncIterator[ProviderEvent]:
        if False:  # pragma: no cover
            yield ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT)

    async def finalize_turn(self, *, was_manual: bool = False) -> str:
        self.finalize_calls += 1
        return ""

    async def close(self) -> None:
        return None


def test_transcript_accumulator_and_automatic_manual_finalization() -> None:
    """Verify incremental/cumulative/revision accumulation, VAD mapping, and finalization."""
    acc = TranscriptAccumulator(max_chars=50)
    acc.reset("rec_1")
    assert acc.apply_event(ProviderEvent(event_type=ProviderEventType.TRANSCRIPT_FRAGMENT, text="Python"), recording_id="rec_1") is True
    assert acc.apply_event(ProviderEvent(event_type=ProviderEventType.TRANSCRIPT_FRAGMENT, text="Python"), recording_id="rec_1") is False
    assert acc.apply_event(ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, cumulative_text="Python supports async"), recording_id="rec_1") is True
    assert acc.current_text == "Python supports async"
    with pytest.raises(VoicePayloadError):
        acc.apply_event(ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, cumulative_text="x" * 60), recording_id="rec_1")

    settings = Settings(_env_file=None, database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"), voice_auth_timeout_seconds=1, voice_connect_timeout_seconds=3)
    stt = GeminiStreamingSTTProvider(settings)
    ev_sos = stt._normalize_vad_signal(SimpleNamespace(voice_activity_detection_signal=SimpleNamespace(vad_signal_type=types.VadSignalType.VAD_SIGNAL_TYPE_SOS), voice_activity=None))
    ev_eos = stt._normalize_vad_signal(SimpleNamespace(voice_activity_detection_signal=SimpleNamespace(vad_signal_type=types.VadSignalType.VAD_SIGNAL_TYPE_EOS), voice_activity=None))
    assert ev_sos is not None and ev_sos.event_type == ProviderEventType.ACTIVITY_START
    assert ev_eos is not None and ev_eos.event_type == ProviderEventType.ACTIVITY_END

    buf = BoundedAudioBuffer(max_queue_items=4, max_frame_bytes=1024, max_audio_seconds=5)
    provider = _FakeSTTProvider()
    ctrl = TranscriptFinalizationController(accumulator=acc, buffer=buf, provider=provider, drain_timeout_seconds=1.0, settle_timeout_seconds=0.05)
    ctrl.observe_event(ProviderEvent(event_type=ProviderEventType.ACTIVITY_END), recording_id="rec_1")
    ctrl.observe_event(ProviderEvent(event_type=ProviderEventType.FINAL_TRANSCRIPT, cumulative_text="Python supports async programming.", is_final=True), recording_id="rec_1")
    res = asyncio.run(ctrl.finalize(was_manual=True))
    assert res.status == "finalized" and res.transcript_text == "Python supports async programming." and provider.finalize_calls == 1


def test_missing_finalization_signal_timeout_and_safe_fallback() -> None:
    """Require confirmation when provider finalization is missing and preserve smoke events."""
    acc = TranscriptAccumulator()
    acc.reset("rec_2")
    buf = BoundedAudioBuffer(max_queue_items=4, max_frame_bytes=1024, max_audio_seconds=5)
    provider = _FakeSTTProvider()
    ctrl = TranscriptFinalizationController(accumulator=acc, buffer=buf, provider=provider, drain_timeout_seconds=1.0, settle_timeout_seconds=0.03)
    ctrl.observe_event(ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, text="Partial only"), recording_id="rec_2")
    res = asyncio.run(ctrl.finalize(was_manual=True, explicit_confirmation=False))
    assert res.status == "needs_confirmation" and res.reason_code == "finalization_unavailable"

    acc_empty = TranscriptAccumulator()
    acc_empty.reset("rec_empty")
    ctrl_empty = TranscriptFinalizationController(accumulator=acc_empty, buffer=buf, provider=provider, drain_timeout_seconds=1.0, settle_timeout_seconds=0.02)
    assert asyncio.run(ctrl_empty.finalize(was_manual=False)).status == "empty_speech"

    class _HangingSession:
        async def send_realtime_input(self, **kwargs: Any) -> None:
            return None
        async def receive(self) -> AsyncIterator[Any]:
            yield SimpleNamespace(voice_activity_detection_signal=None, voice_activity=None, go_away=None, server_content=SimpleNamespace(
                interim_input_transcription=SimpleNamespace(text="Python supports asynchronous programming."), input_transcription=None, turn_complete=None, interrupted=None
            ))
            await asyncio.sleep(1.0)
    class _Ctx:
        async def __aenter__(self) -> _HangingSession:
            return _HangingSession()
        async def __aexit__(self, *args: Any) -> None:
            return None

    base = Settings(_env_file=None, database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"), gemini_api_key=SecretStr("test-gemini-placeholder-key"), voice_auth_timeout_seconds=1, voice_connect_timeout_seconds=3)
    smoke_cfg = build_smoke_settings(base, stt_rpd_limit=1)
    client = SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=lambda **_: _Ctx())))
    report = asyncio.run(run_bounded_live_stt_smoke(
        settings=smoke_cfg, cli_authorized=True,
        env={"INTERVIEWFORGE_LIVE_STT_AUTHORIZED": "1", "INTERVIEWFORGE_FREE_TIER_CONFIRMED": "1"},
        provider_factory=lambda s, g: GeminiStreamingSTTProvider(s, guard=g, client_factory=lambda _: client),
        pcm_synthesizer=lambda _: b"\x01\x00" * 160, total_timeout_seconds=0.08,
    ))
    assert report.recognition_succeeded is True and report.finalization_succeeded is False
    assert "transcript_fragment" in (report.event_types_received or []) and report.error_category == "smoke_timeout"


def test_concurrent_completion_cancellation_and_recording_isolation() -> None:
    """Prevent duplicate finalization, late-event mutation, and cross-recording leaks."""
    acc = TranscriptAccumulator()
    acc.reset("rec_a")
    with pytest.raises(VoicePayloadError):
        acc.apply_event(ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, text="wrong"), recording_id="rec_b")
    acc.apply_event(ProviderEvent(event_type=ProviderEventType.FINAL_TRANSCRIPT, cumulative_text="Confirmed answer", is_final=True), recording_id="rec_a")
    buf = BoundedAudioBuffer(max_queue_items=4, max_frame_bytes=1024, max_audio_seconds=5)
    provider = _FakeSTTProvider()
    ctrl = TranscriptFinalizationController(accumulator=acc, buffer=buf, provider=provider, drain_timeout_seconds=1.0, settle_timeout_seconds=0.05)

    async def _run_concurrent() -> tuple[Any, Any]:
        return await asyncio.gather(ctrl.finalize(was_manual=True), ctrl.finalize(was_manual=True))

    r1, r2 = asyncio.run(_run_concurrent())
    assert r1.transcript_text == "Confirmed answer" and r2.transcript_text == "Confirmed answer"
    assert provider.finalize_calls == 1
    assert acc.apply_event(ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, text="late text"), recording_id="rec_a") is False
    assert acc.current_text == "Confirmed answer"
    acc.reset("rec_b")
    assert acc.current_text == "" and acc.is_locked is False
