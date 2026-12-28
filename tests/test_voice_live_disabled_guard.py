"""Three essential tests for bridged voice-live-disabled guard and audio drain."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from app.ai.speech.provider_factory import create_stt_provider
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.schemas.core_ai import AnswerInputMode
from app.services.interview_access_service import InterviewAccessService
from app.services.voice_session_service import VoiceSessionManager
from tests.test_voice_interview_integration import _build_bridged_app, _settings


class _DrainOrderSTTProvider:
    def __init__(self, transcript: str) -> None:
        self._transcript = transcript
        self._end_signal = asyncio.Event()
        self.received_chunks = 0
        self.received_bytes = 0
        self.bytes_at_finalize: int | None = None
        self.chunks_at_finalize: int | None = None
        self.was_manual_flag: bool | None = None

    async def open_session(self, *, interview_id: str, question_id: str) -> None:
        return None

    async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None:
        self.received_chunks += 1
        self.received_bytes += len(pcm16_bytes)

    async def receive_events(self) -> AsyncIterator[ProviderEvent]:
        await self._end_signal.wait()
        yield ProviderEvent(
            event_type=ProviderEventType.FINAL_TRANSCRIPT,
            text=self._transcript,
            cumulative_text=self._transcript,
            is_final=True,
        )

    async def finalize_turn(self, *, was_manual: bool = False) -> str:
        self.bytes_at_finalize = self.received_bytes
        self.chunks_at_finalize = self.received_chunks
        self.was_manual_flag = was_manual
        self._end_signal.set()
        return self._transcript

    async def close(self) -> None:
        self._end_signal.set()


def test_bridged_voice_session_with_live_disabled_emits_voice_live_disabled_fallback() -> None:
    """Test 1: Bridged session with live voice disabled + mock STT emits fallback, not recording_ready."""
    cfg = _settings()
    iid = "int_guard_disabled_1"
    app, access, _ = _build_bridged_app(
        cfg,
        interview_id=iid,
        provider_factory=lambda: create_stt_provider(cfg, use_mock=True),
    )
    tok, _ = access.issue_session_token(iid)
    with TestClient(app) as client:
        with client.websocket_connect(f"/interviews/{iid}/voice", headers={"Authorization": f"Bearer {tok}"}) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready" and ready["live_voice_enabled"] is False
            qid = ws.receive_json()["question_id"]
            ws.send_json({
                "type": "start_recording", "question_id": qid,
                "input_mode": AnswerInputMode.VOICE_TO_TEXT.value,
                "consent_accepted": True, "require_recording_ready": True,
            })
            fb = ws.receive_json()
            assert fb["type"] == "voice_fallback"
            assert fb["reason_code"] == "voice_live_disabled"
            assert fb["degraded_to"] == "text_to_text"
            assert "Text-to-Text" in fb["message"]
            ws.send_bytes(b"\x01\x00" * 320)
            err = ws.receive_json()
            assert err["type"] == "error" and err["error_code"] == "invalid_voice_payload"


def test_bridged_voice_session_drains_all_audio_before_manual_complete() -> None:
    """Test 2: All accepted PCM16 frames drain to injected STT provider before finalize_turn."""
    cfg = _settings()
    iid = "int_guard_drain_2"
    provider = _DrainOrderSTTProvider(
        "HNSW builds a proximity graph while IVFFlat uses k-means lists with no training step for HNSW and improves latency in production."
    )
    app, access, _ = _build_bridged_app(
        cfg, interview_id=iid, provider_factory=lambda: provider
    )
    tok, _ = access.issue_session_token(iid)
    with TestClient(app) as client:
        with client.websocket_connect(f"/interviews/{iid}/voice", headers={"Authorization": f"Bearer {tok}"}) as ws:
            assert ws.receive_json()["type"] == "session_ready"
            qid = ws.receive_json()["question_id"]
            ws.send_json({
                "type": "start_recording", "question_id": qid,
                "input_mode": AnswerInputMode.VOICE_TO_TEXT.value,
                "consent_accepted": True, "require_recording_ready": True,
            })
            assert ws.receive_json()["type"] == "recording_ready"
            for _ in range(5):
                ws.send_bytes(b"\x02\x00" * 320)
                assert ws.receive_json()["type"] == "audio_ack"
            ws.send_json({"type": "manual_complete", "question_id": qid})
            seen: list[str] = []
            for _ in range(5):
                ev = ws.receive_json()
                seen.append(ev["type"])
                if ev["type"] == "interview_response":
                    break
            assert "final_transcript" in seen and "interview_response" in seen
    assert provider.chunks_at_finalize == 5
    assert provider.bytes_at_finalize == 3200
    assert provider.was_manual_flag is True


def test_unbridged_offline_voice_session_preserves_buffering() -> None:
    """Test 3: Unbridged offline voice session still buffers audio and emits manual_complete_buffered."""
    cfg = _settings()
    access = InterviewAccessService(cfg)
    manager = VoiceSessionManager(
        settings=cfg, access_service=access, emit_transcript_events=False, bridge=None
    )
    app = FastAPI()

    @app.websocket("/interviews/{interview_id}/voice")
    async def _ws(websocket: WebSocket, interview_id: str) -> None:
        await manager.run_session(websocket, interview_id)

    iid = "int_unbridged_buf_3"
    tok, _ = access.issue_session_token(iid)
    with TestClient(app) as client:
        with client.websocket_connect(f"/interviews/{iid}/voice", headers={"Authorization": f"Bearer {tok}"}) as ws:
            assert ws.receive_json()["type"] == "session_ready"
            ws.send_json({
                "type": "start_recording", "question_id": "q1",
                "input_mode": AnswerInputMode.VOICE_TO_TEXT.value,
                "consent_accepted": True, "require_recording_ready": True,
            })
            assert ws.receive_json()["type"] == "recording_ready"
            assert ws.receive_json()["reason_code"] == "voice_live_disabled"
            ws.send_bytes(b"\x03\x00" * 160)
            assert ws.receive_json()["type"] == "audio_ack"
            ws.send_json({"type": "manual_complete", "question_id": "q1"})
            closed = ws.receive_json()
            assert closed["type"] == "session_closed" and closed["reason"] == "manual_complete_buffered"
