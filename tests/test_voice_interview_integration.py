"""Phase 13A.9 — Three essential tests for LangGraph multimodal voice integration."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.ai.speech.exceptions import VoiceSynthesisError
from app.ai.speech.providers import MockTTSProvider
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.api.tunnel_gateway import create_restricted_n8n_gateway
from app.config import Settings
from app.schemas.core_ai import AnswerInputMode, UnifiedCandidateAnswer
from app.services.interview_access_service import InterviewAccessService
from app.services.voice_interview_bridge import VoiceInterviewBridge
from app.services.voice_session_service import VoiceSessionManager
from app.services.voice_synthesis_service import VoiceSynthesisService
from scripts.demo_interview_workflow import build_offline_workflow_service
import asyncio


class _TurnSTTProvider:
    def __init__(self, events: list[ProviderEvent]) -> None:
        self._events = events
        self._ready = asyncio.Event()

    async def open_session(self, *, interview_id: str, question_id: str) -> None:
        return None

    async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None:
        self._ready.set()

    async def receive_events(self) -> AsyncIterator[ProviderEvent]:
        await self._ready.wait()
        for ev in self._events:
            yield ev

    async def finalize_turn(self, *, was_manual: bool = False) -> str:
        return ""

    async def close(self) -> None:
        return None


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        interview_api_key=SecretStr("test-hm-key-123456"),
        interview_token_secret=SecretStr("test-token-secret-123456"),
        voice_auth_timeout_seconds=1,
        voice_connect_timeout_seconds=3,
        voice_idle_timeout_seconds=10,
    )


_JD = "Looking for a Generative AI Developer with pgvector and Python experience."


def _build_bridged_app(
    cfg: Settings,
    *,
    interview_id: str,
    provider_factory: Any,
    tts_provider: Any | None = None,
    run_text_round_one: bool = False,
) -> tuple[FastAPI, InterviewAccessService, dict[str, Any]]:
    access = InterviewAccessService(cfg)
    holder: dict[str, Any] = {}

    @asynccontextmanager
    async def _lifespan(app_inst: FastAPI) -> AsyncIterator[None]:
        wf = build_offline_workflow_service()
        synth = VoiceSynthesisService(settings=cfg, tts_provider=tts_provider) if tts_provider else None
        bridge = VoiceInterviewBridge(workflow_service=wf, synthesis_service=synth)
        manager = VoiceSessionManager(
            settings=cfg, access_service=access, emit_transcript_events=True,
            throttle_interval_seconds=0.0, bridge=bridge,
        )
        snap0 = await wf.start_interview(interview_id=interview_id, job_description=_JD, total_rounds=8)
        if run_text_round_one:
            q1 = snap0["prompt"]["candidate_question"]["question_id"]
            await wf.submit_answer(
                interview_id=interview_id,
                answer=UnifiedCandidateAnswer(
                    session_id=interview_id, question_id=q1, input_mode=AnswerInputMode.TEXT,
                    final_transcript_text="Strong technical explanation with clear trade-offs.", is_finalized=True,
                ),
            )
        holder["wf"] = wf
        holder["manager"] = manager
        try:
            yield
        finally:
            holder["final_state"] = await wf.get_state(interview_id)
            if synth is not None:
                await synth.close()
            await wf.close()

    app = FastAPI(lifespan=_lifespan)

    @app.websocket("/interviews/{iid}/voice")
    async def _ws(websocket: WebSocket, iid: str) -> None:
        await holder["manager"].run_session(websocket, iid, stt_provider_factory=provider_factory)

    return app, access, holder


def test_multimodal_interview_integration_eight_rounds() -> None:
    """Complete 8+ scored rounds mixing text_to_text, voice_to_text, and voice_to_voice."""
    cfg = _settings()
    iid = "int_mm_01"
    turns = iter([
        _TurnSTTProvider([ProviderEvent(
            event_type=ProviderEventType.FINAL_TRANSCRIPT,
            cumulative_text="Strong technical explanation with clear trade-offs." if i % 2 == 1 else "Partial explanation of the core idea.",
            is_final=True,
        )]) for i in range(7)
    ])
    app, access, holder = _build_bridged_app(
        cfg, interview_id=iid, provider_factory=lambda: next(turns), tts_provider=MockTTSProvider(), run_text_round_one=True
    )
    tok, _ = access.issue_session_token(iid)
    responses: list[dict[str, Any]] = []
    audio_events: list[dict[str, Any]] = []
    with TestClient(app) as client:
        with client.websocket_connect(f"/interviews/{iid}/voice", headers={"Authorization": f"Bearer {tok}"}) as ws:
            assert ws.receive_json()["type"] == "session_ready"
            qid = ws.receive_json()["question_id"]
            for idx in range(7):
                mode = "voice_to_voice" if idx % 2 == 0 else "voice_to_text"
                ws.send_json({"type": "start_recording", "question_id": qid, "input_mode": mode, "consent_accepted": True})
                ws.send_bytes(b"\x01\x00" * 40)
                ws.send_json({"type": "manual_complete", "question_id": qid})
                while True:
                    msg = ws.receive_json()
                    assert msg["type"] != "error", f"Unexpected error at idx={idx}: {msg}"
                    if msg["type"] == "audio_response":
                        audio_events.append(msg)
                    if msg["type"] == "interview_response":
                        responses.append(msg)
                        qid = msg["question_id"] or qid
                        if mode == "voice_to_text" and not msg["is_completed"]:
                            break
                    if msg["type"] == "audio_response" and len(responses) == idx + 1 and not responses[-1]["is_completed"]:
                        break
                    if msg["type"] == "session_closed":
                        break
    assert len(responses) == 7 and responses[-1]["is_completed"] is True and responses[-1]["completed_scored_rounds"] == 8
    assert len(audio_events) >= 1 and holder["manager"].active_session_count == 0
    assert holder["final_state"]["final_report"]["valid_scored_rounds"] == 8


def test_voice_idempotency_finalization_and_recovery() -> None:
    """Verify confirmation gating, stale confirmation rejection, idempotency, and TTS fallback."""
    cfg = _settings()
    iid = "int_idem_01"

    class _FailingTTS:
        async def synthesize(self, text: str, *, voice_name: str = "Kore") -> Any:
            raise VoiceSynthesisError("TTS down")
        async def health_check(self) -> bool:
            return False
        async def close(self) -> None:
            return None

    p_unconfirmed = _TurnSTTProvider([ProviderEvent(
        event_type=ProviderEventType.PARTIAL_TRANSCRIPT,
        cumulative_text="Strong technical explanation with clear trade-offs.",
    )])
    app, access, holder = _build_bridged_app(
        cfg, interview_id=iid, provider_factory=lambda: p_unconfirmed, tts_provider=_FailingTTS()
    )
    tok, _ = access.issue_session_token(iid)
    with TestClient(app) as client:
        with client.websocket_connect(f"/interviews/{iid}/voice", headers={"Authorization": f"Bearer {tok}"}) as ws:
            assert ws.receive_json()["type"] == "session_ready"
            qid = ws.receive_json()["question_id"]
            ws.send_json({"type": "start_recording", "question_id": qid, "input_mode": "voice_to_voice", "consent_accepted": True})
            assert ws.receive_json()["type"] == "voice_fallback"
            ws.send_bytes(b"\x01\x00" * 40)
            ws.send_json({"type": "manual_complete", "question_id": qid})
            conf_req = None
            while True:
                m = ws.receive_json()
                if m["type"] == "transcript_confirmation_required":
                    conf_req = m
                    break
            assert conf_req is not None
            ws.send_json({"type": "confirm_transcript", "interview_id": iid, "recording_id": "rec_wrong", "question_id": qid, "revision": 1})
            assert ws.receive_json()["error_code"] == "stale_confirmation"
            ws.send_json({"type": "confirm_transcript", "interview_id": iid, "recording_id": conf_req["recording_id"], "question_id": qid, "revision": conf_req["revision"]})
            got_resp = False
            got_fb = False
            while not (got_resp and got_fb):
                m = ws.receive_json()
                if m["type"] == "interview_response":
                    got_resp = True
                    assert m["completed_scored_rounds"] == 1
                if m["type"] == "voice_fallback":
                    got_fb = True
            ws.send_json({"type": "confirm_transcript", "interview_id": iid, "recording_id": conf_req["recording_id"], "question_id": qid, "revision": conf_req["revision"]})
            assert ws.receive_json()["error_code"] == "stale_confirmation"
    assert holder["final_state"]["current_round"] == 1 and holder["manager"].active_session_count == 0


def test_voice_security_isolation_and_failure_handling() -> None:
    """Verify security boundaries, stale question rejection, cancellation, and cleanup."""
    cfg = _settings()
    iid = "int_sec_01"
    app, access, holder = _build_bridged_app(cfg, interview_id=iid, provider_factory=lambda: _TurnSTTProvider([]))
    tok, _ = access.issue_session_token(iid)
    with TestClient(app) as client:
        with client.websocket_connect(f"/interviews/{iid}/voice", headers={"Authorization": f"Bearer {tok}"}) as ws:
            assert ws.receive_json()["type"] == "session_ready"
            cur = ws.receive_json()
            assert "expected_concepts" not in str(cur)
            ws.send_json({"type": "start_recording", "question_id": "stale_q", "input_mode": "voice_to_text", "consent_accepted": True})
            assert ws.receive_json()["error_code"] == "stale_question_id"
            ws.send_json({"type": "start_recording", "question_id": cur["question_id"], "input_mode": "voice_to_text", "consent_accepted": True})
            ws.send_bytes(b"\x01\x00" * 20)
            ws.send_json({"type": "stop_recording", "question_id": cur["question_id"]})
            assert ws.receive_json()["type"] == "audio_ack"
    assert holder["manager"].active_session_count == 0 and holder["final_state"]["current_round"] == 0
    with TestClient(create_restricted_n8n_gateway(app)) as gw:
        assert gw.get(f"/interviews/{iid}/voice").status_code == 403
