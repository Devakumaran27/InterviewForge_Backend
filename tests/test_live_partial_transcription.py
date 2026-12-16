"""Phase 13A.6 — Three essential tests for real-time WebSocket partial transcription."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest

from app.ai.speech.exceptions import VoiceBackpressureError
from app.ai.speech.finalization_controller import FinalizationResult
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.ai.speech.transcript_publisher import TranscriptPublisher
from app.config import Settings
from app.services.interview_access_service import InterviewAccessService
from app.services.voice_session_service import VoiceSessionManager


class _StreamingMockProvider:
    def __init__(self, events: list[ProviderEvent]) -> None:
        self._events = events
        self._chunk_received = asyncio.Event()
        self.closed = False

    async def open_session(self, *, interview_id: str, question_id: str) -> None:
        self.closed = False

    async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None:
        self._chunk_received.set()

    async def receive_events(self) -> AsyncIterator[ProviderEvent]:
        await self._chunk_received.wait()
        for ev in self._events:
            yield ev

    async def finalize_turn(self, *, was_manual: bool = False) -> str:
        return ""

    async def close(self) -> None:
        self.closed = True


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


def _make_app(provider_factory: object, *, throttle: float = 0.0) -> tuple[FastAPI, InterviewAccessService, VoiceSessionManager]:
    app = FastAPI()
    cfg = _settings()
    access = InterviewAccessService(cfg)
    manager = VoiceSessionManager(
        settings=cfg, access_service=access, emit_transcript_events=True, throttle_interval_seconds=throttle
    )
    app.state.interview_workflow_service = SimpleNamespace(submit_calls=0)

    @app.websocket("/interviews/{interview_id}/voice")
    async def _ws(websocket: WebSocket, interview_id: str) -> None:
        await manager.run_session(websocket, interview_id, stt_provider=provider_factory())

    return app, access, manager


def test_concurrent_realtime_partial_transcription() -> None:
    """Emit monotonic non-final partial transcripts while continuing audio ingestion."""
    events = [
        ProviderEvent(event_type=ProviderEventType.TRANSCRIPT_FRAGMENT, text="very", sequence=1),
        ProviderEvent(event_type=ProviderEventType.TRANSCRIPT_FRAGMENT, text="very", sequence=2),
        ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, cumulative_text="very very fast"),
        ProviderEvent(event_type=ProviderEventType.FINAL_TRANSCRIPT, cumulative_text="very very fast", is_final=True),
    ]
    app, access, manager = _make_app(lambda: _StreamingMockProvider(events), throttle=0.0)
    tok, _ = access.issue_session_token("int_live_01")
    received: list[dict[str, object]] = []
    with TestClient(app) as client:
        with client.websocket_connect("/interviews/int_live_01/voice", headers={"Authorization": f"Bearer {tok}"}) as ws:
            assert ws.receive_json()["type"] == "session_ready"
            ws.send_json({"type": "start_recording", "question_id": "q1", "input_mode": "voice_to_text", "consent_accepted": True})
            ws.send_bytes(b"\x01\x00" * 40)
            ws.send_bytes(b"\x02\x00" * 40)
            ws.send_json({"type": "manual_complete", "question_id": "q1"})
            while True:
                msg = ws.receive_json()
                received.append(msg)
                if msg["type"] == "session_closed":
                    break
    partials = [m for m in received if m["type"] == "partial_transcript"]
    finals = [m for m in received if m["type"] == "final_transcript"]
    assert len(partials) >= 2 and all(p["is_final"] is False for p in partials)
    assert any(p["transcript"] == "very very" for p in partials)
    assert [p["revision"] for p in partials] == sorted(p["revision"] for p in partials)
    assert len(finals) == 1 and finals[0]["transcript"] == "very very fast" and finals[0]["is_final"] is True
    assert manager.active_session_count == 0 and app.state.interview_workflow_service.submit_calls == 0


def test_transcript_throttling_coalescing_and_critical_preservation() -> None:
    """Verify partial coalescing under throttling and critical delivery/backpressure."""
    async def _run() -> None:
        q: asyncio.Queue[dict[str, object] | None] = asyncio.Queue(maxsize=2)
        pub = TranscriptPublisher(
            interview_id="int_t1", recording_id="rec_t1", outbound_queue=q,
            throttle_interval_seconds=0.05, critical_put_timeout_seconds=0.05,
        )
        await pub.publish_partial(transcript="one", revision=1)
        await pub.publish_partial(transcript="one two", revision=2)
        await pub.publish_partial(transcript="one two three", revision=3)
        await asyncio.sleep(0.08)
        items: list[dict[str, object]] = []
        while not q.empty():
            item = q.get_nowait()
            if item is not None:
                items.append(item)
            q.task_done()
        assert len(items) == 2 and items[0]["transcript"] == "one" and items[1]["transcript"] == "one two three"
        await pub.publish_final(FinalizationResult(status="finalized", transcript_text="one two three", was_manual_completion=True))
        final_item = q.get_nowait()
        assert final_item is not None and final_item["type"] == "final_transcript"

        q_full: asyncio.Queue[dict[str, object] | None] = asyncio.Queue(maxsize=1)
        q_full.put_nowait({"type": "blocker"})
        pub2 = TranscriptPublisher(
            interview_id="int_t2", recording_id="rec_t2", outbound_queue=q_full,
            throttle_interval_seconds=0.0, critical_put_timeout_seconds=0.03,
        )
        await pub2.publish_partial(transcript="ignored when full", revision=1)
        with pytest.raises(VoiceBackpressureError):
            await pub2.publish_final(FinalizationResult(status="finalized", transcript_text="blocked"))
        await pub.close()
        await pub2.close()

    asyncio.run(_run())


def test_finalization_confirmation_required_and_recording_isolation() -> None:
    """Emit confirmation_required when unconfirmed and isolate recordings across turns."""
    p_unconfirmed = _StreamingMockProvider([
        ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, cumulative_text="unconfirmed text")
    ])
    p_confirmed = _StreamingMockProvider([
        ProviderEvent(event_type=ProviderEventType.FINAL_TRANSCRIPT, cumulative_text="confirmed text", is_final=True)
    ])
    providers = iter([p_unconfirmed, p_confirmed])
    app, access, manager = _make_app(lambda: next(providers), throttle=0.0)
    tok1, _ = access.issue_session_token("int_iso_01")
    tok2, _ = access.issue_session_token("int_iso_02")

    def _run_turn(client: TestClient, iid: str, tok: str) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        with client.websocket_connect(f"/interviews/{iid}/voice", headers={"Authorization": f"Bearer {tok}"}) as ws:
            assert ws.receive_json()["type"] == "session_ready"
            ws.send_json({"type": "start_recording", "question_id": "q1", "input_mode": "voice_to_text", "consent_accepted": True})
            ws.send_bytes(b"\x01\x00" * 40)
            ws.send_json({"type": "manual_complete", "question_id": "q1"})
            while True:
                msg = ws.receive_json()
                out.append(msg)
                if msg["type"] == "session_closed":
                    break
        return out

    with TestClient(app) as client:
        msgs1 = _run_turn(client, "int_iso_01", tok1)
        msgs2 = _run_turn(client, "int_iso_02", tok2)
    confs = [m for m in msgs1 if m["type"] == "transcript_confirmation_required"]
    assert len(confs) == 1 and confs[0]["is_final"] is False and confs[0]["finalization_source"] == "provider_unconfirmed"
    assert not any(m["type"] == "final_transcript" for m in msgs1)
    finals = [m for m in msgs2 if m["type"] == "final_transcript"]
    assert len(finals) == 1 and finals[0]["recording_id"] != confs[0]["recording_id"]
    assert manager.active_session_count == 0 and app.state.interview_workflow_service.submit_calls == 0
