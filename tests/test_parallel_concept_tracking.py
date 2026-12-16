"""Phase 13A.7 — Three essential tests for parallel preliminary concept tracking."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest

from app.ai.speech.concept_tracker import PreliminaryConceptTracker, TrustedConceptContext
from app.ai.speech.concept_tracking_worker import ConceptTrackingWorker
from app.ai.speech.exceptions import VoicePayloadError
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.config import Settings
from app.schemas.core_ai import ExpectedConceptSpec
from app.services.interview_access_service import InterviewAccessService
from app.services.voice_session_service import VoiceSessionManager


def _trusted_context(interview_id: str = "int_c1", question_id: str = "q1") -> TrustedConceptContext:
    return TrustedConceptContext(
        interview_id=interview_id,
        question_id=question_id,
        expected_concepts=(
            ExpectedConceptSpec(concept_id="c_java", concept_name="Java"),
            ExpectedConceptSpec(concept_id="c_pool", concept_name="connection pooling"),
            ExpectedConceptSpec(concept_id="c_async", concept_name="asynchronous I/O"),
        ),
        aliases={"c_async": ("async io", "asyncio")},
    )


def test_deterministic_concept_tracking_and_revision_correction() -> None:
    """Verify boundary matching, aliases, Unicode/punctuation, repeated words, and revisions."""
    tracker = PreliminaryConceptTracker(_trusted_context())
    obs1 = tracker.evaluate_snapshot(
        recording_id="rec_1",
        question_id="q1",
        transcript="JavaScript is very very fast with async io, plus CONNECTION POOLING!",
        revision=1,
    )
    ids1 = {o.concept_id for o in obs1}
    assert "c_java" not in ids1  # Java must NOT match JavaScript
    assert ids1 == {"c_pool", "c_async"}
    assert all(o.mentioned is True and not hasattr(o, "score") for o in obs1)

    # Revision removes "connection pooling" and adds "Java"
    obs2 = tracker.evaluate_snapshot(
        recording_id="rec_1",
        question_id="q1",
        transcript="Java\u00a0uses asyncio cleanly.",
        revision=2,
    )
    assert {o.concept_id for o in obs2} == {"c_java", "c_async"}


def test_concurrent_concept_worker_coalescing_and_failure_isolation() -> None:
    """Verify mailbox coalescing, non-blocking audio, and worker failure isolation."""
    tracker = PreliminaryConceptTracker(_trusted_context())
    worker = ConceptTrackingWorker(tracker, process_delay_seconds=0.05)

    async def _run_coalesce() -> None:
        worker.start()
        worker.submit_revision(recording_id="rec_1", question_id="q1", transcript="Java", revision=1)
        worker.submit_revision(recording_id="rec_1", question_id="q1", transcript="Java and asyncio", revision=2)
        worker.submit_revision(recording_id="rec_1", question_id="q1", transcript="connection pooling", revision=3)
        await worker.wait_idle(timeout=1.0)
        assert worker.processed_count <= 2
        assert {o.concept_id for o in worker.latest_observations} == {"c_pool"}
        await worker.stop(freeze=False)

    asyncio.run(_run_coalesce())

    class _FailingTracker(PreliminaryConceptTracker):
        def evaluate_snapshot(self, **kwargs: object) -> list[object]:  # type: ignore[override]
            raise RuntimeError("simulated nlp failure")

    async def _run_isolated() -> None:
        bad_worker = ConceptTrackingWorker(_FailingTracker(_trusted_context()))
        bad_worker.start()
        bad_worker.submit_revision(recording_id="rec_1", question_id="q1", transcript="Java", revision=1)
        await bad_worker.wait_idle(timeout=1.0)
        assert bad_worker.error_count == 1 and bad_worker.diagnostic_code == "concept_worker_error"
        await bad_worker.stop(freeze=False)

    asyncio.run(_run_isolated())


def test_concept_security_context_rejection_isolation_and_cleanup() -> None:
    """Reject client concept payloads, hide concepts from WS, and isolate recordings."""
    tracker = PreliminaryConceptTracker(_trusted_context())
    tracker.evaluate_snapshot(recording_id="rec_1", question_id="q1", transcript="Java", revision=1)
    assert tracker.evaluate_snapshot(recording_id="rec_1", question_id="q1", transcript="connection pooling", revision=1) == tracker.latest_observations
    with pytest.raises(VoicePayloadError):
        tracker.evaluate_snapshot(recording_id="rec_2", question_id="q1", transcript="Java", revision=2)

    class _MockSTT:
        async def open_session(self, *, interview_id: str, question_id: str) -> None:
            return None
        async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None:
            return None
        async def receive_events(self) -> AsyncIterator[ProviderEvent]:
            yield ProviderEvent(event_type=ProviderEventType.FINAL_TRANSCRIPT, cumulative_text="Java and connection pooling", is_final=True)
        async def finalize_turn(self, *, was_manual: bool = False) -> str:
            return ""
        async def close(self) -> None:
            return None

    cfg = Settings(
        _env_file=None, database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        interview_api_key=SecretStr("test-hm-key-123456"), interview_token_secret=SecretStr("test-token-secret-123456"),
        voice_auth_timeout_seconds=1, voice_connect_timeout_seconds=3, voice_idle_timeout_seconds=10,
    )
    app = FastAPI()
    access = InterviewAccessService(cfg)
    manager = VoiceSessionManager(settings=cfg, access_service=access, emit_transcript_events=True, throttle_interval_seconds=0.0)
    app.state.interview_workflow_service = SimpleNamespace(submit_calls=0)

    @app.websocket("/interviews/{interview_id}/voice")
    async def _ws(websocket: WebSocket, interview_id: str) -> None:
        await manager.run_session(websocket, interview_id, stt_provider=_MockSTT(), concept_context=_trusted_context(interview_id, "q1"))

    tok, _ = access.issue_session_token("int_c1")
    frames: list[dict[str, object]] = []
    with TestClient(app) as client:
        with client.websocket_connect("/interviews/int_c1/voice", headers={"Authorization": f"Bearer {tok}"}) as ws:
            assert ws.receive_json()["type"] == "session_ready"
            ws.send_json({"type": "start_recording", "question_id": "q1", "input_mode": "voice_to_text", "consent_accepted": True, "expected_concepts": ["cheat"]})
            assert ws.receive_json()["error_code"] == "invalid_voice_payload"
            ws.send_json({"type": "start_recording", "question_id": "q1", "input_mode": "voice_to_text", "consent_accepted": True})
            ws.send_bytes(b"\x01\x00" * 40)
            ws.send_json({"type": "manual_complete", "question_id": "q1"})
            while True:
                msg = ws.receive_json()
                frames.append(msg)
                if msg["type"] == "session_closed":
                    break
    for f in frames:
        assert "c_java" not in str(f) and "c_pool" not in str(f) and "evidence_span" not in str(f)
    assert manager.active_session_count == 0 and app.state.interview_workflow_service.submit_calls == 0
