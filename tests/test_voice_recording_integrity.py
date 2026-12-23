"""Phase 13B.6.3 — Three essential tests for bounded callbacks and premature evaluation prevention."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any

from app.ai.speech.audio_buffer import BoundedAudioBuffer
from app.ai.speech.providers import MockStreamingSTTProvider
from app.config import Settings
from app.schemas.core_ai import AnswerInputMode
from app.schemas.voice import ClientConfirmTranscriptEvent, ClientManualCompleteEvent, ClientStopRecordingEvent
from app.services.interview_access_service import InterviewAccessService
from app.services.voice_session_service import PendingTranscriptConfirmation, VoiceSessionManager, VoiceSessionState
from scripts import manual_voice_acceptance as mva


def test_bounded_callback_scheduling_overflow_and_permit_release() -> None:
    """Test 1: PortAudio callback bounds pending scheduling, detects overflow once, and releases permits."""
    async def _run() -> None:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=4)
        sem = threading.BoundedSemaphore(2)
        ov = asyncio.Event()
        st = mva.HarnessSessionState(question_id="q_1")
        cb = mva._make_audio_callback(loop, q, sem, ov, st)

        cb(b"\x01\x00", 1, None, None)
        cb(b"\x02\x00", 1, None, None)
        cb(b"\x03\x00", 1, None, None)  # 3rd call exceeds BoundedSemaphore(2)
        cb(b"\x04\x00", 1, None, None)  # Ignored after overflow_notified
        await asyncio.sleep(0.02)

        assert ov.is_set() and st.recording_failed is True
        assert q.qsize() == 2
        assert sem.acquire(blocking=False) and sem.acquire(blocking=False)
        sem.release()
        sem.release()

    asyncio.run(_run())


def test_provider_final_before_stop_recording_prevents_evaluation() -> None:
    """Test 2: ClientStopRecordingEvent cancels turn even if provider_final arrived; blocks confirmation."""
    submitted: list[Any] = []
    ws_sent: list[dict[str, Any]] = []
    settings = Settings(_env_file=None, database_url="postgresql://user:pass@localhost:5432/db", gemini_api_key="test-key", interview_api_key="hm", interview_token_secret="sec")
    access = InterviewAccessService(settings)
    mgr = VoiceSessionManager(settings=settings, access_service=access, bridge=SimpleNamespace(submit_finalized_answer=lambda req: submitted.append(req)))  # type: ignore[arg-type]

    class _FakeWS:
        async def send_json(self, payload: dict[str, Any]) -> None:
            ws_sent.append(payload)

    class _FakePipeline:
        accumulator = SimpleNamespace(recording_id="rec_1", revision=2)
        async def stop_and_cancel(self) -> None:
            return None
        async def close(self) -> None:
            return None

    state = VoiceSessionState(
        interview_id="int_1", token=access.issue_session_token("int_1")[0], buffer=BoundedAudioBuffer(max_queue_items=32, max_frame_bytes=65536, max_audio_seconds=180),
        stt_provider=MockStreamingSTTProvider(), pipeline=_FakePipeline(),  # type: ignore[arg-type]
        recording=True, active_question_id="q_1", input_mode=AnswerInputMode.VOICE_TO_TEXT,
        pending_confirmation=PendingTranscriptConfirmation("int_1", "rec_1", "q_1", 2, "partial", AnswerInputMode.VOICE_TO_TEXT),
    )

    async def _run() -> None:
        ws = _FakeWS()
        await mgr._stop_recording(ws, state, ClientStopRecordingEvent(question_id="q_1"))  # type: ignore[arg-type]
        assert state.recording_cancelled is True and state.pending_confirmation is None
        await mgr._confirm_transcript(ws, state, ClientConfirmTranscriptEvent(interview_id="int_1", recording_id="rec_1", question_id="q_1", revision=2, transcript="hi"))  # type: ignore[arg-type]

    asyncio.run(_run())
    assert submitted == []
    assert any(m.get("type") == "error" for m in ws_sent)


def test_successful_completion_integrity_and_exact_once_evaluation() -> None:
    """Test 3: ClientManualCompleteEvent with finalized transcript submits exactly once."""
    submitted: list[Any] = []
    ws_sent: list[dict[str, Any]] = []
    settings = Settings(_env_file=None, database_url="postgresql://user:pass@localhost:5432/db", gemini_api_key="test-key", interview_api_key="hm", interview_token_secret="sec")

    async def _submit(req: Any) -> Any:
        submitted.append(req)
        return SimpleNamespace(
            accepted_event=SimpleNamespace(model_dump=lambda: {"type": "submission_accepted"}),
            response_event=SimpleNamespace(is_completed=False, model_dump=lambda: {"type": "interview_response"}),
            completed_event=None,
            approved_tts_response=None,
        )

    access = InterviewAccessService(settings)
    mgr = VoiceSessionManager(
        settings=settings,
        access_service=access,
        bridge=SimpleNamespace(submit_finalized_answer=_submit, synthesize_if_enabled=lambda _r: asyncio.sleep(0, result=None)),  # type: ignore[arg-type]
    )

    class _FakeWS:
        async def send_json(self, payload: dict[str, Any]) -> None:
            ws_sent.append(payload)

    class _FakePipeline:
        accumulator = SimpleNamespace(recording_id="rec_ok", revision=1)
        async def manual_complete(self) -> Any:
            return SimpleNamespace(status="finalized", transcript_text="RAG retrieves grounded context.")
        async def flush_outbound(self) -> None:
            return None
        async def close(self) -> None:
            return None

    state = VoiceSessionState(
        interview_id="int_1", token=access.issue_session_token("int_1")[0], buffer=BoundedAudioBuffer(max_queue_items=32, max_frame_bytes=65536, max_audio_seconds=180),
        stt_provider=MockStreamingSTTProvider(), pipeline=_FakePipeline(),  # type: ignore[arg-type]
        recording=True, active_question_id="q_1", input_mode=AnswerInputMode.VOICE_TO_TEXT,
    )

    async def _run() -> None:
        ws = _FakeWS()
        await mgr._stop_recording(ws, state, ClientManualCompleteEvent(question_id="q_1"))  # type: ignore[arg-type]
        await mgr._stop_recording(ws, state, ClientManualCompleteEvent(question_id="q_1"))  # type: ignore[arg-type]

    asyncio.run(_run())
    assert len(submitted) == 1
    assert submitted[0].transcript == "RAG retrieves grounded context."
    assert any(m.get("type") == "interview_response" for m in ws_sent)
