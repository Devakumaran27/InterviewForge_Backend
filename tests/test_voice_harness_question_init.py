"""Phase 13B.6.6 — Three essential regression tests for CLI --question-id and Voice-to-Voice lifecycle."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from app.schemas.voice import (
    ServerAudioResponseEvent,
    ServerConceptProgressEvent,
    ServerCurrentQuestionEvent,
    ServerInterviewResponseEvent,
    ServerPartialTranscriptEvent,
    ServerSubmissionAcceptedEvent,
    ServerTranscriptConfirmationRequiredEvent,
)
from scripts import manual_voice_acceptance as mva

_WAV_INIT = b"RIFF\x24\x00\x00\x00WAVEfmt_INIT"
_WAV_POST = b"RIFF\x24\x00\x00\x00WAVEfmt_POST"
_TS = "2026-12-20T16:40:00+00:00"


def _setup_mock_session(
    monkeypatch: pytest.MonkeyPatch,
    inbound: list[dict[str, Any]],
    sent: list[dict[str, Any]],
    timeline: list[str],
) -> None:
    queue = list(inbound)

    class _FakeWS:
        async def send(self, raw: str) -> None:
            sent.append(json.loads(raw))

        async def recv(self) -> str:
            while not queue:
                await asyncio.sleep(0.01)
            return json.dumps(queue.pop(0))

    @asynccontextmanager
    async def _connect(*_args: Any, **_kwargs: Any):
        yield _FakeWS()

    class _FakeInputStream:
        def __init__(self, **kwargs: Any) -> None:
            self._cb = kwargs.get("callback")

        def __enter__(self) -> _FakeInputStream:
            timeline.append("mic_open")
            if self._cb is not None:
                self._cb(b"\x02\x00" * 160, 160, None, None)
            return self

        def __exit__(self, *_args: Any) -> None:
            timeline.append("mic_close")

    async def _fake_play(wav_bytes: bytes, **_kw: Any) -> str:
        timeline.append(f"play:{'init' if wav_bytes == _WAV_INIT else 'post'}")
        return "mme"

    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=_connect))
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawInputStream=_FakeInputStream))
    monkeypatch.setattr(mva, "play_wav_async", _fake_play)
    monkeypatch.setattr("builtins.input", lambda *_args: "")


def _contract_audio_event(response_id: str, wav: bytes, recording_id: str | None = None, seq: int = 0) -> dict[str, Any]:
    return ServerAudioResponseEvent(
        interview_id="int_1", recording_id=recording_id, response_id=response_id,
        event_id=f"evt_{seq}", sequence_number=seq, audio_content=base64.b64encode(wav).decode("ascii"),
        sample_rate_hz=24000, channels=1, sample_width_bytes=2, duration_ms=1000,
        audio_size_bytes=len(wav), timestamp=_TS,
    ).model_dump()


def test_explicit_question_id_receives_current_question_and_initializes_response_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 1: Passing --question-id still awaits current_question and initializes initial_response_id."""
    sent, timeline = [], []
    events = [
        ServerCurrentQuestionEvent(
            interview_id="int_1", question_id="q_cp_8f72da4a5ae4",
            question_text="What does isinstance(True, int) return?", difficulty="medium",
            round_number=2, response_id="resp_init_q2", timestamp=_TS,
        ).model_dump(),
        _contract_audio_event("resp_init_q2", _WAV_INIT, recording_id=None, seq=0),
        ServerTranscriptConfirmationRequiredEvent(
            interview_id="int_1", recording_id="rec_2", event_id="evt_tc",
            sequence_number=1, transcript="It returns True because bool subclasses int.",
            revision=1, timestamp=_TS,
        ).model_dump(),
        ServerInterviewResponseEvent(
            interview_id="int_1", question_id="q_3", submission_id="vsub_2",
            response_id="resp_eval_2", interview_status="in_progress",
            candidate_safe_feedback="Correct.", adaptive_decision_explanation="Advancing.",
            next_question_text="Explain MRO.", difficulty="medium", round_number=3,
            completed_scored_rounds=2, planned_rounds=8, timestamp=_TS,
        ).model_dump(),
        _contract_audio_event("resp_eval_2", _WAV_POST, recording_id="rec_2", seq=1),
    ]
    _setup_mock_session(monkeypatch, events, sent, timeline)

    state = asyncio.run(
        mva.run_voice_ws_session(
            ws_url="ws://local/test", token="tok", interview_id="int_1",
            input_mode="voice_to_voice", consent_accepted=True,
            question_id="q_cp_8f72da4a5ae4", output_device=3,
        )
    )
    assert state.question_received is True and state.initial_response_id == "resp_init_q2"
    assert timeline.index("play:init") < timeline.index("mic_open") < timeline.index("mic_close") < timeline.index("play:post")
    assert state.phase == mva.TurnPhase.COMPLETED and state.evaluation_received is True


def test_full_mocked_voice_to_voice_ws_lifecycle_with_actual_server_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 2: Full run_voice_ws_session without --question-id using actual server schemas."""
    sent, timeline = [], []
    events = [
        ServerCurrentQuestionEvent(
            interview_id="int_1", question_id="q_2", question_text="Explain GIL.",
            difficulty="medium", round_number=2, response_id="resp_q2", timestamp=_TS,
        ).model_dump(),
        _contract_audio_event("resp_q2", _WAV_INIT, recording_id=None, seq=0),
        ServerPartialTranscriptEvent(
            interview_id="int_1", recording_id="rec_2", event_id="evt_p1",
            sequence_number=0, transcript="GIL serializes", revision=1, timestamp=_TS,
        ).model_dump(),
        ServerConceptProgressEvent(
            interview_id="int_1", recording_id="rec_2", question_id="q_2",
            status="tracking_active", revision=1, timestamp=_TS,
        ).model_dump(),
        ServerTranscriptConfirmationRequiredEvent(
            interview_id="int_1", recording_id="rec_2", event_id="evt_tc",
            sequence_number=2, transcript="GIL serializes Python bytecode execution.",
            revision=2, timestamp=_TS,
        ).model_dump(),
        ServerSubmissionAcceptedEvent(
            interview_id="int_1", recording_id="rec_2", question_id="q_2",
            submission_id="vsub_2", consumed_scored_round=True,
            completed_scored_rounds=2, timestamp=_TS,
        ).model_dump(),
        ServerInterviewResponseEvent(
            interview_id="int_1", question_id="q_3", submission_id="vsub_2",
            response_id="resp_eval_2", interview_status="in_progress",
            candidate_safe_feedback="Strong explanation.", adaptive_decision_explanation="Next topic.",
            next_question_text="Explain async await.", difficulty="hard", round_number=3,
            completed_scored_rounds=2, planned_rounds=8, timestamp=_TS,
        ).model_dump(),
        _contract_audio_event("resp_eval_2", _WAV_POST, recording_id="rec_2", seq=1),
    ]
    _setup_mock_session(monkeypatch, events, sent, timeline)

    state = asyncio.run(
        mva.run_voice_ws_session(
            ws_url="ws://local/test", token="tok", interview_id="int_1",
            input_mode="voice_to_voice", consent_accepted=True, output_device=3,
        )
    )
    assert state.phase == mva.TurnPhase.COMPLETED
    assert state.completed_scored_rounds == 2 and state.next_question_text == "Explain async await."
    assert [m["type"] for m in sent].count("confirm_transcript") == 1
    assert timeline == ["play:init", "mic_open", "mic_close", "play:post"]


def test_mismatched_question_id_unmatched_audio_id_and_missing_eval_fail_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 3: Mismatched question ID, unmatched audio ID, and missing eval never mark completed."""
    sent1, timeline1 = [], []
    mismatch_events = [
        ServerCurrentQuestionEvent(
            interview_id="int_1", question_id="q_other", question_text="Other?",
            difficulty="easy", round_number=1, response_id="resp_other", timestamp=_TS,
        ).model_dump(),
    ]
    _setup_mock_session(monkeypatch, mismatch_events, sent1, timeline1)
    with pytest.raises(RuntimeError, match="Question mismatch"):
        asyncio.run(
            mva.run_voice_ws_session(
                ws_url="ws://local/test", token="tok", interview_id="int_1",
                input_mode="voice_to_voice", consent_accepted=True, question_id="q_expected",
            )
        )
    assert not any(m["type"] == "start_recording" for m in sent1)
    assert "mic_open" not in timeline1

    sent2, timeline2 = [], []
    missing_eval_events = [
        ServerCurrentQuestionEvent(
            interview_id="int_1", question_id="q_2", question_text="Explain GIL.",
            difficulty="medium", round_number=2, response_id="resp_q2", timestamp=_TS,
        ).model_dump(),
        _contract_audio_event("resp_q2", _WAV_INIT, recording_id=None, seq=0),
        _contract_audio_event("resp_wrong_id", _WAV_POST, recording_id="rec_2", seq=1),
    ]
    _setup_mock_session(monkeypatch, missing_eval_events, sent2, timeline2)
    bad_state = asyncio.run(
        mva.run_voice_ws_session(
            ws_url="ws://local/test", token="tok", interview_id="int_1",
            input_mode="voice_to_voice", consent_accepted=True, question_id="q_2",
        )
    )
    assert bad_state.phase == mva.TurnPhase.FAILED
    assert bad_state.evaluation_received is False
    assert "Unexpected audio_response before evaluation" in (bad_state.failure_reason or "")
