"""Phase 13B.6.7 — Three essential regression tests for recording cleanup and voice explanation projection."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import json
import sys
import time
from types import SimpleNamespace
from typing import Any

import pytest

from app.schemas.core_ai import AnswerInputMode
from app.schemas.voice import (
    ServerAudioResponseEvent,
    ServerCurrentQuestionEvent,
    ServerInterviewResponseEvent,
    ServerTranscriptConfirmationRequiredEvent,
)
from app.services.voice_interview_bridge import VoiceInterviewBridge, VoiceSubmissionRequest
from scripts import manual_voice_acceptance as mva

_WAV_INIT = b"RIFF\x24\x00\x00\x00WAVEfmt_INIT"
_WAV_POST = b"RIFF\x24\x00\x00\x00WAVEfmt_POST"
_TS = "2026-12-20T17:10:00+00:00"


def _audio_evt(response_id: str, wav: bytes, recording_id: str | None = None, seq: int = 0) -> dict[str, Any]:
    return ServerAudioResponseEvent(
        interview_id="int_1", recording_id=recording_id, response_id=response_id,
        event_id=f"evt_{seq}", sequence_number=seq, audio_content=base64.b64encode(wav).decode("ascii"),
        sample_rate_hz=24000, channels=1, sample_width_bytes=2, duration_ms=1000,
        audio_size_bytes=len(wav), timestamp=_TS,
    ).model_dump()


def _base_v2v_events() -> list[dict[str, Any]]:
    return [
        ServerCurrentQuestionEvent(
            interview_id="int_1", question_id="q_2", question_text="Explain GIL.",
            difficulty="medium", round_number=2, response_id="resp_init", timestamp=_TS,
        ).model_dump(),
        _audio_evt("resp_init", _WAV_INIT, recording_id=None, seq=0),
        ServerTranscriptConfirmationRequiredEvent(
            interview_id="int_1", recording_id="rec_2", event_id="evt_tc",
            sequence_number=1, transcript="GIL serializes execution.", revision=1, timestamp=_TS,
        ).model_dump(),
        ServerInterviewResponseEvent(
            interview_id="int_1", question_id="q_3", submission_id="vsub_2",
            response_id="resp_eval", interview_status="in_progress",
            candidate_safe_feedback="Good.", adaptive_decision_explanation="Next.",
            next_question_text="Explain MRO.", difficulty="medium", round_number=3,
            completed_scored_rounds=2, planned_rounds=8, timestamp=_TS,
        ).model_dump(),
        _audio_evt("resp_eval", _WAV_POST, recording_id="rec_2", seq=1),
    ]


def _install_v2v_mocks(
    monkeypatch: pytest.MonkeyPatch,
    events: list[dict[str, Any]],
    sent: list[dict[str, Any]],
    timeline: list[str],
    *,
    fail_post_play: bool = False,
    overflow_on_enter: bool = False,
) -> None:
    captured_cb: list[Any] = []

    class _FakeWS:
        async def send(self, raw: str) -> None:
            msg = json.loads(raw)
            sent.append(msg)
            if msg["type"] == "confirm_transcript" and captured_cb:
                timeline.append("confirm_sent")
                for _ in range(100):
                    captured_cb[0](b"\x01\x00" * 160, 160, None, None)

        async def recv(self) -> str:
            await asyncio.sleep(0.01)
            return json.dumps(events.pop(0)) if events else await asyncio.sleep(5)

    @asynccontextmanager
    async def _connect(*_a: Any, **_kw: Any):
        yield _FakeWS()

    class _FakeStream:
        def __init__(self, **kw: Any) -> None:
            captured_cb.append(kw["callback"])

        def __enter__(self) -> _FakeStream:
            timeline.append("mic_open")
            status = SimpleNamespace(input_overflow=True) if overflow_on_enter else None
            captured_cb[0](b"\x01\x00" * 160, 160, None, status)
            return self

        def __exit__(self, *_a: Any) -> None:
            timeline.append("mic_close")

    async def _fake_play(wav_bytes: bytes, **_kw: Any) -> str:
        if fail_post_play and wav_bytes == _WAV_POST:
            raise RuntimeError("speaker busy")
        timeline.append(f"play:{'init' if wav_bytes == _WAV_INIT else 'post'}")
        return "mme"

    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=_connect))
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawInputStream=_FakeStream))
    monkeypatch.setattr(mva, "play_wav_async", _fake_play)


def test_voice_to_voice_closes_mic_before_post_recording_and_ignores_late_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 1: Mic closes before confirmation/eval/TTS, and 100 late callbacks cause zero overflow."""
    sent, timeline = [], []
    _install_v2v_mocks(monkeypatch, _base_v2v_events(), sent, timeline)
    monkeypatch.setattr("builtins.input", lambda *_a: "")

    state = asyncio.run(
        mva.run_voice_ws_session(
            ws_url="ws://local/test", token="tok", interview_id="int_1",
            input_mode="voice_to_voice", consent_accepted=True, output_device=3,
        )
    )
    assert timeline.index("mic_close") < timeline.index("confirm_sent") < timeline.index("play:post")
    assert state.recording_failed is False and state.phase == mva.TurnPhase.COMPLETED


def test_genuine_overflow_blocks_submission_while_confirmed_eval_survives_playback_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test 2: Genuine overflow blocks submission; post-eval playback error never claims unsubmitted."""
    sent1, timeline1 = [], []
    ev1 = _base_v2v_events()[:1]
    _install_v2v_mocks(monkeypatch, ev1, sent1, timeline1, overflow_on_enter=True)
    monkeypatch.setattr("builtins.input", lambda *_a: (time.sleep(0.2), "")[1])
    with pytest.raises(RuntimeError, match="Audio capture could not keep up"):
        asyncio.run(mva.run_voice_ws_session(ws_url="ws://local/test", token="tok", interview_id="int_1", input_mode="voice_to_text", consent_accepted=True))
    assert not any(m["type"] == "confirm_transcript" for m in sent1)
    capsys.readouterr()

    sent2, timeline2 = [], []
    _install_v2v_mocks(monkeypatch, _base_v2v_events(), sent2, timeline2, fail_post_play=True)
    monkeypatch.setattr("builtins.input", lambda *_a: "")
    with pytest.raises(RuntimeError, match="speaker busy"):
        asyncio.run(mva.run_voice_ws_session(ws_url="ws://local/test", token="tok", interview_id="int_1", input_mode="voice_to_voice", consent_accepted=True))
    out = capsys.readouterr().out
    assert "Your answer was not submitted" not in out
    assert "answer was evaluated" in out


def test_voice_bridge_projection_prefers_explanation_preserves_fallbacks_and_prevents_leakage() -> None:
    """Test 3: VoiceInterviewBridge._project_result extracts explanation, fallbacks, and hides rubrics."""
    bridge = VoiceInterviewBridge(workflow_service=SimpleNamespace())  # type: ignore[arg-type]
    req = VoiceSubmissionRequest(
        interview_id="int_1", question_id="q_2", recording_id="rec_2",
        submission_id="vsub_2", transcript="bool subclasses int", revision=1,
        input_mode=AnswerInputMode.VOICE_TO_VOICE,
        finalization_source="candidate_confirmed", was_manual_completion=True,
    )
    snap = {
        "current_round": 2, "consumed_scored_round": True, "is_completed": False,
        "current_rubric": {"reference_answer": "SECRET_REF", "criteria": [{"concept": "SECRET_RUBRIC"}]},
        "prompt": {
            "round_number": 3, "redirect_message": None,
            "candidate_question": {"question_id": "q_3", "question_text": "Explain MRO.", "difficulty": "medium"},
            "decision_explanation": {"explanation": "Your answer showed partial understanding.", "internal_reasoning": "SECRET_REASONING"},
        },
    }
    res = bridge._project_result(req, snap, prev_round=1, planned_rounds=8)
    assert res.response_event.adaptive_decision_explanation == "Your answer showed partial understanding."
    assert res.response_event.candidate_safe_feedback == "Your answer has been evaluated and recorded."
    for secret in ("SECRET_REF", "SECRET_RUBRIC", "SECRET_REASONING"):
        assert secret not in res.response_event.adaptive_decision_explanation
        assert secret not in res.response_event.candidate_safe_feedback

    snap_legacy = {"current_round": 2, "consumed_scored_round": True, "is_completed": False, "prompt": {"decision_explanation": {"summary": "Legacy summary."}}}
    res_legacy = bridge._project_result(req, snap_legacy, prev_round=1, planned_rounds=8)
    assert res_legacy.response_event.adaptive_decision_explanation == "Legacy summary."
