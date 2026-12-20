"""Phase 13B.6.5 — Three essential offline regression tests for Voice-to-Voice harness lifecycle."""

from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import manual_voice_acceptance as mva

_WAV_INIT = b"RIFF\x24\x00\x00\x00WAVEfmt_INIT"
_WAV_POST = b"RIFF\x24\x00\x00\x00WAVEfmt_POST"


def _make_fake_ws(inbound_events: list[dict[str, Any]], sent: list[dict[str, Any]]) -> Any:
    queue = list(inbound_events)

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

    return _connect


def _install_fake_audio_and_ws(
    monkeypatch: pytest.MonkeyPatch,
    *,
    inbound_events: list[dict[str, Any]],
    sent: list[dict[str, Any]],
    timeline: list[str],
    play_outcomes: list[str | BaseException],
    played_devices: list[int | None],
) -> None:
    fake_ws = _make_fake_ws(inbound_events, sent)
    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=fake_ws))

    class _FakeInputStream:
        def __init__(self, **_kwargs: Any) -> None:
            self._cb = _kwargs.get("callback")

        def __enter__(self) -> _FakeInputStream:
            timeline.append("mic_open")
            if self._cb is not None:
                self._cb(b"\x01\x00" * 160, 160, None, None)
            return self

        def __exit__(self, *_args: Any) -> None:
            timeline.append("mic_close")

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawInputStream=_FakeInputStream))

    async def _fake_play(wav_bytes: bytes, *, output_device: int | None = None, **_kw: Any) -> str:
        played_devices.append(output_device)
        timeline.append(f"play:{'init' if wav_bytes == _WAV_INIT else 'post'}")
        outcome = play_outcomes.pop(0) if play_outcomes else "wasapi"
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(mva, "play_wav_async", _fake_play)
    monkeypatch.setattr("builtins.input", lambda *_args: "")


def test_initial_question_audio_does_not_terminate_or_contaminate_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 1: Initial question audio plays before mic opens and never marks turn completed."""
    sent: list[dict[str, Any]] = []
    timeline: list[str] = []
    played_devices: list[int | None] = []
    events = [
        {"type": "current_question", "question_id": "q_2", "round_number": 2, "difficulty": "medium", "question_text": "Explain GIL.", "response_id": "resp_init"},
        {"type": "audio_response", "response_id": "resp_init", "recording_id": None, "audio_content": base64.b64encode(_WAV_INIT).decode("ascii")},
        {"type": "partial_transcript", "revision": 1, "transcript": "Python GIL allows one thread at a time " * 4},
        {"type": "transcript_confirmation_required", "recording_id": "rec_2", "revision": 1, "transcript": "Python GIL allows one thread."},
        {"type": "interview_response", "response_id": "resp_eval_2", "candidate_safe_feedback": "Good.", "adaptive_decision_explanation": "Next.", "completed_scored_rounds": 2, "planned_rounds": 8, "next_question_text": "Explain asyncio."},
        {"type": "audio_response", "response_id": "resp_eval_2", "recording_id": "rec_2", "audio_content": base64.b64encode(_WAV_POST).decode("ascii")},
    ]
    _install_fake_audio_and_ws(monkeypatch, inbound_events=events, sent=sent, timeline=timeline, play_outcomes=["wasapi", "wasapi"], played_devices=played_devices)

    state = asyncio.run(
        mva.run_voice_ws_session(ws_url="ws://local/test", token="tok", interview_id="int_1", input_mode="voice_to_voice", consent_accepted=True, output_device=3)
    )
    assert timeline.index("play:init") < timeline.index("mic_open") < timeline.index("mic_close") < timeline.index("play:post")
    assert state.initial_audio_wav == _WAV_INIT and state.pending_audio_wav == _WAV_POST
    assert state.completed is True and state.phase == mva.TurnPhase.COMPLETED
    formatted = mva._format_partial_line(1, "Python GIL allows one thread at a time " * 4, max_cols=60)
    assert len(formatted.lstrip("\r")) == 59


def test_complete_voice_to_voice_sequence_produces_single_turn_and_playback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 2: Full Voice-to-Voice sequence sends exact-once submission and plays both WAVs."""
    sent: list[dict[str, Any]] = []
    timeline: list[str] = []
    played_devices: list[int | None] = []
    events = [
        {"type": "current_question", "question_id": "q_2", "round_number": 2, "difficulty": "medium", "question_text": "Explain GIL.", "response_id": "resp_init"},
        {"type": "audio_response", "response_id": "resp_init", "recording_id": None, "audio_content": base64.b64encode(_WAV_INIT).decode("ascii")},
        {"type": "transcript_confirmation_required", "recording_id": "rec_2", "revision": 1, "transcript": "GIL serializes bytecode."},
        {"type": "interview_response", "response_id": "resp_eval_2", "candidate_safe_feedback": "Accurate.", "adaptive_decision_explanation": "Stepping up.", "completed_scored_rounds": 2, "planned_rounds": 8, "next_question_text": "Explain RAG."},
        {"type": "audio_response", "response_id": "resp_eval_2", "recording_id": "rec_2", "audio_content": base64.b64encode(_WAV_POST).decode("ascii")},
    ]
    _install_fake_audio_and_ws(monkeypatch, inbound_events=events, sent=sent, timeline=timeline, play_outcomes=["wasapi", "wasapi"], played_devices=played_devices)

    state = asyncio.run(
        mva.run_voice_ws_session(ws_url="ws://local/test", token="tok", interview_id="int_1", input_mode="voice_to_voice", consent_accepted=True, output_device=3)
    )
    types = [msg["type"] for msg in sent]
    assert types.count("start_recording") == 1
    assert types.count("confirm_transcript") == 1
    assert played_devices == [3, 3]
    assert state.completed_scored_rounds == 2 and state.next_question_text == "Explain RAG."


def test_playback_failure_fallback_and_cancellation_safe_without_duplicate_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 3: Initial playback failure aborts before mic; fallback completes without duplicate eval."""
    sent_fail: list[dict[str, Any]] = []
    timeline_fail: list[str] = []
    events_fail = [
        {"type": "current_question", "question_id": "q_2", "round_number": 2, "difficulty": "medium", "question_text": "Explain GIL.", "response_id": "resp_init"},
        {"type": "audio_response", "response_id": "resp_init", "recording_id": None, "audio_content": base64.b64encode(_WAV_INIT).decode("ascii")},
    ]
    _install_fake_audio_and_ws(monkeypatch, inbound_events=events_fail, sent=sent_fail, timeline=timeline_fail, play_outcomes=[RuntimeError("device busy")], played_devices=[])
    with pytest.raises(RuntimeError, match="device busy"):
        asyncio.run(mva.run_voice_ws_session(ws_url="ws://local/test", token="tok", interview_id="int_1", input_mode="voice_to_voice", consent_accepted=True, output_device=3))
    assert "mic_open" not in timeline_fail
    assert any(m["type"] == "stop_recording" for m in sent_fail)
    assert not any(m["type"] == "confirm_transcript" for m in sent_fail)

    sent_fb: list[dict[str, Any]] = []
    timeline_fb: list[str] = []
    events_fb = [
        {"type": "current_question", "question_id": "q_2", "round_number": 2, "difficulty": "medium", "question_text": "Explain GIL.", "response_id": "resp_init"},
        {"type": "voice_fallback", "degraded_to": "voice_to_text", "reason_code": "tts_unavailable", "message": "Fallback"},
        {"type": "transcript_confirmation_required", "recording_id": "rec_2", "revision": 1, "transcript": "GIL answer."},
        {"type": "interview_response", "response_id": "resp_eval_2", "candidate_safe_feedback": "Good.", "adaptive_decision_explanation": "Done.", "completed_scored_rounds": 2, "planned_rounds": 8, "next_question_text": "Next Q"},
    ]
    _install_fake_audio_and_ws(monkeypatch, inbound_events=events_fb, sent=sent_fb, timeline=timeline_fb, play_outcomes=[], played_devices=[])
    fb_state = asyncio.run(mva.run_voice_ws_session(ws_url="ws://local/test", token="tok", interview_id="int_1", input_mode="voice_to_voice", consent_accepted=True, output_device=3))
    assert fb_state.completed is True and fb_state.phase == mva.TurnPhase.COMPLETED
    assert [m["type"] for m in sent_fb].count("confirm_transcript") == 1
