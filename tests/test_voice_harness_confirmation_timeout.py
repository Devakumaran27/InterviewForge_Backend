"""Phase 13B.6.10 — Three essential regression tests for phase-aware voice confirmation timeouts."""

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

from app.schemas.voice import (
    ServerAudioResponseEvent,
    ServerCurrentQuestionEvent,
    ServerInterviewResponseEvent,
    ServerPartialTranscriptEvent,
    ServerTranscriptConfirmationRequiredEvent,
)
from scripts import manual_voice_acceptance as mva

_WAV_INIT = b"RIFF\x24\x00\x00\x00WAVEfmt_INIT"
_WAV_POST = b"RIFF\x24\x00\x00\x00WAVEfmt_POST"
_TS = "2026-12-21T08:50:00+00:00"


def _audio_evt(response_id: str, wav: bytes, recording_id: str | None = None, seq: int = 0) -> dict[str, Any]:
    return ServerAudioResponseEvent(
        interview_id="int_1", recording_id=recording_id, response_id=response_id,
        event_id=f"evt_{seq}", sequence_number=seq, audio_content=base64.b64encode(wav).decode("ascii"),
        sample_rate_hz=24000, channels=1, sample_width_bytes=2, duration_ms=1000,
        audio_size_bytes=len(wav), timestamp=_TS,
    ).model_dump()


def _install_session_mocks(
    monkeypatch: pytest.MonkeyPatch,
    events: list[dict[str, Any]],
    sent: list[dict[str, Any]],
    played: list[bytes],
    *,
    on_confirm_input: Any = None,
) -> None:
    class _FakeWS:
        async def send(self, raw: str) -> None:
            sent.append(json.loads(raw))

        async def recv(self) -> str:
            if events:
                await asyncio.sleep(0.005)
                return json.dumps(events.pop(0))
            await asyncio.sleep(5)
            return "{}"

    @asynccontextmanager
    async def _connect(*_a: Any, **_kw: Any):
        yield _FakeWS()

    class _FakeStream:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _FakeStream:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    async def _fake_play(wav: bytes, **_kw: Any) -> str:
        played.append(wav)
        return "wasapi"

    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=_connect))
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawInputStream=_FakeStream))
    monkeypatch.setattr(mva, "play_wav_async", _fake_play)
    if on_confirm_input is not None:
        monkeypatch.setattr(mva, "_read_console_line_async", on_confirm_input)


def test_confirmation_after_45s_deadline_succeeds_with_eval_and_post_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 1: Confirmation after >45s (including 65s TTS spacing) succeeds with eval and TTS."""
    now = [0.0]

    def _clock() -> float:
        return now[0]

    sent, played = [], []
    events = [
        ServerCurrentQuestionEvent(
            interview_id="int_1", question_id="q_3", question_text="Explain classmethod.",
            difficulty="medium", round_number=3, response_id="resp_init", timestamp=_TS,
        ).model_dump(),
        _audio_evt("resp_init", _WAV_INIT, recording_id=None, seq=0),
        ServerTranscriptConfirmationRequiredEvent(
            interview_id="int_1", recording_id="rec_3", event_id="evt_tc",
            sequence_number=1, transcript="classmethod receives cls.", revision=1, timestamp=_TS,
        ).model_dump(),
        ServerInterviewResponseEvent(
            interview_id="int_1", question_id="q_4", submission_id="vsub_3",
            response_id="resp_eval", interview_status="in_progress",
            candidate_safe_feedback="Clear.", adaptive_decision_explanation="Advancing.",
            next_question_text="Explain staticmethod.", difficulty="medium", round_number=4,
            completed_scored_rounds=3, planned_rounds=8, timestamp=_TS,
        ).model_dump(),
        _audio_evt("resp_eval", _WAV_POST, recording_id="rec_3", seq=1),
    ]

    async def _fake_read_line(prompt: str, _timeout: float, **_kw: Any) -> str:
        if not prompt:
            now[0] += 20.0
            return ""
        now[0] += 30.0
        return ""

    orig_sleep = asyncio.sleep

    async def _fast_sleep(_sec: float) -> None:
        now[0] += 10.0
        await orig_sleep(0)

    _install_session_mocks(monkeypatch, events, sent, played, on_confirm_input=_fake_read_line)
    monkeypatch.setattr(mva.asyncio, "sleep", _fast_sleep)
    state = asyncio.run(
        mva.run_voice_ws_session(
            ws_url="ws://local/test", token="tok", interview_id="int_1",
            input_mode="voice_to_voice", consent_accepted=True, question_id="q_3",
            output_device=8, timeouts=mva.PhaseTimeouts(), clock=_clock,
        )
    )
    assert state.phase == mva.TurnPhase.COMPLETED and state.evaluation_received is True
    assert played == [_WAV_INIT, _WAV_POST]
    assert [m["type"] for m in sent].count("confirm_transcript") == 1


def test_human_confirmation_timeout_aborts_without_confirm_or_orphaned_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 2: Human confirmation timeout aborts cleanly without sending confirm_transcript."""
    sent, played = [], []
    events = [
        ServerCurrentQuestionEvent(
            interview_id="int_1", question_id="q_3", question_text="Q3",
            difficulty="medium", round_number=3, response_id="resp_init", timestamp=_TS,
        ).model_dump(),
        ServerTranscriptConfirmationRequiredEvent(
            interview_id="int_1", recording_id="rec_3", event_id="evt_tc",
            sequence_number=1, transcript="Answer.", revision=1, timestamp=_TS,
        ).model_dump(),
    ]

    async def _timeout_on_confirm(prompt: str, timeout_seconds: float, **_kw: Any) -> str:
        if not prompt:
            return ""
        await asyncio.sleep(timeout_seconds + 0.05)
        raise TimeoutError("Timed out waiting for console input.")

    _install_session_mocks(monkeypatch, events, sent, played, on_confirm_input=_timeout_on_confirm)
    cfg = mva.PhaseTimeouts(human_confirmation_seconds=0.05, tts_min_spacing_seconds=0.0)
    with pytest.raises(TimeoutError, match="console input"):
        asyncio.run(
            mva.run_voice_ws_session(
                ws_url="ws://local/test", token="tok", interview_id="int_1",
                input_mode="voice_to_text", consent_accepted=True, timeouts=cfg,
            )
        )
    assert not any(m["type"] == "confirm_transcript" for m in sent)
    assert any(m["type"] == "stop_recording" for m in sent)


def test_evaluation_response_timeout_marks_unknown_without_duplicate_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 3: Evaluation timeout marks outcome unknown and never retries confirm_transcript."""
    sent, played = [], []
    events = [
        ServerCurrentQuestionEvent(
            interview_id="int_1", question_id="q_3", question_text="Q3",
            difficulty="medium", round_number=3, response_id="resp_init", timestamp=_TS,
        ).model_dump(),
        ServerTranscriptConfirmationRequiredEvent(
            interview_id="int_1", recording_id="rec_3", event_id="evt_tc",
            sequence_number=1, transcript="Answer.", revision=1, timestamp=_TS,
        ).model_dump(),
        ServerPartialTranscriptEvent(
            interview_id="int_1", recording_id="rec_3", event_id="evt_p",
            sequence_number=2, transcript="noise", revision=2, timestamp=_TS,
        ).model_dump(),
    ]

    async def _immediate_enter(_prompt: str, _timeout: float, **_kw: Any) -> str:
        return ""

    _install_session_mocks(monkeypatch, events, sent, played, on_confirm_input=_immediate_enter)
    cfg = mva.PhaseTimeouts(evaluation_response_seconds=0.08, tts_min_spacing_seconds=0.0)
    with pytest.raises(TimeoutError, match="submission outcome is unknown"):
        asyncio.run(
            mva.run_voice_ws_session(
                ws_url="ws://local/test", token="tok", interview_id="int_1",
                input_mode="voice_to_text", consent_accepted=True, timeouts=cfg,
            )
        )
    assert [m["type"] for m in sent].count("confirm_transcript") == 1
    assert not any(m["type"] == "stop_recording" for m in sent)
