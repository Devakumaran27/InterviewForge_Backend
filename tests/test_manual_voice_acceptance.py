"""Phase 13B.6.2 — Three essential regression tests for the CLI voice acceptance harness."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest

from app.schemas.voice import parse_inbound_voice_event
from scripts import manual_voice_acceptance as mva


def test_harness_payload_builders_match_voice_contracts() -> None:
    """Test 1: Auth, start_recording, and audio_chunk payloads validate against server voice schemas."""
    auth = parse_inbound_voice_event(mva.build_auth_payload("tok_sample"))
    start = parse_inbound_voice_event(mva.build_start_payload("q_1", "voice_to_text", True))
    chunk = parse_inbound_voice_event(mva.build_chunk_payload(0, b"\x01\x00" * 160))
    assert auth.type == "auth"
    assert start.type == "start_recording" and start.sample_rate == 16000
    assert chunk.type == "audio_chunk" and chunk.sequence == 0


def test_harness_handles_confirmation_fallback_and_concept_progress() -> None:
    """Test 2: Harness tracks partial/concept events and sends confirm_transcript on fallback."""
    sent: list[dict[str, Any]] = []

    class _FakeWS:
        async def send(self, raw: str) -> None:
            sent.append(json.loads(raw))

    state = mva.HarnessSessionState()
    ws = _FakeWS()

    async def _run() -> None:
        await mva._handle_server_event(
            {"type": "current_question", "question_id": "q_1", "round_number": 1, "difficulty": "medium", "question_text": "Explain RAG."},
            state, ws, "int_1",
        )
        await mva._handle_server_event({"type": "partial_transcript", "revision": 1, "transcript": "RAG retrieves"}, state, ws, "int_1")
        await mva._handle_server_event({"type": "concept_progress", "status": "tracking_active", "revision": 1}, state, ws, "int_1")
        await mva._handle_server_event(
            {"type": "transcript_confirmation_required", "recording_id": "rec_1", "revision": 2, "transcript": "RAG retrieves context."},
            state, ws, "int_1", auto_confirm=True,
        )

    asyncio.run(_run())
    assert state.question_id == "q_1"
    assert state.events_seen == ["current_question", "partial_transcript", "concept_progress", "transcript_confirmation_required"]
    assert len(sent) == 1
    assert sent[0]["type"] == "confirm_transcript" and sent[0]["transcript"] == "RAG retrieves context."


def test_harness_handles_voice_to_voice_playback_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 3: Harness captures pending WAV on audio_response and closes cleanly on error."""
    played: list[bytes] = []
    monkeypatch.setattr(mva, "play_wav_bytes", lambda b, **_: played.append(b) or "wasapi")
    state = mva.HarnessSessionState(question_id="q_1")
    wav_sample = b"RIFF\x24\x00\x00\x00WAVEfmt "

    async def _run() -> None:
        await mva._handle_server_event(
            {"type": "audio_response", "audio_content": base64.b64encode(wav_sample).decode("ascii")},
            state, None, "int_1",
        )
        assert state.completed is True and state.pending_audio_wav == wav_sample
        mva.play_wav_bytes(state.pending_audio_wav)
        state2 = mva.HarnessSessionState(question_id="q_1")
        await mva._handle_server_event(
            {"type": "error", "error_code": "voice_quota_exhausted", "message": "Quota reached."},
            state2, None, "int_1",
        )
        assert state2.completed is True

    asyncio.run(_run())
    assert played == [wav_sample]
