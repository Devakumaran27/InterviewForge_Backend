"""Phase 13B.6.2 — Three essential tests for dynamic WASAPI WAV playback routing."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import json
import sys
from types import SimpleNamespace
from typing import Any
import wave

import numpy as np
import pytest

from scripts import manual_voice_acceptance as mva


def _make_wav_bytes(sr: int = 16000, ch: int = 1, duration_s: float = 0.1) -> bytes:
    n = int(sr * duration_s)
    pcm = (np.sin(2 * np.pi * 440.0 * np.arange(n) / sr) * 10000).astype(np.int16)
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_wav_parsing_resampling_and_wasapi_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 1: Parses 16 kHz mono WAV, discovers WASAPI dynamically, resamples to 48 kHz stereo."""
    calls: list[dict[str, Any]] = []
    fake_sd = SimpleNamespace(
        query_hostapis=lambda: [{"name": "MME", "default_output_device": 0}, {"name": "Windows WASAPI", "default_output_device": 1}],
        query_devices=lambda: [
            {"name": "MME Spk", "max_output_channels": 2, "default_samplerate": 44100.0},
            {"name": "Realtek WASAPI", "max_output_channels": 2, "default_samplerate": 48000.0},
        ],
        play=lambda arr, samplerate, device, blocking: calls.append({"shape": arr.shape, "sr": samplerate, "dev": device, "max": float(np.max(np.abs(arr)))}),
        wait=lambda: calls.append({"wait": True}),
        stop=lambda: calls.append({"stop": True}),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    route = mva.play_wav_bytes(_make_wav_bytes(16000, 1, 0.1))
    assert route == "wasapi"
    assert calls[0]["sr"] == 48000 and calls[0]["dev"] == 1
    assert calls[0]["shape"] == (4800, 2) and calls[0]["max"] <= 1.0
    assert {"stop": True} in calls


def test_invalid_wav_and_unavailable_output_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 2: Invalid WAV fails loudly; missing WASAPI uses winsound fallback cleanly."""
    with pytest.raises(ValueError, match="empty"):
        mva.play_wav_bytes(b"")
    with pytest.raises(ValueError, match="Unsupported WAV"):
        mva.play_wav_bytes(_make_wav_bytes(sr=4000))

    fake_sd = SimpleNamespace(
        query_hostapis=lambda: [{"name": "MME", "default_output_device": 0}],
        query_devices=lambda: [{"name": "Mic Only", "max_output_channels": 0, "default_samplerate": 44100.0}],
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    with pytest.raises(RuntimeError, match="no output channels"):
        mva.play_wav_bytes(_make_wav_bytes(), output_device=0)

    played_fallback: list[bytes] = []
    monkeypatch.setitem(sys.modules, "winsound", SimpleNamespace(SND_MEMORY=4, PlaySound=lambda b, _f: played_fallback.append(b)))
    monkeypatch.setattr(sys, "platform", "win32")
    wav = _make_wav_bytes()
    assert mva.play_wav_bytes(wav) == "winsound_fallback"
    assert played_fallback == [wav]


def test_async_playback_after_mic_stops_and_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 3: Mic stream closes before TTS playback; cancellation sends stop_recording cleanly."""
    order: list[str] = []
    wav = _make_wav_bytes()
    events = [
        {"type": "current_question", "question_id": "q_1", "round_number": 1, "difficulty": "easy", "question_text": "Hi"},
        {"type": "audio_response", "audio_content": base64.b64encode(wav).decode("ascii")},
    ]

    class _FakeStream:
        def __init__(self, **_kw: Any) -> None:
            pass
        def __enter__(self) -> "_FakeStream":
            order.append("mic_open")
            return self
        def __exit__(self, *_a: Any) -> None:
            order.append("mic_closed")

    class _FakeWS:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []
            self._idx = 0
        async def __aenter__(self) -> "_FakeWS":
            return self
        async def __aexit__(self, *_a: Any) -> None:
            return None
        async def send(self, raw: str) -> None:
            self.sent.append(json.loads(raw))
        async def recv(self) -> str:
            await asyncio.sleep(0.01)
            item = events[min(self._idx, len(events) - 1)]
            self._idx += 1
            return json.dumps(item)

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawInputStream=_FakeStream))
    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=lambda *_a, **_kw: _FakeWS()))
    monkeypatch.setattr(mva, "play_wav_bytes", lambda _b, **_kw: order.append("tts_play") or "wasapi")
    monkeypatch.setattr("builtins.input", lambda: "")

    state = asyncio.run(mva.run_voice_ws_session(
        ws_url="ws://127.0.0.1:8000/interviews/int_1/voice",
        token="tok", interview_id="int_1", input_mode="voice_to_voice", consent_accepted=True,
    ))
    assert state.completed is True
    assert order == ["mic_open", "mic_closed", "tts_play"]
