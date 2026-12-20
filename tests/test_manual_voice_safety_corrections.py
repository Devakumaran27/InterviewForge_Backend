"""Phase 13B.6.2 — Three essential tests for audio queue overflow and playback cancellation."""

from __future__ import annotations

import asyncio
from io import BytesIO
import json
import sys
import threading
from types import SimpleNamespace
from typing import Any
import wave

import numpy as np
import pytest

from scripts import manual_voice_acceptance as mva


def _wav_bytes(duration_s: float = 0.2) -> bytes:
    n = int(16000 * duration_s)
    pcm = (np.sin(2 * np.pi * 440.0 * np.arange(n) / 16000) * 8000).astype(np.int16)
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_queue_overflow_cancels_recording_and_prevents_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 1: Enqueue handles QueueFull/input_overflow, cancels via stop_recording, never sends manual_complete."""
    async def _run() -> None:
        q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=2)
        ov = asyncio.Event()
        st = mva.HarnessSessionState(question_id="q_1")
        mva._enqueue_audio_frame(q, ov, st, b"a")
        mva._enqueue_audio_frame(q, ov, st, b"b")
        assert q.qsize() == 2 and not st.recording_failed
        mva._enqueue_audio_frame(q, ov, st, b"c")
        assert st.recording_failed is True and ov.is_set()
        mva._enqueue_audio_frame(q, ov, st, b"d")
        assert q.qsize() == 2

        sent_confirm: list[Any] = []
        fake_ws = SimpleNamespace(send=lambda raw: asyncio.sleep(0, result=sent_confirm.append(raw)))
        await mva._handle_server_event(
            {"type": "transcript_confirmation_required", "recording_id": "r1", "revision": 1, "transcript": "hi"},
            st, fake_ws, "int_1", auto_confirm=True,
        )
        assert sent_confirm == []

    asyncio.run(_run())

    sent_ws: list[dict[str, Any]] = []

    class _FakeStream:
        def __init__(self, **kw: Any) -> None:
            self._cb = kw["callback"]
        def __enter__(self) -> "_FakeStream":
            self._cb(b"\x01\x00" * 160, 160, None, SimpleNamespace(input_overflow=True))
            return self
        def __exit__(self, *_a: Any) -> None:
            return None

    class _FakeWS:
        async def __aenter__(self) -> "_FakeWS":
            return self
        async def __aexit__(self, *_a: Any) -> None:
            return None
        async def send(self, raw: str) -> None:
            sent_ws.append(json.loads(raw))
        async def recv(self) -> str:
            await asyncio.sleep(0.02)
            return json.dumps({"type": "current_question", "question_id": "q_1", "round_number": 1, "difficulty": "easy", "question_text": "Hi"})

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawInputStream=_FakeStream))
    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=lambda *_a, **_kw: _FakeWS()))
    monkeypatch.setattr("builtins.input", lambda: "")

    with pytest.raises(RuntimeError, match="Audio capture could not keep up"):
        asyncio.run(mva.run_voice_ws_session(ws_url="ws://127.0.0.1:8000/v", token="t", interview_id="i1", input_mode="voice_to_text", consent_accepted=True))
    types = [m["type"] for m in sent_ws]
    assert "stop_recording" in types and "manual_complete" not in types


def test_active_wasapi_playback_cancellation_and_pre_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 2: Pre-cancelled and active WASAPI playback both stop sounddevice cleanly without orphaned workers."""
    pre = threading.Event()
    pre.set()
    assert mva.play_wav_bytes(_wav_bytes(), stop_event=pre) == "cancelled"

    started = threading.Event()
    stopped = threading.Event()
    fake_sd = SimpleNamespace(
        query_hostapis=lambda: [{"name": "Windows WASAPI", "default_output_device": 0}],
        query_devices=lambda: [{"name": "Realtek", "max_output_channels": 2, "default_samplerate": 48000.0}],
        play=lambda *_a, **_kw: started.set(),
        get_stream=lambda: SimpleNamespace(active=not stopped.is_set()),
        stop=lambda: stopped.set(),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    async def _run() -> None:
        task = asyncio.create_task(mva.play_wav_async(_wav_bytes(1.0), allow_non_cancellable_fallback=False))
        while not started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
    assert started.is_set() and stopped.is_set()


def test_fallback_restrictions_and_ws_cancellation_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 3: Cancellation-sensitive playback rejects non-cancellable fallback; winsound uses SND_MEMORY only."""
    no_wasapi_sd = SimpleNamespace(
        query_hostapis=lambda: [{"name": "MME", "default_output_device": 0}],
        query_devices=lambda: [{"name": "MME Spk", "max_output_channels": 2, "default_samplerate": 44100.0}],
    )
    monkeypatch.setitem(sys.modules, "sounddevice", no_wasapi_sd)
    with pytest.raises(RuntimeError, match="Windows WASAPI output device unavailable for cancellable playback"):
        asyncio.run(mva.play_wav_async(_wav_bytes(), allow_non_cancellable_fallback=False))

    flags_seen: list[int] = []
    monkeypatch.setitem(sys.modules, "winsound", SimpleNamespace(SND_MEMORY=4, SND_ASYNC=1, PlaySound=lambda _b, f: flags_seen.append(f)))
    monkeypatch.setattr(sys, "platform", "win32")
    assert mva.play_wav_bytes(_wav_bytes(), allow_non_cancellable_fallback=True) == "winsound_fallback"
    assert flags_seen == [4]

    sent_ws: list[dict[str, Any]] = []
    mic_closed = threading.Event()

    class _FakeStream:
        def __init__(self, **_kw: Any) -> None:
            pass
        def __enter__(self) -> "_FakeStream":
            return self
        def __exit__(self, *_a: Any) -> None:
            mic_closed.set()

    class _FakeWS:
        async def __aenter__(self) -> "_FakeWS":
            return self
        async def __aexit__(self, *_a: Any) -> None:
            return None
        async def send(self, raw: str) -> None:
            sent_ws.append(json.loads(raw))
        async def recv(self) -> str:
            await asyncio.sleep(0.01)
            return json.dumps({"type": "current_question", "question_id": "q_1", "round_number": 1, "difficulty": "easy", "question_text": "Hi"})

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawInputStream=_FakeStream))
    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=lambda *_a, **_kw: _FakeWS()))
    monkeypatch.setattr("builtins.input", lambda: threading.Event().wait(0.2))

    async def _cancel_ws() -> None:
        t = asyncio.create_task(mva.run_voice_ws_session(ws_url="ws://127.0.0.1:8000/v", token="t", interview_id="i1", input_mode="voice_to_text", consent_accepted=True))
        await asyncio.sleep(0.08)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

    asyncio.run(_cancel_ws())
    assert mic_closed.is_set()
    assert any(m["type"] == "stop_recording" for m in sent_ws)
