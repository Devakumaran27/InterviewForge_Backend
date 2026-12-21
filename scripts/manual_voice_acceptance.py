"""Phase 13B.6.2 — Minimal CLI WebSocket acceptance harness for real microphone testing."""

from __future__ import annotations

import argparse
import asyncio
import base64
import builtins
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any
import wave

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_FRAMES = 1600  # 100 ms @ 16 kHz = 3200 bytes PCM16
OVERFLOW_ERROR_MSG = (
    "Audio capture could not keep up with processing. "
    "Your answer was not submitted. Please record your answer again."
)


_ORIG_BUILTIN_INPUT = builtins.input


@dataclass(frozen=True, slots=True)
class PhaseTimeouts:
    """Bounded per-phase deadlines aligned with backend 120s idle timeout."""

    stt_finalization_seconds: float = 45.0
    human_confirmation_seconds: float = 90.0
    evaluation_response_seconds: float = 60.0
    post_eval_audio_seconds: float = 30.0
    tts_min_spacing_seconds: float = 65.0


class TurnPhase(StrEnum):
    """Explicit lifecycle states for one CLI voice acceptance turn."""

    AWAITING_QUESTION = "awaiting_question"
    WAITING_INITIAL_AUDIO = "waiting_initial_audio"
    INITIAL_PLAYBACK = "initial_playback"
    RECORDING = "recording"
    FINALIZING = "finalizing"
    CONFIRMING = "confirming"
    AWAITING_EVALUATION = "awaiting_evaluation"
    AWAITING_POST_EVAL_AUDIO = "awaiting_post_eval_audio"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(slots=True)
class HarnessSessionState:
    """Tracks sanitized turn state during one CLI voice acceptance round."""

    question_id: str | None = None
    expected_question_id: str | None = None
    question_received: bool = False
    input_mode: str = "voice_to_text"
    phase: TurnPhase = TurnPhase.AWAITING_QUESTION
    initial_response_id: str | None = None
    evaluation_response_id: str | None = None
    recording_id: str | None = None
    pending_revision: int | None = None
    pending_transcript: str = ""
    initial_audio_wav: bytes | None = None
    pending_audio_wav: bytes | None = None
    initial_tts_finished_at: float | None = None
    evaluation_received: bool = False
    evaluation_outcome_unknown: bool = False
    next_question_text: str | None = None
    tts_fallback_reason: str | None = None
    completed_scored_rounds: int | None = None
    planned_rounds: int | None = None
    last_partial_key: tuple[Any, str] | None = None
    completed: bool = False
    recording_failed: bool = False
    failure_reason: str | None = None
    events_seen: list[str] = field(default_factory=list)


def _parse_wav_bytes(wav_bytes: bytes) -> tuple[np.ndarray, int, int]:
    """Parse and validate in-memory 16-bit PCM WAV bytes into float32 (N, C)."""
    if not wav_bytes:
        raise ValueError("WAV audio payload is empty.")
    with wave.open(BytesIO(wav_bytes), "rb") as wf:
        channels, sample_width, sample_rate, nframes = (
            wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        )
        raw = wf.readframes(nframes)
    if sample_width != 2 or not (1 <= channels <= 2) or not (8000 <= sample_rate <= 96000) or nframes <= 0:
        raise ValueError(f"Unsupported WAV format: sr={sample_rate}, ch={channels}, width={sample_width}, frames={nframes}.")
    if len(raw) != nframes * channels * 2:
        raise ValueError("WAV audio frame payload is truncated.")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm.reshape((nframes, channels)), sample_rate, channels


def _select_wasapi_output_device(sd: Any, output_device: int | None = None) -> tuple[int, int, int] | None:
    """Dynamically locate the active Windows WASAPI output device without hardcoding indices."""
    apis = sd.query_hostapis()
    devices = sd.query_devices()
    if output_device is not None:
        info = devices[output_device]
        if int(info["max_output_channels"]) < 1:
            raise RuntimeError(f"Selected output device {output_device} has no output channels.")
        return output_device, int(info["default_samplerate"]), int(info["max_output_channels"])
    for api in apis:
        if "wasapi" not in str(api.get("name", "")).lower():
            continue
        def_out = int(api.get("default_output_device", -1))
        if 0 <= def_out < len(devices) and int(devices[def_out]["max_output_channels"]) >= 1:
            info = devices[def_out]
            return def_out, int(info["default_samplerate"]), int(info["max_output_channels"])
    return None


def _prepare_playback_array(audio: np.ndarray, src_rate: int, dst_rate: int, dst_channels: int) -> np.ndarray:
    """Resample audio preserving duration, adapt mono/stereo, and prevent clipping."""
    nframes, src_ch = audio.shape
    target_len = max(1, int(round(nframes * (dst_rate / src_rate))))
    if src_rate != dst_rate:
        x_old = np.arange(nframes, dtype=np.float64)
        x_new = np.linspace(0, nframes - 1, target_len, dtype=np.float64)
        cols = [np.interp(x_new, x_old, audio[:, c]) for c in range(src_ch)]
        resampled = np.column_stack(cols).astype(np.float32)
    else:
        resampled = audio
    if src_ch == 1 and dst_channels >= 2:
        out = np.column_stack([resampled[:, 0], resampled[:, 0]])
    elif src_ch > dst_channels:
        out = resampled[:, :dst_channels]
    else:
        out = resampled
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _wait_cancellable_sd(sd: Any, duration_s: float, stop_event: threading.Event | None) -> str:
    deadline = time.monotonic() + duration_s + 0.5
    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            return "cancelled"
        stream = sd.get_stream() if hasattr(sd, "get_stream") else None
        if stream is not None and not getattr(stream, "active", False):
            return "wasapi"
        if stop_event is not None:
            if stop_event.wait(0.05):
                return "cancelled"
        else:
            time.sleep(0.05)
    return "wasapi"


def play_wav_bytes(
    wav_bytes: bytes,
    *,
    output_device: int | None = None,
    stop_event: threading.Event | None = None,
    allow_non_cancellable_fallback: bool = True,
) -> str:
    """Play in-memory WAV bytes via cancellable WASAPI (or explicit winsound fallback)."""
    if stop_event is not None and stop_event.is_set():
        return "cancelled"
    audio, src_rate, _ = _parse_wav_bytes(wav_bytes)
    import sounddevice as sd

    selected = _select_wasapi_output_device(sd, output_device=output_device)
    if selected is not None:
        dev_id, dst_rate, dst_ch = selected
        prepared = _prepare_playback_array(audio, src_rate, dst_rate, min(2, dst_ch))
        try:
            if stop_event is not None and stop_event.is_set():
                return "cancelled"
            sd.play(prepared, samplerate=dst_rate, device=dev_id, blocking=False)
            return _wait_cancellable_sd(sd, len(prepared) / float(dst_rate), stop_event)
        finally:
            sd.stop()
    if sys.platform == "win32" and allow_non_cancellable_fallback:
        import winsound

        print("[Audio Notice]: Windows WASAPI unavailable; using synchronous non-cancellable winsound fallback.")
        winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
        return "winsound_fallback"
    raise RuntimeError("Windows WASAPI output device unavailable for cancellable playback.")


async def play_wav_async(
    wav_bytes: bytes,
    *,
    output_device: int | None = None,
    allow_non_cancellable_fallback: bool = False,
) -> str:
    """Run cancellable WAV playback on a worker thread and supervise cleanup on cancel."""
    stop_event = threading.Event()
    worker = asyncio.create_task(
        asyncio.to_thread(
            play_wav_bytes,
            wav_bytes,
            output_device=output_device,
            stop_event=stop_event,
            allow_non_cancellable_fallback=allow_non_cancellable_fallback,
        )
    )
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        stop_event.set()
        await asyncio.gather(worker, return_exceptions=True)
        raise


def _mark_overflow(overflow_event: asyncio.Event, state: HarnessSessionState, reason: str) -> None:
    if state.evaluation_received or state.phase not in {TurnPhase.RECORDING, TurnPhase.AWAITING_QUESTION}:
        return
    if not state.recording_failed:
        state.recording_failed = True
        state.failure_reason = reason
        overflow_event.set()


def _enqueue_audio_frame(
    audio_q: asyncio.Queue[bytes | None],
    overflow_event: asyncio.Event,
    state: HarnessSessionState,
    raw: bytes | None,
    callback_sem: threading.BoundedSemaphore | None = None,
    recording_active: threading.Event | None = None,
) -> None:
    """Enqueue PCM16 frame strictly on the event-loop thread and release callback permit."""
    try:
        if raw is not None and recording_active is not None and not recording_active.is_set():
            return
        if state.recording_failed or overflow_event.is_set():
            return
        try:
            audio_q.put_nowait(raw)
        except asyncio.QueueFull:
            if raw is not None:
                _mark_overflow(overflow_event, state, OVERFLOW_ERROR_MSG)
    finally:
        if callback_sem is not None:
            callback_sem.release()


def build_auth_payload(token: str) -> dict[str, Any]:
    """Build first-frame ClientAuthEvent payload without logging the token."""
    return {"type": "auth", "token": token}


def build_start_payload(question_id: str, input_mode: str, consent_accepted: bool) -> dict[str, Any]:
    """Build ClientStartRecordingEvent payload."""
    return {
        "type": "start_recording",
        "question_id": question_id,
        "input_mode": input_mode,
        "consent_accepted": consent_accepted,
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
    }


def build_chunk_payload(sequence: int, pcm_bytes: bytes) -> dict[str, Any]:
    """Encode a 16 kHz mono PCM16 frame into a ClientAudioChunkEvent payload."""
    return {
        "type": "audio_chunk",
        "sequence": sequence,
        "pcm16_base64": base64.b64encode(pcm_bytes).decode("ascii"),
        "sample_rate": SAMPLE_RATE,
    }


def _format_partial_line(revision: Any, transcript: str, max_cols: int | None = None) -> str:
    """Format a single non-wrapping terminal status line for partial transcripts."""
    cols = max_cols or shutil.get_terminal_size((80, 24)).columns
    prefix = f"[Partial rev={revision}]: "
    avail = max(16, cols - len(prefix) - 1)
    clean = " ".join(str(transcript).split())
    if len(clean) > avail:
        clean = "..." + clean[-(avail - 3):]
    return f"\r{prefix}{clean}".ljust(max(1, cols - 1))


def _is_initial_question_audio(evt: dict[str, Any], state: HarnessSessionState) -> bool:
    """Distinguish initial question audio from post-evaluation audio using IDs and phase."""
    resp_id = evt.get("response_id")
    rec_id = evt.get("recording_id")
    if state.initial_response_id and resp_id == state.initial_response_id:
        return True
    if state.evaluation_response_id and resp_id == state.evaluation_response_id:
        return False
    if state.phase in {TurnPhase.WAITING_INITIAL_AUDIO, TurnPhase.INITIAL_PLAYBACK}:
        return rec_id is None and not state.evaluation_received and (resp_id is None or resp_id == state.initial_response_id)
    return bool(state.initial_response_id and state.input_mode == "voice_to_voice" and rec_id is None and not state.evaluation_received)


def _handle_audio_response(evt: dict[str, Any], state: HarnessSessionState) -> None:
    wav_bytes = base64.b64decode(str(evt.get("audio_content", "")))
    if _is_initial_question_audio(evt, state):
        state.initial_audio_wav = wav_bytes
        return
    resp_id = evt.get("response_id")
    rec_id = evt.get("recording_id")
    if state.evaluation_received:
        if state.evaluation_response_id and resp_id != state.evaluation_response_id:
            state.phase = TurnPhase.FAILED
            state.failure_reason = f"Mismatched post-evaluation audio response_id: {resp_id}"
            state.completed = True
            return
        if state.recording_id and rec_id is not None and rec_id != state.recording_id:
            state.phase = TurnPhase.FAILED
            state.failure_reason = f"Mismatched post-evaluation audio recording_id: {rec_id}"
            state.completed = True
            return
        state.pending_audio_wav = wav_bytes
        state.phase = TurnPhase.COMPLETED
        state.completed = True
        return
    if state.initial_response_id is not None or resp_id is not None:
        state.phase = TurnPhase.FAILED
        state.failure_reason = f"Unexpected audio_response before evaluation (response_id={resp_id})."
        state.completed = True
        return
    state.pending_audio_wav = wav_bytes
    state.phase = TurnPhase.COMPLETED
    state.completed = True


def _handle_interview_response(evt: dict[str, Any], state: HarnessSessionState) -> None:
    state.evaluation_received = True
    state.evaluation_response_id = str(evt.get("response_id", "")) or state.evaluation_response_id
    state.completed_scored_rounds = evt.get("completed_scored_rounds")
    state.planned_rounds = evt.get("planned_rounds")
    state.next_question_text = evt.get("next_question_text")
    print(f"\n[Feedback]: {evt.get('candidate_safe_feedback')}")
    print(f"[Adaptive Explanation]: {evt.get('adaptive_decision_explanation')}")
    print(f"[Progress]: {state.completed_scored_rounds}/{state.planned_rounds}")
    if state.next_question_text:
        print(f"[Next Question ({evt.get('difficulty')})]: {state.next_question_text}")
    if state.input_mode == "voice_to_voice" and not state.tts_fallback_reason:
        state.phase = TurnPhase.AWAITING_POST_EVAL_AUDIO
    else:
        state.phase = TurnPhase.COMPLETED
        state.completed = True


async def _read_win_tty_line(prompt: str, deadline: float, clock: Callable[[], float]) -> str:
    """Non-blocking Windows console reader using msvcrt so cancellation never leaks threads."""
    import msvcrt

    if prompt:
        sys.stdout.write(prompt)
        sys.stdout.flush()
    buf: list[str] = []
    while True:
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in {"\r", "\n"}:
                sys.stdout.write("\n")
                sys.stdout.flush()
                return "".join(buf)
            if ch == "\x03":
                raise KeyboardInterrupt
            if ch in {"\x08", "\x7f"}:
                if buf:
                    buf.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
            elif ch in {"\x00", "\xe0"}:
                if msvcrt.kbhit():
                    msvcrt.getwch()
            elif ch >= " ":
                buf.append(ch)
                sys.stdout.write(ch)
                sys.stdout.flush()
        if clock() >= deadline:
            raise TimeoutError("Timed out waiting for console input.")
        await asyncio.sleep(0.05)


async def _read_console_line_async(
    prompt: str, timeout_seconds: float, *, clock: Callable[[], float] = time.monotonic
) -> str:
    """Read a line from console with genuine timeout and cancellation safety."""
    deadline = clock() + max(0.05, timeout_seconds)
    is_tty = sys.stdin is not None and getattr(sys.stdin, "isatty", lambda: False)()
    if sys.platform == "win32" and is_tty and builtins.input is _ORIG_BUILTIN_INPUT:
        return await _read_win_tty_line(prompt, deadline, clock)
    return await asyncio.wait_for(asyncio.to_thread(builtins.input, prompt), timeout=max(0.05, timeout_seconds))


async def _enforce_tts_spacing(
    state: HarnessSessionState,
    timeouts: PhaseTimeouts,
    clock: Callable[[], float],
    confirm_deadline: float,
) -> None:
    """Wait remaining 1-RPM TTS cooldown after early confirmation without losing transcript."""
    if state.input_mode != "voice_to_voice" or state.initial_tts_finished_at is None or state.tts_fallback_reason:
        return
    if timeouts.tts_min_spacing_seconds <= 0:
        return
    elapsed = clock() - state.initial_tts_finished_at
    remaining_tts = timeouts.tts_min_spacing_seconds - elapsed
    if remaining_tts <= 0:
        return
    if clock() + remaining_tts > confirm_deadline:
        raise TimeoutError("Confirmation deadline exceeded while waiting for TTS cooldown.")
    print(f"[TTS Quota Spacing]: Transcript saved; waiting {remaining_tts:.1f}s for 1-RPM TTS spacing...")
    target = clock() + remaining_tts
    while clock() < target:
        await asyncio.sleep(min(0.25, max(0.01, target - clock())))


async def _handle_confirmation_required(
    evt: dict[str, Any],
    state: HarnessSessionState,
    ws: Any,
    interview_id: str,
    auto_confirm: bool,
    *,
    timeouts: PhaseTimeouts | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    if state.recording_failed:
        return
    if timeouts is not None:
        cfg = timeouts
    elif builtins.input is _ORIG_BUILTIN_INPUT:
        cfg = PhaseTimeouts()
    else:
        cfg = PhaseTimeouts(tts_min_spacing_seconds=0.0)
    state.phase = TurnPhase.CONFIRMING
    state.recording_id = str(evt.get("recording_id", ""))
    state.pending_revision = int(evt.get("revision", 1))
    state.pending_transcript = str(evt.get("transcript", ""))
    print(f"\n[Confirm Transcript rev={state.pending_revision}]: {state.pending_transcript}")
    confirm_deadline = clock() + cfg.human_confirmation_seconds
    if state.input_mode == "voice_to_voice" and state.initial_tts_finished_at is not None:
        wait_s = max(0.0, cfg.tts_min_spacing_seconds - (clock() - state.initial_tts_finished_at))
        if wait_s > 0:
            print(f"[TTS Quota Spacing]: Recommended safe wait before post-eval TTS: {wait_s:.0f}s")
    if auto_confirm:
        edited = state.pending_transcript
    else:
        raw_line = await _read_console_line_async(
            "Press Enter to confirm or type replacement text: ", cfg.human_confirmation_seconds, clock=clock
        )
        edited = raw_line.strip() or state.pending_transcript
    await _enforce_tts_spacing(state, cfg, clock, confirm_deadline)
    state.phase = TurnPhase.AWAITING_EVALUATION
    await ws.send(json.dumps({
        "type": "confirm_transcript", "interview_id": interview_id,
        "recording_id": state.recording_id, "question_id": state.question_id or "",
        "revision": state.pending_revision, "transcript": edited,
    }))


async def _handle_server_event(
    evt: dict[str, Any],
    state: HarnessSessionState,
    ws: Any,
    interview_id: str,
    *,
    auto_confirm: bool = False,
    timeouts: PhaseTimeouts | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    etype = str(evt.get("type", ""))
    state.events_seen.append(etype)
    if etype == "current_question" and not state.question_received:
        server_qid = str(evt.get("question_id", ""))
        if state.expected_question_id and server_qid != state.expected_question_id:
            state.phase = TurnPhase.FAILED
            state.failure_reason = f"Question mismatch: expected {state.expected_question_id}, got {server_qid}"
            state.completed = True
            print(f"\n[Question Mismatch]: {state.failure_reason}")
            return
        state.question_id = server_qid
        state.initial_response_id = str(evt.get("response_id", "")) or None
        state.question_received = True
        print(f"\n[Question {evt.get('round_number')}] ({evt.get('difficulty')}): {evt.get('question_text')}")
    elif etype == "partial_transcript":
        key = (evt.get("revision"), str(evt.get("transcript", "")))
        if key != state.last_partial_key:
            state.last_partial_key = key
            print(_format_partial_line(key[0], key[1]), end="", flush=True)
    elif etype == "concept_progress":
        print(f"\n[Concept Tracking]: status={evt.get('status')} rev={evt.get('revision')}")
    elif etype == "final_transcript":
        print(f"\n[Final ({evt.get('finalization_source')})]: {evt.get('transcript', '')}")
    elif etype == "transcript_confirmation_required":
        await _handle_confirmation_required(
            evt, state, ws, interview_id, auto_confirm, timeouts=timeouts, clock=clock
        )
    elif etype == "interview_response":
        _handle_interview_response(evt, state)
    elif etype == "voice_fallback":
        state.tts_fallback_reason = str(evt.get("reason_code") or "tts_unavailable")
        print(f"\n[Voice Fallback ({state.tts_fallback_reason})]: {evt.get('message', '')}")
        if state.evaluation_received:
            state.phase = TurnPhase.COMPLETED
            state.completed = True
    elif etype == "audio_response":
        _handle_audio_response(evt, state)
    elif etype in {"interview_completed", "session_closed", "error"}:
        print(f"\n[{etype}]: { {k: v for k, v in evt.items() if k != 'audio_content'} }")
        state.phase = TurnPhase.FAILED if etype == "error" else TurnPhase.COMPLETED
        state.completed = True


async def _stream_microphone(
    ws: Any,
    audio_q: asyncio.Queue[bytes | None],
    overflow_event: asyncio.Event,
    max_seconds: int,
) -> None:
    seq = 0
    deadline = asyncio.get_running_loop().time() + max_seconds
    while asyncio.get_running_loop().time() < deadline and not overflow_event.is_set():
        try:
            chunk = await asyncio.wait_for(audio_q.get(), timeout=0.25)
        except TimeoutError:
            continue
        if chunk is None or overflow_event.is_set():
            break
        await ws.send(json.dumps(build_chunk_payload(seq, chunk)))
        seq += 1


async def _receive_loop(
    ws: Any,
    state: HarnessSessionState,
    interview_id: str,
    *,
    timeouts: PhaseTimeouts | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    while not state.completed:
        await _handle_server_event(
            json.loads(await ws.recv()), state, ws, interview_id, timeouts=timeouts, clock=clock
        )


def _phase_timeout_seconds(phase: TurnPhase, timeouts: PhaseTimeouts) -> float:
    if phase == TurnPhase.AWAITING_EVALUATION:
        return timeouts.evaluation_response_seconds
    if phase == TurnPhase.AWAITING_POST_EVAL_AUDIO:
        return timeouts.post_eval_audio_seconds
    return timeouts.stt_finalization_seconds


def _handle_phase_timeout(state: HarnessSessionState, phase: TurnPhase) -> bool:
    """Handle expired phase deadline; return True if session can still complete safely."""
    if phase == TurnPhase.AWAITING_POST_EVAL_AUDIO:
        state.tts_fallback_reason = "post_eval_audio_timeout"
        state.phase = TurnPhase.COMPLETED
        state.completed = True
        print("\n[Voice Fallback (timeout)]: Evaluation succeeded; post-evaluation audio timed out.")
        return True
    if phase == TurnPhase.AWAITING_EVALUATION:
        state.evaluation_outcome_unknown = True
        state.phase = TurnPhase.FAILED
        state.failure_reason = (
            "Evaluation response timed out; submission outcome is unknown. "
            "Verify persisted interview state before retrying."
        )
        raise TimeoutError(state.failure_reason)
    state.phase = TurnPhase.FAILED
    state.failure_reason = "Timed out waiting for transcript finalization."
    raise TimeoutError(state.failure_reason)


async def _await_post_recording_phases(
    ws: Any,
    state: HarnessSessionState,
    interview_id: str,
    timeouts: PhaseTimeouts,
    clock: Callable[[], float],
) -> None:
    """Await STT finalization, human confirmation, evaluation, and TTS with phase deadlines."""
    deadlines: dict[TurnPhase, float] = {}
    while not state.completed:
        phase = state.phase
        if phase not in deadlines:
            deadlines[phase] = clock() + _phase_timeout_seconds(phase, timeouts)
        remaining = deadlines[phase] - clock()
        if remaining <= 0:
            if _handle_phase_timeout(state, phase):
                return
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.01, remaining))
        except TimeoutError:
            if _handle_phase_timeout(state, phase):
                return
        await _handle_server_event(json.loads(raw), state, ws, interview_id, timeouts=timeouts, clock=clock)


async def _safe_send_stop(ws: Any, question_id: str | None) -> None:
    if not question_id:
        return
    try:
        await ws.send(json.dumps({"type": "stop_recording", "question_id": question_id}))
    except Exception:  # noqa: BLE001
        pass


async def _await_ws_question(ws: Any, state: HarnessSessionState, interview_id: str, timeout_seconds: float = 15.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while not state.question_received:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            state.phase = TurnPhase.FAILED
            state.failure_reason = "Timed out waiting for server current_question event."
            return False
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        await _handle_server_event(json.loads(raw), state, ws, interview_id)
        if state.completed:
            return False
    return True


def _make_audio_callback(
    loop: asyncio.AbstractEventLoop,
    audio_q: asyncio.Queue[bytes | None],
    callback_sem: threading.BoundedSemaphore,
    overflow_event: asyncio.Event,
    state: HarnessSessionState,
    recording_active: threading.Event | None = None,
) -> Any:
    """Create a non-blocking PortAudio callback bounded by callback_sem."""
    overflow_notified = False

    def _notify_overflow_once() -> None:
        nonlocal overflow_notified
        if not overflow_notified:
            overflow_notified = True
            try:
                loop.call_soon_threadsafe(_mark_overflow, overflow_event, state, OVERFLOW_ERROR_MSG)
            except RuntimeError:
                pass

    def _on_audio(indata: Any, _frames: int, _time_info: Any, status: Any) -> None:
        if recording_active is not None and not recording_active.is_set():
            return
        if state.recording_failed or overflow_event.is_set() or overflow_notified:
            return
        if status and getattr(status, "input_overflow", False):
            _notify_overflow_once()
            return
        if not callback_sem.acquire(blocking=False):
            _notify_overflow_once()
            return
        try:
            loop.call_soon_threadsafe(
                _enqueue_audio_frame, audio_q, overflow_event, state, bytes(indata), callback_sem, recording_active
            )
        except RuntimeError:
            callback_sem.release()

    return _on_audio


async def _await_and_play_initial_question(
    ws: Any,
    state: HarnessSessionState,
    interview_id: str,
    output_device: int | None,
    timeout_seconds: float = 30.0,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Wait for initial question TTS audio (or fallback) and play it before mic capture."""
    state.phase = TurnPhase.WAITING_INITIAL_AUDIO
    deadline = clock() + timeout_seconds
    while state.initial_audio_wav is None and state.tts_fallback_reason is None and not state.completed:
        remaining = deadline - clock()
        if remaining <= 0:
            state.phase = TurnPhase.FAILED
            state.failure_reason = "Timed out waiting for initial question audio."
            raise TimeoutError(state.failure_reason)
        raw = await asyncio.wait_for(ws.recv(), timeout=max(0.01, remaining))
        await _handle_server_event(json.loads(raw), state, ws, interview_id, clock=clock)
    if state.completed:
        return False
    if state.initial_audio_wav is not None:
        state.phase = TurnPhase.INITIAL_PLAYBACK
        try:
            await play_wav_async(
                state.initial_audio_wav,
                output_device=output_device,
                allow_non_cancellable_fallback=False,
            )
            state.initial_tts_finished_at = clock()
        except BaseException as exc:
            state.phase = TurnPhase.FAILED
            state.recording_failed = True
            state.failure_reason = str(exc)
            await _safe_send_stop(ws, state.question_id)
            raise
    return True


async def _capture_microphone_phase(
    ws: Any,
    state: HarnessSessionState,
    audio_q: asyncio.Queue[bytes | None],
    overflow_event: asyncio.Event,
    on_audio: Any,
    recording_active: threading.Event,
    sender: asyncio.Task[None],
    receiver: asyncio.Task[None],
    max_seconds: int,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Run RawInputStream strictly during active capture and close it before confirmation."""
    import sounddevice as sd

    state.phase = TurnPhase.RECORDING
    print("Recording live microphone... press Enter when finished speaking.")
    overflow_wait = asyncio.create_task(overflow_event.wait())
    wait_enter = asyncio.create_task(_read_console_line_async("", float(max_seconds + 5), clock=clock))
    recording_active.set()
    try:
        with sd.RawInputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="int16", blocksize=CHUNK_FRAMES, callback=on_audio):
            await asyncio.wait({sender, receiver, overflow_wait, wait_enter}, return_when=asyncio.FIRST_COMPLETED)
            recording_active.clear()
    finally:
        recording_active.clear()
        for task in (overflow_wait, wait_enter):
            if not task.done():
                task.cancel()
        await asyncio.gather(overflow_wait, wait_enter, return_exceptions=True)


async def _record_and_complete_turn(
    ws: Any,
    state: HarnessSessionState,
    interview_id: str,
    audio_q: asyncio.Queue[bytes | None],
    overflow_event: asyncio.Event,
    on_audio: Any,
    max_seconds: int,
    recording_active: threading.Event | None = None,
    *,
    timeouts: PhaseTimeouts | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Capture mic audio, close stream, drain accepted frames, then await phase-bounded completion."""
    if timeouts is not None:
        cfg = timeouts
    elif builtins.input is _ORIG_BUILTIN_INPUT:
        cfg = PhaseTimeouts()
    else:
        cfg = PhaseTimeouts(tts_min_spacing_seconds=0.0)
    active_flag = recording_active or threading.Event()
    sender = asyncio.create_task(_stream_microphone(ws, audio_q, overflow_event, max_seconds))
    receiver = asyncio.create_task(_receive_loop(ws, state, interview_id, timeouts=cfg, clock=clock))
    try:
        await _capture_microphone_phase(
            ws, state, audio_q, overflow_event, on_audio, active_flag, sender, receiver, max_seconds, clock=clock
        )
        if overflow_event.is_set() or state.recording_failed:
            state.phase = TurnPhase.FAILED
            await _safe_send_stop(ws, state.question_id)
            print(f"\n[Audio Error]: {OVERFLOW_ERROR_MSG}")
            raise RuntimeError(OVERFLOW_ERROR_MSG)
        if not sender.done():
            await asyncio.wait_for(audio_q.put(None), timeout=5)
            await asyncio.wait_for(sender, timeout=10)
        if not receiver.done():
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
        if not state.completed:
            if state.phase == TurnPhase.RECORDING:
                state.phase = TurnPhase.FINALIZING
            if not state.evaluation_received and not state.recording_id:
                await ws.send(json.dumps({"type": "manual_complete", "question_id": state.question_id}))
            await _await_post_recording_phases(ws, state, interview_id, cfg, clock)
    except BaseException as exc:
        if not state.evaluation_received and (not isinstance(exc, RuntimeError) or state.phase != TurnPhase.FAILED):
            state.phase = TurnPhase.FAILED
            state.failure_reason = state.failure_reason or str(exc)
        if not state.evaluation_received and not state.evaluation_outcome_unknown:
            await _safe_send_stop(ws, state.question_id)
        raise
    finally:
        for task in (sender, receiver):
            if not task.done():
                task.cancel()
        await asyncio.gather(sender, receiver, return_exceptions=True)


async def run_voice_ws_session(
    *,
    ws_url: str,
    token: str,
    interview_id: str,
    input_mode: str,
    consent_accepted: bool,
    question_id: str | None = None,
    max_seconds: int = 25,
    output_device: int | None = None,
    timeouts: PhaseTimeouts | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> HarnessSessionState:
    """Connect to the voice WebSocket, manage turn lifecycle, and play TTS safely."""
    import websockets

    if timeouts is not None:
        cfg = timeouts
    elif builtins.input is _ORIG_BUILTIN_INPUT:
        cfg = PhaseTimeouts()
    else:
        cfg = PhaseTimeouts(tts_min_spacing_seconds=0.0)
    loop = asyncio.get_running_loop()
    audio_q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=64)
    callback_sem = threading.BoundedSemaphore(64)
    overflow_event = asyncio.Event()
    recording_active = threading.Event()
    state = HarnessSessionState(expected_question_id=question_id, input_mode=input_mode)
    on_audio = _make_audio_callback(loop, audio_q, callback_sem, overflow_event, state, recording_active)

    async with websockets.connect(ws_url, open_timeout=15) as ws:
        await ws.send(json.dumps(build_auth_payload(token)))
        if not await _await_ws_question(ws, state, interview_id):
            if state.phase == TurnPhase.FAILED and state.failure_reason:
                raise RuntimeError(state.failure_reason)
            return state
        await ws.send(json.dumps(build_start_payload(state.question_id or "", input_mode, consent_accepted)))
        if input_mode == "voice_to_voice" and state.initial_response_id:
            if not await _await_and_play_initial_question(ws, state, interview_id, output_device, clock=clock):
                return state
        await _record_and_complete_turn(
            ws, state, interview_id, audio_q, overflow_event, on_audio, max_seconds,
            recording_active, timeouts=cfg, clock=clock,
        )
    if state.pending_audio_wav is not None and (state.evaluation_received or not state.recording_failed):
        try:
            await play_wav_async(state.pending_audio_wav, output_device=output_device, allow_non_cancellable_fallback=False)
        except BaseException as exc:
            if not state.evaluation_received:
                state.phase = TurnPhase.FAILED
            state.failure_reason = f"Post-evaluation playback failed (answer was evaluated): {exc}"
            print(f"\n[Playback Error]: {state.failure_reason}")
            raise
    if state.phase == TurnPhase.COMPLETED and not state.evaluation_received and state.initial_response_id is not None:
        state.phase = TurnPhase.FAILED
        state.failure_reason = "Session ended without interview evaluation."
    print(f"\n[Turn Status]: {state.phase.value}")
    if state.failure_reason and not state.evaluation_received:
        print(f"[Turn Failure]: {state.failure_reason}")
    return state


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for manual microphone acceptance testing."""
    parser = argparse.ArgumentParser(description="InterviewForge CLI voice WebSocket acceptance harness.")
    parser.add_argument("--interview-id", required=True)
    parser.add_argument("--mode", choices=("voice_to_text", "voice_to_voice"), default="voice_to_text")
    parser.add_argument("--question-id", default=None)
    parser.add_argument("--ws-url", default=None)
    parser.add_argument("--token-env", default="IF_VOICE_BEARER_TOKEN")
    parser.add_argument("--consent", action="store_true", help="Explicit consent for cloud speech processing.")
    parser.add_argument("--max-seconds", type=int, default=25)
    parser.add_argument("--output-device", type=int, default=None)
    args = parser.parse_args(argv)
    token = os.environ.get(args.token_env, "").strip()
    if not token:
        print(f"ERROR: Set {args.token_env} in your shell before running.", file=sys.stderr)
        return 1
    ws_url = args.ws_url or f"ws://127.0.0.1:8000/interviews/{args.interview_id}/voice"
    try:
        asyncio.run(run_voice_ws_session(
            ws_url=ws_url, token=token, interview_id=args.interview_id,
            input_mode=args.mode, consent_accepted=args.consent,
            question_id=args.question_id, max_seconds=args.max_seconds,
            output_device=args.output_device,
        ))
    except (TimeoutError, RuntimeError, KeyboardInterrupt) as exc:
        print(f"\n[Turn Aborted]: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
