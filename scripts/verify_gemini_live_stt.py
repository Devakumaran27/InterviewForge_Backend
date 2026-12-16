"""Bounded single-attempt live smoke test for Gemini Live STT (Phase 13A.4.1)."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any
import wave

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.speech.exceptions import VoiceConfigurationError, VoiceError  # noqa: E402
from app.ai.speech.gemini_stt import GeminiStreamingSTTProvider, VoiceExecutionGuard  # noqa: E402
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402

EXPECTED_PHRASE = "Python supports asynchronous programming."
MAX_AUDIO_SECONDS = 3.0
SAMPLE_RATE = 16000
MAX_AUDIO_BYTES = int(MAX_AUDIO_SECONDS * SAMPLE_RATE * 2)
CHUNK_BYTES = 3200  # 100 ms of 16 kHz mono PCM16


@dataclass(slots=True)
class LiveSTTSmokeReport:
    """Sanitized evidence report for bounded Gemini Live STT verification."""

    model_id: str
    api_version: str
    connection_attempts: int = 0
    connection_succeeded: bool = False
    recognition_succeeded: bool = False
    finalization_succeeded: bool = False
    transcription_succeeded: bool = False
    audio_duration_seconds: float = 0.0
    bytes_transmitted: int = 0
    event_types_received: list[str] | None = None
    partial_transcript_available: bool = False
    final_transcript_available: bool = False
    expected_phrase: str = EXPECTED_PHRASE
    actual_transcript: str = ""
    time_to_first_transcription_ms: float | None = None
    total_execution_ms: float = 0.0
    cleanup_completed: bool = False
    retry_count: int = 0
    error_category: str = ""
    quota_usage: dict[str, int] | None = None


def synthesize_windows_pcm16(phrase: str = EXPECTED_PHRASE) -> bytes:
    """Synthesize <= 3s of 16 kHz mono PCM16 speech via Windows SAPI."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "fixture.wav"
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
            "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
            "[System.Speech.AudioFormat.AudioChannel]::Mono); "
            f"$s.SetOutputToWaveFile('{wav_path}', $fmt); "
            f"$s.Speak('{phrase}'); $s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True, timeout=15)
        with wave.open(str(wav_path), "rb") as wf:
            pcm = wf.readframes(wf.getnframes())
    return pcm[:MAX_AUDIO_BYTES]


def build_smoke_settings(base: Settings, *, stt_rpd_limit: int) -> Settings:
    """Create temporary process-local Settings without modifying .env."""
    if stt_rpd_limit < 1:
        raise VoiceConfigurationError("STT RPD limit must be >= 1.")
    data = base.model_dump()
    data.update({
        "voice_live_enabled": True,
        "voice_quota_verified": True,
        "voice_stt_rpd_limit": stt_rpd_limit,
        "voice_tts_rpd_limit": base.voice_tts_rpd_limit or 1,
        "voice_max_concurrent_sessions": 1,
    })
    return Settings.model_validate(data)


def validate_authorization(*, cli_authorized: bool, env: dict[str, str], settings: Settings) -> None:
    """Fail closed unless explicit CLI, env, free-tier, and API key checks pass."""
    if not cli_authorized or env.get("INTERVIEWFORGE_LIVE_STT_AUTHORIZED") != "1":
        raise VoiceConfigurationError("Live STT verification requires --authorize-live-stt and INTERVIEWFORGE_LIVE_STT_AUTHORIZED=1.")
    if env.get("INTERVIEWFORGE_FREE_TIER_CONFIRMED") != "1":
        raise VoiceConfigurationError("Free-tier confirmation INTERVIEWFORGE_FREE_TIER_CONFIRMED=1 is required.")
    if not settings.voice_quota_verified or settings.voice_stt_rpd_limit is None:
        raise VoiceConfigurationError("Verified voice quota and RPD limit are required.")
    settings.require_gemini_api_key()


async def _collect_events(provider: GeminiStreamingSTTProvider, report: LiveSTTSmokeReport, start_ts: float) -> None:
    if report.event_types_received is None:
        report.event_types_received = []
    async for ev in provider.receive_events():
        if not isinstance(ev, ProviderEvent):
            continue
        report.event_types_received.append(ev.event_type.value)
        if ev.event_type in (ProviderEventType.TRANSCRIPT_FRAGMENT, ProviderEventType.PARTIAL_TRANSCRIPT) and ev.text:
            report.partial_transcript_available = True
            report.actual_transcript = ev.cumulative_text or ev.text
            report.recognition_succeeded = bool(report.actual_transcript.strip())
            report.transcription_succeeded = report.recognition_succeeded
            if report.time_to_first_transcription_ms is None:
                report.time_to_first_transcription_ms = round((time.monotonic() - start_ts) * 1000.0, 2)
        elif ev.event_type == ProviderEventType.FINAL_TRANSCRIPT:
            report.final_transcript_available = True
            report.finalization_succeeded = True
            report.actual_transcript = ev.cumulative_text or ev.text or report.actual_transcript
            report.recognition_succeeded = bool(report.actual_transcript.strip())
            report.transcription_succeeded = report.recognition_succeeded
            if report.time_to_first_transcription_ms is None:
                report.time_to_first_transcription_ms = round((time.monotonic() - start_ts) * 1000.0, 2)
        elif ev.event_type == ProviderEventType.TURN_COMPLETE:
            report.finalization_succeeded = True
        elif ev.event_type == ProviderEventType.PROVIDER_ERROR:
            report.error_category = ev.error_code or "provider_error"
            break


async def run_bounded_live_stt_smoke(
    *,
    settings: Settings,
    cli_authorized: bool,
    env: dict[str, str] | None = None,
    guard: VoiceExecutionGuard | None = None,
    provider_factory: Callable[[Settings, VoiceExecutionGuard], GeminiStreamingSTTProvider] | None = None,
    pcm_synthesizer: Callable[[str], bytes] = synthesize_windows_pcm16,
    total_timeout_seconds: float = 20.0,
) -> LiveSTTSmokeReport:
    """Execute at most one bounded live Gemini STT smoke test."""
    environ = env if env is not None else dict(os.environ)
    validate_authorization(cli_authorized=cli_authorized, env=environ, settings=settings)
    active_guard = guard or VoiceExecutionGuard(settings)
    provider = provider_factory(settings, active_guard) if provider_factory else GeminiStreamingSTTProvider(settings, guard=active_guard)
    report = LiveSTTSmokeReport(model_id=settings.voice_stt_model, api_version=settings.voice_api_version, event_types_received=[])
    start_ts = time.monotonic()
    recv_task: asyncio.Task[None] | None = None
    try:
        pcm = pcm_synthesizer(EXPECTED_PHRASE)[:MAX_AUDIO_BYTES]
        report.audio_duration_seconds = round(len(pcm) / (SAMPLE_RATE * 2), 3)
        report.connection_attempts = 1
        await provider.open_session(interview_id="smoke_stt_01", question_id="smoke_q1")
        report.connection_succeeded = True
        recv_task = asyncio.create_task(_collect_events(provider, report, start_ts))
        for offset in range(0, len(pcm), CHUNK_BYTES):
            chunk = pcm[offset : offset + CHUNK_BYTES]
            await provider.send_audio_chunk(chunk, sample_rate=SAMPLE_RATE)
            report.bytes_transmitted += len(chunk)
        await provider.finalize_turn(was_manual=True)
        await asyncio.wait_for(recv_task, timeout=total_timeout_seconds)
    except asyncio.TimeoutError:
        report.error_category = "smoke_timeout"
    except VoiceError as exc:
        report.error_category = exc.error_code
    except Exception:  # noqa: BLE001
        report.error_category = "unexpected_smoke_error"
    finally:
        if recv_task is not None and not recv_task.done():
            recv_task.cancel()
            await asyncio.gather(recv_task, return_exceptions=True)
        await provider.close()
        report.cleanup_completed = True
        report.total_execution_ms = round((time.monotonic() - start_ts) * 1000.0, 2)
        report.quota_usage = {"stt_sessions_used": active_guard.stt_sessions_used}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Bounded single-attempt Gemini Live STT smoke test.")
    parser.add_argument("--authorize-live-stt", action="store_true", help="Explicitly authorize 1 live Gemini STT attempt.")
    parser.add_argument("--stt-rpd-limit", type=int, default=1, help="Temporary process-local STT RPD limit (default 1).")
    args = parser.parse_args()
    smoke_settings = build_smoke_settings(get_settings(), stt_rpd_limit=args.stt_rpd_limit)
    report = asyncio.run(run_bounded_live_stt_smoke(settings=smoke_settings, cli_authorized=args.authorize_live_stt))
    print(json.dumps(asdict(report), indent=2))
    return 0 if report.connection_succeeded and report.transcription_succeeded and not report.error_category else 1


if __name__ == "__main__":
    raise SystemExit(main())
