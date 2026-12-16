"""Bounded single-request live smoke test for Gemini TTS (Phase 13A.8.1)."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass
import io
import json
import os
from pathlib import Path
import sys
import time
import wave

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.speech.audio_codec import process_synthesized_audio  # noqa: E402
from app.ai.speech.exceptions import VoiceConfigurationError, VoiceError  # noqa: E402
from app.ai.speech.gemini_stt import VoiceExecutionGuard  # noqa: E402
from app.ai.speech.gemini_tts import GeminiTTSProvider  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402

SYNTHETIC_INTERVIEWER_TEXT = (
    "Welcome to InterviewForge AI. Please explain how retrieval augmented generation works."
)
MAX_INPUT_WORDS = 15
MAX_OUTPUT_AUDIO_BYTES = 2_500_000


@dataclass(slots=True)
class LiveTTSSmokeReport:
    """Sanitized evidence report for bounded Gemini TTS verification."""

    model_id: str
    api_version: str
    voice_name: str
    request_count: int = 0
    retry_count: int = 0
    synthesis_succeeded: bool = False
    audio_validation_succeeded: bool = False
    provider_mime_type: str = ""
    wav_metadata: dict[str, int] | None = None
    duration_ms: int = 0
    audio_size_bytes: int = 0
    synthesis_latency_ms: float | None = None
    total_execution_ms: float = 0.0
    usage_metadata: dict[str, int] | None = None
    cleanup_completed: bool = False
    error_category: str = ""


def build_tts_smoke_settings(base: Settings, *, tts_rpd_limit: int) -> Settings:
    """Create temporary process-level Settings without modifying .env."""
    if tts_rpd_limit < 1:
        raise VoiceConfigurationError("TTS RPD limit must be >= 1.")
    data = base.model_dump()
    data.update({
        "voice_live_enabled": True,
        "voice_quota_verified": True,
        "voice_stt_rpd_limit": base.voice_stt_rpd_limit or 1,
        "voice_tts_rpd_limit": tts_rpd_limit,
        "voice_tts_max_concurrency": 1,
        "voice_tts_max_output_bytes": MAX_OUTPUT_AUDIO_BYTES,
    })
    return Settings.model_validate(data)


def validate_tts_authorization(*, cli_authorized: bool, env: dict[str, str], settings: Settings) -> None:
    """Fail closed unless explicit CLI, env, free-tier, and API key checks pass."""
    if not cli_authorized or env.get("INTERVIEWFORGE_LIVE_TTS_AUTHORIZED") != "1":
        raise VoiceConfigurationError(
            "Live TTS verification requires --authorize-live-tts and INTERVIEWFORGE_LIVE_TTS_AUTHORIZED=1."
        )
    if env.get("INTERVIEWFORGE_FREE_TIER_CONFIRMED") != "1":
        raise VoiceConfigurationError("Free-tier confirmation INTERVIEWFORGE_FREE_TIER_CONFIRMED=1 is required.")
    if not settings.voice_quota_verified or settings.voice_tts_rpd_limit is None:
        raise VoiceConfigurationError("Verified voice quota and TTS RPD limit are required.")
    if len(SYNTHETIC_INTERVIEWER_TEXT.split()) > MAX_INPUT_WORDS:
        raise VoiceConfigurationError("Synthetic interviewer text exceeds 15-word cap.")
    settings.require_gemini_api_key()


def _verify_wav_bytes(wav_bytes: bytes) -> dict[str, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return {
            "channels": wf.getnchannels(),
            "sample_width_bytes": wf.getsampwidth(),
            "sample_rate_hz": wf.getframerate(),
            "frame_count": wf.getnframes(),
        }


async def _execute_tts_smoke_call(
    provider: GeminiTTSProvider,
    guard: VoiceExecutionGuard,
    settings: Settings,
    report: LiveTTSSmokeReport,
    start_ts: float,
    play_callback: Callable[[bytes], None] | None,
) -> None:
    await guard.check_and_reserve_tts_request()
    report.request_count = 1
    async with guard.tts_semaphore:
        resp = await provider._call_gemini_tts(SYNTHETIC_INTERVIEWER_TEXT, voice_name=settings.voice_tts_voice_name)
    report.synthesis_latency_ms = round((time.monotonic() - start_ts) * 1000.0, 2)
    usage = getattr(resp, "usage_metadata", None)
    toks = getattr(usage, "total_token_count", 0) if usage is not None else 0
    if isinstance(toks, int) and toks > 0:
        guard.reconcile_tts_usage(toks)
    raw_bytes, mime_type = provider._extract_audio_part(resp)
    report.provider_mime_type = mime_type
    report.synthesis_succeeded = True
    audio = process_synthesized_audio(raw_bytes, mime_type=mime_type, max_bytes=MAX_OUTPUT_AUDIO_BYTES)
    report.wav_metadata = _verify_wav_bytes(audio.wav_bytes)
    report.duration_ms = audio.duration_ms
    report.audio_size_bytes = audio.audio_size_bytes
    report.audio_validation_succeeded = True
    if play_callback is not None:
        play_callback(audio.wav_bytes)


async def run_bounded_live_tts_smoke(
    *,
    settings: Settings,
    cli_authorized: bool,
    env: dict[str, str] | None = None,
    guard: VoiceExecutionGuard | None = None,
    provider_factory: Callable[[Settings, VoiceExecutionGuard], GeminiTTSProvider] | None = None,
    total_timeout_seconds: float = 25.0,
    play_callback: Callable[[bytes], None] | None = None,
) -> LiveTTSSmokeReport:
    """Execute at most one bounded unary Gemini TTS request."""
    environ = env if env is not None else dict(os.environ)
    validate_tts_authorization(cli_authorized=cli_authorized, env=environ, settings=settings)
    active_guard = guard or VoiceExecutionGuard(settings)
    provider = provider_factory(settings, active_guard) if provider_factory else GeminiTTSProvider(settings, guard=active_guard)
    report = LiveTTSSmokeReport(
        model_id=settings.voice_tts_model,
        api_version=settings.voice_api_version,
        voice_name=settings.voice_tts_voice_name,
    )
    start_ts = time.monotonic()
    try:
        await asyncio.wait_for(
            _execute_tts_smoke_call(provider, active_guard, settings, report, start_ts, play_callback),
            timeout=total_timeout_seconds,
        )
    except asyncio.TimeoutError:
        report.error_category = "tts_smoke_timeout"
    except asyncio.CancelledError:
        report.error_category = "tts_smoke_cancelled"
        raise
    except VoiceError as exc:
        report.error_category = exc.error_code
    except Exception:  # noqa: BLE001
        report.error_category = "unexpected_tts_smoke_error"
    finally:
        await provider.close()
        report.cleanup_completed = True
        report.total_execution_ms = round((time.monotonic() - start_ts) * 1000.0, 2)
        report.usage_metadata = {
            "tts_requests_used": active_guard.tts_requests_used,
            "tts_tokens_used": active_guard.tts_tokens_used,
        }
    return report


def _play_in_memory_windows(wav_bytes: bytes) -> None:
    import winsound

    winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)


def main() -> int:
    parser = argparse.ArgumentParser(description="Bounded single-request Gemini TTS smoke test.")
    parser.add_argument("--authorize-live-tts", action="store_true", help="Explicitly authorize 1 live Gemini TTS call.")
    parser.add_argument("--tts-rpd-limit", type=int, default=1, help="Temporary process-local TTS RPD limit (default 1).")
    parser.add_argument("--play-local", action="store_true", help="Optionally play synthesized WAV in memory on Windows.")
    args = parser.parse_args()
    smoke_cfg = build_tts_smoke_settings(get_settings(), tts_rpd_limit=args.tts_rpd_limit)
    cb = _play_in_memory_windows if args.play_local else None
    report = asyncio.run(run_bounded_live_tts_smoke(settings=smoke_cfg, cli_authorized=args.authorize_live_tts, play_callback=cb))
    print(json.dumps(asdict(report), indent=2))
    return 0 if report.synthesis_succeeded and report.audio_validation_succeeded and not report.error_category else 1


if __name__ == "__main__":
    raise SystemExit(main())
