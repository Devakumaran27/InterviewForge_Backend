"""Standard-library audio validation and PCM-to-WAV packaging for TTS."""

from __future__ import annotations

from dataclasses import dataclass
import io
import wave

from app.ai.speech.exceptions import VoiceAudioFormatError

_SUPPORTED_WAV_MIME = frozenset({"audio/wav", "audio/x-wav", "audio/wave"})
_SUPPORTED_PCM_MIME = frozenset({"audio/l16", "audio/pcm"})
_SUPPORTED_SAMPLE_RATES = frozenset({16000, 22050, 24000, 44100, 48000})
_MAX_AUDIO_DURATION_MS = 120_000


@dataclass(frozen=True, slots=True)
class SynthesizedAudio:
    """Validated WAV audio bytes and metadata."""

    wav_bytes: bytes
    mime_type: str
    sample_rate_hz: int
    channels: int
    sample_width_bytes: int
    duration_ms: int
    audio_size_bytes: int


def _parse_mime(mime_type: str) -> tuple[str, int | None]:
    parts = [p.strip().lower() for p in mime_type.split(";") if p.strip()]
    base = parts[0] if parts else ""
    rate: int | None = None
    for param in parts[1:]:
        if "=" not in param:
            continue
        key, val = (item.strip() for item in param.split("=", 1))
        if key == "rate":
            if not val.isdigit():
                raise VoiceAudioFormatError("Invalid sample rate parameter in audio MIME type.")
            rate = int(val)
        elif key == "channels" and val != "1":
            raise VoiceAudioFormatError("Only mono (1-channel) synthesized audio is supported.")
        elif key == "endianness" and val != "little":
            raise VoiceAudioFormatError("Unsupported PCM byte order; little-endian required.")
    return base, rate


def _validate_wav(wav_bytes: bytes, *, max_bytes: int) -> SynthesizedAudio:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            rate = wf.getframerate()
            nframes = wf.getnframes()
    except Exception as exc:  # noqa: BLE001
        raise VoiceAudioFormatError("Malformed WAV audio container.") from exc
    if channels != 1 or width != 2 or rate not in _SUPPORTED_SAMPLE_RATES or nframes <= 0:
        raise VoiceAudioFormatError("Unsupported WAV audio parameters.")
    if len(wav_bytes) > max_bytes:
        raise VoiceAudioFormatError("Synthesized WAV exceeds maximum allowed size.")
    duration_ms = max(1, int((nframes / rate) * 1000))
    if duration_ms > _MAX_AUDIO_DURATION_MS:
        raise VoiceAudioFormatError("Synthesized WAV duration exceeds maximum allowed limit.")
    return SynthesizedAudio(
        wav_bytes=wav_bytes,
        mime_type="audio/wav",
        sample_rate_hz=rate,
        channels=channels,
        sample_width_bytes=width,
        duration_ms=duration_ms,
        audio_size_bytes=len(wav_bytes),
    )


def _wrap_pcm_to_wav(pcm_bytes: bytes, *, sample_rate_hz: int, max_bytes: int) -> SynthesizedAudio:
    if len(pcm_bytes) < 2 or len(pcm_bytes) % 2 != 0:
        raise VoiceAudioFormatError("Raw PCM16 audio must be non-empty and 16-bit aligned.")
    if sample_rate_hz not in _SUPPORTED_SAMPLE_RATES:
        raise VoiceAudioFormatError("Unsupported PCM sample rate.")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(pcm_bytes)
    wav_bytes = buf.getvalue()
    if len(wav_bytes) > max_bytes:
        raise VoiceAudioFormatError("Packaged WAV exceeds maximum allowed size.")
    nframes = len(pcm_bytes) // 2
    duration_ms = max(1, int((nframes / sample_rate_hz) * 1000))
    if duration_ms > _MAX_AUDIO_DURATION_MS:
        raise VoiceAudioFormatError("Synthesized PCM duration exceeds maximum allowed limit.")
    return SynthesizedAudio(
        wav_bytes=wav_bytes,
        mime_type="audio/wav",
        sample_rate_hz=sample_rate_hz,
        channels=1,
        sample_width_bytes=2,
        duration_ms=duration_ms,
        audio_size_bytes=len(wav_bytes),
    )


def process_synthesized_audio(
    raw_bytes: bytes,
    *,
    mime_type: str,
    max_bytes: int,
    default_sample_rate: int = 24000,
) -> SynthesizedAudio:
    """Validate synthesized audio and normalize raw PCM16 to WAV without double headers."""
    if not raw_bytes:
        raise VoiceAudioFormatError("Synthesized audio response is empty.")
    if len(raw_bytes) > max_bytes:
        raise VoiceAudioFormatError("Synthesized audio exceeds maximum allowed size.")
    base_mime, parsed_rate = _parse_mime(mime_type)
    if raw_bytes[:4] == b"RIFF":
        if base_mime and base_mime not in _SUPPORTED_WAV_MIME:
            raise VoiceAudioFormatError(f"Mismatched WAV MIME type: '{base_mime}'.")
        return _validate_wav(raw_bytes, max_bytes=max_bytes)
    if base_mime in _SUPPORTED_PCM_MIME:
        return _wrap_pcm_to_wav(raw_bytes, sample_rate_hz=parsed_rate or default_sample_rate, max_bytes=max_bytes)
    raise VoiceAudioFormatError(f"Unsupported synthesized audio MIME type: '{base_mime}'.")
