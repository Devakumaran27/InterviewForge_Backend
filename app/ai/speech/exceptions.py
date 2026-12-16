"""Typed exceptions for Phase 13A voice streaming infrastructure."""

from __future__ import annotations


class VoiceError(Exception):
    """Base sanitized exception for voice streaming."""

    def __init__(self, message: str, *, error_code: str = "voice_error", recoverable: bool = True) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.recoverable = recoverable


class VoiceAuthenticationError(VoiceError):
    """Raised when WebSocket authentication, origin, or ownership fails."""

    def __init__(self, message: str = "Unauthorized voice session.", *, error_code: str = "voice_unauthorized") -> None:
        super().__init__(message, error_code=error_code, recoverable=False)


class VoiceConsentError(VoiceError):
    """Raised when cloud audio processing consent is missing or declined."""

    def __init__(self, message: str = "Explicit cloud audio consent is required.") -> None:
        super().__init__(message, error_code="consent_required", recoverable=True)


class VoiceBackpressureError(VoiceError):
    """Raised when the bounded audio queue or byte ceiling is saturated."""

    def __init__(self, message: str = "Audio buffer capacity reached; slow down.") -> None:
        super().__init__(message, error_code="audio_backpressure", recoverable=True)


class VoiceSessionLimitError(VoiceError):
    """Raised on duplicate interview voice session or global concurrency cap."""

    def __init__(self, message: str = "Voice session limit reached.", *, error_code: str = "voice_session_limit") -> None:
        super().__init__(message, error_code=error_code, recoverable=False)


class VoicePayloadError(VoiceError):
    """Raised on malformed, out-of-order, or unsupported audio frames."""

    def __init__(self, message: str = "Invalid voice event or audio frame.", *, error_code: str = "invalid_voice_payload") -> None:
        super().__init__(message, error_code=error_code, recoverable=True)


class VoiceTimeoutError(VoiceError):
    """Raised on WebSocket auth, idle, or connection timeout."""

    def __init__(self, message: str = "Voice session timed out.", *, error_code: str = "voice_timeout") -> None:
        super().__init__(message, error_code=error_code, recoverable=False)


class VoiceConfigurationError(VoiceError):
    """Raised when voice configuration or live enablement fails closed."""

    def __init__(self, message: str = "Voice provider configuration is invalid or disabled.") -> None:
        super().__init__(message, error_code="voice_configuration_error", recoverable=False)


class VoiceProviderError(VoiceError):
    """Raised on sanitized upstream speech provider failures."""

    def __init__(self, message: str = "Speech provider failure.", *, error_code: str = "voice_provider_error", recoverable: bool = True) -> None:
        super().__init__(message, error_code=error_code, recoverable=recoverable)


class VoiceQuotaExhaustedError(VoiceProviderError):
    """Raised on HTTP 429 / resource-exhausted or local voice quota ceiling."""

    def __init__(self, message: str = "Voice free-tier quota exhausted.") -> None:
        super().__init__(message, error_code="voice_quota_exhausted", recoverable=True)


class VoiceQuotaStoreError(VoiceProviderError):
    """Raised when persistent voice quota storage is unavailable or locked."""

    def __init__(self, message: str = "Voice quota storage unavailable.") -> None:
        super().__init__(message, error_code="voice_quota_store_error", recoverable=True)


class VoiceAudioFormatError(VoiceError):
    """Raised when synthesized or incoming audio fails format/size validation."""

    def __init__(self, message: str = "Invalid or unsupported audio format.") -> None:
        super().__init__(message, error_code="invalid_audio_format", recoverable=True)


class VoiceSynthesisError(VoiceProviderError):
    """Raised when Gemini TTS synthesis fails or returns empty/invalid audio."""

    def __init__(self, message: str = "Speech synthesis unavailable.", *, error_code: str = "tts_unavailable") -> None:
        super().__init__(message, error_code=error_code, recoverable=True)
