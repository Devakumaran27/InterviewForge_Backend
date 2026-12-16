"""Typed internal provider events and recording lifecycle state machine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from app.ai.speech.exceptions import VoicePayloadError


class RecordingState(StrEnum):
    """Explicit lifecycle states for a voice turn recording."""

    IDLE = "idle"
    INITIALIZING = "initializing"
    STREAMING = "streaming"
    DRAINING = "draining"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


_ALLOWED_TRANSITIONS: dict[RecordingState, frozenset[RecordingState]] = {
    RecordingState.IDLE: frozenset({RecordingState.INITIALIZING, RecordingState.CANCELLED}),
    RecordingState.INITIALIZING: frozenset({RecordingState.STREAMING, RecordingState.FAILED, RecordingState.CANCELLED}),
    RecordingState.STREAMING: frozenset({RecordingState.DRAINING, RecordingState.CANCELLED, RecordingState.FAILED}),
    RecordingState.DRAINING: frozenset({RecordingState.FINALIZING, RecordingState.CANCELLED, RecordingState.FAILED}),
    RecordingState.FINALIZING: frozenset({RecordingState.COMPLETED, RecordingState.CANCELLED, RecordingState.FAILED}),
    RecordingState.COMPLETED: frozenset({RecordingState.IDLE}),
    RecordingState.CANCELLED: frozenset({RecordingState.IDLE}),
    RecordingState.FAILED: frozenset({RecordingState.IDLE}),
}


def validate_recording_transition(current: RecordingState, target: RecordingState) -> RecordingState:
    """Validate and return the next RecordingState or raise VoicePayloadError."""
    if target not in _ALLOWED_TRANSITIONS.get(current, frozenset()):
        raise VoicePayloadError(f"Invalid recording state transition: {current} -> {target}.")
    return target


class ProviderEventType(StrEnum):
    """Typed internal events emitted by StreamingSTTProvider implementations."""

    TRANSCRIPT_FRAGMENT = "transcript_fragment"
    PARTIAL_TRANSCRIPT = "partial_transcript"
    FINAL_TRANSCRIPT = "final_transcript"
    ACTIVITY_START = "activity_start"
    ACTIVITY_END = "activity_end"
    TURN_COMPLETE = "turn_complete"
    INTERRUPTED = "interrupted"
    GO_AWAY = "go_away"
    PROVIDER_ERROR = "provider_error"
    SESSION_CLOSED = "session_closed"


@dataclass(frozen=True, slots=True)
class ProviderEvent:
    """Internal typed event from a streaming speech provider."""

    event_type: ProviderEventType
    text: str = ""
    cumulative_text: str = ""
    is_final: bool = False
    sequence: int = 0
    time_left: str = ""
    error_code: str = ""
    message: str = ""
    recoverable: bool = True
