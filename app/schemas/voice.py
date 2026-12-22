"""Strict Pydantic WebSocket event contracts for Phase 13A voice streaming."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from app.schemas.core_ai import AnswerInputMode


class _StrictVoiceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClientAuthEvent(_StrictVoiceModel):
    """First-frame authentication event for browser WebSocket clients."""

    type: Literal["auth"] = "auth"
    token: str = Field(..., min_length=1, max_length=2048)


class ClientStartRecordingEvent(_StrictVoiceModel):
    """Initialize a turn recording after explicit cloud-processing consent."""

    type: Literal["start_recording"] = "start_recording"
    question_id: str = Field(..., min_length=1, max_length=128)
    input_mode: Literal[AnswerInputMode.VOICE_TO_TEXT, AnswerInputMode.VOICE_TO_VOICE]
    consent_accepted: bool
    sample_rate: int = Field(default=16000, ge=16000, le=16000)
    channels: int = Field(default=1, ge=1, le=1)
    require_recording_ready: bool = False


class ClientAudioChunkEvent(_StrictVoiceModel):
    """Structured base64 PCM16 audio chunk event."""

    type: Literal["audio_chunk"] = "audio_chunk"
    sequence: int = Field(..., ge=0)
    pcm16_base64: str = Field(..., min_length=4, max_length=131072)
    sample_rate: int = Field(default=16000, ge=16000, le=16000)


class ClientManualCompleteEvent(_StrictVoiceModel):
    """Manual end-of-speech completion fallback."""

    type: Literal["manual_complete"] = "manual_complete"
    question_id: str = Field(..., min_length=1, max_length=128)


class ClientStopRecordingEvent(_StrictVoiceModel):
    """Cancel or stop active recording without evaluation."""

    type: Literal["stop_recording"] = "stop_recording"
    question_id: str = Field(..., min_length=1, max_length=128)


class ClientConfirmTranscriptEvent(_StrictVoiceModel):
    """Explicit candidate confirmation (with optional text edit) for unconfirmed transcripts."""

    type: Literal["confirm_transcript"] = "confirm_transcript"
    interview_id: str = Field(..., min_length=1, max_length=128)
    recording_id: str = Field(..., min_length=1, max_length=128)
    question_id: str = Field(..., min_length=1, max_length=128)
    revision: int = Field(..., ge=1)
    transcript: str | None = Field(default=None, min_length=1, max_length=20000)


class ClientRetryEvaluationEvent(_StrictVoiceModel):
    """Idempotent evaluation retry for a transient failure on an already-confirmed transcript."""

    type: Literal["retry_evaluation"] = "retry_evaluation"
    interview_id: str = Field(..., min_length=1, max_length=128)
    submission_id: str = Field(..., min_length=1, max_length=128)
    question_id: str = Field(..., min_length=1, max_length=128)
    recording_id: str = Field(..., min_length=1, max_length=128)


class ClientPingEvent(_StrictVoiceModel):
    """Client heartbeat ping."""

    type: Literal["ping"] = "ping"
    timestamp_ms: int | None = Field(default=None, ge=0)


InboundVoiceEvent = Annotated[
    Union[
        ClientAuthEvent,
        ClientStartRecordingEvent,
        ClientAudioChunkEvent,
        ClientManualCompleteEvent,
        ClientStopRecordingEvent,
        ClientConfirmTranscriptEvent,
        ClientRetryEvaluationEvent,
        ClientPingEvent,
    ],
    Field(discriminator="type"),
]
_INBOUND_EVENT_ADAPTER: TypeAdapter[InboundVoiceEvent] = TypeAdapter(InboundVoiceEvent)


def parse_inbound_voice_event(payload: dict[str, Any]) -> InboundVoiceEvent:
    """Validate and parse an inbound client WebSocket JSON event."""
    return _INBOUND_EVENT_ADAPTER.validate_python(payload)


class ServerSessionReadyEvent(_StrictVoiceModel):
    """Emitted once WebSocket authentication and session ownership succeed."""

    type: Literal["session_ready"] = "session_ready"
    interview_id: str
    max_audio_seconds: int
    sample_rate: int = 16000
    channels: int = 1
    live_voice_enabled: bool = False
    cloud_processing_disclosure: str = (
        "Audio is streamed to external Gemini speech services for real-time transcription "
        "and synthesis; raw audio is not permanently stored by InterviewForge AI."
    )


class ServerRecordingReadyEvent(_StrictVoiceModel):
    """Emitted once speech provider initialization succeeds and audio streaming is accepted."""

    type: Literal["recording_ready"] = "recording_ready"
    interview_id: str
    recording_id: str
    question_id: str
    sample_rate: int = 16000
    channels: int = 1


class ServerAudioAckEvent(_StrictVoiceModel):
    """Acknowledges accepted PCM16 audio frame."""

    type: Literal["audio_ack"] = "audio_ack"
    sequence: int = Field(..., ge=0)
    queued_chunks: int = Field(..., ge=0)
    total_bytes: int = Field(..., ge=0)


class ServerPongEvent(_StrictVoiceModel):
    """Server heartbeat pong."""

    type: Literal["pong"] = "pong"
    timestamp_ms: int | None = None


class ServerErrorEvent(_StrictVoiceModel):
    """Sanitized error event."""

    type: Literal["error"] = "error"
    error_code: str
    message: str
    recoverable: bool = True
    retryable_evaluation: bool = False
    submission_id: str | None = None
    question_id: str | None = None
    recording_id: str | None = None


class ServerVoiceFallbackEvent(_StrictVoiceModel):
    """Signals safe degradation to text_to_text or voice_to_text."""

    type: Literal["voice_fallback"] = "voice_fallback"
    degraded_to: Literal["text_to_text", "voice_to_text"]
    reason_code: str
    message: str


class ServerSessionClosedEvent(_StrictVoiceModel):
    """Emitted prior to controlled WebSocket shutdown."""

    type: Literal["session_closed"] = "session_closed"
    reason: str
    completed_safely: bool = True


class ServerPartialTranscriptEvent(_StrictVoiceModel):
    """Real-time non-final candidate transcript snapshot."""

    type: Literal["partial_transcript"] = "partial_transcript"
    interview_id: str
    recording_id: str
    event_id: str
    sequence_number: int = Field(..., ge=0)
    transcript: str
    revision: int = Field(..., ge=1)
    is_final: Literal[False] = False
    timestamp: str


class ServerFinalTranscriptEvent(_StrictVoiceModel):
    """Immutable finalized candidate transcript event."""

    type: Literal["final_transcript"] = "final_transcript"
    interview_id: str
    recording_id: str
    event_id: str
    sequence_number: int = Field(..., ge=0)
    transcript: str
    revision: int = Field(..., ge=1)
    is_final: Literal[True] = True
    timestamp: str
    finalization_source: str = "provider_final"
    completion_reason: str = "manual_complete"


class ServerTranscriptConfirmationRequiredEvent(_StrictVoiceModel):
    """Emitted when provider finalization is unavailable and explicit confirmation is required."""

    type: Literal["transcript_confirmation_required"] = "transcript_confirmation_required"
    interview_id: str
    recording_id: str
    event_id: str
    sequence_number: int = Field(..., ge=0)
    transcript: str
    revision: int = Field(..., ge=1)
    is_final: Literal[False] = False
    timestamp: str
    finalization_source: str = "provider_unconfirmed"
    completion_reason: str = "finalization_unavailable"


# Reserved / neutral Phase 13A.7+ event contracts
class ServerConceptProgressEvent(_StrictVoiceModel):
    """Candidate-safe neutral concept tracking status (no concepts, counts, or scores)."""

    type: Literal["concept_progress"] = "concept_progress"
    interview_id: str
    recording_id: str
    question_id: str
    status: Literal["tracking_active", "tracking_disabled"]
    revision: int = Field(..., ge=0)
    timestamp: str


class ServerInterviewResponseEvent(_StrictVoiceModel):
    """Candidate-safe adaptive interview turn response after finalized evaluation."""

    type: Literal["interview_response"] = "interview_response"
    interview_id: str
    question_id: str | None = None
    submission_id: str
    response_id: str
    interview_status: str
    candidate_safe_feedback: str
    adaptive_decision_explanation: str = ""
    next_question_text: str | None = None
    difficulty: str | None = None
    round_number: int | None = None
    completed_scored_rounds: int = Field(..., ge=0)
    planned_rounds: int = Field(..., ge=8)
    is_completed: bool = False
    timestamp: str


class ServerCurrentQuestionEvent(_StrictVoiceModel):
    """Candidate-safe active question delivered on WebSocket connection."""

    type: Literal["current_question"] = "current_question"
    interview_id: str
    question_id: str
    question_text: str
    difficulty: str
    round_number: int = Field(..., ge=1)
    response_id: str
    timestamp: str


class ServerSubmissionStartedEvent(_StrictVoiceModel):
    """Indicates finalized transcript submission has entered workflow evaluation."""

    type: Literal["submission_started"] = "submission_started"
    interview_id: str
    recording_id: str
    question_id: str
    submission_id: str
    timestamp: str


class ServerSubmissionAcceptedEvent(_StrictVoiceModel):
    """Indicates workflow evaluation committed safely."""

    type: Literal["submission_accepted"] = "submission_accepted"
    interview_id: str
    recording_id: str
    question_id: str
    submission_id: str
    consumed_scored_round: bool
    completed_scored_rounds: int = Field(..., ge=0)
    timestamp: str


class ServerInterviewCompletedEvent(_StrictVoiceModel):
    """Indicates the interview reached completion and final assessment is ready."""

    type: Literal["interview_completed"] = "interview_completed"
    interview_id: str
    submission_id: str
    completed_scored_rounds: int = Field(..., ge=0)
    planned_rounds: int = Field(..., ge=8)
    timestamp: str


class ApprovedInterviewerResponse(_StrictVoiceModel):
    """Trusted server-side interviewer text approved for candidate-facing TTS."""

    interview_id: str = Field(..., min_length=1, max_length=128)
    response_id: str = Field(..., min_length=1, max_length=128)
    response_kind: Literal["question", "follow_up", "redirection", "introduction", "completion"]
    text: str = Field(..., min_length=1, max_length=8192)
    recording_id: str | None = Field(default=None, max_length=128)


class ServerAudioResponseEvent(_StrictVoiceModel):
    """Candidate-safe unary synthesized WAV audio response event."""

    type: Literal["audio_response"] = "audio_response"
    interview_id: str
    recording_id: str | None = None
    response_id: str
    event_id: str
    sequence_number: int = Field(..., ge=0)
    audio_content: str
    mime_type: Literal["audio/wav"] = "audio/wav"
    sample_rate_hz: int = Field(..., ge=8000, le=48000)
    channels: int = Field(default=1, ge=1, le=2)
    sample_width_bytes: int = Field(default=2, ge=1, le=4)
    duration_ms: int = Field(..., ge=1)
    audio_size_bytes: int = Field(..., ge=1)
    timestamp: str
