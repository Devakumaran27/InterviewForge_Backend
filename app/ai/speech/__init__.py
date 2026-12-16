"""Phase 13A speech streaming abstractions, buffers, and exceptions."""

from app.ai.speech.audio_buffer import BoundedAudioBuffer, QueuedAudioFrame
from app.ai.speech.audio_codec import SynthesizedAudio, process_synthesized_audio
from app.ai.speech.concept_tracker import (
    PreliminaryConceptObservation,
    PreliminaryConceptTracker,
    TrustedConceptContext,
)
from app.ai.speech.concept_tracking_worker import ConceptTrackingWorker
from app.ai.speech.exceptions import (
    VoiceAuthenticationError,
    VoiceAudioFormatError,
    VoiceBackpressureError,
    VoiceConfigurationError,
    VoiceConsentError,
    VoiceError,
    VoicePayloadError,
    VoiceProviderError,
    VoiceQuotaExhaustedError,
    VoiceSessionLimitError,
    VoiceSynthesisError,
    VoiceTimeoutError,
)
from app.ai.speech.finalization_controller import FinalizationResult, TranscriptFinalizationController
from app.ai.speech.gemini_stt import GeminiStreamingSTTProvider, VoiceExecutionGuard
from app.ai.speech.gemini_tts import GeminiTTSProvider
from app.ai.speech.provider_factory import create_stt_provider, create_tts_provider
from app.ai.speech.providers import (
    MockStreamingSTTProvider,
    MockTTSProvider,
    StreamingSTTProvider,
    TranscriptChunk,
    TTSProvider,
)
from app.ai.speech.streaming_events import (
    ProviderEvent,
    ProviderEventType,
    RecordingState,
    validate_recording_transition,
)
from app.ai.speech.streaming_pipeline import ParallelAudioPipeline
from app.ai.speech.transcript_accumulator import TranscriptAccumulator
from app.ai.speech.transcript_publisher import TranscriptPublisher

__all__ = [
    "BoundedAudioBuffer",
    "ConceptTrackingWorker",
    "FinalizationResult",
    "GeminiStreamingSTTProvider",
    "GeminiTTSProvider",
    "MockStreamingSTTProvider",
    "MockTTSProvider",
    "ParallelAudioPipeline",
    "PreliminaryConceptObservation",
    "PreliminaryConceptTracker",
    "ProviderEvent",
    "ProviderEventType",
    "QueuedAudioFrame",
    "RecordingState",
    "StreamingSTTProvider",
    "SynthesizedAudio",
    "TTSProvider",
    "TranscriptAccumulator",
    "TranscriptChunk",
    "TranscriptFinalizationController",
    "TranscriptPublisher",
    "TrustedConceptContext",
    "VoiceAudioFormatError",
    "VoiceAuthenticationError",
    "VoiceBackpressureError",
    "VoiceConfigurationError",
    "VoiceConsentError",
    "VoiceError",
    "VoiceExecutionGuard",
    "VoicePayloadError",
    "VoiceProviderError",
    "VoiceQuotaExhaustedError",
    "VoiceSessionLimitError",
    "VoiceSynthesisError",
    "VoiceTimeoutError",
    "create_stt_provider",
    "create_tts_provider",
    "process_synthesized_audio",
    "validate_recording_transition",
]
