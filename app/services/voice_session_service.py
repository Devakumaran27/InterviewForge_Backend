"""Phase 13A.2 Voice WebSocket session lifecycle, concurrency, and buffering service.

Note: Concurrency and duplicate-session tracking are process-local in-memory,
restricting deployment to a single Uvicorn worker until distributed session
coordination (e.g., Redis/PostgreSQL advisory leases) is introduced.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import time
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from app.ai.speech.audio_buffer import BoundedAudioBuffer
from app.ai.speech.concept_tracker import TrustedConceptContext
from app.ai.speech.exceptions import (
    VoiceAuthenticationError,
    VoiceBackpressureError,
    VoiceConsentError,
    VoiceError,
    VoicePayloadError,
    VoiceSessionLimitError,
    VoiceTimeoutError,
)
from app.ai.speech.providers import MockStreamingSTTProvider, StreamingSTTProvider
from app.ai.speech.streaming_pipeline import ParallelAudioPipeline
from app.config import Settings
from app.schemas.core_ai import AnswerInputMode
from app.schemas.interview import InterviewCompletedError, StaleQuestionError
from app.schemas.voice import (
    ClientAudioChunkEvent,
    ClientAuthEvent,
    ClientConfirmTranscriptEvent,
    ClientManualCompleteEvent,
    ClientPingEvent,
    ClientRetryEvaluationEvent,
    ClientStartRecordingEvent,
    ClientStopRecordingEvent,
    ServerAudioAckEvent,
    ServerErrorEvent,
    ServerPongEvent,
    ServerRecordingReadyEvent,
    ServerSessionClosedEvent,
    ServerSessionReadyEvent,
    ServerSubmissionStartedEvent,
    ServerVoiceFallbackEvent,
    parse_inbound_voice_event,
)
from app.services.interview_access_service import AuthenticationError, AuthorizationError, InterviewAccessService
from app.services.ownership_guard import authorize_interview_token
from app.services.voice_interview_bridge import (
    VoiceInterviewBridge,
    VoiceSubmissionRequest,
    stable_voice_submission_id,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PendingTranscriptConfirmation:
    """Tracks an unconfirmed transcript awaiting explicit candidate confirmation."""

    interview_id: str
    recording_id: str
    question_id: str
    revision: int
    transcript: str
    input_mode: AnswerInputMode
    expires_at_monotonic: float = field(default_factory=lambda: time.monotonic() + 300.0)


@dataclass
class PendingEvaluationRetry:
    """Preserved confirmed submission metadata eligible for idempotent evaluation retry."""

    interview_id: str
    submission_id: str
    question_id: str
    recording_id: str
    transcript: str
    revision: int
    input_mode: AnswerInputMode
    finalization_source: str
    was_manual: bool


@dataclass
class VoiceSessionState:
    """Mutable per-connection state for an authenticated voice WebSocket."""

    interview_id: str
    token: str
    buffer: BoundedAudioBuffer
    stt_provider: StreamingSTTProvider
    stt_provider_factory: Callable[[], StreamingSTTProvider] | None = None
    use_pipeline: bool = False
    pipeline: ParallelAudioPipeline | None = None
    concept_context: TrustedConceptContext | None = None
    pending_confirmation: PendingTranscriptConfirmation | None = None
    pending_retry: PendingEvaluationRetry | None = None
    synthesized_response_ids: set[str] = field(default_factory=set)
    recording: bool = False
    recording_cancelled: bool = False
    consent_accepted: bool = False
    active_question_id: str | None = None
    input_mode: AnswerInputMode | None = None
    binary_sequence: int = 0
    closed: bool = False
    last_ownership_verified_monotonic: float | None = None
    extra_tasks: list[asyncio.Task[Any]] = field(default_factory=list)


class VoiceSessionManager:
    """Manages authenticated voice WebSocket sessions with process-local limits.

    Binary PCM16 audio frames reuse connection-scoped ownership verification for
    at most 5.0 seconds (maximum streaming revocation detection delay), while
    initial auth, control frames, and finalized submissions always revalidate.
    """

    def __init__(
        self,
        settings: Settings,
        access_service: InterviewAccessService,
        *,
        emit_transcript_events: bool = False,
        throttle_interval_seconds: float = 0.2,
        bridge: VoiceInterviewBridge | None = None,
        stt_provider_factory: Callable[[], StreamingSTTProvider] | None = None,
        ownership_repo: Any | None = None,
    ) -> None:
        self._settings = settings
        self._access = access_service
        self._emit_transcript_events = emit_transcript_events
        self._throttle_interval = throttle_interval_seconds
        self._bridge = bridge
        self._stt_provider_factory = stt_provider_factory
        self._ownership_repo = ownership_repo
        self._active_interviews: set[str] = set()
        self._lock = asyncio.Lock()

    @property
    def active_session_count(self) -> int:
        return len(self._active_interviews)

    def validate_origin(self, websocket: WebSocket) -> None:
        """Reject unauthorized browser Origin headers against interview_cors_origins."""
        origin = websocket.headers.get("origin")
        if origin is None:
            return
        allowed = {item.rstrip("/") for item in self._settings.interview_cors_origins}
        if origin.rstrip("/") not in allowed:
            raise VoiceAuthenticationError("WebSocket origin is not allowed.", error_code="origin_forbidden")

    def reject_query_token(self, websocket: WebSocket) -> None:
        """Reject tokens passed via URL query parameters to prevent log leakage."""
        if "token" in websocket.query_params or "access_token" in websocket.query_params:
            raise VoiceAuthenticationError("Query-string tokens are forbidden.", error_code="query_token_forbidden")

    async def authenticate(self, websocket: WebSocket, interview_id: str) -> str:
        """Authenticate via Authorization Bearer header or bounded first-frame auth."""
        auth_header = websocket.headers.get("authorization")
        token: str | None = None
        if auth_header and auth_header.lower().startswith("bearer "):
            token = auth_header.split(" ", 1)[1].strip()
        if token is None:
            token = await self._receive_first_frame_token(websocket)
        await self._verify_token(token, interview_id)
        return token

    async def _verify_token(self, token: str, interview_id: str) -> str:
        try:
            return await authorize_interview_token(
                self._access,
                token,
                expected_interview_id=interview_id,
                ownership_repo=self._ownership_repo,
            )
        except (AuthenticationError, AuthorizationError) as exc:
            raise VoiceAuthenticationError(str(exc), error_code="invalid_token") from exc
        except RuntimeError as exc:
            raise VoiceAuthenticationError(
                "Ownership verification is temporarily unavailable.", error_code="auth_unavailable"
            ) from exc

    async def _verify_binary_frame_auth(self, state: VoiceSessionState) -> None:
        try:
            self._access.verify_session_token_claims(state.token, expected_interview_id=state.interview_id)
        except (AuthenticationError, AuthorizationError) as exc:
            self._abort_unauthorized_recording(state)
            raise VoiceAuthenticationError(str(exc), error_code="invalid_token") from exc
        now = time.monotonic()
        if state.last_ownership_verified_monotonic is not None and (now - state.last_ownership_verified_monotonic) < 5.0:
            return
        try:
            await self._verify_token(state.token, state.interview_id)
        except VoiceAuthenticationError:
            self._abort_unauthorized_recording(state)
            raise
        state.last_ownership_verified_monotonic = now

    @staticmethod
    def _abort_unauthorized_recording(state: VoiceSessionState) -> None:
        state.last_ownership_verified_monotonic = None
        state.recording = False
        state.recording_cancelled = True
        state.buffer.clear()

    async def _receive_first_frame_token(self, websocket: WebSocket) -> str:
        try:
            raw = await asyncio.wait_for(websocket.receive_json(), timeout=self._settings.voice_auth_timeout_seconds)
        except asyncio.TimeoutError as exc:
            raise VoiceTimeoutError("Authentication frame timed out.", error_code="auth_timeout") from exc
        except Exception as exc:  # noqa: BLE001
            raise VoiceAuthenticationError("Malformed authentication frame.") from exc
        if not isinstance(raw, dict):
            raise VoiceAuthenticationError("Authentication frame must be a JSON object.")
        try:
            event = parse_inbound_voice_event(raw)
        except Exception as exc:  # noqa: BLE001
            raise VoiceAuthenticationError("Invalid authentication frame.") from exc
        if not isinstance(event, ClientAuthEvent):
            raise VoiceAuthenticationError("First WebSocket frame must be 'auth'.")
        return event.token

    async def acquire_slot(self, interview_id: str) -> None:
        """Enforce single active voice session per interview and global concurrency cap."""
        async with self._lock:
            if interview_id in self._active_interviews:
                raise VoiceSessionLimitError("An active voice session already exists for this interview.")
            if len(self._active_interviews) >= self._settings.voice_max_concurrent_sessions:
                raise VoiceSessionLimitError("Maximum concurrent voice sessions reached.")
            self._active_interviews.add(interview_id)

    async def release_slot(self, interview_id: str) -> None:
        async with self._lock:
            self._active_interviews.discard(interview_id)

    def build_state(
        self,
        interview_id: str,
        *,
        token: str = "",
        stt_provider: StreamingSTTProvider | None = None,
        stt_provider_factory: Callable[[], StreamingSTTProvider] | None = None,
        concept_context: TrustedConceptContext | None = None,
    ) -> VoiceSessionState:
        """Create per-session bounded audio buffer and mock/configured STT provider."""
        buf = BoundedAudioBuffer(
            max_queue_items=self._settings.voice_audio_queue_maxsize,
            max_frame_bytes=self._settings.voice_max_audio_frame_bytes,
            max_audio_seconds=self._settings.voice_max_audio_seconds,
        )
        effective_factory = stt_provider_factory or self._stt_provider_factory
        if self._settings.voice_live_enabled and stt_provider is None and effective_factory is None:
            raise VoiceConfigurationError("Live voice mode requires a configured STT provider or factory.")
        initial_provider = stt_provider or MockStreamingSTTProvider()
        return VoiceSessionState(
            interview_id=interview_id,
            token=token,
            buffer=buf,
            stt_provider=initial_provider,
            stt_provider_factory=effective_factory,
            use_pipeline=(stt_provider is not None) or (effective_factory is not None) or self._settings.voice_live_enabled,
            concept_context=concept_context,
        )

    async def run_session(
        self,
        websocket: WebSocket,
        interview_id: str,
        stt_provider: StreamingSTTProvider | None = None,
        concept_context: TrustedConceptContext | None = None,
        stt_provider_factory: Callable[[], StreamingSTTProvider] | None = None,
    ) -> None:
        """Run full authenticated WebSocket lifecycle with guaranteed cleanup."""
        self.reject_query_token(websocket)
        self.validate_origin(websocket)
        await websocket.accept()
        slot_acquired = False
        state: VoiceSessionState | None = None
        try:
            token = await self.authenticate(websocket, interview_id)
            await self.acquire_slot(interview_id)
            slot_acquired = True
            state = self.build_state(
                interview_id,
                token=token,
                stt_provider=stt_provider,
                stt_provider_factory=stt_provider_factory,
                concept_context=concept_context,
            )
            await self._send_session_ready(websocket, state)
            await self._send_initial_question_if_bridged(websocket, state)
            await self._message_loop(websocket, state)
        except WebSocketDisconnect:
            logger.info("Voice WebSocket disconnected", extra={"interview_id": interview_id})
        except VoiceError as exc:
            await self._send_error_and_close(websocket, exc)
        finally:
            await self._cleanup(state, interview_id if slot_acquired else None)

    async def _send_initial_question_if_bridged(self, websocket: WebSocket, state: VoiceSessionState) -> None:
        if self._bridge is None:
            return
        try:
            binding = await self._bridge.resolve_active_turn(state.interview_id)
        except (KeyError, InterviewCompletedError, StaleQuestionError) as exc:
            raise VoicePayloadError(str(exc), error_code="interview_not_accepting_answers") from exc
        await websocket.send_json(binding.to_question_event().model_dump())

    async def _send_session_ready(self, websocket: WebSocket, state: VoiceSessionState) -> None:
        ready = ServerSessionReadyEvent(
            interview_id=state.interview_id,
            max_audio_seconds=self._settings.voice_max_audio_seconds,
            live_voice_enabled=self._settings.voice_live_enabled,
        )
        await websocket.send_json(ready.model_dump())

    async def _message_loop(self, websocket: WebSocket, state: VoiceSessionState) -> None:
        while not state.closed:
            recv_timeout = float(self._settings.voice_idle_timeout_seconds)
            if state.pending_confirmation is not None:
                remaining = max(1.0, state.pending_confirmation.expires_at_monotonic - time.monotonic())
                recv_timeout = max(recv_timeout, remaining)
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=recv_timeout)
            except asyncio.TimeoutError as exc:
                raise VoiceTimeoutError("Voice session idle timeout.", error_code="idle_timeout") from exc
            if message.get("type") == "websocket.disconnect":
                break
            await self._dispatch_message(websocket, state, message)

    async def _dispatch_message(self, websocket: WebSocket, state: VoiceSessionState, message: dict[str, Any]) -> None:
        if message.get("bytes") is not None:
            if state.token:
                await self._verify_binary_frame_auth(state)
            seq = state.binary_sequence
            await self._enqueue_pcm(websocket, state, message["bytes"], sequence=seq, sample_rate=16000)
            state.binary_sequence += 1
            return
        if state.token:
            await self._verify_token(state.token, state.interview_id)
            state.last_ownership_verified_monotonic = time.monotonic()
        text_data = message.get("text")
        if text_data is None:
            raise VoicePayloadError("Empty WebSocket frame.")
        await self._handle_text_frame(websocket, state, text_data)

    async def _handle_text_frame(self, websocket: WebSocket, state: VoiceSessionState, text_data: str) -> None:
        import json

        try:
            raw = json.loads(text_data)
            event = parse_inbound_voice_event(raw)
        except Exception as exc:  # noqa: BLE001
            await self._send_error(websocket, VoicePayloadError("Malformed voice event payload."))
            return
        await self._handle_event(websocket, state, event)

    async def _handle_event(self, websocket: WebSocket, state: VoiceSessionState, event: Any) -> None:
        if isinstance(event, ClientPingEvent):
            await websocket.send_json(ServerPongEvent(timestamp_ms=event.timestamp_ms).model_dump())
            return
        if isinstance(event, ClientStartRecordingEvent):
            await self._start_recording(websocket, state, event)
            return
        if isinstance(event, ClientAudioChunkEvent):
            await self._handle_audio_event(websocket, state, event)
            return
        if isinstance(event, (ClientManualCompleteEvent, ClientStopRecordingEvent)):
            await self._stop_recording(websocket, state, event)
            return
        if isinstance(event, ClientConfirmTranscriptEvent):
            await self._confirm_transcript(websocket, state, event)
            return
        if isinstance(event, ClientRetryEvaluationEvent):
            await self._retry_evaluation(websocket, state, event)
            return
        await self._send_error(websocket, VoicePayloadError("Unexpected event for current session state."), state=state)

    async def _start_recording(
        self, websocket: WebSocket, state: VoiceSessionState, event: ClientStartRecordingEvent
    ) -> None:
        if not event.consent_accepted:
            await self._send_error(websocket, VoiceConsentError(), state=state)
            return
        if state.recording:
            await self._send_error(websocket, VoicePayloadError("Recording is already active."), state=state)
            return
        if self._bridge is not None:
            if not await self._bind_turn_with_bridge(websocket, state, event):
                return
        state.pending_confirmation = None
        state.pending_retry = None
        state.buffer.clear()
        state.binary_sequence = 0
        state.consent_accepted = True
        state.active_question_id = event.question_id
        state.input_mode = event.input_mode
        state.recording = True
        state.recording_cancelled = False
        if state.stt_provider_factory is not None:
            state.stt_provider = state.stt_provider_factory()
        if self._is_bridged_live_disabled_mock(state):
            await self._reject_bridged_mock_recording(websocket, state)
            return
        await self._open_recording_pipeline(
            websocket,
            state,
            event.question_id,
            require_recording_ready=event.require_recording_ready,
        )

    def _is_bridged_live_disabled_mock(self, state: VoiceSessionState) -> bool:
        return (
            self._bridge is not None
            and not self._settings.voice_live_enabled
            and isinstance(state.stt_provider, MockStreamingSTTProvider)
        )

    async def _reject_bridged_mock_recording(
        self, websocket: WebSocket, state: VoiceSessionState
    ) -> None:
        state.recording = False
        state.active_question_id = None
        logger.warning(
            "Bridged voice recording blocked: live STT disabled | interview_id=%s",
            state.interview_id,
        )
        fb = ServerVoiceFallbackEvent(
            degraded_to="text_to_text",
            reason_code="voice_live_disabled",
            message="Live voice transcription is disabled on the server. Please use Text-to-Text mode.",
        ).model_dump()
        await websocket.send_json(fb)

    async def _bind_turn_with_bridge(
        self, websocket: WebSocket, state: VoiceSessionState, event: ClientStartRecordingEvent
    ) -> bool:
        assert self._bridge is not None
        if state.recording_cancelled:
            await self._send_error(websocket, VoicePayloadError("Cancelled recording cannot be evaluated.", error_code="recording_cancelled"), state=state)
            return
        try:
            await self._verify_token(state.token, state.interview_id)
        except VoiceAuthenticationError as exc:
            await self._send_error(websocket, exc, state=state)
            state.closed = True
            if hasattr(websocket, "close"):
                await websocket.close(code=4403)
            return
        try:
            binding = await self._bridge.resolve_active_turn(state.interview_id)
        except (KeyError, InterviewCompletedError, StaleQuestionError) as exc:
            await self._send_error(websocket, VoicePayloadError(str(exc), error_code="stale_question_id"), state=state)
            return False
        if event.question_id != binding.question_id:
            await self._send_error(
                websocket,
                VoicePayloadError("Recording question_id does not match active question.", error_code="stale_question_id"),
                state=state,
            )
            return False
        if binding.concept_context is not None:
            state.concept_context = binding.concept_context
        if event.input_mode == AnswerInputMode.VOICE_TO_VOICE and binding.response_id not in state.synthesized_response_ids:
            state.synthesized_response_ids.add(binding.response_id)
            tts_out = await self._bridge.synthesize_if_enabled(binding.to_approved_tts())
            if tts_out is not None:
                ev = tts_out.audio_event or tts_out.fallback_event
                if ev is not None:
                    await websocket.send_json(ev.model_dump())
        return True

    async def _open_recording_pipeline(
        self,
        websocket: WebSocket,
        state: VoiceSessionState,
        question_id: str,
        *,
        require_recording_ready: bool = False,
    ) -> None:
        if state.use_pipeline:
            state.pipeline = ParallelAudioPipeline(
                websocket=websocket,
                buffer=state.buffer,
                stt_provider=state.stt_provider,
                send_timeout_seconds=float(self._settings.voice_connect_timeout_seconds),
                emit_transcript_events=self._emit_transcript_events,
                throttle_interval_seconds=self._throttle_interval,
                concept_context=state.concept_context,
            )
            await state.pipeline.start(interview_id=state.interview_id, question_id=question_id)
        else:
            await state.stt_provider.open_session(interview_id=state.interview_id, question_id=question_id)
        if require_recording_ready:
            rec_id = getattr(state.pipeline, "recording_id", None) or f"rec_{state.interview_id}_{question_id}"
            ready_ev = ServerRecordingReadyEvent(
                interview_id=state.interview_id,
                recording_id=rec_id,
                question_id=question_id,
            ).model_dump()
            await (state.pipeline.send_ws_event(ready_ev) if state.pipeline else websocket.send_json(ready_ev))
        if self._bridge is None and not self._settings.voice_live_enabled:
            fb = ServerVoiceFallbackEvent(
                degraded_to="text_to_text",
                reason_code="voice_live_disabled",
                message="Live Gemini speech is disabled; buffering verified offline only.",
            ).model_dump()
            await (state.pipeline.send_ws_event(fb) if state.pipeline else websocket.send_json(fb))

    async def _handle_audio_event(
        self, websocket: WebSocket, state: VoiceSessionState, event: ClientAudioChunkEvent
    ) -> None:
        try:
            pcm_bytes = base64.b64decode(event.pcm16_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            await self._send_error(websocket, VoicePayloadError("Invalid base64 PCM16 audio chunk."))
            return
        await self._enqueue_pcm(websocket, state, pcm_bytes, sequence=event.sequence, sample_rate=event.sample_rate)

    async def _enqueue_pcm(
        self, websocket: WebSocket, state: VoiceSessionState, pcm_bytes: bytes, *, sequence: int, sample_rate: int
    ) -> None:
        if not state.recording or not state.consent_accepted:
            await self._send_error(websocket, VoicePayloadError("Audio received before start_recording and consent."), state=state)
            return
        try:
            if state.pipeline is not None:
                ack = await state.pipeline.enqueue_audio(pcm_bytes, sequence=sequence, sample_rate=sample_rate)
                await state.pipeline.send_ws_event(ack)
                return
            frame = state.buffer.push_frame(pcm_bytes, sequence=sequence, sample_rate=sample_rate)
        except (VoiceError, VoicePayloadError, VoiceBackpressureError) as exc:
            await self._send_error(websocket, exc, state=state)
            return
        ack_ev = ServerAudioAckEvent(
            sequence=frame.sequence, queued_chunks=state.buffer.queued_count, total_bytes=state.buffer.total_bytes
        )
        await websocket.send_json(ack_ev.model_dump())

    async def _stop_recording(
        self,
        websocket: WebSocket,
        state: VoiceSessionState,
        event: ClientManualCompleteEvent | ClientStopRecordingEvent,
    ) -> None:
        if not state.recording or state.active_question_id != event.question_id:
            await self._send_error(websocket, VoicePayloadError("No matching active recording for question_id."), state=state)
            return
        state.recording = False
        is_manual = isinstance(event, ClientManualCompleteEvent)
        if not is_manual:
            state.recording_cancelled = True
            state.pending_confirmation = None
        if self._bridge is not None:
            await self._complete_bridged_turn(websocket, state, event.question_id, is_manual=is_manual)
            return
        reason = "manual_complete_buffered" if is_manual else "recording_stopped"
        closed_payload = ServerSessionClosedEvent(reason=reason, completed_safely=True).model_dump()
        if state.pipeline is not None:
            if is_manual:
                await state.pipeline.manual_complete()
                await state.pipeline.send_ws_event(closed_payload)
                await state.pipeline.flush_outbound()
            else:
                await state.pipeline.stop_and_cancel()
                await websocket.send_json(closed_payload)
            await state.pipeline.close()
            state.pipeline = None
        else:
            await websocket.send_json(closed_payload)
        state.buffer.clear()
        state.closed = True
        await websocket.close(code=1000)

    async def _complete_bridged_turn(
        self, websocket: WebSocket, state: VoiceSessionState, question_id: str, *, is_manual: bool
    ) -> None:
        assert state.pipeline is not None
        rec_id = state.pipeline.accumulator.recording_id or "rec_unknown"
        rev = max(1, state.pipeline.accumulator.revision)
        input_mode = state.input_mode or AnswerInputMode.VOICE_TO_TEXT
        if not is_manual:
            await state.pipeline.stop_and_cancel()
            await state.pipeline.close()
            state.pipeline = None
            state.buffer.clear()
            return
        result = await state.pipeline.manual_complete()
        await state.pipeline.flush_outbound()
        await state.pipeline.close()
        state.pipeline = None
        state.buffer.clear()
        if result.status == "finalized":
            await self._submit_to_bridge(
                websocket, state, question_id=question_id, recording_id=rec_id,
                transcript=result.transcript_text, revision=rev, input_mode=input_mode,
                finalization_source="provider_final", was_manual=True,
            )
        elif result.status == "needs_confirmation":
            state.pending_confirmation = PendingTranscriptConfirmation(
                interview_id=state.interview_id, recording_id=rec_id, question_id=question_id,
                revision=rev, transcript=result.transcript_text, input_mode=input_mode,
            )

    async def _confirm_transcript(
        self, websocket: WebSocket, state: VoiceSessionState, event: ClientConfirmTranscriptEvent
    ) -> None:
        pending = state.pending_confirmation
        if state.recording_cancelled or pending is None or self._bridge is None:
            await self._send_error(websocket, VoicePayloadError("No pending transcript confirmation.", error_code="stale_confirmation"), state=state)
            return
        if (
            event.interview_id != pending.interview_id
            or event.recording_id != pending.recording_id
            or event.question_id != pending.question_id
            or event.revision != pending.revision
        ):
            await self._send_error(websocket, VoicePayloadError("Stale or mismatched transcript confirmation.", error_code="stale_confirmation"), state=state)
            return
        if time.monotonic() > pending.expires_at_monotonic:
            state.pending_confirmation = None
            await self._send_error(
                websocket,
                VoicePayloadError("Transcript confirmation window expired. Please record your answer again.", error_code="confirmation_expired"),
                state=state,
            )
            return
        state.pending_confirmation = None
        final_text = (event.transcript or pending.transcript).strip()
        await self._submit_to_bridge(
            websocket, state, question_id=pending.question_id, recording_id=pending.recording_id,
            transcript=final_text, revision=pending.revision, input_mode=pending.input_mode,
            finalization_source="candidate_confirmed", was_manual=True,
        )

    async def _retry_evaluation(
        self, websocket: WebSocket, state: VoiceSessionState, event: ClientRetryEvaluationEvent
    ) -> None:
        retry = state.pending_retry
        if state.recording or state.recording_cancelled or retry is None or self._bridge is None:
            await self._send_error(websocket, VoicePayloadError("No retryable evaluation is available.", error_code="stale_retry"), state=state)
            return
        if (
            event.interview_id != retry.interview_id
            or event.submission_id != retry.submission_id
            or event.question_id != retry.question_id
            or event.recording_id != retry.recording_id
        ):
            await self._send_error(websocket, VoicePayloadError("Mismatched evaluation retry payload.", error_code="stale_retry"), state=state)
            return
        await self._submit_to_bridge(
            websocket,
            state,
            question_id=retry.question_id,
            recording_id=retry.recording_id,
            transcript=retry.transcript,
            revision=retry.revision,
            input_mode=retry.input_mode,
            finalization_source=retry.finalization_source,
            was_manual=retry.was_manual,
            submission_id_override=retry.submission_id,
        )

    async def _revalidate_submission_auth(self, websocket: WebSocket, state: VoiceSessionState) -> bool:
        try:
            await self._verify_token(state.token, state.interview_id)
            return True
        except VoiceAuthenticationError as exc:
            await self._send_error(websocket, exc, state=state)
            state.closed = True
            if hasattr(websocket, "close"):
                await websocket.close(code=4403)
            return False

    async def _submit_to_bridge(
        self,
        websocket: WebSocket,
        state: VoiceSessionState,
        *,
        question_id: str,
        recording_id: str,
        transcript: str,
        revision: int,
        input_mode: AnswerInputMode,
        finalization_source: str,
        was_manual: bool,
        submission_id_override: str | None = None,
    ) -> None:
        assert self._bridge is not None
        if state.recording_cancelled:
            await self._send_error(websocket, VoicePayloadError("Cancelled recording cannot be evaluated.", error_code="recording_cancelled"), state=state)
            return
        if not await self._revalidate_submission_auth(websocket, state):
            return
        sub_id = submission_id_override or stable_voice_submission_id(
            interview_id=state.interview_id, question_id=question_id, recording_id=recording_id
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        await websocket.send_json(ServerSubmissionStartedEvent(
            interview_id=state.interview_id, recording_id=recording_id,
            question_id=question_id, submission_id=sub_id, timestamp=now_iso,
        ).model_dump())
        try:
            res = await self._bridge.submit_finalized_answer(VoiceSubmissionRequest(
                interview_id=state.interview_id, question_id=question_id, recording_id=recording_id,
                transcript=transcript, revision=revision, input_mode=input_mode,
                finalization_source=finalization_source, was_manual_completion=was_manual, submission_id=sub_id,
            ))
        except Exception as exc:  # noqa: BLE001
            await self._handle_submission_error(
                websocket, state, exc, sub_id=sub_id, question_id=question_id, recording_id=recording_id,
                transcript=transcript, revision=revision, input_mode=input_mode,
                finalization_source=finalization_source, was_manual=was_manual,
            )
            return
        state.pending_retry = None
        await websocket.send_json(res.accepted_event.model_dump())
        await websocket.send_json(res.response_event.model_dump())
        if res.completed_event is not None:
            await websocket.send_json(res.completed_event.model_dump())
        tts_out = await self._bridge.synthesize_if_enabled(res.approved_tts_response)
        if tts_out is not None:
            if tts_out.audio_event is not None and res.response_event.question_id:
                state.synthesized_response_ids.add(f"resp_{state.interview_id}_{res.response_event.question_id}")
            ev = tts_out.audio_event or tts_out.fallback_event
            if ev is not None:
                await websocket.send_json(ev.model_dump())
        if res.response_event.is_completed:
            state.closed = True
            await websocket.send_json(ServerSessionClosedEvent(reason="interview_completed", completed_safely=True).model_dump())
            await websocket.close(code=1000)

    async def _handle_submission_error(
        self,
        websocket: WebSocket,
        state: VoiceSessionState,
        exc: Exception,
        *,
        sub_id: str,
        question_id: str,
        recording_id: str,
        transcript: str,
        revision: int,
        input_mode: AnswerInputMode,
        finalization_source: str,
        was_manual: bool,
    ) -> None:
        if isinstance(exc, (InterviewCompletedError, StaleQuestionError, VoicePayloadError)):
            await self._send_error(websocket, VoicePayloadError(str(exc), error_code="submission_failed"), state=state)
            return
        state.pending_retry = PendingEvaluationRetry(
            interview_id=state.interview_id, submission_id=sub_id, question_id=question_id,
            recording_id=recording_id, transcript=transcript, revision=revision,
            input_mode=input_mode, finalization_source=finalization_source, was_manual=was_manual,
        )
        err = ServerErrorEvent(
            error_code="submission_failed",
            message="The AI evaluation service is temporarily unavailable. Your answer has been preserved. Please retry evaluation.",
            recoverable=True,
            retryable_evaluation=True,
            submission_id=sub_id,
            question_id=question_id,
            recording_id=recording_id,
        ).model_dump()
        await websocket.send_json(err)

    async def _send_error(
        self, websocket: WebSocket, exc: VoiceError, *, state: VoiceSessionState | None = None
    ) -> None:
        err = ServerErrorEvent(error_code=exc.error_code, message=str(exc), recoverable=exc.recoverable).model_dump()
        if state is not None and state.pipeline is not None:
            await state.pipeline.send_ws_event(err)
            return
        await websocket.send_json(err)

    async def _send_error_and_close(self, websocket: WebSocket, exc: VoiceError) -> None:
        code = 4401 if isinstance(exc, VoiceAuthenticationError) else 4408 if isinstance(exc, VoiceTimeoutError) else 4429
        try:
            await self._send_error(websocket, exc)
            await websocket.close(code=code)
        except Exception:  # noqa: BLE001
            pass

    async def _cleanup(self, state: VoiceSessionState | None, interview_id: str | None) -> None:
        if state is not None:
            state.recording = False
            if state.pipeline is not None:
                await state.pipeline.close()
                state.pipeline = None
            state.buffer.clear()
            state.pending_confirmation = None
            state.pending_retry = None
            state.concept_context = None
            state.synthesized_response_ids.clear()
            state.active_question_id = None
            state.token = ""
            for task in state.extra_tasks:
                task.cancel()
            await state.stt_provider.close()
            if state.closed and self._bridge is not None and self._bridge.synthesis_service is not None:
                await self._bridge.synthesis_service.evict_interview(state.interview_id)
        if interview_id is not None:
            await self.release_slot(interview_id)
