"""Transcript accumulation, deduplication, revision, and recording isolation."""

from __future__ import annotations

from app.ai.speech.exceptions import VoicePayloadError
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType

MAX_TRANSCRIPT_CHARS = 20000


class TranscriptAccumulator:
    """Accumulates partial and final transcript updates for one recording turn."""

    def __init__(self, *, max_chars: int = MAX_TRANSCRIPT_CHARS) -> None:
        self._max_chars = max_chars
        self._recording_id: str | None = None
        self._text = ""
        self._last_fragment = ""
        self._last_fragment_seq = 0
        self._revision = 0
        self._final_text: str | None = None
        self._provider_finalized = False
        self._locked = False

    @property
    def recording_id(self) -> str | None:
        return self._recording_id

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def current_text(self) -> str:
        return self._final_text if self._final_text is not None else self._text

    @property
    def is_provider_finalized(self) -> bool:
        return self._provider_finalized

    @property
    def is_locked(self) -> bool:
        return self._locked

    def reset(self, recording_id: str) -> None:
        """Bind accumulator to a new recording turn and clear prior state."""
        if not recording_id.strip():
            raise VoicePayloadError("recording_id must not be blank.")
        self._recording_id = recording_id
        self._text = ""
        self._last_fragment = ""
        self._last_fragment_seq = 0
        self._revision = 0
        self._final_text = None
        self._provider_finalized = False
        self._locked = False

    def lock_final(self) -> None:
        """Freeze transcript state to prevent late-event modifications."""
        self._locked = True

    def clear(self) -> None:
        """Clear accumulated transcript buffers on session close or cleanup."""
        self._recording_id = ""
        self._text = ""
        self._last_fragment = ""
        self._last_fragment_seq = 0
        self._revision = 0
        self._final_text = None
        self._provider_finalized = False
        self._locked = False

    def apply_event(self, event: ProviderEvent, *, recording_id: str | None = None) -> bool:
        """Apply a normalized provider event; return True if transcript text changed."""
        if self._locked:
            return False
        if recording_id is not None and recording_id != self._recording_id:
            raise VoicePayloadError("Transcript event does not match active recording_id.")
        if event.event_type == ProviderEventType.TRANSCRIPT_FRAGMENT:
            return self._apply_incremental(event.text, sequence=event.sequence)
        if event.event_type == ProviderEventType.PARTIAL_TRANSCRIPT:
            return self._apply_cumulative_or_fragment(event.cumulative_text or event.text)
        if event.event_type == ProviderEventType.FINAL_TRANSCRIPT:
            changed = self._apply_cumulative_or_fragment(event.cumulative_text or event.text)
            self._provider_finalized = True
            self._final_text = self._text
            return changed
        return False

    def _apply_incremental(self, fragment: str, *, sequence: int = 0) -> bool:
        cleaned = fragment.strip()
        if not cleaned:
            return False
        if sequence > 0 and sequence <= self._last_fragment_seq:
            return False
        if sequence == 0 and cleaned == self._last_fragment:
            return False
        candidate = f"{self._text} {cleaned}".strip() if self._text else cleaned
        if len(candidate) > self._max_chars:
            raise VoicePayloadError("Transcript exceeds maximum allowed length.")
        self._last_fragment = cleaned
        if sequence > 0:
            self._last_fragment_seq = sequence
        self._text = candidate
        self._revision += 1
        return True

    def _apply_cumulative_or_fragment(self, text: str) -> bool:
        cleaned = " ".join(text.split())
        if not cleaned or cleaned == self._text:
            return False
        if len(cleaned) > self._max_chars:
            raise VoicePayloadError("Transcript exceeds maximum allowed length.")
        self._text = cleaned
        self._revision += 1
        return True
