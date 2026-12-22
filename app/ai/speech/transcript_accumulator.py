"""Transcript accumulation, deduplication, revision, and recording isolation."""

from __future__ import annotations

from difflib import SequenceMatcher
import re

from app.ai.speech.exceptions import VoicePayloadError
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType

MAX_TRANSCRIPT_CHARS = 20000


def _norm_words(text: str) -> list[str]:
    return [re.sub(r"[^\w']", "", w).lower() for w in text.split() if re.sub(r"[^\w']", "", w)]


def _is_revised_hypothesis(cur: str, inc: str) -> bool:
    """Detect mid-utterance ASR revisions (punctuation, spelling, or earlier-word edits).

    Limit: Requires >=2 normalized words in both strings and either matching 2-word
    opening anchor or >=0.60 word-sequence similarity so short repeated phrases append.
    """
    cur_w = _norm_words(cur)
    inc_w = _norm_words(inc)
    if len(cur_w) < 2 or len(inc_w) < 2 or len(inc_w) < int(len(cur_w) * 0.6):
        return False
    if cur_w[:2] == inc_w[:2]:
        return True
    return SequenceMatcher(None, cur_w, inc_w).ratio() >= 0.60


def merge_transcript_text(current: str, incoming: str, *, allow_overlap: bool = True) -> str:
    """Merge cumulative snapshots, revised hypotheses, or incremental fragments."""
    cur = " ".join(current.split())
    inc = " ".join(incoming.split())
    if not inc:
        return cur
    if not cur:
        return inc
    cur_words = cur.split()
    inc_words = inc.split()
    if inc.lower() == cur.lower():
        return cur if allow_overlap else f"{cur} {inc}"
    if inc.lower().startswith(cur.lower()) and (allow_overlap or len(cur_words) >= 2):
        return inc
    if cur.lower().startswith(inc.lower()) and (allow_overlap or len(inc_words) >= 2):
        return cur
    if _is_revised_hypothesis(cur, inc):
        return inc
    if allow_overlap:
        max_k = min(len(cur_words), len(inc_words))
        for k in range(max_k, 0, -1):
            if [w.lower() for w in cur_words[-k:]] == [w.lower() for w in inc_words[:k]]:
                return " ".join([*cur_words, *inc_words[k:]])
    return f"{cur} {inc}"


class TranscriptAccumulator:
    """Accumulates partial and final transcript updates for one recording turn."""

    def __init__(self, *, max_chars: int = MAX_TRANSCRIPT_CHARS) -> None:
        self._max_chars = max_chars
        self._recording_id: str | None = None
        self._committed_segments: list[str] = []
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
        if self._final_text is not None:
            return self._final_text
        parts = [*self._committed_segments]
        if self._text:
            parts.append(self._text)
        return " ".join(parts)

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
        self._committed_segments = []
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
        self._committed_segments = []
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
            if self._text:
                self._committed_segments.append(self._text)
                self._text = ""
                self._last_fragment = ""
            self._provider_finalized = True
            self._final_text = " ".join(self._committed_segments)
            return changed
        if event.event_type == ProviderEventType.TURN_COMPLETE and self._text:
            self._committed_segments.append(self._text)
            self._text = ""
            self._last_fragment = ""
            return False
        return False

    def _apply_incremental(self, fragment: str, *, sequence: int = 0) -> bool:
        cleaned = " ".join(fragment.split())
        if not cleaned:
            return False
        if sequence > 0 and sequence <= self._last_fragment_seq:
            return False
        if sequence == 0 and cleaned == self._last_fragment:
            return False
        candidate = merge_transcript_text(self._text, cleaned, allow_overlap=False)
        if candidate == self._text:
            return False
        full_len = len(" ".join([*self._committed_segments, candidate]))
        if full_len > self._max_chars:
            raise VoicePayloadError("Transcript exceeds maximum allowed length.")
        self._last_fragment = cleaned
        if sequence > 0:
            self._last_fragment_seq = sequence
        self._text = candidate
        self._revision += 1
        return True

    def _apply_cumulative_or_fragment(self, text: str) -> bool:
        cleaned = " ".join(text.split())
        if not cleaned:
            return False
        candidate = merge_transcript_text(self._text, cleaned, allow_overlap=True)
        if candidate == self._text:
            return False
        full_len = len(" ".join([*self._committed_segments, candidate]))
        if full_len > self._max_chars:
            raise VoicePayloadError("Transcript exceeds maximum allowed length.")
        self._text = candidate
        self._revision += 1
        return True
