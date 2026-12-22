"""Phase 16.6.5 regression tests for cumulative vs incremental transcript deduplication."""

from __future__ import annotations

from types import SimpleNamespace
import pytest

from app.ai.speech.exceptions import VoicePayloadError
from app.ai.speech.gemini_stt import GeminiStreamingSTTProvider
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.ai.speech.transcript_accumulator import TranscriptAccumulator
from app.config import Settings


def _msg(interim: str | None = None, tx: str | None = None, finished: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        voice_activity_detection_signal=None,
        voice_activity=None,
        go_away=None,
        server_content=SimpleNamespace(
            interim_input_transcription=SimpleNamespace(text=interim) if interim is not None else None,
            input_transcription=SimpleNamespace(text=tx, finished=finished) if tx is not None else None,
            turn_complete=None,
            interrupted=None,
        ),
    )


def test_cumulative_and_incremental_transcript_merging_prevents_duplication() -> None:
    """Test 1: Cumulative snapshots and overlapping fragments merge without duplication."""
    provider = GeminiStreamingSTTProvider(Settings())
    acc = TranscriptAccumulator()
    acc.reset("rec_1")

    messages = [
        _msg(interim="How do"),
        _msg(tx="How do"),
        _msg(tx="How do conditional"),
        _msg(interim="How do"),  # stale shorter interim
        _msg(tx="conditional edges work in LangGraph?", finished=True),
    ]
    for msg in messages:
        for ev in provider._normalize_message(msg):
            acc.apply_event(ev, recording_id="rec_1")

    assert acc.current_text == "How do conditional edges work in LangGraph?"
    assert acc.is_provider_finalized is True


def test_duplicate_events_repeated_speech_revisions_and_failure_boundaries() -> None:
    """Test 2: Preserve legitimate repeated speech, deduplicate replays, and enforce boundaries."""
    acc = TranscriptAccumulator()
    acc.reset("rec_2")

    assert acc.apply_event(ProviderEvent(event_type=ProviderEventType.TRANSCRIPT_FRAGMENT, text="very", sequence=1), recording_id="rec_2") is True
    assert acc.apply_event(ProviderEvent(event_type=ProviderEventType.TRANSCRIPT_FRAGMENT, text="very important", sequence=2), recording_id="rec_2") is True
    assert acc.current_text == "very very important"
    rev_before = acc.revision

    # Duplicate sequence / identical snapshot replay must not bump revision or duplicate text
    assert acc.apply_event(ProviderEvent(event_type=ProviderEventType.TRANSCRIPT_FRAGMENT, text="very important", sequence=2), recording_id="rec_2") is False
    assert acc.apply_event(ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, cumulative_text="very very important"), recording_id="rec_2") is False
    assert acc.revision == rev_before

    with pytest.raises(VoicePayloadError):
        acc.apply_event(ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, cumulative_text="other"), recording_id="rec_other")

    acc.lock_final()
    assert acc.apply_event(ProviderEvent(event_type=ProviderEventType.PARTIAL_TRANSCRIPT, cumulative_text="late"), recording_id="rec_2") is False
