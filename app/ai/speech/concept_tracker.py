"""Deterministic local preliminary concept tracker (observational only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
import unicodedata

from app.ai.speech.exceptions import VoicePayloadError
from app.schemas.core_ai import ExpectedConceptSpec

_MAX_TRANSCRIPT_CHARS = 20000
_SEP_PATTERN = re.compile(r"[^\w]+", flags=re.UNICODE)


def normalize_for_concept_match(text: str) -> str:
    """Apply NFKC Unicode normalization, lowercasing, and punctuation spacing."""
    nfkc = unicodedata.normalize("NFKC", text).lower()
    return " ".join(_SEP_PATTERN.sub(" ", nfkc).split())


def _compile_boundary_pattern(term: str) -> re.Pattern[str] | None:
    norm = normalize_for_concept_match(term)
    if not norm:
        return None
    return re.compile(rf"(?<![a-z0-9_]){re.escape(norm)}(?![a-z0-9_])")


@dataclass(frozen=True, slots=True)
class TrustedConceptContext:
    """Server-side trusted expected concepts and approved aliases for one question."""

    interview_id: str
    question_id: str
    expected_concepts: tuple[ExpectedConceptSpec, ...]
    aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PreliminaryConceptObservation:
    """Internal-only preliminary mention observation (not correctness or score)."""

    concept_id: str
    mentioned: bool
    evidence_span: str
    transcript_revision: int
    recording_id: str
    observed_at: str


class PreliminaryConceptTracker:
    """Recomputes boundary-safe concept mentions against the latest transcript."""

    def __init__(self, context: TrustedConceptContext) -> None:
        self._context = context
        self._patterns: dict[str, list[re.Pattern[str]]] = self._build_patterns(context)
        self._active_recording_id: str | None = None
        self._last_revision = 0
        self._latest_observations: list[PreliminaryConceptObservation] = []
        self._frozen = False

    @staticmethod
    def _build_patterns(context: TrustedConceptContext) -> dict[str, list[re.Pattern[str]]]:
        compiled: dict[str, list[re.Pattern[str]]] = {}
        for spec in context.expected_concepts:
            terms = [spec.concept_name, *context.aliases.get(spec.concept_id, ())]
            pats = [p for t in terms if (p := _compile_boundary_pattern(t)) is not None]
            if pats:
                compiled[spec.concept_id] = pats
        return compiled

    @property
    def latest_observations(self) -> list[PreliminaryConceptObservation]:
        return list(self._latest_observations)

    @property
    def last_revision(self) -> int:
        return self._last_revision

    def freeze(self) -> None:
        self._frozen = True

    def clear(self) -> None:
        self._active_recording_id = None
        self._last_revision = 0
        self._latest_observations = []
        self._frozen = False

    def evaluate_snapshot(
        self,
        *,
        recording_id: str,
        question_id: str,
        transcript: str,
        revision: int,
    ) -> list[PreliminaryConceptObservation]:
        """Recompute observations for the latest snapshot; ignore stale revisions."""
        if len(transcript) > _MAX_TRANSCRIPT_CHARS:
            raise VoicePayloadError("Transcript exceeds maximum length for concept tracking.")
        if question_id != self._context.question_id:
            raise VoicePayloadError("Question identifier mismatch in concept tracking.")
        if self._active_recording_id is None:
            self._active_recording_id = recording_id
        elif recording_id != self._active_recording_id:
            raise VoicePayloadError("Cross-recording observation rejected.")
        if self._frozen or revision <= self._last_revision:
            return list(self._latest_observations)
        norm_text = normalize_for_concept_match(transcript)
        now_iso = datetime.now(timezone.utc).isoformat()
        observations: list[PreliminaryConceptObservation] = []
        if norm_text:
            for concept_id, pats in self._patterns.items():
                for pat in pats:
                    match = pat.search(norm_text)
                    if match is not None:
                        observations.append(PreliminaryConceptObservation(
                            concept_id=concept_id,
                            mentioned=True,
                            evidence_span=match.group(0),
                            transcript_revision=revision,
                            recording_id=recording_id,
                            observed_at=now_iso,
                        ))
                        break
        self._last_revision = revision
        self._latest_observations = observations
        return list(observations)
