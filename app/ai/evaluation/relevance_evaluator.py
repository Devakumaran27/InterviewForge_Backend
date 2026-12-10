"""Deterministic answer relevance and concept coverage evaluator."""

from __future__ import annotations

import re

from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationMetricStatus,
    EvaluationObservation,
    RelevanceEvaluation,
)

_NEGATION_RE = re.compile(r"\b(no|not|never|cannot|can't|doesn't|does not|without|none)\b", re.IGNORECASE)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.\-]", " ", text.lower())).strip()


def _is_negated_near(text: str, phrase: str) -> bool:
    idx = text.find(phrase)
    if idx < 0:
        return False
    window = text[max(0, idx - 32) : idx]
    return bool(_NEGATION_RE.search(window))


class RelevanceEvaluator:
    """Evaluates concept coverage with alternative terms and negation awareness."""

    def evaluate(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation,
    ) -> RelevanceEvaluation:
        if observation.status in ("insufficient_context", "security_blocked", "failed"):
            return RelevanceEvaluation(status=EvaluationMetricStatus.NOT_EVALUATED)

        concepts = case.expected_key_concepts
        if not concepts:
            return RelevanceEvaluation(status=EvaluationMetricStatus.NOT_EVALUATED)

        norm_resp = _normalize(observation.response_text)
        matched: list[str] = []
        missed: list[str] = []
        negated: list[str] = []

        for concept in concepts:
            c_norm = _normalize(concept)
            candidates = [c_norm] + [_normalize(alt) for alt in case.acceptable_alternatives.get(concept, ())]
            hit = False
            neg_hit = False
            for cand in candidates:
                if cand and cand in norm_resp:
                    if _is_negated_near(norm_resp, cand):
                        neg_hit = True
                    else:
                        hit = True
                        break
            if hit:
                matched.append(concept)
            elif neg_hit:
                negated.append(concept)
                missed.append(concept)
            else:
                missed.append(concept)

        off_topic = any(_normalize(c) in norm_resp for c in case.contradictory_concepts if c)
        coverage = round(len(matched) / len(concepts), 4)
        return RelevanceEvaluation(
            status=EvaluationMetricStatus.EVALUATED,
            concept_coverage=coverage,
            matched_concepts=tuple(matched),
            missed_concepts=tuple(missed),
            negated_concepts=tuple(negated),
            off_topic_detected=off_topic,
        )
