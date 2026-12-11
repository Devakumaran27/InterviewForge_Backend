"""Phase 6.6 Deterministic Rubric-Based Evaluator."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.runnables import RunnableLambda

from app.schemas.core_ai import (
    AnswerAnalysisResult,
    ConceptAssessment,
    CriterionEvaluation,
    InternalGeneratedQuestion,
    PerformanceBand,
    RubricEvaluationResult,
)
from app.schemas.rubric import RubricCriterion, RubricRecord

STRONG_SCORE_THRESHOLD = 80.0
MODERATE_SCORE_THRESHOLD = 50.0
CONSERVATIVE_PARTIAL_CREDIT_RATIO = 0.5

_POINTS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:points?|pts?)\b", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)


class RubricValidationError(ValueError):
    """Raised when rubric linkage, criteria coverage, or score bounds are invalid."""


def classify_performance_band(normalized_score: float) -> PerformanceBand:
    """Classify a normalized 0-100 score into strong, moderate, or weak."""
    if normalized_score >= STRONG_SCORE_THRESHOLD:
        return "strong"
    if normalized_score >= MODERATE_SCORE_THRESHOLD:
        return "moderate"
    return "weak"


def _resolve_partial_credit(
    criterion: RubricCriterion,
    conservative_ratio: float = CONSERVATIVE_PARTIAL_CREDIT_RATIO,
) -> float:
    rules = criterion.partial_credit_rules
    pts_match = _POINTS_RE.search(rules)
    if pts_match:
        pts = float(pts_match.group(1))
        if 0.0 <= pts <= float(criterion.max_score):
            return round(pts, 2)
    pct_match = _PERCENT_RE.search(rules)
    if pct_match:
        pct = float(pct_match.group(1))
        if 0.0 <= pct <= 100.0:
            return round(criterion.max_score * (pct / 100.0), 2)
    # Documented conservative fallback when partial-credit text has no numeric rule
    return round(criterion.max_score * conservative_ratio, 2)


def _score_criterion(
    criterion: RubricCriterion,
    assessment: ConceptAssessment,
    conservative_ratio: float,
) -> float:
    if assessment.status == "correct":
        return float(criterion.max_score)
    if assessment.status == "partial":
        return _resolve_partial_credit(criterion, conservative_ratio=conservative_ratio)
    return 0.0


def _validate_rubric_linkage(
    internal_question: InternalGeneratedQuestion,
    analysis: AnswerAnalysisResult,
    rubric: RubricRecord,
) -> None:
    if analysis.analysis_status != "completed":
        raise RubricValidationError(
            f"Cannot score incomplete or failed analysis (status={analysis.analysis_status})."
        )
    if analysis.question_id != internal_question.question_id:
        raise RubricValidationError(
            "AnswerAnalysisResult.question_id does not match InternalGeneratedQuestion.question_id."
        )
    expected_source_qid = internal_question.source_question_id or internal_question.question_id
    if rubric.question_id not in (internal_question.question_id, expected_source_qid):
        raise RubricValidationError(
            f"Rubric '{rubric.rubric_id}' belongs to '{rubric.question_id}', "
            f"not question '{expected_source_qid}'."
        )
    if internal_question.rubric_id and rubric.rubric_id != internal_question.rubric_id:
        raise RubricValidationError(
            f"Rubric ID '{rubric.rubric_id}' does not match question rubric_id '{internal_question.rubric_id}'."
        )


def _match_assessment_for_criterion(
    idx: int,
    criterion: RubricCriterion,
    by_id: dict[str, ConceptAssessment],
    by_name: dict[str, ConceptAssessment],
) -> ConceptAssessment:
    cid = f"c{idx}"
    if cid in by_id:
        return by_id[cid]
    name_key = criterion.concept.strip().lower()
    if name_key in by_name:
        return by_name[name_key]
    raise RubricValidationError(
        f"Missing concept assessment for rubric criterion '{cid}' ({criterion.concept})."
    )


class RubricEvaluator:
    """Deterministic rubric scorer over validated CandidateAnswerAnalyzer outputs."""

    def __init__(self, *, conservative_partial_ratio: float = CONSERVATIVE_PARTIAL_CREDIT_RATIO) -> None:
        if not (0.0 <= conservative_partial_ratio <= 1.0):
            raise ValueError("conservative_partial_ratio must be between 0.0 and 1.0.")
        self._conservative_partial_ratio = conservative_partial_ratio

    def calculate_score(
        self, criterion_results: list[CriterionEvaluation]
    ) -> tuple[float, float, float, PerformanceBand]:
        """Deterministically compute raw, maximum, normalized score, and band.

        Reusable by the future FastMCP ``calculate_score`` tool.
        """
        if not criterion_results:
            raise RubricValidationError("At least one criterion evaluation is required.")
        seen_ids: set[str] = set()
        raw_score = 0.0
        maximum_score = 0.0
        for item in criterion_results:
            cid = item.criterion_id.strip().lower()
            if cid in seen_ids:
                raise RubricValidationError(f"Duplicate criterion_id: {item.criterion_id}")
            seen_ids.add(cid)
            if item.awarded_score < 0.0 or item.awarded_score > float(item.maximum_score):
                raise RubricValidationError(
                    f"Criterion '{item.criterion_id}' awarded_score out of bounds."
                )
            raw_score += float(item.awarded_score)
            maximum_score += float(item.maximum_score)

        if maximum_score <= 0.0:
            raise RubricValidationError("Total rubric maximum_score must be positive.")

        raw_score = round(raw_score, 2)
        maximum_score = round(maximum_score, 2)
        normalized_score = round(min(100.0, max(0.0, (raw_score / maximum_score) * 100.0)), 2)
        return raw_score, maximum_score, normalized_score, classify_performance_band(normalized_score)

    def evaluate(
        self,
        *,
        internal_question: InternalGeneratedQuestion,
        analysis: AnswerAnalysisResult,
        rubric: RubricRecord,
    ) -> RubricEvaluationResult:
        """Score a validated AnswerAnalysisResult against its linked RubricRecord."""
        _validate_rubric_linkage(internal_question, analysis, rubric)

        by_id = {c.concept_id.strip().lower(): c for c in analysis.concept_assessments}
        by_name = {c.concept_name.strip().lower(): c for c in analysis.concept_assessments}

        criterion_results: list[CriterionEvaluation] = []
        improvement_areas: list[str] = []
        for idx, criterion in enumerate(rubric.criteria, start=1):
            assessment = _match_assessment_for_criterion(idx, criterion, by_id, by_name)
            awarded = _score_criterion(criterion, assessment, self._conservative_partial_ratio)
            criterion_results.append(
                CriterionEvaluation(
                    criterion_id=f"c{idx}",
                    concept=criterion.concept,
                    maximum_score=criterion.max_score,
                    awarded_score=awarded,
                    assessment_status=assessment.status,
                    evidence=assessment.evidence_quote,
                    feedback=assessment.explanation,
                )
            )
            if assessment.status != "correct":
                improvement_areas.append(f"{criterion.concept} ({assessment.status})")

        raw_score, maximum_score, normalized_score, band = self.calculate_score(criterion_results)

        return RubricEvaluationResult(
            question_id=internal_question.question_id,
            rubric_id=rubric.rubric_id,
            competency_id=analysis.competency_id,
            criterion_results=criterion_results,
            raw_score=raw_score,
            maximum_score=maximum_score,
            normalized_score=normalized_score,
            performance_band=band,
            strengths=list(analysis.strengths),
            improvement_areas=improvement_areas,
            evaluation_status="completed",
        )

    def as_runnable(self) -> RunnableLambda[dict[str, Any], RubricEvaluationResult]:
        """Expose RubricEvaluator.evaluate as a langchain-core RunnableLambda."""
        return RunnableLambda(
            lambda payload: self.evaluate(
                internal_question=payload["internal_question"],
                analysis=payload["analysis"],
                rubric=payload["rubric"],
            ),
            name="core_ai:rubric_evaluator",
        )
