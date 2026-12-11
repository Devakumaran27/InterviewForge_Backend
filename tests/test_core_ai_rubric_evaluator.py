"""Tests for Phase 6.6 RubricEvaluator."""

from __future__ import annotations

import pytest

from app.ai.core.rubric_evaluator import (
    RubricEvaluator,
    RubricValidationError,
    classify_performance_band,
)
from app.schemas.core_ai import (
    AnswerAnalysisResult,
    ConceptAssessment,
    CriterionEvaluation,
    InternalGeneratedQuestion,
)
from app.schemas.question import DifficultyLevel
from app.schemas.rubric import RubricCriterion, RubricRecord


def _question(qid: str = "q_1", rubric_id: str = "rub_1") -> InternalGeneratedQuestion:
    return InternalGeneratedQuestion(
        question_id=qid,
        source_question_id=qid,
        competency_id="comp_rag",
        skill="RAG",
        question_text="Explain RAG retrieval, embeddings, and generation.",
        difficulty="medium",
        reference_answer="Reference.",
        expected_concepts=["Retrieval", "Embeddings", "Generation"],
        rubric_id=rubric_id,
        source_ids=[qid],
        generation_method="retrieval_selected",
    )


def _rubric(qid: str = "q_1", rubric_id: str = "rub_1") -> RubricRecord:
    return RubricRecord(
        rubric_id=rubric_id,
        question_id=qid,
        criteria=[
            RubricCriterion(
                concept="Retrieval",
                max_score=30,
                partial_credit_rules="Award 15 points for partial retrieval explanation.",
            ),
            RubricCriterion(
                concept="Embeddings",
                max_score=30,
                partial_credit_rules="Award 15 points for partial embedding explanation.",
            ),
            RubricCriterion(
                concept="Generation",
                max_score=40,
                partial_credit_rules="Award 20 points for partial generation explanation.",
            ),
        ],
        maximum_score=100,
    )


def _analysis(
    statuses: tuple[str, str, str],
    *,
    qid: str = "q_1",
    analysis_status: str = "completed",
) -> AnswerAnalysisResult:
    concepts = ("Retrieval", "Embeddings", "Generation")
    assessments = [
        ConceptAssessment(
            concept_id=f"c{idx}",
            concept_name=concepts[idx - 1],
            status=statuses[idx - 1],  # type: ignore[arg-type]
            evidence_quote=None if statuses[idx - 1] == "missing" else "quoted evidence",
            explanation="Assessed concept.",
        )
        for idx in (1, 2, 3)
    ]
    return AnswerAnalysisResult(
        question_id=qid,
        competency_id="comp_rag",
        concept_assessments=assessments,
        strengths=["Retrieval"] if statuses[0] == "correct" else [],
        misconceptions=[],
        missing_concepts=[],
        answer_relevance="relevant",
        assessment_summary="Summary of candidate answer.",
        analysis_status=analysis_status,  # type: ignore[arg-type]
    )


def test_rubric_evaluator_full_partial_and_zero_scores() -> None:
    evaluator = RubricEvaluator()
    q = _question()
    r = _rubric()

    full = evaluator.evaluate(
        internal_question=q, analysis=_analysis(("correct", "correct", "correct")), rubric=r
    )
    assert full.raw_score == 100.0
    assert full.normalized_score == 100.0
    assert full.performance_band == "strong"

    # Illustrative example: 30 + 15 + 40 = 85 -> strong
    partial_strong = evaluator.evaluate(
        internal_question=q, analysis=_analysis(("correct", "partial", "correct")), rubric=r
    )
    assert partial_strong.raw_score == 85.0
    assert partial_strong.normalized_score == 85.0
    assert partial_strong.performance_band == "strong"

    # 30 + 15 + 0 = 45 -> weak; 30 + 0 + 20 = 50 -> moderate
    moderate = evaluator.evaluate(
        internal_question=q, analysis=_analysis(("correct", "missing", "partial")), rubric=r
    )
    assert moderate.normalized_score == 50.0
    assert moderate.performance_band == "moderate"

    zero = evaluator.evaluate(
        internal_question=q, analysis=_analysis(("incorrect", "missing", "missing")), rubric=r
    )
    assert zero.raw_score == 0.0
    assert zero.normalized_score == 0.0
    assert zero.performance_band == "weak"


@pytest.mark.parametrize(
    ("score", "expected_band"),
    [
        (100.0, "strong"),
        (80.0, "strong"),
        (79.99, "moderate"),
        (50.0, "moderate"),
        (49.99, "weak"),
        (0.0, "weak"),
    ],
)
def test_performance_band_thresholds(score: float, expected_band: str) -> None:
    assert classify_performance_band(score) == expected_band


def test_rubric_evaluator_validation_errors_and_score_bounds() -> None:
    evaluator = RubricEvaluator()
    q = _question()
    r = _rubric()

    # Invalid rubric linkage
    wrong_rubric = _rubric(qid="q_other", rubric_id="rub_other")
    with pytest.raises(RubricValidationError, match="belongs to"):
        evaluator.evaluate(
            internal_question=q,
            analysis=_analysis(("correct", "correct", "correct")),
            rubric=wrong_rubric,
        )

    # Incomplete analysis cannot be scored as weak
    with pytest.raises(RubricValidationError, match="incomplete or failed"):
        evaluator.evaluate(
            internal_question=q,
            analysis=_analysis(("missing", "missing", "missing"), analysis_status="failed"),
            rubric=r,
        )

    # Missing criterion coverage
    incomplete_analysis = _analysis(("correct", "correct", "correct"))
    incomplete_analysis = incomplete_analysis.model_copy(
        update={"concept_assessments": incomplete_analysis.concept_assessments[:2]}
    )
    with pytest.raises(RubricValidationError, match="Missing concept assessment"):
        evaluator.evaluate(internal_question=q, analysis=incomplete_analysis, rubric=r)

    # Duplicate criterion IDs in calculate_score
    dup_crit = CriterionEvaluation(
        criterion_id="c1",
        concept="A",
        maximum_score=50,
        awarded_score=50.0,
        assessment_status="correct",
        feedback="Good.",
    )
    with pytest.raises(RubricValidationError, match="Duplicate criterion_id"):
        evaluator.calculate_score([dup_crit, dup_crit])

    # Score bounds enforced by CriterionEvaluation
    with pytest.raises(ValueError):
        CriterionEvaluation(
            criterion_id="c1",
            concept="A",
            maximum_score=30,
            awarded_score=35.0,
            assessment_status="correct",
            feedback="Overflow.",
        )


def test_rubric_calculate_score_normalization_non_100_max() -> None:
    evaluator = RubricEvaluator()
    items = [
        CriterionEvaluation(
            criterion_id="c1",
            concept="A",
            maximum_score=20,
            awarded_score=20.0,
            assessment_status="correct",
            feedback="Good.",
        ),
        CriterionEvaluation(
            criterion_id="c2",
            concept="B",
            maximum_score=20,
            awarded_score=10.0,
            assessment_status="partial",
            feedback="Partial.",
        ),
    ]
    raw, max_s, norm, band = evaluator.calculate_score(items)
    assert raw == 30.0
    assert max_s == 40.0
    assert norm == 75.0
    assert band == "moderate"
