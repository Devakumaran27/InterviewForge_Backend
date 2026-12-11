"""Tests for Phase 6.7 KnowledgeGapAnalyzer."""

from __future__ import annotations

from app.ai.core.knowledge_gap_analyzer import KnowledgeGapAnalyzer
from app.schemas.core_ai import (
    AnswerAnalysisResult,
    ConceptAssessment,
    CriterionEvaluation,
    RubricEvaluationResult,
)


def _build_inputs(statuses: tuple[str, str, str]) -> tuple[AnswerAnalysisResult, RubricEvaluationResult]:
    concepts = ("HNSW graph", "IVFFlat lists", "No training step")
    scores = {"correct": (40.0, 25.0, 35.0), "partial": (20.0, 12.0, 17.0), "incorrect": (0.0, 0.0, 0.0), "missing": (0.0, 0.0, 0.0)}
    maxes = (40, 25, 35)
    assessments = [
        ConceptAssessment(
            concept_id=f"c{i+1}",
            concept_name=concepts[i],
            status=statuses[i],  # type: ignore[arg-type]
            evidence_quote=None if statuses[i] == "missing" else "candidate quote",
            explanation=f"Assessment for {concepts[i]}",
        )
        for i in range(3)
    ]
    criteria = [
        CriterionEvaluation(
            criterion_id=f"c{i+1}",
            concept=concepts[i],
            maximum_score=maxes[i],
            awarded_score=scores[statuses[i]][i],
            assessment_status=statuses[i],  # type: ignore[arg-type]
            evidence=None if statuses[i] == "missing" else "candidate quote",
            feedback=f"Feedback for {concepts[i]}",
        )
        for i in range(3)
    ]
    raw = sum(c.awarded_score for c in criteria)
    band = "strong" if raw >= 80 else ("moderate" if raw >= 50 else "weak")
    analysis = AnswerAnalysisResult(
        question_id="q_1",
        competency_id="comp_pgvector",
        concept_assessments=assessments,
        strengths=[],
        misconceptions=[],
        missing_concepts=[],
        answer_relevance="relevant",
        assessment_summary="Evaluation summary.",
        analysis_status="completed",
    )
    evaluation = RubricEvaluationResult(
        question_id="q_1",
        rubric_id="rub_001",
        competency_id="comp_pgvector",
        criterion_results=criteria,
        raw_score=raw,
        maximum_score=100.0,
        normalized_score=raw,
        performance_band=band,  # type: ignore[arg-type]
        strengths=[],
        improvement_areas=[],
        evaluation_status="completed",
    )
    return analysis, evaluation


def test_knowledge_gap_detection_types_and_priority_ordering() -> None:
    analyzer = KnowledgeGapAnalyzer()
    analysis, evaluation = _build_inputs(("missing", "partial", "incorrect"))
    result = analyzer.analyze(analysis=analysis, evaluation=evaluation, competency_priority="required")

    assert result.demonstrated_concepts == []
    assert len(result.knowledge_gaps) == 3
    by_id = {g.concept_id: g for g in result.knowledge_gaps}
    assert by_id["c1"].gap_type == "missing_knowledge"
    assert by_id["c2"].gap_type == "partial_understanding"
    assert by_id["c3"].gap_type == "misconception"
    # c1 has highest weight (40) among high-severity missing/incorrect concepts
    assert result.priority_gap is not None
    assert result.priority_gap.concept_id == "c1"
    assert result.observation_scope == "single_question_observation"


def test_no_knowledge_gaps_when_all_concepts_correct() -> None:
    analyzer = KnowledgeGapAnalyzer()
    analysis, evaluation = _build_inputs(("correct", "correct", "correct"))
    result = analyzer.analyze(analysis=analysis, evaluation=evaluation)

    assert result.demonstrated_concepts == ["HNSW graph", "IVFFlat lists", "No training step"]
    assert result.knowledge_gaps == []
    assert result.priority_gap is None
    assert result.recommended_focus is None
    assert result.observation_scope == "single_question_observation"
