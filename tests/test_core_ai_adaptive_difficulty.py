"""Tests for Phase 6.8 AdaptiveDifficultyEngine."""

from __future__ import annotations

import pytest

from app.ai.core.adaptive_difficulty import AdaptiveDifficultyEngine
from app.schemas.core_ai import (
    AdaptiveDifficultyRequest,
    CompetencyAssessmentRecord,
    CompetencyItem,
    CompetencyProfile,
    CriterionEvaluation,
    KnowledgeGap,
    KnowledgeGapAnalysisResult,
    RubricEvaluationResult,
)
from app.schemas.question import DifficultyLevel


def _profile() -> CompetencyProfile:
    return CompetencyProfile(
        job_title="GenAI Engineer",
        seniority="medium",
        competencies=[
            CompetencyItem(
                competency_id="comp_rag",
                skill="RAG",
                domain="Generative AI",
                priority="required",
                weight=0.6,
                initial_difficulty="medium",
            ),
            CompetencyItem(
                competency_id="comp_python",
                skill="Python",
                domain="Backend",
                priority="required",
                weight=0.4,
                initial_difficulty="medium",
            ),
        ],
        total_weight=1.0,
    )


def _eval(score: float, *, status: str = "completed") -> RubricEvaluationResult:
    band = "strong" if score >= 80 else ("moderate" if score >= 50 else "weak")
    return RubricEvaluationResult(
        question_id="q_1",
        rubric_id="rub_1",
        competency_id="comp_rag",
        criterion_results=[
            CriterionEvaluation(
                criterion_id="c1",
                concept="Vector retrieval",
                maximum_score=100,
                awarded_score=score,
                assessment_status="correct" if score >= 80 else ("partial" if score >= 50 else "missing"),
                feedback="Feedback.",
            )
        ],
        raw_score=score,
        maximum_score=100.0,
        normalized_score=score,
        performance_band=band,  # type: ignore[arg-type]
        strengths=[],
        improvement_areas=[],
        evaluation_status=status,  # type: ignore[arg-type]
    )


def _gaps(*, with_gap: bool) -> KnowledgeGapAnalysisResult:
    gap = (
        KnowledgeGap(
            competency_id="comp_rag",
            concept_id="c1",
            concept_name="Vector retrieval",
            gap_type="partial_understanding",
            severity="medium",
            supporting_evidence="Incomplete explanation.",
            improvement_focus="Clarify Vector retrieval.",
        )
        if with_gap
        else None
    )
    return KnowledgeGapAnalysisResult(
        question_id="q_1",
        competency_id="comp_rag",
        demonstrated_concepts=[] if with_gap else ["Vector retrieval"],
        knowledge_gaps=[gap] if gap else [],
        priority_gap=gap,
        recommended_focus=gap.improvement_focus if gap else None,
    )


@pytest.mark.parametrize(
    ("score", "curr_diff", "with_gap", "expected_diff", "expected_action"),
    [
        (80.0, "easy", False, "medium", "increase_difficulty"),
        (85.0, "medium", False, "hard", "increase_difficulty"),
        (50.0, "medium", True, "medium", "probe_knowledge_gap"),
        (79.0, "medium", True, "medium", "probe_knowledge_gap"),
        (49.0, "hard", True, "medium", "decrease_difficulty"),
        (30.0, "medium", True, "easy", "decrease_difficulty"),
        (20.0, "easy", True, "easy", "probe_knowledge_gap"),
    ],
)
def test_adaptive_routing_thresholds_and_boundaries(
    score: float,
    curr_diff: DifficultyLevel,
    with_gap: bool,
    expected_diff: DifficultyLevel,
    expected_action: str,
) -> None:
    engine = AdaptiveDifficultyEngine()
    decision = engine.decide(
        AdaptiveDifficultyRequest(
            current_competency_id="comp_rag",
            current_difficulty=curr_diff,
            evaluation_result=_eval(score),
            knowledge_gap_result=_gaps(with_gap=with_gap),
            competency_profile=_profile(),
            completed_scored_rounds=1,
            planned_scored_rounds=8,
            competency_history=[CompetencyAssessmentRecord(competency_id="comp_rag", rounds_assessed=1)],
        )
    )
    assert decision.next_difficulty == expected_diff
    assert decision.next_action == expected_action


def test_hard_ceiling_and_competency_switching_for_coverage() -> None:
    engine = AdaptiveDifficultyEngine()
    # At HARD with unassessed comp_python -> switches competency
    decision = engine.decide(
        AdaptiveDifficultyRequest(
            current_competency_id="comp_rag",
            current_difficulty="hard",
            evaluation_result=_eval(90.0),
            knowledge_gap_result=_gaps(with_gap=False),
            competency_profile=_profile(),
            completed_scored_rounds=2,
            planned_scored_rounds=8,
            competency_history=[CompetencyAssessmentRecord(competency_id="comp_rag", rounds_assessed=2)],
        )
    )
    assert decision.next_action == "switch_competency"
    assert decision.target_competency_id == "comp_python"

    # At HARD with all competencies assessed -> maintains HARD (never exceeds HARD)
    decision_all = engine.decide(
        AdaptiveDifficultyRequest(
            current_competency_id="comp_rag",
            current_difficulty="hard",
            evaluation_result=_eval(95.0),
            knowledge_gap_result=_gaps(with_gap=False),
            competency_profile=_profile(),
            completed_scored_rounds=5,
            planned_scored_rounds=8,
            competency_history=[
                CompetencyAssessmentRecord(competency_id="comp_rag", rounds_assessed=3),
                CompetencyAssessmentRecord(competency_id="comp_python", rounds_assessed=2),
            ],
        )
    )
    assert decision_all.next_difficulty == "hard"
    assert decision_all.next_action == "maintain_difficulty"


def test_round_completion_boundaries_and_invalid_evaluation() -> None:
    engine = AdaptiveDifficultyEngine()
    # Round 7 must NOT complete
    d7 = engine.decide(
        AdaptiveDifficultyRequest(
            current_competency_id="comp_rag",
            current_difficulty="medium",
            evaluation_result=_eval(85.0),
            knowledge_gap_result=_gaps(with_gap=False),
            competency_profile=_profile(),
            completed_scored_rounds=7,
            planned_scored_rounds=8,
        )
    )
    assert d7.next_action != "complete_interview"

    # Round 8 completes
    d8 = engine.decide(
        AdaptiveDifficultyRequest(
            current_competency_id="comp_rag",
            current_difficulty="medium",
            evaluation_result=_eval(85.0),
            knowledge_gap_result=_gaps(with_gap=False),
            competency_profile=_profile(),
            completed_scored_rounds=8,
            planned_scored_rounds=8,
        )
    )
    assert d8.next_action == "complete_interview"
    assert d8.completed_scored_rounds == 8

    # Invalid evaluation must raise and never advance
    with pytest.raises(ValueError, match="Invalid or incomplete"):
        engine.decide(
            AdaptiveDifficultyRequest(
                current_competency_id="comp_rag",
                current_difficulty="medium",
                evaluation_result=_eval(0.0, status="failed"),
                knowledge_gap_result=_gaps(with_gap=False),
                competency_profile=_profile(),
                completed_scored_rounds=3,
                planned_scored_rounds=8,
            )
        )
