"""Phase 6.7 Deterministic Knowledge-Gap Analyzer."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableLambda

from app.schemas.core_ai import (
    AnswerAnalysisResult,
    CompetencyAssessmentRecord,
    CompetencyPriority,
    ConceptAssessment,
    CriterionEvaluation,
    KnowledgeGap,
    KnowledgeGapAnalysisResult,
    KnowledgeGapSeverity,
    KnowledgeGapType,
    RubricEvaluationResult,
)

_SEVERITY_RANK: dict[KnowledgeGapSeverity, int] = {"high": 3, "medium": 2, "low": 1}


def _map_gap_type(status: str) -> KnowledgeGapType:
    if status == "missing":
        return "missing_knowledge"
    if status == "incorrect":
        return "misconception"
    return "partial_understanding"


def _compute_severity(
    *,
    status: str,
    criterion_max: int,
    awarded_ratio: float,
    competency_priority: CompetencyPriority,
    repeated_weakness: bool,
) -> KnowledgeGapSeverity:
    if status in ("missing", "incorrect"):
        if criterion_max >= 25 or repeated_weakness:
            return "high"
        if competency_priority == "required" and criterion_max >= 20:
            return "high"
        return "medium"
    if criterion_max >= 25 or awarded_ratio < 0.5 or repeated_weakness:
        return "medium"
    return "low"


def _build_supporting_evidence(assessment: ConceptAssessment, criterion: CriterionEvaluation | None) -> str:
    if assessment.status == "missing":
        return f"Concept '{assessment.concept_name}' was not addressed in the finalized answer."
    if assessment.evidence_quote:
        return f"Quote: \"{assessment.evidence_quote}\" — {assessment.explanation}"
    if criterion is not None:
        return f"Scored {criterion.awarded_score}/{criterion.maximum_score}: {assessment.explanation}"
    return assessment.explanation


class KnowledgeGapAnalyzer:
    """Identifies and prioritizes technical knowledge gaps from validated analysis & rubric scores."""

    def analyze(
        self,
        *,
        analysis: AnswerAnalysisResult,
        evaluation: RubricEvaluationResult,
        competency_priority: CompetencyPriority = "required",
        competency_history: list[CompetencyAssessmentRecord] | None = None,
    ) -> KnowledgeGapAnalysisResult:
        """Deterministically extract demonstrated concepts and prioritized knowledge gaps."""
        if analysis.analysis_status != "completed":
            raise ValueError("Cannot analyze knowledge gaps for incomplete answer analysis.")
        if evaluation.evaluation_status != "completed":
            raise ValueError("Cannot analyze knowledge gaps for incomplete rubric evaluation.")
        if analysis.question_id != evaluation.question_id:
            raise ValueError("analysis.question_id must match evaluation.question_id.")

        criterion_by_id = {c.criterion_id.strip().lower(): c for c in evaluation.criterion_results}
        repeated_weakness = any(
            h.competency_id == evaluation.competency_id
            and h.rounds_assessed >= 1
            and h.latest_score is not None
            and h.latest_score < 50.0
            for h in (competency_history or [])
        )

        demonstrated: list[str] = []
        scored_gaps: list[tuple[tuple[int, int, float, str], KnowledgeGap]] = []

        for assessment in analysis.concept_assessments:
            if assessment.status == "correct":
                demonstrated.append(assessment.concept_name)
                continue

            crit = criterion_by_id.get(assessment.concept_id.strip().lower())
            crit_max = crit.maximum_score if crit is not None else 20
            awarded_ratio = (crit.awarded_score / crit_max) if (crit is not None and crit_max > 0) else 0.0
            severity = _compute_severity(
                status=assessment.status,
                criterion_max=crit_max,
                awarded_ratio=awarded_ratio,
                competency_priority=competency_priority,
                repeated_weakness=repeated_weakness,
            )
            gap = KnowledgeGap(
                competency_id=evaluation.competency_id,
                concept_id=assessment.concept_id,
                concept_name=assessment.concept_name,
                gap_type=_map_gap_type(assessment.status),
                severity=severity,
                supporting_evidence=_build_supporting_evidence(assessment, crit),
                improvement_focus=f"Clarify and practice {assessment.concept_name}.",
                follow_up_recommended=True,
            )
            sort_key = (_SEVERITY_RANK[severity], crit_max, -awarded_ratio, assessment.concept_id)
            scored_gaps.append((sort_key, gap))

        scored_gaps.sort(key=lambda item: item[0], reverse=True)
        gaps = [item[1] for item in scored_gaps]
        priority_gap = gaps[0] if gaps else None
        recommended_focus = priority_gap.improvement_focus if priority_gap else None
        scope = "multi_round_observation" if competency_history else "single_question_observation"

        return KnowledgeGapAnalysisResult(
            question_id=evaluation.question_id,
            competency_id=evaluation.competency_id,
            demonstrated_concepts=demonstrated,
            knowledge_gaps=gaps,
            priority_gap=priority_gap,
            recommended_focus=recommended_focus,
            observation_scope=scope,
        )

    def as_runnable(self) -> RunnableLambda[dict[str, Any], KnowledgeGapAnalysisResult]:
        """Expose KnowledgeGapAnalyzer.analyze as a langchain-core RunnableLambda."""
        return RunnableLambda(
            lambda payload: self.analyze(
                analysis=payload["analysis"],
                evaluation=payload["evaluation"],
                competency_priority=payload.get("competency_priority", "required"),
                competency_history=payload.get("competency_history"),
            ),
            name="core_ai:knowledge_gap_analyzer",
        )
