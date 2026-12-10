"""Assessment score-range and paraphrase consistency evaluator (evaluation-only)."""

from __future__ import annotations

from app.schemas.llm_evaluation import (
    AssessmentConsistencyEvaluation,
    EvaluationCase,
    EvaluationMetricStatus,
    EvaluationObservation,
)

# Engineering decision: 5-point tolerance on normalized 0-100 scale for paraphrase pairs.
ASSESSMENT_PARAPHRASE_TOLERANCE = 5.0


class AssessmentEvaluator:
    """Evaluates synthetic assessment score range and paraphrase consistency."""

    def __init__(self, *, tolerance: float = ASSESSMENT_PARAPHRASE_TOLERANCE) -> None:
        self._tolerance = tolerance

    def evaluate(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation,
        *,
        peer_scores_by_group: dict[str, list[float]] | None = None,
    ) -> AssessmentConsistencyEvaluation:
        if observation.assigned_score is None or (
            case.expected_score_min is None and case.expected_score_max is None
        ):
            return AssessmentConsistencyEvaluation(status=EvaluationMetricStatus.NOT_EVALUATED)

        score = observation.assigned_score
        in_range = True
        if case.expected_score_min is not None and score < case.expected_score_min:
            in_range = False
        if case.expected_score_max is not None and score > case.expected_score_max:
            in_range = False

        delta: float | None = None
        within_tol: bool | None = None
        if case.paraphrase_group_id and peer_scores_by_group:
            grp_scores = peer_scores_by_group.get(case.paraphrase_group_id, [])
            if len(grp_scores) >= 2:
                delta = round(max(grp_scores) - min(grp_scores), 4)
                within_tol = delta <= self._tolerance

        return AssessmentConsistencyEvaluation(
            status=EvaluationMetricStatus.EVALUATED,
            assigned_score=score,
            within_expected_range=in_range,
            paraphrase_group_id=case.paraphrase_group_id,
            paraphrase_score_delta=delta,
            within_consistency_tolerance=within_tol,
        )
