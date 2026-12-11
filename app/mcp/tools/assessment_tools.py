"""MCP tools for rubric lookup, deterministic scoring, and skill-gap analysis (Phases 7.4, 7.5, 7.7)."""

from __future__ import annotations

from app.ai.core.rubric_evaluator import RubricValidationError
from app.mcp.dependencies import MCPDependencies
from app.schemas.core_ai import CriterionEvaluation
from app.schemas.mcp_tools import (
    AnalyzeSkillGapInput,
    AnalyzeSkillGapOutput,
    CalculateScoreInput,
    CalculateScoreOutput,
    GetRubricInput,
    GetRubricOutput,
    RubricCriterionProjection,
)
from app.schemas.rubric import RubricRecord


async def run_get_rubric(
    request: GetRubricInput,
    deps: MCPDependencies,
) -> GetRubricOutput:
    """Retrieve and validate the internal rubric linked to a question."""
    req = (
        request
        if isinstance(request, GetRubricInput)
        else GetRubricInput.model_validate(request)
    )
    if deps.rubric_lookup is None:
        return GetRubricOutput(
            status="not_found",
            question_id=req.question_id,
            error_message="Rubric lookup repository is not configured.",
        )

    raw = await deps.rubric_lookup(req.question_id, req.rubric_id)
    if raw is None:
        return GetRubricOutput(
            status="not_found",
            rubric_id=req.rubric_id,
            question_id=req.question_id,
            error_message="No evaluation rubric found for the requested question.",
        )

    rubric = RubricRecord.model_validate(raw)
    if rubric.question_id != req.question_id or (
        req.rubric_id is not None and rubric.rubric_id != req.rubric_id
    ):
        return GetRubricOutput(
            status="mismatch",
            rubric_id=rubric.rubric_id,
            question_id=req.question_id,
            error_message="Rubric linkage does not match the requested question or rubric ID.",
        )

    criteria = [
        RubricCriterionProjection(
            criterion_id=f"c{idx}",
            concept=c.concept,
            max_score=c.max_score,
            scoring_guidance=c.scoring_guidance,
            partial_credit_rules=c.partial_credit_rules,
        )
        for idx, c in enumerate(rubric.criteria, start=1)
    ]
    return GetRubricOutput(
        status="found",
        rubric_id=rubric.rubric_id,
        question_id=rubric.question_id,
        criteria=criteria,
        maximum_score=rubric.maximum_score,
    )


def _build_validated_criterion_evals(
    req: CalculateScoreInput,
    rubric: RubricRecord,
) -> list[CriterionEvaluation]:
    auth_criteria = {f"c{idx}": crit for idx, crit in enumerate(rubric.criteria, start=1)}
    by_id: dict[str, CriterionEvaluation] = {}
    for item in req.criterion_assessments:
        cid = item.criterion_id.strip().lower()
        if cid in by_id:
            raise RubricValidationError(f"Duplicate criterion_id: {item.criterion_id}")
        if cid not in auth_criteria:
            raise RubricValidationError(
                f"Unknown criterion_id '{item.criterion_id}' for rubric '{rubric.rubric_id}'."
            )
        auth = auth_criteria[cid]
        if item.awarded_score < 0.0 or item.awarded_score > float(auth.max_score):
            raise RubricValidationError(
                f"awarded_score {item.awarded_score} exceeds authoritative max_score {auth.max_score} for '{cid}'."
            )
        by_id[cid] = CriterionEvaluation(
            criterion_id=cid,
            concept=auth.concept,
            maximum_score=auth.max_score,
            awarded_score=item.awarded_score,
            assessment_status=item.assessment_status,
            evidence=item.evidence,
            feedback=item.feedback,
        )
    missing = [cid for cid in auth_criteria if cid not in by_id]
    if missing:
        raise RubricValidationError(
            f"Incomplete criterion assessments; missing: {', '.join(missing)}"
        )
    return [by_id[cid] for cid in auth_criteria]


async def run_calculate_score(
    request: CalculateScoreInput,
    deps: MCPDependencies,
) -> CalculateScoreOutput:
    """Calculate a deterministic normalized score using authoritative rubric bounds."""
    req = (
        request
        if isinstance(request, CalculateScoreInput)
        else CalculateScoreInput.model_validate(request)
    )
    if deps.rubric_lookup is None:
        raise RubricValidationError("Rubric lookup repository is required for score calculation.")

    raw_rubric = await deps.rubric_lookup(req.question_id, req.rubric_id)
    if raw_rubric is None:
        raise RubricValidationError(
            f"Rubric '{req.rubric_id}' not found for question '{req.question_id}'."
        )
    rubric = RubricRecord.model_validate(raw_rubric)
    if rubric.question_id != req.question_id or rubric.rubric_id != req.rubric_id:
        raise RubricValidationError(
            "Rubric linkage mismatch: rubric does not belong to the requested question."
        )

    ordered = _build_validated_criterion_evals(req, rubric)
    raw_score, max_score, norm_score, band = deps.rubric_evaluator.calculate_score(ordered)
    return CalculateScoreOutput(
        question_id=req.question_id,
        rubric_id=rubric.rubric_id,
        raw_score=raw_score,
        maximum_score=max_score,
        normalized_score=norm_score,
        performance_band=band,
        evaluation_status="completed",
    )


def run_analyze_skill_gap(
    request: AnalyzeSkillGapInput,
    deps: MCPDependencies,
) -> AnalyzeSkillGapOutput:
    """Identify technical knowledge gaps from validated analysis and rubric evaluation."""
    req = (
        request
        if isinstance(request, AnalyzeSkillGapInput)
        else AnalyzeSkillGapInput.model_validate(request)
    )
    res = deps.knowledge_gap_analyzer.analyze(
        analysis=req.analysis,
        evaluation=req.evaluation,
        competency_priority=req.competency_priority,
    )
    return AnalyzeSkillGapOutput(
        competency_id=res.competency_id,
        demonstrated_concepts=res.demonstrated_concepts,
        knowledge_gaps=res.knowledge_gaps,
        priority_gap=res.priority_gap,
        severity=res.priority_gap.severity if res.priority_gap is not None else None,
        recommended_focus=res.recommended_focus,
        observation_scope=res.observation_scope,
    )
