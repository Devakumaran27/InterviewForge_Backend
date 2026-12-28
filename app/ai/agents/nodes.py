"""Phase 8.4–8.7 Modular LangGraph node implementations (<= 60 lines each)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langgraph.types import interrupt

from app.ai.agents.mcp_client import MCPClientGateway
from app.ai.agents.state import (
    CompetencyScoreSummary,
    FinalInterviewAssessment,
    InterviewState,
)
from app.ai.core.adaptive_difficulty import AdaptiveDifficultyEngine
from app.ai.core.answer_analyzer import CandidateAnswerAnalyzer
from app.ai.core.competency_extractor import CompetencyExtractor
from app.ai.core.decision_explanation import DecisionExplanationGenerator
from app.ai.core.jd_analyzer import JobDescriptionAnalyzer
from app.ai.core.off_topic_detector import OffTopicDetector
from app.ai.core.rubric_evaluator import RubricEvaluator
from app.schemas.core_ai import (
    AdaptiveDifficultyDecision,
    AdaptiveDifficultyRequest,
    AnswerAnalysisRequest,
    AnswerAnalysisResult,
    CompetencyAssessmentRecord,
    CompetencyExtractionRequest,
    CompetencyItem,
    CompetencyProfile,
    InternalGeneratedQuestion,
    JobDescriptionAnalysisRequest,
    JobDescriptionAnalysisResult,
    KnowledgeGapAnalysisResult,
    OffTopicDetectionResult,
    RubricEvaluationResult,
    UnifiedCandidateAnswer,
)
from app.schemas.mcp_tools import (
    AnalyzeSkillGapInput,
    CalculateScoreInput,
    CheckDuplicateQuestionInput,
    CriterionScoreInput,
    GetRubricInput,
    RecommendResourcesInput,
    SearchQuestionsInput,
)
from app.schemas.question import DifficultyLevel
from app.schemas.rubric import RubricCriterion, RubricRecord

_FALLBACK_ORDER: dict[DifficultyLevel, tuple[DifficultyLevel, ...]] = {
    "easy": ("easy", "medium"),
    "medium": ("medium", "easy", "hard"),
    "hard": ("hard", "medium"),
}

_VALIDATED_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "rag": ("embeddings", "chunking", "pgvector"),
    "java": ("java_core", "java_concurrency"),
    "oop": ("java_core", "java_concurrency"),
}

_CROSS_COMP_EXPLANATION = (
    "We have completed the available questions for this skill. "
    "We are moving to another required competency to assess your broader technical understanding."
)


@dataclass
class WorkflowDependencies:
    """Shared stateless services and MCP gateway injected into graph nodes."""

    jd_analyzer: JobDescriptionAnalyzer
    competency_extractor: CompetencyExtractor
    answer_analyzer: CandidateAnswerAnalyzer
    rubric_evaluator: RubricEvaluator
    difficulty_engine: AdaptiveDifficultyEngine
    off_topic_detector: OffTopicDetector
    explanation_generator: DecisionExplanationGenerator
    mcp_gateway: MCPClientGateway


def _build_question_and_rubric_dicts(
    q: Any,
    rub: Any,
    *,
    competency_id: str,
    requested_diff: DifficultyLevel,
    cand_diff: DifficultyLevel,
) -> tuple[dict[str, Any], dict[str, Any], InternalGeneratedQuestion, str | None]:
    fb = None if cand_diff == requested_diff else f"Fell back from {requested_diff} to {cand_diff}."
    rubric_model = RubricRecord(
        rubric_id=rub.rubric_id,
        question_id=rub.question_id,
        criteria=[
            RubricCriterion(
                concept=c.concept,
                max_score=c.max_score,
                scoring_guidance=c.scoring_guidance,
                partial_credit_rules=c.partial_credit_rules,
            )
            for c in rub.criteria
        ],
        maximum_score=rub.maximum_score or 100,
    )
    internal_q = InternalGeneratedQuestion(
        question_id=q.question_id,
        source_question_id=q.question_id,
        competency_id=competency_id,
        skill=q.skill,
        question_text=q.question_text,
        difficulty=q.difficulty,
        expected_concepts=[c.concept for c in rub.criteria],
        rubric_id=rub.rubric_id,
        source_ids=[q.question_id],
        generation_method="retrieval_selected",
        fallback_reason=fb,
    )
    return internal_q.model_dump(), rubric_model.model_dump(), internal_q, fb


async def _select_question_via_mcp(
    deps: WorkflowDependencies,
    *,
    skill: str,
    domain: str,
    difficulty: DifficultyLevel,
    target_concept: str | None,
    asked_ids: list[str],
    prev_texts: list[str],
    competency_id: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, InternalGeneratedQuestion | None, str | None]:
    for cand_diff in _FALLBACK_ORDER[difficulty]:
        search_res = await deps.mcp_gateway.search_questions(
            SearchQuestionsInput(
                competency_or_skill=skill,
                domain=domain,
                difficulty=cand_diff,
                target_concept=target_concept,
                excluded_question_ids=asked_ids,
                limit=5,
            )
        )
        for q in search_res.questions:
            dup = await deps.mcp_gateway.check_duplicate_question(
                CheckDuplicateQuestionInput(
                    question_id=q.question_id,
                    question_text=q.question_text,
                    asked_question_ids=asked_ids,
                    previous_question_texts=prev_texts,
                )
            )
            if dup.is_duplicate:
                continue
            rub = await deps.mcp_gateway.get_rubric(GetRubricInput(question_id=q.question_id))
            if rub.status == "found" and rub.rubric_id:
                return _build_question_and_rubric_dicts(
                    q, rub, competency_id=competency_id, requested_diff=difficulty, cand_diff=cand_diff
                )
    return None, None, None, "no_eligible_questions"


async def analyze_jd_node(state: InterviewState, deps: WorkflowDependencies) -> dict[str, Any]:
    """Analyze the raw job description into structured skills and seniority."""
    req = JobDescriptionAnalysisRequest(
        raw_jd_text=state["job_description"],
        target_role=state.get("target_role"),
    )
    jd_res = await deps.jd_analyzer.analyze(req)
    return {
        "jd_analysis": jd_res.model_dump(),
        "seniority": jd_res.seniority,
    }


def extract_competencies_node(state: InterviewState, deps: WorkflowDependencies) -> dict[str, Any]:
    """Extract weighted competencies and initialize interview tracking state."""
    jd_res = JobDescriptionAnalysisResult.model_validate(state["jd_analysis"])
    planned = max(8, int(state.get("total_rounds", 8)))
    profile = deps.competency_extractor.extract(
        CompetencyExtractionRequest(jd_analysis=jd_res, planned_rounds=planned)
    )
    first = profile.competencies[0]
    return {
        "competency_profile": profile.model_dump(),
        "competencies": [c.model_dump() for c in profile.competencies],
        "current_competency_id": first.competency_id,
        "current_skill": first.skill,
        "current_difficulty": first.initial_difficulty,
        "current_round": 0,
        "total_rounds": planned,
        "asked_question_ids": [],
        "previous_question_texts": [],
        "conversation_history": [],
        "competency_scores": {c.competency_id: [] for c in profile.competencies},
        "competency_history": [],
        "all_knowledge_gaps": [],
        "is_completed": False,
        "completion_status": "in_progress",
    }


async def _select_initial_question(
    deps: WorkflowDependencies,
    *,
    profile: CompetencyProfile,
    comp: Any,
    difficulty: DifficultyLevel,
    asked_ids: list[str],
    prev_texts: list[str],
    comp_scores_map: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, InternalGeneratedQuestion | None, str | None, Any]:
    iq_dict, rub_dict, iq_obj, fb = await _select_question_via_mcp(
        deps, skill=comp.skill, domain=comp.domain, difficulty=difficulty,
        target_concept=None, asked_ids=asked_ids, prev_texts=prev_texts,
        competency_id=comp.competency_id,
    )
    if iq_dict is not None and iq_obj is not None:
        return iq_dict, rub_dict, iq_obj, fb, comp
    for alias in _VALIDATED_SKILL_ALIASES.get(comp.skill.lower(), ()):
        iq_dict, rub_dict, iq_obj, _ = await _select_question_via_mcp(
            deps, skill=alias, domain=comp.domain, difficulty=difficulty,
            target_concept=None, asked_ids=asked_ids, prev_texts=prev_texts,
            competency_id=comp.competency_id,
        )
        if iq_dict is not None and iq_obj is not None:
            return iq_dict, rub_dict, iq_obj, f"skill_alias_fallback:{alias}", comp
    iq_dict, rub_dict, iq_obj, fb, selected_comp, _ = await _select_with_hierarchy(
        deps, profile=profile, target_comp=comp, difficulty=difficulty,
        target_concept=None, asked_ids=asked_ids, prev_texts=prev_texts,
        comp_scores_map=comp_scores_map,
    )
    return iq_dict, rub_dict, iq_obj, fb, selected_comp


async def retrieve_question_node(state: InterviewState, deps: WorkflowDependencies) -> dict[str, Any]:
    """Retrieve the initial interview question and rubric through MCP."""
    profile = CompetencyProfile.model_validate(state["competency_profile"])
    comp = next(c for c in profile.competencies if c.competency_id == state["current_competency_id"])
    iq_dict, rub_dict, iq_obj, fb, selected_comp = await _select_initial_question(
        deps,
        profile=profile,
        comp=comp,
        difficulty=state["current_difficulty"],  # type: ignore[arg-type]
        asked_ids=list(state.get("asked_question_ids", [])),
        prev_texts=list(state.get("previous_question_texts", [])),
        comp_scores_map=dict(state.get("competency_scores") or {}),
    )
    if iq_dict is None or iq_obj is None:
        return {
            "current_question": None,
            "candidate_question": None,
            "current_rubric": None,
            "next_action": "questions_exhausted",
            "completion_status": "questions_exhausted",
            "follow_up_reason": fb,
        }
    cand_q = iq_obj.to_candidate_question(round_number=int(state.get("current_round", 0)) + 1)
    return {
        "current_competency_id": selected_comp.competency_id,
        "current_skill": selected_comp.skill,
        "current_question": iq_dict,
        "candidate_question": cand_q.model_dump(),
        "current_rubric": rub_dict,
        "current_difficulty": iq_obj.difficulty,
        "redirect_message": None,
        "follow_up_reason": fb,
    }


def wait_for_answer_node(state: InterviewState) -> dict[str, Any]:
    """Pause via LangGraph interrupt() until a finalized candidate answer arrives."""
    payload = {
        "interview_id": state["interview_id"],
        "round_number": int(state.get("current_round", 0)) + 1,
        "candidate_question": state.get("candidate_question"),
        "redirect_message": state.get("redirect_message"),
        "decision_explanation": state.get("decision_explanation"),
    }
    raw_answer = interrupt(payload)
    answer = UnifiedCandidateAnswer.model_validate(raw_answer)
    current_q = state.get("current_question") or {}
    if answer.question_id != current_q.get("question_id"):
        raise ValueError("Candidate answer question_id does not match active question.")
    return {"candidate_answer": answer.model_dump()}


async def evaluate_answer_node(state: InterviewState, deps: WorkflowDependencies) -> dict[str, Any]:
    """Analyze finalized candidate answer and run deterministic off-topic detection."""
    profile = CompetencyProfile.model_validate(state["competency_profile"])
    comp = next(c for c in profile.competencies if c.competency_id == state["current_competency_id"])
    iq = InternalGeneratedQuestion.model_validate(state["current_question"])
    rubric = RubricRecord.model_validate(state["current_rubric"])
    ans = UnifiedCandidateAnswer.model_validate(state["candidate_answer"])

    analysis = await deps.answer_analyzer.analyze(
        AnswerAnalysisRequest(
            interview_id=state["interview_id"],
            round_number=int(state.get("current_round", 0)) + 1,
            internal_question=iq,
            candidate_answer=ans,
            selected_competency=comp,
            rubric=rubric,
        )
    )
    off_topic = deps.off_topic_detector.detect(
        analysis=analysis,
        question_text=iq.question_text,
    )
    return {
        "answer_analysis": analysis.model_dump(),
        "off_topic_result": off_topic.model_dump(),
    }


def redirect_candidate_node(state: InterviewState, deps: WorkflowDependencies) -> dict[str, Any]:
    """Redirect off-topic or invalid responses without scoring or advancing rounds."""
    off_topic = OffTopicDetectionResult.model_validate(state["off_topic_result"])
    explanation = deps.explanation_generator.generate(
        off_topic_result=off_topic,
        current_difficulty=state["current_difficulty"],  # type: ignore[arg-type]
        current_competency_id=state["current_competency_id"],
    )
    return {
        "redirect_message": off_topic.redirect_message,
        "decision_explanation": explanation.model_dump(),
        "next_action": "redirect_off_topic",
        "follow_up_reason": off_topic.reason_code,
    }


def _build_score_state_update(
    state: InterviewState,
    iq: InternalGeneratedQuestion,
    comp: CompetencyItem,
    final_eval: RubricEvaluationResult,
    gap_result: KnowledgeGapAnalysisResult,
) -> dict[str, Any]:
    new_round = int(state.get("current_round", 0)) + 1
    comp_scores = {k: list(v) for k, v in (state.get("competency_scores") or {}).items()}
    comp_scores.setdefault(comp.competency_id, []).append(final_eval.normalized_score)
    history_map = {h["competency_id"]: dict(h) for h in state.get("competency_history", [])}
    prev_h = history_map.get(comp.competency_id, {"competency_id": comp.competency_id, "rounds_assessed": 0})
    history_map[comp.competency_id] = {
        "competency_id": comp.competency_id,
        "rounds_assessed": int(prev_h["rounds_assessed"]) + 1,
        "latest_score": final_eval.normalized_score,
        "latest_difficulty": iq.difficulty,
    }
    convo = [*list(state.get("conversation_history", [])), {
        "round": new_round,
        "question_id": iq.question_id,
        "competency_id": comp.competency_id,
        "difficulty": iq.difficulty,
        "score": final_eval.normalized_score,
        "band": final_eval.performance_band,
    }]
    all_gaps = [*list(state.get("all_knowledge_gaps", [])), *[g.model_dump() for g in gap_result.knowledge_gaps]]
    return {
        "current_round": new_round,
        "asked_question_ids": [*list(state.get("asked_question_ids", [])), iq.question_id],
        "previous_question_texts": [*list(state.get("previous_question_texts", [])), iq.question_text],
        "competency_scores": comp_scores,
        "competency_history": list(history_map.values()),
        "conversation_history": convo,
        "rubric_evaluation": final_eval.model_dump(),
        "knowledge_gaps": gap_result.model_dump(),
        "all_knowledge_gaps": all_gaps,
        "redirect_message": None,
    }


async def score_and_analyze_gaps_node(
    state: InterviewState, deps: WorkflowDependencies
) -> dict[str, Any]:
    """Score answer via MCP calculate_score and detect gaps via MCP analyze_skill_gap."""
    iq = InternalGeneratedQuestion.model_validate(state["current_question"])
    rubric = RubricRecord.model_validate(state["current_rubric"])
    analysis = AnswerAnalysisResult.model_validate(state["answer_analysis"])
    profile = CompetencyProfile.model_validate(state["competency_profile"])
    comp = next(c for c in profile.competencies if c.competency_id == state["current_competency_id"])

    local_eval = deps.rubric_evaluator.evaluate(internal_question=iq, analysis=analysis, rubric=rubric)
    mcp_score = await deps.mcp_gateway.calculate_score(
        CalculateScoreInput(
            question_id=iq.question_id,
            rubric_id=rubric.rubric_id,
            criterion_assessments=[
                CriterionScoreInput(
                    criterion_id=c.criterion_id, concept=c.concept, awarded_score=c.awarded_score,
                    assessment_status=c.assessment_status, evidence=c.evidence, feedback=c.feedback,
                )
                for c in local_eval.criterion_results
            ],
        )
    )
    final_eval = local_eval.model_copy(
        update={
            "raw_score": mcp_score.raw_score, "maximum_score": mcp_score.maximum_score,
            "normalized_score": mcp_score.normalized_score, "performance_band": mcp_score.performance_band,
        }
    )
    gap_out = await deps.mcp_gateway.analyze_skill_gap(
        AnalyzeSkillGapInput(analysis=analysis, evaluation=final_eval, competency_priority=comp.priority)
    )
    gap_result = KnowledgeGapAnalysisResult(
        question_id=iq.question_id, competency_id=gap_out.competency_id,
        demonstrated_concepts=gap_out.demonstrated_concepts, knowledge_gaps=gap_out.knowledge_gaps,
        priority_gap=gap_out.priority_gap, recommended_focus=gap_out.recommended_focus,
        observation_scope=gap_out.observation_scope,
    )
    return _build_score_state_update(state, iq, comp, final_eval, gap_result)


def adaptive_router_node(state: InterviewState, deps: WorkflowDependencies) -> dict[str, Any]:
    """Compute adaptive difficulty/competency decision and candidate-safe explanation."""
    profile = CompetencyProfile.model_validate(state["competency_profile"])
    evaluation = RubricEvaluationResult.model_validate(state["rubric_evaluation"])
    gaps = KnowledgeGapAnalysisResult.model_validate(state["knowledge_gaps"])
    off_topic = OffTopicDetectionResult.model_validate(state["off_topic_result"])
    history = [CompetencyAssessmentRecord.model_validate(h) for h in state.get("competency_history", [])]

    decision = deps.difficulty_engine.decide(
        AdaptiveDifficultyRequest(
            current_competency_id=state["current_competency_id"],
            current_difficulty=state["current_difficulty"],  # type: ignore[arg-type]
            evaluation_result=evaluation,
            knowledge_gap_result=gaps,
            competency_profile=profile,
            completed_scored_rounds=int(state["current_round"]),
            planned_scored_rounds=int(state["total_rounds"]),
            competency_history=history,
        )
    )
    explanation = deps.explanation_generator.generate(
        off_topic_result=off_topic,
        current_difficulty=state["current_difficulty"],  # type: ignore[arg-type]
        current_competency_id=state["current_competency_id"],
        adaptive_decision=decision,
    )
    completed = decision.next_action == "complete_interview"
    return {
        "adaptive_decision": decision.model_dump(),
        "next_action": decision.next_action,
        "follow_up_reason": decision.reason_code,
        "decision_explanation": explanation.model_dump(),
        "is_completed": completed,
        "completion_status": "completed" if completed else "in_progress",
    }


def _order_fallback_competencies(
    profile: CompetencyProfile,
    target_comp: Any,
    comp_scores_map: dict[str, Any],
) -> list[Any]:
    others = [c for c in profile.competencies if c.competency_id != target_comp.competency_id]
    others.sort(
        key=lambda c: (
            len(comp_scores_map.get(c.competency_id) or []),
            -float(c.weight),
            c.competency_id,
        )
    )
    return [target_comp, *others]


async def _select_with_hierarchy(
    deps: WorkflowDependencies,
    *,
    profile: CompetencyProfile,
    target_comp: Any,
    difficulty: DifficultyLevel,
    target_concept: str | None,
    asked_ids: list[str],
    prev_texts: list[str],
    comp_scores_map: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, InternalGeneratedQuestion | None, str | None, Any, bool]:
    ordered = _order_fallback_competencies(profile, target_comp, comp_scores_map)
    for idx, comp in enumerate(ordered):
        concept = target_concept if idx == 0 else None
        iq_dict, rub_dict, iq_obj, fb = await _select_question_via_mcp(
            deps, skill=comp.skill, domain=comp.domain, difficulty=difficulty,
            target_concept=concept, asked_ids=asked_ids, prev_texts=prev_texts,
            competency_id=comp.competency_id,
        )
        if iq_dict is not None and iq_obj is not None:
            return iq_dict, rub_dict, iq_obj, fb, comp, idx > 0
    for comp in ordered:
        for alias in _VALIDATED_SKILL_ALIASES.get(comp.skill.lower(), ()):
            iq_dict, rub_dict, iq_obj, _ = await _select_question_via_mcp(
                deps, skill=alias, domain=comp.domain, difficulty=difficulty,
                target_concept=None, asked_ids=asked_ids, prev_texts=prev_texts,
                competency_id=comp.competency_id,
            )
            if iq_dict is not None and iq_obj is not None:
                return iq_dict, rub_dict, iq_obj, f"skill_alias_fallback:{alias}", comp, True
    seen_domains: set[str] = set()
    for comp in ordered:
        if comp.domain in seen_domains:
            continue
        seen_domains.add(comp.domain)
        iq_dict, rub_dict, iq_obj, _ = await _select_question_via_mcp(
            deps, skill=comp.domain, domain=comp.domain, difficulty=difficulty,
            target_concept=None, asked_ids=asked_ids, prev_texts=prev_texts,
            competency_id=comp.competency_id,
        )
        if iq_dict is not None and iq_obj is not None:
            return iq_dict, rub_dict, iq_obj, "domain_bank_fallback", comp, True
    return None, None, None, "no_eligible_questions", target_comp, False


async def generate_follow_up_node(state: InterviewState, deps: WorkflowDependencies) -> dict[str, Any]:
    """Retrieve the next adaptive follow-up question via MCP with hierarchical fallback."""
    decision = AdaptiveDifficultyDecision.model_validate(state["adaptive_decision"])
    profile = CompetencyProfile.model_validate(state["competency_profile"])
    target_comp = next(c for c in profile.competencies if c.competency_id == decision.target_competency_id)

    iq_dict, rub_dict, iq_obj, fb, selected_comp, is_cross_comp = await _select_with_hierarchy(
        deps,
        profile=profile,
        target_comp=target_comp,
        difficulty=decision.next_difficulty,
        target_concept=decision.target_concept,
        asked_ids=list(state.get("asked_question_ids", [])),
        prev_texts=list(state.get("previous_question_texts", [])),
        comp_scores_map=dict(state.get("competency_scores") or {}),
    )
    if iq_dict is None or iq_obj is None:
        return {
            "current_question": None,
            "candidate_question": None,
            "current_rubric": None,
            "next_action": "questions_exhausted",
            "completion_status": "questions_exhausted",
            "is_completed": False,
            "follow_up_reason": fb,
        }
    cand_q = iq_obj.to_candidate_question(round_number=int(state["current_round"]) + 1)
    update: dict[str, Any] = {
        "current_competency_id": selected_comp.competency_id,
        "current_skill": selected_comp.skill,
        "current_difficulty": iq_obj.difficulty,
        "current_question": iq_dict,
        "candidate_question": cand_q.model_dump(),
        "current_rubric": rub_dict,
        "redirect_message": None,
        "follow_up_reason": "cross_competency_fallback" if is_cross_comp else fb,
    }
    if is_cross_comp:
        expl_dict = dict(state.get("decision_explanation") or {})
        expl_dict["explanation"] = _CROSS_COMP_EXPLANATION
        expl_dict["summary"] = _CROSS_COMP_EXPLANATION
        expl_dict["difficulty_label"] = str(iq_obj.difficulty)
        update["decision_explanation"] = expl_dict
    return update


def _derive_assessed_strengths(
    summaries: list[CompetencyScoreSummary],
    threshold: float = 80.0,
) -> list[str]:
    """Derive deterministic candidate strengths from assessed competencies >= threshold."""
    strong = [
        s for s in summaries
        if s.assessed and s.average_score is not None and s.average_score >= threshold
    ]
    strong.sort(key=lambda s: (-float(s.average_score or 0.0), s.skill))
    return [
        f"{s.skill}: {float(s.average_score):.1f}/100 ({s.rounds_assessed} round{'s' if s.rounds_assessed != 1 else ''} assessed)"
        for s in strong
    ]


async def _collect_gap_resources(
    profile: CompetencyProfile,
    gap_list: list[dict[str, Any]],
    deps: WorkflowDependencies,
    *,
    max_resources: int = 6,
) -> list[dict[str, Any]]:
    """Collect deduplicated MCP resources across distinct knowledge-gap skills."""
    comp_skill = {c.competency_id: c.skill for c in profile.competencies}
    sev_rank = {"high": 0, "medium": 1, "low": 2}
    ordered_gaps = sorted(gap_list, key=lambda g: sev_rank.get(str(g.get("severity", "medium")).lower(), 1))
    skill_concepts: dict[str, list[str]] = {}
    for g in ordered_gaps:
        skill = comp_skill.get(str(g.get("competency_id", "")))
        if not skill:
            continue
        concepts = skill_concepts.setdefault(skill, [])
        cname = g.get("concept_name")
        if isinstance(cname, str) and cname and cname not in concepts:
            concepts.append(cname)
    if not skill_concepts and profile.competencies:
        skill_concepts[profile.competencies[0].skill] = []
    seen_keys: set[str] = set()
    collected: list[dict[str, Any]] = []
    for skill, concepts in list(skill_concepts.items())[:3]:
        try:
            out = await deps.mcp_gateway.recommend_resources(
                RecommendResourcesInput(competency_or_skill=skill, target_concepts=concepts[:3], limit=3)
            )
        except Exception:  # noqa: BLE001
            continue
        for res in out.resources:
            key = str(getattr(res, "resource_id", "") or getattr(res, "url", "") or getattr(res, "title", ""))
            if key and key not in seen_keys:
                seen_keys.add(key)
                collected.append(res.model_dump())
            if len(collected) >= max_resources:
                return collected
    return collected


async def generate_report_node(state: InterviewState, deps: WorkflowDependencies) -> dict[str, Any]:
    """Aggregate scores, gaps, unassessed skills, strengths, and MCP resource recommendations."""
    profile = CompetencyProfile.model_validate(state["competency_profile"])
    comp_scores_map = state.get("competency_scores") or {}
    summaries: list[CompetencyScoreSummary] = []
    unassessed: list[str] = []
    all_round_scores: list[float] = []

    for comp in profile.competencies:
        scores = [float(s) for s in comp_scores_map.get(comp.competency_id, [])]
        all_round_scores.extend(scores)
        avg = round(sum(scores) / len(scores), 2) if scores else None
        if not scores:
            unassessed.append(comp.skill)
        summaries.append(
            CompetencyScoreSummary(
                competency_id=comp.competency_id,
                skill=comp.skill,
                rounds_assessed=len(scores),
                average_score=avg,
                assessed=bool(scores),
            )
        )

    overall = round(sum(all_round_scores) / len(all_round_scores), 2) if all_round_scores else 0.0
    gap_list = list(state.get("all_knowledge_gaps", []))
    strengths = _derive_assessed_strengths(summaries, threshold=80.0)
    resources = await _collect_gap_resources(profile, gap_list, deps)
    status = "completed" if state.get("is_completed") else "questions_exhausted"
    report = FinalInterviewAssessment(
        interview_id=state["interview_id"],
        overall_score=overall,
        competency_scores=summaries,
        unassessed_competencies=unassessed,
        strengths=strengths,
        knowledge_gaps=gap_list,
        recommended_resources=resources,
        valid_scored_rounds=int(state.get("current_round", 0)),
        planned_rounds=int(state.get("total_rounds", 8)),
        completion_status=status,
    )
    return {"final_report": report.model_dump()}
