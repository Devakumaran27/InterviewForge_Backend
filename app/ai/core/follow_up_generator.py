"""Phase 6.9 Adaptive Follow-Up Question Generator."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableLambda
from psycopg import AsyncConnection

from app.ai.core.adaptive_difficulty import MIN_INTERVIEW_SCORED_ROUNDS
from app.ai.core.question_generator import InterviewQuestionGenerator
from app.ai.rag.embeddings.embedding_service import EmbeddingProvider
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.schemas.core_ai import (
    CompetencyItem,
    FollowUpGenerationRequest,
    FollowUpGenerationResult,
    QuestionGenerationRequest,
)


def _find_target_competency(req: FollowUpGenerationRequest) -> CompetencyItem:
    target_id = req.adaptive_decision.target_competency_id
    for item in req.competency_profile.competencies:
        if item.competency_id == target_id:
            return item
    raise ValueError(f"Target competency '{target_id}' not found in CompetencyProfile.")


def _build_question_request(
    req: FollowUpGenerationRequest,
    target_comp: CompetencyItem,
) -> QuestionGenerationRequest:
    asked_ids = list(req.asked_question_ids)
    for qid in (req.current_question.question_id, req.current_question.source_question_id):
        if qid and qid not in asked_ids:
            asked_ids.append(qid)

    prev_texts = list(req.previous_question_texts)
    if req.current_question.question_text not in prev_texts:
        prev_texts.append(req.current_question.question_text)

    gap_concept = req.adaptive_decision.target_concept
    if gap_concept is None and req.knowledge_gap_result.priority_gap is not None:
        gap_concept = req.knowledge_gap_result.priority_gap.concept_name

    return QuestionGenerationRequest(
        interview_id=req.interview_id,
        competency_id=target_comp.competency_id,
        skill=target_comp.skill,
        domain=target_comp.domain,
        seniority=req.competency_profile.seniority,
        difficulty=req.adaptive_decision.next_difficulty,
        round_number=req.completed_scored_rounds + 1,
        asked_question_ids=asked_ids,
        previous_question_texts=prev_texts,
        knowledge_gap=gap_concept,
        use_llm_formulation=req.use_llm_formulation,
    )


class FollowUpQuestionGenerator:
    """Generates the next adaptive question by reusing InterviewQuestionGenerator."""

    def __init__(self, question_generator: InterviewQuestionGenerator) -> None:
        self._question_generator = question_generator

    async def generate(
        self,
        request: FollowUpGenerationRequest,
        *,
        conn: AsyncConnection[Any],
        embedding_provider: EmbeddingProvider | None = None,
        embedding_quota_manager: QuotaManager | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> FollowUpGenerationResult:
        """Select or formulate the next eligible follow-up question."""
        req = (
            request
            if isinstance(request, FollowUpGenerationRequest)
            else FollowUpGenerationRequest.model_validate(request)
        )
        decision = req.adaptive_decision
        min_rounds = max(MIN_INTERVIEW_SCORED_ROUNDS, req.planned_scored_rounds)

        if decision.next_action == "complete_interview":
            if req.completed_scored_rounds < min_rounds:
                raise ValueError(
                    f"Cannot complete interview before {min_rounds} valid scored rounds."
                )
            return FollowUpGenerationResult(
                next_action="complete_interview",
                next_question=None,
                candidate_next_question=None,
                target_competency_id=decision.target_competency_id,
                target_concept=None,
                next_difficulty=decision.next_difficulty,
                reason_code=decision.reason_code,
                generation_status="completed",
                fallback_reason=decision.fallback_reason,
            )

        target_comp = _find_target_competency(req)
        q_req = _build_question_request(req, target_comp)
        generated = await self._question_generator.generate(
            q_req,
            conn=conn,
            embedding_provider=embedding_provider,
            embedding_quota_manager=embedding_quota_manager,
            precomputed_query_vector=precomputed_query_vector,
        )
        if generated.generation_method == "exhausted":
            others = [c for c in req.competency_profile.competencies if c.competency_id != target_comp.competency_id]
            others.sort(key=lambda c: (-float(c.weight), c.competency_id))
            for alt_comp in others:
                alt_req = _build_question_request(req, alt_comp)
                alt_gen = await self._question_generator.generate(
                    alt_req,
                    conn=conn,
                    embedding_provider=embedding_provider,
                    embedding_quota_manager=embedding_quota_manager,
                    precomputed_query_vector=precomputed_query_vector,
                )
                if alt_gen.generation_method != "exhausted":
                    target_comp, q_req, generated = alt_comp, alt_req, alt_gen
                    break

        if generated.generation_method == "exhausted":
            return FollowUpGenerationResult(
                next_action=decision.next_action,
                next_question=None,
                candidate_next_question=None,
                target_competency_id=target_comp.competency_id,
                target_concept=decision.target_concept,
                next_difficulty=generated.difficulty,
                reason_code="follow_up_questions_exhausted",
                generation_status="exhausted",
                fallback_reason=generated.fallback_reason or decision.fallback_reason,
            )

        return FollowUpGenerationResult(
            next_action=decision.next_action,
            next_question=generated,
            candidate_next_question=generated.to_candidate_question(q_req.round_number),
            target_competency_id=target_comp.competency_id,
            target_concept=decision.target_concept,
            next_difficulty=generated.difficulty,
            reason_code=decision.reason_code,
            generation_status="generated",
            fallback_reason=generated.fallback_reason or decision.fallback_reason,
        )

    def as_runnable(self) -> RunnableLambda[dict[str, Any], FollowUpGenerationResult]:
        """Expose FollowUpQuestionGenerator.generate as an async RunnableLambda."""
        async def _invoke(payload: dict[str, Any]) -> FollowUpGenerationResult:
            return await self.generate(
                payload["request"],
                conn=payload["conn"],
                embedding_provider=payload.get("embedding_provider"),
                embedding_quota_manager=payload.get("embedding_quota_manager"),
                precomputed_query_vector=payload.get("precomputed_query_vector"),
            )

        return RunnableLambda(_invoke, name="core_ai:follow_up_question_generator")
