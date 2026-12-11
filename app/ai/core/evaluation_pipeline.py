"""Phase 6 Batch B end-to-end evaluation pipeline composition."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableLambda
from psycopg import AsyncConnection

from app.ai.core.adaptive_difficulty import AdaptiveDifficultyEngine
from app.ai.core.answer_analyzer import CandidateAnswerAnalyzer
from app.ai.core.decision_explanation import DecisionExplanationGenerator
from app.ai.core.follow_up_generator import FollowUpQuestionGenerator
from app.ai.core.knowledge_gap_analyzer import KnowledgeGapAnalyzer
from app.ai.core.off_topic_detector import OffTopicDetector
from app.ai.core.rubric_evaluator import RubricEvaluator
from app.ai.rag.embeddings.embedding_service import EmbeddingProvider
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.schemas.core_ai import (
    AdaptiveDifficultyRequest,
    AnswerAnalysisRequest,
    AnswerAnalysisResult,
    BatchBEvaluationPipelineResult,
    CandidateSafeEvaluationProjection,
    CandidateSafeTurnProjection,
    CompetencyAssessmentRecord,
    CompetencyProfile,
    FollowUpGenerationRequest,
    InterviewTurnResult,
    InterviewTurnStatus,
    OffTopicDetectionResult,
)
from app.schemas.rubric import RubricRecord


class BatchBEvaluationPipeline:
    """Stateless LangGraph-ready composition of Phases 6.5 -> 6.6 -> 6.7 -> 6.8."""

    def __init__(
        self,
        *,
        answer_analyzer: CandidateAnswerAnalyzer,
        rubric_evaluator: RubricEvaluator | None = None,
        knowledge_gap_analyzer: KnowledgeGapAnalyzer | None = None,
        difficulty_engine: AdaptiveDifficultyEngine | None = None,
        off_topic_detector: OffTopicDetector | None = None,
        follow_up_generator: FollowUpQuestionGenerator | None = None,
        explanation_generator: DecisionExplanationGenerator | None = None,
    ) -> None:
        self._answer_analyzer = answer_analyzer
        self._rubric_evaluator = rubric_evaluator or RubricEvaluator()
        self._gap_analyzer = knowledge_gap_analyzer or KnowledgeGapAnalyzer()
        self._difficulty_engine = difficulty_engine or AdaptiveDifficultyEngine()
        self._off_topic_detector = off_topic_detector or OffTopicDetector()
        self._follow_up_generator = follow_up_generator
        self._explanation_generator = explanation_generator or DecisionExplanationGenerator()

    async def run(
        self,
        *,
        analysis_request: AnswerAnalysisRequest,
        rubric: RubricRecord,
        competency_profile: CompetencyProfile,
        completed_scored_rounds_before: int,
        planned_scored_rounds: int = 8,
        competency_history: list[CompetencyAssessmentRecord] | None = None,
    ) -> BatchBEvaluationPipelineResult:
        """Execute answer analysis, rubric scoring, gap analysis, and adaptive routing."""
        req_with_rubric = (
            analysis_request
            if analysis_request.rubric is not None
            else analysis_request.model_copy(update={"rubric": rubric})
        )
        analysis = await self._answer_analyzer.analyze(req_with_rubric)
        evaluation = self._rubric_evaluator.evaluate(
            internal_question=req_with_rubric.internal_question,
            analysis=analysis,
            rubric=rubric,
        )
        gaps = self._gap_analyzer.analyze(
            analysis=analysis,
            evaluation=evaluation,
            competency_priority=req_with_rubric.selected_competency.priority,
            competency_history=competency_history,
        )
        completed_after = completed_scored_rounds_before + 1
        decision = self._difficulty_engine.decide(
            AdaptiveDifficultyRequest(
                current_competency_id=req_with_rubric.selected_competency.competency_id,
                current_difficulty=req_with_rubric.internal_question.difficulty,
                evaluation_result=evaluation,
                knowledge_gap_result=gaps,
                competency_profile=competency_profile,
                completed_scored_rounds=completed_after,
                planned_scored_rounds=planned_scored_rounds,
                competency_history=competency_history or [],
            )
        )
        candidate_safe = CandidateSafeEvaluationProjection(
            question_id=evaluation.question_id,
            competency_id=evaluation.competency_id,
            normalized_score=evaluation.normalized_score,
            performance_band=evaluation.performance_band,
            strengths=evaluation.strengths,
            improvement_areas=evaluation.improvement_areas,
            next_difficulty=decision.next_difficulty,
            next_action=decision.next_action,
            decision_summary=decision.decision_summary,
            completed_scored_rounds=completed_after,
        )
        return BatchBEvaluationPipelineResult(
            answer_analysis=analysis,
            evaluation=evaluation,
            knowledge_gaps=gaps,
            difficulty_decision=decision,
            candidate_safe_summary=candidate_safe,
            completed_scored_rounds=completed_after,
        )

    def _build_redirect_turn(
        self,
        *,
        req: AnswerAnalysisRequest,
        analysis: AnswerAnalysisResult,
        off_topic: OffTopicDetectionResult,
        completed_scored_rounds_before: int,
    ) -> InterviewTurnResult:
        explanation = self._explanation_generator.generate(
            off_topic_result=off_topic,
            current_difficulty=req.internal_question.difficulty,
            current_competency_id=req.selected_competency.competency_id,
        )
        turn_status: InterviewTurnStatus = (
            "redirected_off_topic" if off_topic.is_off_topic else "invalid_answer_retry"
        )
        candidate_proj = CandidateSafeTurnProjection(
            interview_id=req.interview_id,
            current_question_id=req.internal_question.question_id,
            turn_status=turn_status,
            consumes_scored_round=False,
            completed_scored_rounds=completed_scored_rounds_before,
            next_question=req.internal_question.to_candidate_question(req.round_number),
            redirect_message=off_topic.redirect_message,
            decision_explanation=explanation,
            is_completed=False,
        )
        return InterviewTurnResult(
            interview_id=req.interview_id,
            current_question_id=req.internal_question.question_id,
            turn_status=turn_status,
            consumes_scored_round=False,
            completed_scored_rounds=completed_scored_rounds_before,
            answer_analysis=analysis,
            off_topic_result=off_topic,
            redirect_message=off_topic.redirect_message,
            decision_explanation=explanation,
            candidate_projection=candidate_proj,
            is_completed=False,
        )

    def _build_scored_turn_result(
        self,
        *,
        req: AnswerAnalysisRequest,
        analysis: AnswerAnalysisResult,
        off_topic: OffTopicDetectionResult,
        evaluation: Any,
        gaps: Any,
        decision: Any,
        follow_up: Any,
        completed_after: int,
    ) -> InterviewTurnResult:
        explanation = self._explanation_generator.generate(
            off_topic_result=off_topic,
            current_difficulty=req.internal_question.difficulty,
            current_competency_id=req.selected_competency.competency_id,
            adaptive_decision=decision,
            follow_up_result=follow_up,
        )
        is_completed = decision.next_action == "complete_interview"
        turn_status: InterviewTurnStatus = (
            "completed"
            if is_completed
            else ("questions_exhausted" if (follow_up and follow_up.generation_status == "exhausted") else "scored_and_advanced")
        )
        next_q = follow_up.next_question if follow_up else None
        cand_next = follow_up.candidate_next_question if follow_up else None
        candidate_proj = CandidateSafeTurnProjection(
            interview_id=req.interview_id,
            current_question_id=req.internal_question.question_id,
            turn_status=turn_status,
            consumes_scored_round=True,
            completed_scored_rounds=completed_after,
            normalized_score=evaluation.normalized_score,
            performance_band=evaluation.performance_band,
            next_question=cand_next,
            redirect_message=None,
            decision_explanation=explanation,
            is_completed=is_completed,
        )
        return InterviewTurnResult(
            interview_id=req.interview_id,
            current_question_id=req.internal_question.question_id,
            turn_status=turn_status,
            consumes_scored_round=True,
            completed_scored_rounds=completed_after,
            answer_analysis=analysis,
            off_topic_result=off_topic,
            evaluation_result=evaluation,
            knowledge_gap_result=gaps,
            adaptive_decision=decision,
            follow_up_result=follow_up,
            next_question=next_q,
            redirect_message=None,
            decision_explanation=explanation,
            candidate_projection=candidate_proj,
            is_completed=is_completed,
        )

    async def process_turn(
        self,
        *,
        analysis_request: AnswerAnalysisRequest,
        rubric: RubricRecord,
        competency_profile: CompetencyProfile,
        completed_scored_rounds_before: int,
        planned_scored_rounds: int = 8,
        competency_history: list[CompetencyAssessmentRecord] | None = None,
        asked_question_ids: list[str] | None = None,
        previous_question_texts: list[str] | None = None,
        conn: AsyncConnection[Any] | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        embedding_quota_manager: QuotaManager | None = None,
        use_llm_formulation: bool = False,
    ) -> InterviewTurnResult:
        """Execute the full Core AI turn: analyze -> off-topic -> score -> gaps -> route -> follow-up -> explain."""
        req = (
            analysis_request
            if analysis_request.rubric is not None
            else analysis_request.model_copy(update={"rubric": rubric})
        )
        analysis = await self._answer_analyzer.analyze(req)
        off_topic = self._off_topic_detector.detect(
            analysis=analysis, question_text=req.internal_question.question_text
        )
        if off_topic.should_redirect:
            return self._build_redirect_turn(
                req=req,
                analysis=analysis,
                off_topic=off_topic,
                completed_scored_rounds_before=completed_scored_rounds_before,
            )

        evaluation = self._rubric_evaluator.evaluate(
            internal_question=req.internal_question, analysis=analysis, rubric=rubric
        )
        gaps = self._gap_analyzer.analyze(
            analysis=analysis,
            evaluation=evaluation,
            competency_priority=req.selected_competency.priority,
            competency_history=competency_history,
        )
        completed_after = completed_scored_rounds_before + 1
        decision = self._difficulty_engine.decide(
            AdaptiveDifficultyRequest(
                current_competency_id=req.selected_competency.competency_id,
                current_difficulty=req.internal_question.difficulty,
                evaluation_result=evaluation,
                knowledge_gap_result=gaps,
                competency_profile=competency_profile,
                completed_scored_rounds=completed_after,
                planned_scored_rounds=planned_scored_rounds,
                competency_history=competency_history or [],
            )
        )
        follow_up = None
        if self._follow_up_generator is not None and conn is not None:
            follow_up = await self._follow_up_generator.generate(
                FollowUpGenerationRequest(
                    interview_id=req.interview_id,
                    current_question=req.internal_question,
                    competency_profile=competency_profile,
                    answer_analysis=analysis,
                    evaluation_result=evaluation,
                    knowledge_gap_result=gaps,
                    adaptive_decision=decision,
                    asked_question_ids=asked_question_ids or [],
                    previous_question_texts=previous_question_texts or [],
                    completed_scored_rounds=completed_after,
                    planned_scored_rounds=planned_scored_rounds,
                    use_llm_formulation=use_llm_formulation,
                ),
                conn=conn,
                embedding_provider=embedding_provider,
                embedding_quota_manager=embedding_quota_manager,
            )
        return self._build_scored_turn_result(
            req=req,
            analysis=analysis,
            off_topic=off_topic,
            evaluation=evaluation,
            gaps=gaps,
            decision=decision,
            follow_up=follow_up,
            completed_after=completed_after,
        )

    def as_turn_runnable(self) -> RunnableLambda[dict, InterviewTurnResult]:
        """Expose process_turn as an async langchain-core RunnableLambda."""
        async def _invoke(payload: dict) -> InterviewTurnResult:
            return await self.process_turn(**payload)

        return RunnableLambda(_invoke, name="core_ai:interview_turn_pipeline")

    def as_runnable(self) -> RunnableLambda[dict, BatchBEvaluationPipelineResult]:
        """Expose the complete Batch B pipeline as an async langchain-core RunnableLambda."""
        async def _invoke(payload: dict) -> BatchBEvaluationPipelineResult:
            return await self.run(**payload)

        return RunnableLambda(
            _invoke,
            name="core_ai:batch_b_evaluation_pipeline",
        )
