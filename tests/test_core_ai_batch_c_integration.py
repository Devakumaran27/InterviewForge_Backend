"""Focused 4-test integration suite for Phase 6 Batch C (Phases 6.9-6.12)."""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from typing import Any

from app.ai.core.answer_analyzer import CandidateAnswerAnalyzer
from app.ai.core.evaluation_pipeline import BatchBEvaluationPipeline
from app.ai.core.follow_up_generator import FollowUpQuestionGenerator
from app.ai.core.question_generator import InterviewQuestionGenerator
from app.ai.llm.base import BaseLLMProvider
from app.config import Settings
from app.schemas.core_ai import (
    AnswerAnalysisRequest,
    AnswerInputMode,
    CompetencyAssessmentRecord,
    CompetencyItem,
    CompetencyProfile,
    InternalGeneratedQuestion,
    UnifiedCandidateAnswer,
)
from app.schemas.llm import (
    LLMFinishReason,
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMUsage,
)
from app.schemas.retrieval import (
    RetrievalContext,
    RetrievalMetrics,
    RetrievalQuery,
    RetrievalResult,
    RetrievedQuestion,
)
from app.schemas.rubric import RubricCriterion, RubricRecord
from app.services.llm_service import LLMService

os.environ["LANGCHAIN_TRACING_V2"] = "false"


class _MockBatchCProvider(BaseLLMProvider):
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    @property
    def provider_name(self) -> LLMProviderName:
        return LLMProviderName.MOCK

    @property
    def model_name(self) -> str:
        return "mock-offline-v1"

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        raise NotImplementedError

    async def generate_structured(
        self, request: LLMStructuredRequest
    ) -> LLMStructuredResponse[Any]:
        parsed = request.response_schema.model_validate(self._payload)
        return LLMStructuredResponse(
            provider=LLMProviderName.MOCK,
            model="mock-offline-v1",
            requested_model="mock-offline-v1",
            parsed=parsed,
            raw_text=json.dumps(self._payload),
            schema_name=request.response_schema.__name__,
            usage=LLMUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            finish_reason=LLMFinishReason.STOP,
            latency_ms=1.0,
        )

    def get_model_info(self, model: str | None = None) -> LLMModelInfo:
        return LLMModelInfo(
            provider=LLMProviderName.MOCK,
            model=model or "mock-offline-v1",
            supports_structured_output=True,
        )

    async def close(self) -> None:
        return None


def _build_fake_retrieval(followup_rq: RetrievedQuestion) -> Any:
    class _FakeRetrieval:
        def __init__(self) -> None:
            self.last_excluded: list[str] = []

        async def retrieve(self, req: Any, **_kw: Any) -> RetrievalResult:
            self.last_excluded = list(req.filters.excluded_question_ids)
            return RetrievalResult(
                retrieval_purpose="internal_assessment",
                execution_mode="offline_mocked",
                status="completed",
                query=RetrievalQuery(
                    query_text="rag",
                    query_text_hash="0" * 64,
                    retrieval_purpose="internal_assessment",
                ),
                questions=[followup_rq],
                context=RetrievalContext(
                    retrieval_purpose="internal_assessment",
                    context_text="",
                    estimated_tokens=0,
                    token_budget=2048,
                    included_count=1,
                    is_empty=False,
                ),
                metrics=RetrievalMetrics(
                    requested_top_k=5,
                    query_embedding_duration_ms=0.0,
                    cache_hit=True,
                    external_api_requests=0,
                    db_search_duration_ms=0.0,
                    context_build_duration_ms=0.0,
                ),
            )

    return _FakeRetrieval()


def _fixtures() -> tuple[
    InternalGeneratedQuestion,
    RubricRecord,
    CompetencyItem,
    CompetencyProfile,
    Any,
    Any,
]:
    iq = InternalGeneratedQuestion(
        question_id="q_curr",
        source_question_id="q_curr",
        competency_id="comp_rag",
        skill="RAG",
        question_text="What is Retrieval-Augmented Generation?",
        difficulty="medium",
        reference_answer="SECRET_REF_ANSWER_CANARY",
        expected_concepts=["Retrieval", "Grounding"],
        rubric_id="rub_curr",
        source_ids=["q_curr"],
        generation_method="retrieval_selected",
    )
    rubric = RubricRecord(
        rubric_id="rub_curr",
        question_id="q_curr",
        criteria=[
            RubricCriterion(concept="Retrieval", max_score=50),
            RubricCriterion(concept="Grounding", max_score=50),
        ],
        maximum_score=100,
    )
    comp = CompetencyItem(
        competency_id="comp_rag",
        skill="RAG",
        domain="rag_vector_db",
        priority="required",
        weight=0.6,
        initial_difficulty="medium",
    )
    profile = CompetencyProfile(
        job_title="AI Engineer",
        seniority="medium",
        competencies=[
            comp,
            CompetencyItem(
                competency_id="comp_py",
                skill="Python",
                domain="backend",
                priority="required",
                weight=0.4,
                initial_difficulty="medium",
            ),
        ],
        total_weight=1.0,
    )
    followup_rq = RetrievedQuestion(
        question_id="q_next",
        chunk_id="chk_next",
        document_id="doc_next",
        title="Follow-up",
        question_text="How do you mitigate retrieval hallucinations?",
        reference_answer="Use strict context grounding and citations.",
        expected_concepts=["Grounding"],
        domain="rag_vector_db",
        skill="RAG",
        difficulty="hard",
        review_status="requires_human_review",
        similarity=0.9,
    )
    ret = _build_fake_retrieval(followup_rq)

    async def _resolve_rubric(_qid: str) -> str:
        return "rub_next"

    fgen = FollowUpQuestionGenerator(
        InterviewQuestionGenerator(retrieval_service=ret, rubric_resolver=_resolve_rubric)
    )
    return iq, rubric, comp, profile, fgen, ret


def _build_pipeline(payload: dict[str, Any], fgen: FollowUpQuestionGenerator) -> BatchBEvaluationPipeline:
    settings = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="offline-test-key-not-real",
        llm_provider="mock",
        llm_model="mock-offline-v1",
        llm_live_enabled=False,
    )
    return BatchBEvaluationPipeline(
        answer_analyzer=CandidateAnswerAnalyzer(
            LLMService(settings, provider=_MockBatchCProvider(payload))
        ),
        follow_up_generator=fgen,
    )


def _make_req(iq: InternalGeneratedQuestion, comp: CompetencyItem, text: str) -> AnswerAnalysisRequest:
    return AnswerAnalysisRequest(
        interview_id="int_c",
        round_number=1,
        internal_question=iq,
        candidate_answer=UnifiedCandidateAnswer(
            session_id="sess_c",
            question_id=iq.question_id,
            input_mode=AnswerInputMode.TEXT,
            final_transcript_text=text,
            is_finalized=True,
        ),
        selected_competency=comp,
    )


def test_adaptive_follow_up_generation() -> None:
    iq, rubric, comp, profile, fgen, ret = _fixtures()
    ans = "RAG combines vector retrieval with grounded generation."
    payload = {
        "concept_assessments": [
            {"concept_id": "c1", "concept_name": "Retrieval", "status": "correct", "evidence_quote": "vector retrieval", "explanation": "Clear."},
            {"concept_id": "c2", "concept_name": "Grounding", "status": "correct", "evidence_quote": "grounded generation", "explanation": "Clear."},
        ],
        "strengths": ["Accurate"], "misconceptions": [], "missing_concepts": [],
        "answer_relevance": "relevant", "assessment_summary": "Strong answer.",
    }
    res = asyncio.run(
        _build_pipeline(payload, fgen).process_turn(
            analysis_request=_make_req(iq, comp, ans),
            rubric=rubric,
            competency_profile=profile,
            completed_scored_rounds_before=0,
            conn=SimpleNamespace(),  # type: ignore[arg-type]
        )
    )
    assert res.turn_status == "scored_and_advanced"
    assert res.completed_scored_rounds == 1
    assert res.next_question is not None
    assert res.next_question.question_id == "q_next"
    assert res.next_question.rubric_id == "rub_next"
    assert "q_curr" in ret.last_excluded
    assert res.decision_explanation.next_difficulty == "hard"
    assert "SECRET_REF_ANSWER_CANARY" not in res.candidate_projection.model_dump_json()


def test_off_topic_redirection() -> None:
    iq, rubric, comp, profile, fgen, _ = _fixtures()
    payload = {
        "concept_assessments": [
            {"concept_id": "c1", "concept_name": "Retrieval", "status": "missing", "evidence_quote": None, "explanation": "Off-topic."},
            {"concept_id": "c2", "concept_name": "Grounding", "status": "missing", "evidence_quote": None, "explanation": "Off-topic."},
        ],
        "strengths": [], "misconceptions": [], "missing_concepts": ["Retrieval", "Grounding"],
        "answer_relevance": "off_topic", "assessment_summary": "Unrelated cricket question.",
    }
    res = asyncio.run(
        _build_pipeline(payload, fgen).process_turn(
            analysis_request=_make_req(iq, comp, "Can you tell me today's cricket score?"),
            rubric=rubric,
            competency_profile=profile,
            completed_scored_rounds_before=3,
            conn=SimpleNamespace(),  # type: ignore[arg-type]
        )
    )
    assert res.turn_status == "redirected_off_topic"
    assert res.consumes_scored_round is False
    assert res.completed_scored_rounds == 3
    assert res.evaluation_result is None
    assert res.redirect_message is not None and "focused" in res.redirect_message.lower()
    assert res.candidate_projection.next_question is not None
    assert res.candidate_projection.next_question.question_id == "q_curr"
    assert res.decision_explanation.decision_type == "off_topic_redirect"


def test_legitimate_weak_explicit_unknown_answer() -> None:
    iq, rubric, comp, profile, fgen, _ = _fixtures()
    payload = {
        "concept_assessments": [
            {"concept_id": "c1", "concept_name": "Retrieval", "status": "missing", "evidence_quote": None, "explanation": "Candidate stated they do not know."},
            {"concept_id": "c2", "concept_name": "Grounding", "status": "missing", "evidence_quote": None, "explanation": "Candidate stated they do not know."},
        ],
        "strengths": [], "misconceptions": [], "missing_concepts": ["Retrieval", "Grounding"],
        "answer_relevance": "explicit_unknown", "assessment_summary": "Explicit unknown response.",
    }
    res = asyncio.run(
        _build_pipeline(payload, fgen).process_turn(
            analysis_request=_make_req(iq, comp, "I don't know."),
            rubric=rubric,
            competency_profile=profile,
            completed_scored_rounds_before=1,
            conn=SimpleNamespace(),  # type: ignore[arg-type]
        )
    )
    assert res.off_topic_result.is_off_topic is False
    assert res.consumes_scored_round is True
    assert res.completed_scored_rounds == 2
    assert res.evaluation_result is not None and res.evaluation_result.normalized_score == 0.0
    assert res.adaptive_decision is not None and res.adaptive_decision.next_difficulty == "easy"
    assert res.next_question is not None
    assert "SECRET_REF_ANSWER_CANARY" not in res.decision_explanation.explanation


def test_eight_round_completion_and_candidate_safety_boundary() -> None:
    iq, rubric, comp, profile, fgen, _ = _fixtures()
    ans = "RAG combines vector retrieval with grounded generation."
    payload = {
        "concept_assessments": [
            {"concept_id": "c1", "concept_name": "Retrieval", "status": "correct", "evidence_quote": "vector retrieval", "explanation": "Clear."},
            {"concept_id": "c2", "concept_name": "Grounding", "status": "correct", "evidence_quote": "grounded generation", "explanation": "Clear."},
        ],
        "strengths": ["Accurate"], "misconceptions": [], "missing_concepts": [],
        "answer_relevance": "relevant", "assessment_summary": "Strong answer.",
    }
    history = [CompetencyAssessmentRecord(competency_id="comp_rag", rounds_assessed=4)]

    # Before 8 scored rounds (6 -> 7): must NOT complete
    res7 = asyncio.run(
        _build_pipeline(payload, fgen).process_turn(
            analysis_request=_make_req(iq, comp, ans),
            rubric=rubric,
            competency_profile=profile,
            completed_scored_rounds_before=6,
            competency_history=history,
            conn=SimpleNamespace(),  # type: ignore[arg-type]
        )
    )
    assert res7.is_completed is False
    assert res7.next_question is not None

    # At 8 scored rounds (7 -> 8): completes with no next question
    res8 = asyncio.run(
        _build_pipeline(payload, fgen).process_turn(
            analysis_request=_make_req(iq, comp, ans),
            rubric=rubric,
            competency_profile=profile,
            completed_scored_rounds_before=7,
            competency_history=history,
            conn=SimpleNamespace(),  # type: ignore[arg-type]
        )
    )
    assert res8.is_completed is True
    assert res8.turn_status == "completed"
    assert res8.next_question is None
    safe_json = res8.candidate_projection.model_dump_json()
    assert "SECRET_REF_ANSWER_CANARY" not in safe_json
    assert "rub_curr" not in safe_json
