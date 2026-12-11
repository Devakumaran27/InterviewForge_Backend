"""Integration tests for Phase 6 Batch A -> Batch B pipeline and offline demonstration."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.ai.core.answer_analyzer import CandidateAnswerAnalyzer
from app.ai.core.evaluation_pipeline import BatchBEvaluationPipeline
from app.ai.core.question_generator import InterviewQuestionGenerator
from app.ai.llm.base import BaseLLMProvider
from app.config import Settings
from app.schemas.core_ai import (
    AnswerAnalysisRequest,
    AnswerInputMode,
    CompetencyItem,
    CompetencyProfile,
    QuestionGenerationRequest,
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
from app.schemas.question import DifficultyLevel
from app.schemas.retrieval import (
    RetrievalContext,
    RetrievalMetrics,
    RetrievalQuery,
    RetrievalResult,
    RetrievedQuestion,
)
from app.schemas.rubric import RubricRecord
from app.services.llm_service import LLMService

os.environ["LANGCHAIN_TRACING_V2"] = "false"


class _MockBatchBProvider(BaseLLMProvider):
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)
        self.call_count = 0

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
        self.call_count += 1
        item = self._payloads.pop(0)
        parsed = request.response_schema.model_validate(item)
        return LLMStructuredResponse(
            provider=LLMProviderName.MOCK,
            model="mock-offline-v1",
            requested_model="mock-offline-v1",
            parsed=parsed,
            raw_text=json.dumps(item),
            schema_name=request.response_schema.__name__,
            usage=LLMUsage(prompt_tokens=120, completion_tokens=60, total_tokens=180),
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


def _load_real_rag_question_and_rubric() -> tuple[RetrievedQuestion, RubricRecord]:
    q_path = Path("data/processed/mvp_questions.json")
    r_path = Path("data/processed/mvp_rubrics.json")
    questions = json.loads(q_path.read_text(encoding="utf-8"))
    rubrics = {r["question_id"]: r for r in json.loads(r_path.read_text(encoding="utf-8"))}
    raw_q = questions[0]
    raw_r = rubrics[raw_q["question_id"]]
    rq = RetrievedQuestion(
        question_id=raw_q["question_id"],
        chunk_id="chk_001",
        document_id="doc_001",
        title=raw_q.get("title") or f"{raw_q['skill']} ({raw_q['difficulty']})",
        question_text=raw_q["question_text"],
        reference_answer=raw_q["reference_answer"],
        expected_concepts=raw_q["expected_concepts"],
        domain=raw_q["domain"],
        skill=raw_q["skill"],
        difficulty=raw_q["difficulty"],
        review_status="requires_human_review",
        similarity=0.92,
    )
    return rq, RubricRecord.model_validate(raw_r)


def _make_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="offline-test-key-not-real",
        llm_provider="mock",
        llm_model="mock-offline-v1",
        llm_live_enabled=False,
    )


def _make_profile(comp: CompetencyItem) -> CompetencyProfile:
    return CompetencyProfile(
        job_title="AI Engineer",
        seniority="medium",
        competencies=[
            comp,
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


def test_batch_a_to_batch_b_pipeline_and_multimodal_equivalence() -> None:
    asyncio.run(_run_batch_a_to_batch_b_pipeline())


def _build_fake_retrieval_service(rq: RetrievedQuestion) -> Any:
    class _FakeRetrieval:
        async def retrieve(self, _req: Any, **_kw: Any) -> RetrievalResult:
            return RetrievalResult(
                retrieval_purpose="internal_assessment",
                execution_mode="offline_mocked",
                status="completed",
                query=RetrievalQuery(
                    query_text="pgvector rag_vector_db medium",
                    query_text_hash="0" * 64,
                    retrieval_purpose="internal_assessment",
                ),
                questions=[rq],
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


async def _run_batch_a_to_batch_b_pipeline() -> None:
    rq, rubric = _load_real_rag_question_and_rubric()

    async def _resolve_rubric(_qid: str) -> str:
        return rubric.rubric_id

    qgen = InterviewQuestionGenerator(
        retrieval_service=_build_fake_retrieval_service(rq),
        rubric_resolver=_resolve_rubric,
    )
    comp = CompetencyItem(
        competency_id="comp_vector",
        skill=rq.skill,
        domain=rq.domain,
        priority="required",
        weight=0.6,
        initial_difficulty=rq.difficulty,
    )
    internal_q = await qgen.generate(
        QuestionGenerationRequest(
            interview_id="int_batch_b",
            competency_id=comp.competency_id,
            skill=comp.skill,
            domain=comp.domain,
            seniority="medium",
            difficulty=rq.difficulty,
            round_number=1,
        ),
        conn=SimpleNamespace(),  # type: ignore[arg-type]
    )
    candidate_q = internal_q.to_candidate_question(round_number=1)

    answer_text = "HNSW builds a proximity graph, IVFFlat uses k-means lists, there is no training step for HNSW, and it improves latency in production."
    mock_payload = {
        "concept_assessments": [
            {"concept_id": "c1", "concept_name": rubric.criteria[0].concept, "status": "correct", "evidence_quote": "HNSW builds a proximity graph", "explanation": "Accurate."},
            {"concept_id": "c2", "concept_name": rubric.criteria[1].concept, "status": "correct", "evidence_quote": "IVFFlat uses k-means lists", "explanation": "Accurate."},
            {"concept_id": "c3", "concept_name": rubric.criteria[2].concept, "status": "correct", "evidence_quote": "no training step for HNSW", "explanation": "Accurate."},
            {"concept_id": "c4", "concept_name": rubric.criteria[3].concept, "status": "correct", "evidence_quote": "improves latency in production", "explanation": "Clear engineering context."},
        ],
        "strengths": ["Strong grasp of vector index trade-offs"],
        "misconceptions": [],
        "missing_concepts": [],
        "answer_relevance": "relevant",
        "assessment_summary": "Comprehensive answer covering all criteria.",
    }

    scores: list[float] = []
    for mode in (AnswerInputMode.TEXT, AnswerInputMode.VOICE_TO_TEXT, AnswerInputMode.VOICE_TO_VOICE):
        provider = _MockBatchBProvider([mock_payload])
        pipeline = BatchBEvaluationPipeline(
            answer_analyzer=CandidateAnswerAnalyzer(LLMService(_make_settings(), provider=provider))
        )
        res = await pipeline.as_runnable().ainvoke({
            "analysis_request": AnswerAnalysisRequest(
                interview_id="int_batch_b",
                round_number=1,
                internal_question=internal_q,
                candidate_answer=UnifiedCandidateAnswer(
                    session_id="sess_1",
                    question_id=candidate_q.question_id,
                    input_mode=mode,
                    final_transcript_text=answer_text,
                    is_finalized=True,
                ),
                selected_competency=comp,
            ),
            "rubric": rubric,
            "competency_profile": _make_profile(comp),
            "completed_scored_rounds_before": 0,
        })
        scores.append(res.evaluation.normalized_score)
        serialized_safe = res.candidate_safe_summary.model_dump_json()
        assert rq.reference_answer not in serialized_safe
        assert provider.call_count == 1

    assert scores == [100.0, 100.0, 100.0]
