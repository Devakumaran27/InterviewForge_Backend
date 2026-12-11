"""Offline Batch A integration tests: JDAnalyzer -> CompetencyExtractor -> QuestionGenerator."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from app.ai.core.competency_extractor import CompetencyExtractor
from app.ai.core.jd_analyzer import JobDescriptionAnalyzer
from app.ai.core.question_generator import InterviewQuestionGenerator
from app.schemas.core_ai import (
    AnswerInputMode,
    CandidateQuestion,
    CompetencyExtractionRequest,
    JobDescriptionAnalysisRequest,
    JobDescriptionAnalysisResult,
    LLMQuestionFormulationOutput,
    QuestionGenerationRequest,
    UnifiedCandidateAnswer,
)
from app.schemas.llm import LLMGenerationPurpose, LLMProviderName, LLMStructuredResponse
from app.schemas.retrieval import (
    RetrievalMetrics,
    RetrievalQuery,
    RetrievalResult,
    RetrievalContext,
    RetrievedQuestion,
)


def _build_mock_llm_service() -> MagicMock:
    llm_service = MagicMock()
    llm_service.generate_structured_from_rendered_prompt = AsyncMock(
        side_effect=[
            LLMStructuredResponse(
                provider=LLMProviderName.MOCK,
                model="mock-offline-v1",
                parsed=JobDescriptionAnalysisResult(
                    role_title="Generative AI Developer",
                    seniority="easy",
                    required_skills=["Python", "RAG", "LangChain", "Vector Database", "FastAPI"],
                    preferred_skills=[],
                    evidence_quotes=[
                        "entry-level Generative AI Developer with Python, RAG, LangChain, vector database and FastAPI knowledge."
                    ],
                ),
                raw_text="{}",
            ),
            LLMStructuredResponse(
                provider=LLMProviderName.MOCK,
                model="mock-offline-v1",
                parsed=LLMQuestionFormulationOutput(
                    question_text="In a Python FastAPI service, how do vector database embeddings support RAG retrieval?",
                    preserves_original_scope=True,
                    target_concepts=["embeddings", "rag", "vector database"],
                ),
                raw_text="{}",
            ),
        ]
    )
    return llm_service


def _build_mock_retrieval_service() -> MagicMock:
    retrieval = MagicMock()
    retrieval.retrieve = AsyncMock(
        return_value=RetrievalResult(
            status="completed",
            execution_mode="offline_mocked",
            retrieval_purpose="internal_assessment",
            query=RetrievalQuery(
                query_text="rag rag_vector_db easy",
                query_text_hash="0" * 64,
                retrieval_purpose="internal_assessment",
            ),
            questions=[
                RetrievedQuestion(
                    question_id="q_rag_entry_1",
                    chunk_id="chunk_rag_entry_1",
                    document_id="doc_rag_entry_1",
                    title="Vector Embeddings in RAG",
                    question_text="How do vector database embeddings support RAG retrieval?",
                    reference_answer="Query embeddings are compared via cosine similarity against stored chunk vectors.",
                    expected_concepts=["embeddings", "rag", "vector database"],
                    domain="rag_vector_db",
                    skill="rag",
                    difficulty="easy",
                    review_status="verified_open_source",
                    similarity=0.91,
                )
            ],
            context=RetrievalContext(
                retrieval_purpose="internal_assessment",
                context_text="",
                estimated_tokens=0,
                token_budget=2048,
                included_count=1,
                is_empty=False,
            ),
            metrics=RetrievalMetrics(
                query_embedding_duration_ms=0.0,
                cache_hit=True,
                external_api_requests=0,
                db_search_duration_ms=0.0,
                context_build_duration_ms=0.0,
                total_duration_ms=0.5,
                requested_top_k=5,
                returned_count=1,
                applied_filters={},
            ),
        )
    )
    return retrieval


def test_end_to_end_batch_a_pipeline_and_multimodal_compatibility() -> None:
    synthetic_jd = (
        "Looking for an entry-level Generative AI Developer with Python, "
        "RAG, LangChain, vector database and FastAPI knowledge."
    )
    llm_service = _build_mock_llm_service()
    jd_analyzer = JobDescriptionAnalyzer(llm_service=llm_service)
    extractor = CompetencyExtractor()
    retrieval = _build_mock_retrieval_service()

    async def _rubric(qid: str) -> str | None:
        return "rub_rag_entry_1" if qid == "q_rag_entry_1" else None

    q_gen = InterviewQuestionGenerator(
        retrieval_service=retrieval,
        rubric_resolver=_rubric,
        llm_service=llm_service,
    )

    async def _run() -> tuple[CandidateQuestion, UnifiedCandidateAnswer]:
        # Step 1: JDAnalyzer -> CompetencyExtractor via langchain-core RunnableSequence
        chain = jd_analyzer.as_runnable() | (
            lambda jd_res: extractor.extract(CompetencyExtractionRequest(jd_analysis=jd_res))
        )
        profile = await chain.ainvoke(JobDescriptionAnalysisRequest(raw_jd_text=synthetic_jd))
        assert abs(profile.total_weight - 1.0) <= 1e-6

        selected_comp = next(c for c in profile.competencies if c.skill == "rag")
        q_runnable = q_gen.as_runnable(conn=MagicMock())
        internal_q = await q_runnable.ainvoke(
            QuestionGenerationRequest(
                interview_id="demo-session-1",
                competency_id=selected_comp.competency_id,
                skill=selected_comp.skill,
                domain=selected_comp.domain,
                seniority=profile.seniority,
                difficulty=selected_comp.initial_difficulty,
                round_number=1,
                use_llm_formulation=True,
            )
        )
        assert internal_q.generation_method == "llm_reformulated"
        assert internal_q.rubric_id == "rub_rag_entry_1"
        assert internal_q.source_question_id == "q_rag_entry_1"

        candidate_q = internal_q.to_candidate_question(round_number=1)
        unified_ans = UnifiedCandidateAnswer(
            session_id="demo-session-1",
            question_id=candidate_q.question_id,
            input_mode=AnswerInputMode.VOICE_TO_TEXT,
            final_transcript_text="Embeddings map chunks into 768-dimensional vectors for cosine search.",
            is_finalized=True,
        )
        return candidate_q, unified_ans

    cand_q, ans = asyncio.run(_run())
    assert cand_q.round_number == 1
    assert ans.input_mode == AnswerInputMode.VOICE_TO_TEXT
