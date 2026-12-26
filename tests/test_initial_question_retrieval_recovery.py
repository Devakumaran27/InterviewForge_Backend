"""Three essential offline tests for initial question retrieval failure distinction."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import pytest

from app.ai.agents.mcp_client import MCPClientGateway, MCPToolInvocationError
from app.ai.agents.nodes import WorkflowDependencies, retrieve_question_node
from app.ai.core.adaptive_difficulty import AdaptiveDifficultyEngine
from app.ai.core.answer_analyzer import CandidateAnswerAnalyzer
from app.ai.core.competency_extractor import CompetencyExtractor
from app.ai.core.decision_explanation import DecisionExplanationGenerator
from app.ai.core.jd_analyzer import JobDescriptionAnalyzer
from app.ai.core.off_topic_detector import OffTopicDetector
from app.ai.core.rubric_evaluator import RubricEvaluator
from app.ai.security.input_validator import InputSecurityValidator
from app.ai.security.output_validator import OutputSecurityValidator
from app.api.errors import map_exception_to_http
from app.config import Settings
from app.mcp.dependencies import MCPDependencies
from app.mcp.server import create_mcp_server
from app.schemas.core_ai import CompetencyItem, CompetencyProfile
from app.schemas.retrieval import RetrievalContext, RetrievalMetrics, RetrievalQuery, RetrievalResult, RetrievedQuestion
from app.services.llm_service import LLMService
from scripts.demo_interview_workflow import _DemoLangGraphLLM


@asynccontextmanager
async def _noop_conn() -> Any:
    yield object()


class _FakeRetrievalService:
    def __init__(self, result: RetrievalResult) -> None:
        self._result = result

    async def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
        return self._result


def _make_retrieval_result(status: str, questions: list[RetrievedQuestion] | None = None, errors: list[str] | None = None) -> RetrievalResult:
    q_list = questions or []
    return RetrievalResult(
        status=status,  # type: ignore[arg-type]
        execution_mode="offline_mocked",
        retrieval_purpose="internal_assessment",
        query=RetrievalQuery(retrieval_purpose="internal_assessment", query_text="python", query_text_hash="0" * 64, target_skill="python"),
        questions=q_list,
        context=RetrievalContext(retrieval_purpose="internal_assessment", context_text="", estimated_tokens=0, token_budget=1000),
        metrics=RetrievalMetrics(
            query_embedding_duration_ms=1.0, cache_hit=True, external_api_requests=0,
            db_search_duration_ms=1.0, context_build_duration_ms=0.5, total_duration_ms=2.5,
            requested_top_k=5, returned_count=len(q_list), applied_filters={},
        ),
        errors=errors or [],
    )


def _make_deps(result: RetrievalResult) -> WorkflowDependencies:
    async def _rubric_lookup(question_id: str, rubric_id: str | None = None) -> dict[str, Any]:
        return {
            "rubric_id": "rub_py_1",
            "question_id": question_id,
            "criteria": [{"criterion_id": "c1", "concept": "Python basics", "max_score": 100, "partial_credit_rules": "Award 50 points for partial explanation.", "scoring_guidance": "Explain clearly."}],
            "maximum_score": 100,
        }

    offline_settings = Settings(_env_file=None, database_url="postgresql://postgres:offline@localhost:5432/testdb")
    mcp_deps = MCPDependencies(
        settings=offline_settings,
        retrieval_service=_FakeRetrievalService(result),  # type: ignore[arg-type]
        input_validator=InputSecurityValidator(),
        output_validator=OutputSecurityValidator(),
        rubric_lookup=_rubric_lookup,
    )
    gateway = MCPClientGateway(create_mcp_server(deps=mcp_deps, conn_ctx=_noop_conn, initialize_db=False))
    llm_svc = LLMService(settings=offline_settings, provider=_DemoLangGraphLLM())
    return WorkflowDependencies(
        jd_analyzer=JobDescriptionAnalyzer(llm_service=llm_svc),
        competency_extractor=CompetencyExtractor(),
        answer_analyzer=CandidateAnswerAnalyzer(llm_service=llm_svc),
        rubric_evaluator=RubricEvaluator(),
        difficulty_engine=AdaptiveDifficultyEngine(),
        off_topic_detector=OffTopicDetector(),
        explanation_generator=DecisionExplanationGenerator(),
        mcp_gateway=gateway,
    )


def _initial_state() -> dict[str, Any]:
    profile = CompetencyProfile(
        job_title="Python Engineer",
        seniority="medium",
        total_weight=1.0,
        competencies=[
            CompetencyItem(
                competency_id="comp_python",
                skill="python",
                domain="backend",
                weight=1.0,
                priority="required",
                initial_difficulty="medium",
            )
        ],
    )
    return {
        "interview_id": "int_init_test",
        "current_competency_id": "comp_python",
        "current_difficulty": "medium",
        "current_round": 0,
        "asked_question_ids": [],
        "previous_question_texts": [],
        "competency_profile": profile.model_dump(),
    }


def test_initial_question_retrieval_succeeds_with_valid_result() -> None:
    """Test 1: Completed retrieval returns the initial question without exhausting."""
    async def _run() -> None:
        q = RetrievedQuestion(
            question_id="q_py_1", chunk_id="chk_1", document_id="doc_1", title="Python Q1",
            domain="backend", skill="python", difficulty="medium",
            question_text="Explain how Python decorators preserve function metadata using functools.wraps.",
            reference_answer="Decorators wrap functions and functools.wraps copies __name__ and __doc__.",
            expected_concepts=["Decorators"], review_status="requires_human_review", similarity=0.9,
        )
        deps = _make_deps(_make_retrieval_result("completed", questions=[q]))
        await deps.mcp_gateway.open()
        try:
            out = await retrieve_question_node(_initial_state(), deps)  # type: ignore[arg-type]
        finally:
            await deps.mcp_gateway.close()
        assert out["current_question"]["question_id"] == "q_py_1"
        assert out["candidate_question"]["question_id"] == "q_py_1"
        assert out.get("completion_status") != "questions_exhausted"

    asyncio.run(_run())


def test_initial_question_retrieval_genuine_empty_preserves_exhausted() -> None:
    """Test 2: Genuine empty retrieval preserves existing questions_exhausted behavior."""
    async def _run() -> None:
        deps = _make_deps(_make_retrieval_result("empty", questions=[]))
        await deps.mcp_gateway.open()
        try:
            out = await retrieve_question_node(_initial_state(), deps)  # type: ignore[arg-type]
        finally:
            await deps.mcp_gateway.close()
        assert out["current_question"] is None
        assert out["next_action"] == "questions_exhausted"
        assert out["completion_status"] == "questions_exhausted"

    asyncio.run(_run())


def test_initial_question_retrieval_failure_propagates_and_avoids_exhausted() -> None:
    """Test 3: Failed retrieval raises MCPToolInvocationError (503) instead of questions_exhausted."""
    async def _run() -> None:
        deps = _make_deps(_make_retrieval_result("failed", errors=["ConnectionError: db down"]))
        await deps.mcp_gateway.open()
        try:
            with pytest.raises(MCPToolInvocationError) as exc_info:
                await retrieve_question_node(_initial_state(), deps)  # type: ignore[arg-type]
        finally:
            await deps.mcp_gateway.close()
        resp = map_exception_to_http(exc_info.value, "req-init-503")
        assert resp.status_code == 503
        assert b'"service_unavailable"' in resp.body

    asyncio.run(_run())
