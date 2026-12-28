"""Three essential offline tests for initial question retrieval failure distinction."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from fastapi.testclient import TestClient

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
from app.api.routes.interviews import start_interview
from app.api.dependencies import get_persistence_repos, get_workflow_service, require_candidate_session
from app.config import Settings
from app.main import app
from app.mcp.dependencies import MCPDependencies
from app.mcp.server import create_mcp_server
from app.schemas.core_ai import CompetencyItem, CompetencyProfile
from app.schemas.interview import InterviewStatus
from app.schemas.retrieval import RetrievalContext, RetrievalMetrics, RetrievalQuery, RetrievalRequest, RetrievalResult, RetrievedQuestion
from app.services.llm_service import LLMService
from scripts.demo_interview_workflow import _DemoLangGraphLLM


@asynccontextmanager
async def _noop_conn() -> Any:
    yield object()


class _FakeRetrievalService:
    def __init__(self, handler: RetrievalResult | Callable[[RetrievalRequest], RetrievalResult]) -> None:
        self._handler = handler
        self.calls: list[tuple[str | None, str | None, str | None]] = []

    async def retrieve(self, request: RetrievalRequest, *args: Any, **kwargs: Any) -> RetrievalResult:
        self.calls.append((request.filters.domain, request.filters.skill, request.filters.difficulty))
        return self._handler(request) if callable(self._handler) else self._handler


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


def _make_deps(handler: RetrievalResult | Callable[[RetrievalRequest], RetrievalResult]) -> tuple[WorkflowDependencies, _FakeRetrievalService]:
    async def _rubric_lookup(question_id: str, rubric_id: str | None = None) -> dict[str, Any]:
        return {
            "rubric_id": "rub_java_1",
            "question_id": question_id,
            "criteria": [{"criterion_id": "c1", "concept": "Java OOP basics", "max_score": 100, "partial_credit_rules": "Award 50 points for partial explanation.", "scoring_guidance": "Explain clearly."}],
            "maximum_score": 100,
        }

    fake_retrieval = _FakeRetrievalService(handler)
    offline_settings = Settings(_env_file=None, database_url="postgresql://postgres:offline@localhost:5432/testdb")
    mcp_deps = MCPDependencies(
        settings=offline_settings,
        retrieval_service=fake_retrieval,  # type: ignore[arg-type]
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
    ), fake_retrieval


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


def _java_initial_state() -> dict[str, Any]:
    profile = CompetencyProfile(
        job_title="Java Developer",
        seniority="easy",
        total_weight=1.0,
        competencies=[
            CompetencyItem(
                competency_id="comp_oop",
                skill="oop",
                domain="java_oop",
                weight=0.6,
                priority="required",
                initial_difficulty="easy",
            ),
            CompetencyItem(
                competency_id="comp_spring_boot",
                skill="spring_boot",
                domain="spring_boot",
                weight=0.4,
                priority="required",
                initial_difficulty="easy",
            ),
        ],
    )
    return {
        "interview_id": "int_java_init_test",
        "current_competency_id": "comp_oop",
        "current_skill": "oop",
        "current_difficulty": "easy",
        "current_round": 0,
        "asked_question_ids": [],
        "previous_question_texts": [],
        "competency_profile": profile.model_dump(),
    }


def test_initial_question_retrieval_succeeds_with_valid_result() -> None:
    """Exact-skill initial retrieval returns the first question without exhausting."""
    async def _run() -> None:
        q = RetrievedQuestion(
            question_id="q_py_1", chunk_id="chk_1", document_id="doc_1", title="Python Q1",
            domain="backend", skill="python", difficulty="medium",
            question_text="Explain how Python decorators preserve function metadata using functools.wraps.",
            reference_answer="Decorators wrap functions and functools.wraps copies __name__ and __doc__.",
            expected_concepts=["Decorators"], review_status="requires_human_review", similarity=0.9,
        )
        deps, _ = _make_deps(_make_retrieval_result("completed", questions=[q]))
        await deps.mcp_gateway.open()
        try:
            out = await retrieve_question_node(_initial_state(), deps)  # type: ignore[arg-type]
        finally:
            await deps.mcp_gateway.close()
        assert out["current_question"]["question_id"] == "q_py_1"
        assert out["candidate_question"]["question_id"] == "q_py_1"
        assert out.get("completion_status") != "questions_exhausted"

    asyncio.run(_run())


def test_java_initial_question_retrieval_uses_validated_skill_alias() -> None:
    """Test 1: Java/OOP initial retrieval falls back via validated alias to java_core."""
    async def _run() -> None:
        q = RetrievedQuestion(
            question_id="q_java_core_1", chunk_id="chk_1", document_id="doc_1", title="Java Core Q1",
            domain="java_oop", skill="java_core", difficulty="easy",
            question_text="Explain the difference between method overloading and method overriding in Java.",
            reference_answer="Overloading uses same name with different parameters; overriding redefines a superclass method.",
            expected_concepts=["Overloading", "Overriding"], review_status="requires_human_review", similarity=0.91,
        )

        def _handler(req: RetrievalRequest) -> RetrievalResult:
            if req.filters.skill == "java_core" and req.filters.difficulty == "easy":
                return _make_retrieval_result("completed", questions=[q])
            return _make_retrieval_result("empty", questions=[])

        deps, fake_retrieval = _make_deps(_handler)
        await deps.mcp_gateway.open()
        try:
            out = await retrieve_question_node(_java_initial_state(), deps)  # type: ignore[arg-type]
        finally:
            await deps.mcp_gateway.close()
        assert out["current_question"]["question_id"] == "q_java_core_1"
        assert out["candidate_question"]["question_id"] == "q_java_core_1"
        assert out["current_competency_id"] == "comp_oop"
        assert out["current_skill"] == "oop"
        assert out["follow_up_reason"] == "skill_alias_fallback:java_core"
        assert out.get("completion_status") != "questions_exhausted"
        assert ("java_oop", "oop", "easy") in fake_retrieval.calls
        assert ("java_oop", "java_core", "easy") in fake_retrieval.calls

    asyncio.run(_run())


def test_java_initial_question_retrieval_preserves_difficulty_fallback() -> None:
    """Junior Java/OOP alias retrieval falls back from easy to medium when easy is empty."""
    async def _run() -> None:
        q = RetrievedQuestion(
            question_id="q_java_core_med", chunk_id="chk_med", document_id="doc_med", title="Java Core Medium",
            domain="java_oop", skill="java_core", difficulty="medium",
            question_text="Explain how equals and hashCode contracts interact in HashMap keys.",
            reference_answer="Equal objects must produce identical hashCode values for HashMap bucket lookup.",
            expected_concepts=["equals", "hashCode"], review_status="requires_human_review", similarity=0.89,
        )

        def _handler(req: RetrievalRequest) -> RetrievalResult:
            if req.filters.skill == "java_core" and req.filters.difficulty == "medium":
                return _make_retrieval_result("completed", questions=[q])
            return _make_retrieval_result("empty", questions=[])

        deps, fake_retrieval = _make_deps(_handler)
        await deps.mcp_gateway.open()
        try:
            out = await retrieve_question_node(_java_initial_state(), deps)  # type: ignore[arg-type]
        finally:
            await deps.mcp_gateway.close()
        assert out["current_question"]["question_id"] == "q_java_core_med"
        assert out["current_difficulty"] == "medium"
        assert out["current_question"]["rubric_id"] == "rub_java_1"
        assert ("java_oop", "java_core", "easy") in fake_retrieval.calls
        assert ("java_oop", "java_core", "medium") in fake_retrieval.calls

    asyncio.run(_run())


def test_initial_question_retrieval_exhausts_only_after_all_fallbacks() -> None:
    """Test 2: Exhausts only after trying primary, aliases, and remaining competencies; start API reflects status."""
    async def _run() -> None:
        deps, fake_retrieval = _make_deps(_make_retrieval_result("empty", questions=[]))
        await deps.mcp_gateway.open()
        try:
            out = await retrieve_question_node(_java_initial_state(), deps)  # type: ignore[arg-type]
        finally:
            await deps.mcp_gateway.close()
        assert out["current_question"] is None
        assert out["next_action"] == "questions_exhausted"
        assert out["completion_status"] == "questions_exhausted"
        searched_skills = {skill for _, skill, _ in fake_retrieval.calls}
        assert {"oop", "java_core", "java_concurrency", "spring_boot"}.issubset(searched_skills)

        @asynccontextmanager
        async def _lock(_iid: str) -> Any:
            yield

        rec = SimpleNamespace(
            interview_id="int_java_init_test", job_description="Java Developer JD " * 3,
            target_role="Java Developer", planned_rounds=8, interview_status=InterviewStatus.CREATED,
        )
        repos = SimpleNamespace(interviews=SimpleNamespace(acquire_interview_lock=_lock, get_interview=lambda _i: asyncio.sleep(0, result=rec)))
        wf = SimpleNamespace(
            get_state=lambda _i: asyncio.sleep(0, result={}),
            start_interview=lambda **_kw: asyncio.sleep(0, result={"status": "questions_exhausted", "current_round": 0, "prompt": None}),
        )
        resp = await start_interview("int_java_init_test", _="sub", repos=repos, workflow_svc=wf)  # type: ignore[arg-type]
        assert resp.interview_status == InterviewStatus.QUESTIONS_EXHAUSTED
        assert resp.current_question is None

        wf_ok = SimpleNamespace(
            get_state=lambda _i: asyncio.sleep(0, result={}),
            start_interview=lambda **_kw: asyncio.sleep(0, result={
                "status": "awaiting_answer", "current_round": 0,
                "prompt": {"candidate_question": {"question_id": "q1", "question_text": "Explain OOP.", "difficulty": "easy", "round_number": 1}},
            }),
        )
        ok_resp = await start_interview("int_java_init_test", _="sub", repos=repos, workflow_svc=wf_ok)  # type: ignore[arg-type]
        assert ok_resp.interview_status == InterviewStatus.IN_PROGRESS
        assert ok_resp.current_question is not None and ok_resp.current_question.question_id == "q1"

        wf_unexpected = SimpleNamespace(
            get_state=lambda _i: asyncio.sleep(0, result={}),
            start_interview=lambda **_kw: asyncio.sleep(0, result={"status": "awaiting_answer", "current_round": 0, "prompt": None}),
        )
        with pytest.raises(RuntimeError) as exc_info:
            await start_interview("int_java_init_test", _="sub", repos=repos, workflow_svc=wf_unexpected)  # type: ignore[arg-type]
        err_resp = map_exception_to_http(exc_info.value, "req-null-q")
        assert err_resp.status_code == 503
        assert b'"questions_exhausted"' not in err_resp.body

    asyncio.run(_run())


def test_start_interview_http_unexpected_null_question_returns_503() -> None:
    """Real FastAPI HTTP request with awaiting_answer + prompt=None triggers 503 service_unavailable."""
    @asynccontextmanager
    async def _lock(_iid: str) -> Any:
        yield

    async def _get_interview(_iid: str) -> Any:
        return SimpleNamespace(
            interview_id="int_http_null_q", job_description="Java Developer JD " * 3,
            target_role="Java Developer", planned_rounds=8, interview_status=InterviewStatus.CREATED,
        )

    async def _get_state(_iid: str) -> dict[str, Any]:
        return {}

    async def _start_interview(**_kw: Any) -> dict[str, Any]:
        return {"status": "awaiting_answer", "current_round": 0, "prompt": None}

    repos = SimpleNamespace(interviews=SimpleNamespace(acquire_interview_lock=_lock, get_interview=_get_interview))
    wf = SimpleNamespace(get_state=_get_state, start_interview=_start_interview)

    app.dependency_overrides[require_candidate_session] = lambda: "cand_sub"
    app.dependency_overrides[get_persistence_repos] = lambda: repos
    app.dependency_overrides[get_workflow_service] = lambda: wf
    try:
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post("/interviews/int_http_null_q/start")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 503
    body = resp.json()
    assert body["error_code"] == "service_unavailable"
    assert body["retryable"] is True
    assert "questions_exhausted" not in resp.text


def test_initial_question_retrieval_transient_failure_remains_retryable() -> None:
    """Test 3: Failed retrieval raises MCPToolInvocationError (503) instead of questions_exhausted."""
    async def _run() -> None:
        deps, _ = _make_deps(_make_retrieval_result("failed", errors=["ConnectionError: db down"]))
        await deps.mcp_gateway.open()
        try:
            with pytest.raises(MCPToolInvocationError) as exc_info:
                await retrieve_question_node(_java_initial_state(), deps)  # type: ignore[arg-type]
        finally:
            await deps.mcp_gateway.close()
        resp = map_exception_to_http(exc_info.value, "req-init-503")
        assert resp.status_code == 503
        assert b'"service_unavailable"' in resp.body
        assert b'"retryable":true' in resp.body

    asyncio.run(_run())
