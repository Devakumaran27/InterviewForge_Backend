"""Phase 8 Offline 8-Round LangGraph Adaptive Interview Demonstration."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ["LANGCHAIN_TRACING_V2"] = "false"

from app.ai.agents import MCPClientGateway, WorkflowDependencies, build_interview_graph  # noqa: E402
from app.ai.core.adaptive_difficulty import AdaptiveDifficultyEngine  # noqa: E402
from app.ai.core.answer_analyzer import CandidateAnswerAnalyzer  # noqa: E402
from app.ai.core.competency_extractor import CompetencyExtractor  # noqa: E402
from app.ai.core.decision_explanation import DecisionExplanationGenerator  # noqa: E402
from app.ai.core.jd_analyzer import JobDescriptionAnalyzer  # noqa: E402
from app.ai.core.off_topic_detector import OffTopicDetector  # noqa: E402
from app.ai.core.rubric_evaluator import RubricEvaluator  # noqa: E402
from app.ai.llm.base import BaseLLMProvider  # noqa: E402
from app.config import Settings  # noqa: E402
from app.mcp.dependencies import MCPDependencies  # noqa: E402
from app.mcp.server import create_mcp_server  # noqa: E402
from app.schemas.core_ai import AnswerInputMode, UnifiedCandidateAnswer  # noqa: E402
from app.schemas.llm import (  # noqa: E402
    LLMFinishReason,
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMUsage,
)
from app.schemas.retrieval import RetrievalContext, RetrievalMetrics, RetrievalQuery, RetrievalResult, RetrievedQuestion  # noqa: E402
from app.services.interview_workflow_service import InterviewWorkflowService  # noqa: E402
from app.services.llm_service import LLMService  # noqa: E402


class _DemoLangGraphLLM(BaseLLMProvider):
    def __init__(self) -> None:
        self._jd_done = False

    @property
    def provider_name(self) -> LLMProviderName:
        return LLMProviderName.MOCK

    @property
    def model_name(self) -> str:
        return "mock-offline-v1"

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        raise NotImplementedError

    async def generate_structured(self, request: LLMStructuredRequest) -> LLMStructuredResponse[Any]:
        schema_name = request.response_schema.__name__
        if schema_name == "JobDescriptionAnalysisResult":
            payload = {
                "role_title": "Generative AI Developer",
                "seniority": "medium",
                "required_skills": ["pgvector", "Python"],
                "preferred_skills": [],
                "responsibilities": ["Build RAG backends"],
                "experience_requirements": {"min_years": 2, "max_years": 4, "raw_text": "2-4 years"},
                "evidence_quotes": ["Generative AI Developer with pgvector and Python"],
                "conflicting_signals": [],
            }
        else:
            user_msg = request.messages[0].content
            payload = _mock_answer_payload(user_msg)
        parsed = request.response_schema.model_validate(payload)
        return LLMStructuredResponse(
            provider=LLMProviderName.MOCK, model="mock-offline-v1", requested_model="mock-offline-v1",
            parsed=parsed, raw_text=json.dumps(payload), schema_name=schema_name,
            usage=LLMUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            finish_reason=LLMFinishReason.STOP, latency_ms=1.0,
        )

    def get_model_info(self, model: str | None = None) -> LLMModelInfo:
        return LLMModelInfo(provider=LLMProviderName.MOCK, model=model or "mock-offline-v1", supports_structured_output=True)

    async def close(self) -> None:
        return None


def _mock_answer_payload(prompt_text: str) -> dict[str, Any]:
    if "cricket score" in prompt_text.lower():
        return {
            "concept_assessments": [
                {"concept_id": "c1", "concept_name": "Core concept", "status": "missing", "evidence_quote": None, "explanation": "Off-topic."},
                {"concept_id": "c2", "concept_name": "Trade-offs", "status": "missing", "evidence_quote": None, "explanation": "Off-topic."},
            ],
            "strengths": [], "misconceptions": [], "missing_concepts": ["Core concept", "Trade-offs"],
            "answer_relevance": "off_topic", "assessment_summary": "Unrelated question.",
        }
    if "strong" in prompt_text.lower():
        return {
            "concept_assessments": [
                {"concept_id": "c1", "concept_name": "Core concept", "status": "correct", "evidence_quote": "strong technical explanation", "explanation": "Accurate."},
                {"concept_id": "c2", "concept_name": "Trade-offs", "status": "correct", "evidence_quote": "trade-offs", "explanation": "Accurate."},
            ],
            "strengths": ["Clear architecture"], "misconceptions": [], "missing_concepts": [],
            "answer_relevance": "relevant", "assessment_summary": "Strong answer.",
        }
    if "partial" in prompt_text.lower():
        return {
            "concept_assessments": [
                {"concept_id": "c1", "concept_name": "Core concept", "status": "correct", "evidence_quote": "partial explanation", "explanation": "Good core."},
                {"concept_id": "c2", "concept_name": "Trade-offs", "status": "missing", "evidence_quote": None, "explanation": "Missed trade-offs."},
            ],
            "strengths": ["Core intuition"], "misconceptions": [], "missing_concepts": ["Trade-offs"],
            "answer_relevance": "partially_relevant", "assessment_summary": "Moderate answer.",
        }
    return {
        "concept_assessments": [
            {"concept_id": "c1", "concept_name": "Core concept", "status": "missing", "evidence_quote": None, "explanation": "Weak or unknown."},
            {"concept_id": "c2", "concept_name": "Trade-offs", "status": "missing", "evidence_quote": None, "explanation": "Weak or unknown."},
        ],
        "strengths": [], "misconceptions": [], "missing_concepts": ["Core concept", "Trade-offs"],
        "answer_relevance": "explicit_unknown" if "don't know" in prompt_text.lower() else "relevant",
        "assessment_summary": "Needs foundational review.",
    }


def _build_demo_catalog() -> tuple[list[RetrievedQuestion], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    questions: list[RetrievedQuestion] = []
    rubrics: dict[str, dict[str, Any]] = {}
    for idx in range(1, 11):
        skill = "rag" if idx <= 5 else "python"
        domain = "rag_vector_db" if idx <= 5 else "python"
        diff = ("medium", "hard", "easy", "medium", "hard")[(idx - 1) % 5]
        qid = f"q_demo_{idx}"
        questions.append(
            RetrievedQuestion(
                question_id=qid, chunk_id=f"chk_{idx}", document_id=f"doc_{idx}",
                title=f"{skill} Q{idx}", question_text=f"[{skill} {diff}] Explain concept {idx}.",
                reference_answer=f"REF_{idx}", expected_concepts=["Core concept", "Trade-offs"],
                domain=domain, skill=skill, difficulty=diff, review_status="requires_human_review", similarity=0.9,
            )
        )
        rubrics[qid] = {
            "rubric_id": f"rub_demo_{idx}", "question_id": qid, "maximum_score": 100, "requires_human_review": True,
            "criteria": [
                {"concept": "Core concept", "max_score": 60, "scoring_guidance": "Explain core.", "partial_credit_rules": "Award 30 points for partial."},
                {"concept": "Trade-offs", "max_score": 40, "scoring_guidance": "Explain trade-offs.", "partial_credit_rules": "Award 20 points for partial."},
            ],
        }
    resources = [{"resource_id": "res_1", "skill": "pgvector", "difficulty": "medium", "title": "pgvector Docs", "url": "https://github.com/pgvector/pgvector", "resource_type": "documentation", "cost": "free"}]
    return questions, rubrics, resources


def build_offline_workflow_service(llm_provider: BaseLLMProvider | None = None) -> InterviewWorkflowService:
    """Create a complete offline InterviewWorkflowService with mocked LLM & MCP storage."""
    questions, rubrics, resources = _build_demo_catalog()

    class _MockRetrieval:
        async def retrieve(self, req: Any, **_kw: Any) -> RetrievalResult:
            excl = set(req.filters.excluded_question_ids or [])
            matches = [q for q in questions if q.question_id not in excl and q.skill.lower() == (req.target_skill or "").lower()]
            if req.difficulty:
                diff_matches = [q for q in matches if q.difficulty == req.difficulty]
                matches = diff_matches or matches
            return RetrievalResult(
                retrieval_purpose=req.retrieval_purpose, execution_mode="offline_mocked",
                status="completed" if matches else "empty",
                query=RetrievalQuery(query_text="demo", query_text_hash="0" * 64, retrieval_purpose=req.retrieval_purpose),
                questions=matches,
                context=RetrievalContext(retrieval_purpose=req.retrieval_purpose, context_text="", estimated_tokens=0, token_budget=2048, included_count=len(matches), is_empty=not bool(matches)),
                metrics=RetrievalMetrics(requested_top_k=5, query_embedding_duration_ms=0.0, cache_hit=True, external_api_requests=0, db_search_duration_ms=0.0, context_build_duration_ms=0.0),
            )

    @asynccontextmanager
    async def _dummy_conn():
        yield SimpleNamespace()

    settings = Settings(_env_file=None, database_url="postgresql://user:pass@localhost:5432/db", gemini_api_key="offline-test-key-not-real", llm_provider="mock", llm_model="mock-offline-v1", llm_live_enabled=False)
    mcp_deps = MCPDependencies(
        settings=settings, retrieval_service=_MockRetrieval(),  # type: ignore[arg-type]
        rubric_lookup=lambda qid, _rid=None: asyncio.sleep(0, result=rubrics.get(qid)),
        resource_lookup=lambda _s=None: asyncio.sleep(0, result=resources),
        db_pool_managed=False,
    )
    server = create_mcp_server(deps=mcp_deps, conn_ctx=_dummy_conn, initialize_db=False)
    llm_svc = LLMService(settings, provider=llm_provider or _DemoLangGraphLLM())
    deps = WorkflowDependencies(
        jd_analyzer=JobDescriptionAnalyzer(llm_svc), competency_extractor=CompetencyExtractor(),
        answer_analyzer=CandidateAnswerAnalyzer(llm_svc), rubric_evaluator=RubricEvaluator(),
        difficulty_engine=AdaptiveDifficultyEngine(), off_topic_detector=OffTopicDetector(),
        explanation_generator=DecisionExplanationGenerator(), mcp_gateway=MCPClientGateway(server),
    )
    return InterviewWorkflowService(deps)


async def run_demo() -> dict[str, Any]:
    svc = build_offline_workflow_service()
    answers = [
        "Can you tell me today's cricket score?",
        "Strong technical explanation with clear trade-offs.",
        "Partial explanation of the core idea.",
        "I don't know.",
        "Strong technical explanation with clear trade-offs.",
        "Partial explanation of the core idea.",
        "Strong technical explanation with clear trade-offs.",
        "Partial explanation of the core idea.",
        "Strong technical explanation with clear trade-offs.",
    ]
    turns: list[dict[str, Any]] = []
    try:
        snap = await svc.start_interview(
            interview_id="demo_lg_001",
            job_description="Looking for a Generative AI Developer with pgvector and Python experience.",
            total_rounds=8,
        )
        for idx, ans_text in enumerate(answers, start=1):
            q = snap["prompt"]["candidate_question"]
            snap = await svc.submit_answer(
                interview_id="demo_lg_001",
                answer=UnifiedCandidateAnswer(
                    session_id="demo_lg_001", question_id=q["question_id"],
                    input_mode=AnswerInputMode.TEXT, final_transcript_text=ans_text, is_finalized=True,
                ),
            )
            expl = (snap.get("prompt", {}).get("decision_explanation") if snap["status"] == "awaiting_answer" else snap.get("decision_explanation")) or {}
            turns.append({
                "turn": idx, "question": q["question_text"], "difficulty": q["difficulty"],
                "candidate_answer": ans_text, "scored_rounds_after": snap["current_round"],
                "decision_explanation": expl.get("explanation"),
            })
            if snap["is_completed"]:
                break
        report = {
            "phase": "Phase 8 — LangGraph Adaptive Interview Workflow",
            "execution_mode": "offline_mocked_demonstration",
            "note": "LLM and retrieval dependencies are mocked; LangGraph StateGraph, interrupt/resume, and FastMCP client protocol are real.",
            "external_gemini_requests": 0, "database_writes": 0,
            "turns": turns, "final_assessment": snap["final_report"],
        }
        out_path = BACKEND_ROOT / "data/reports/langgraph_phase_8_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        await svc.close()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_demo()), indent=2))
