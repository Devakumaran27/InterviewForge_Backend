"""Three essential offline tests for answer-evaluation recovery and idempotency."""

from __future__ import annotations

import asyncio
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
import pytest

from app.ai.core.answer_analyzer import AnswerAnalysisValidationError, CandidateAnswerAnalyzer
from app.ai.core.rubric_evaluator import RubricEvaluator
from app.ai.llm.exceptions import LLMTransientError
from app.api.errors import map_exception_to_http
from app.schemas.core_ai import AnswerInputMode, UnifiedCandidateAnswer
from app.services.interview_workflow_service import InterviewWorkflowService
from app.services.llm_service import LLMService
from scripts.demo_interview_workflow import _DemoLangGraphLLM, build_offline_workflow_service
from tests.test_core_ai_answer_analyzer import _MockProvider, _make_request, _make_settings
from tests.test_persistent_memory import _MemoryRepoBundle


def _analysis_payload(quote1: str | None, quote2: str | None) -> dict[str, Any]:
    return {
        "concept_assessments": [
            {"concept_id": "c1", "concept_name": "Vector retrieval", "status": "correct", "evidence_quote": quote1, "explanation": "Accurate."},
            {"concept_id": "c2", "concept_name": "Grounding constraints", "status": "correct" if quote2 else "missing", "evidence_quote": quote2, "explanation": "Evaluated."},
        ],
        "strengths": ["Clear answer"],
        "misconceptions": [],
        "missing_concepts": [] if quote2 else ["Grounding constraints"],
        "answer_relevance": "relevant",
        "assessment_summary": "Candidate addressed the core concept.",
    }


def test_evidence_normalization_accepts_valid_and_rejects_fabricated() -> None:
    """Test 1: All-ungrounded quotes fail closed; partial fabricated quotes downgrade to missing."""
    answer = "We use \u201cpgvector\u201d \u2014 specifically \ufb01ltered\u00a0HNSW\n  search \u2018by default\u2019."
    req = _make_request(answer)

    all_bad_svc = LLMService(_make_settings(), provider=_MockProvider([_analysis_payload("invented c1 quote", "invented c2 quote")]))
    with pytest.raises(AnswerAnalysisValidationError) as exc_info:
        asyncio.run(CandidateAnswerAnalyzer(all_bad_svc).analyze(req))
    resp = map_exception_to_http(exc_info.value, "req-eval-422")
    assert resp.status_code == 422 and b'"evaluation_validation_failed"' in resp.body

    partial_svc = LLMService(_make_settings(), provider=_MockProvider([_analysis_payload('"pgvector" - specifically filtered HNSW search \'by default\'', "invented grounding quote")]))
    res = asyncio.run(CandidateAnswerAnalyzer(partial_svc).analyze(req))
    assert res.concept_assessments[0].status == "correct"
    assert res.concept_assessments[1].status == "missing"
    assert res.concept_assessments[1].evidence_quote is None
    assert all("invented grounding quote" not in (c.evidence_quote or "") for c in res.concept_assessments)

    rubric_eval = RubricEvaluator().evaluate(internal_question=req.internal_question, analysis=res, rubric=req.rubric)
    assert rubric_eval.criterion_results[1].assessment_status == "missing"
    assert rubric_eval.criterion_results[1].awarded_score == 0.0
    assert rubric_eval.normalized_score == 50.0


def test_completed_submission_replay_does_not_duplicate_evaluation() -> None:
    """Test 2: Replaying a completed submission_id returns cached result without another LLM call."""
    async def _run() -> None:
        repos = _MemoryRepoBundle().as_persistence()
        base = build_offline_workflow_service(llm_provider=_DemoLangGraphLLM())
        svc = InterviewWorkflowService(base._deps, checkpointer=InMemorySaver(), persistence=repos)
        orig_analyze = svc._deps.answer_analyzer.analyze
        calls = 0

        async def _counted_analyze(req: Any) -> Any:
            nonlocal calls
            calls += 1
            return await orig_analyze(req)

        svc._deps.answer_analyzer.analyze = _counted_analyze  # type: ignore[method-assign]
        start_snap = await svc.start_interview(interview_id="int_replay_1", job_description="Looking for a Generative AI Developer with pgvector and Python experience.", total_rounds=8)
        qid = start_snap["prompt"]["candidate_question"]["question_id"]
        ans = UnifiedCandidateAnswer(session_id="int_replay_1", question_id=qid, input_mode=AnswerInputMode.TEXT, final_transcript_text="HNSW builds a proximity graph while IVFFlat uses k-means lists with no training step for HNSW and improves latency in production.")
        first = await svc.submit_answer(interview_id="int_replay_1", answer=ans, submission_id="sub-replay-1")
        second = await svc.submit_answer(interview_id="int_replay_1", answer=ans, submission_id="sub-replay-1")
        assert calls == 1 and first["current_round"] == 1 and second["current_round"] == 1
        await svc.close()

    asyncio.run(_run())


def test_failed_submission_retry_and_concurrent_duplicate_safety() -> None:
    """Test 3: Failed evaluation preserves checkpoint; retry and concurrent duplicates are safe."""
    async def _run() -> None:
        repos = _MemoryRepoBundle().as_persistence()
        base = build_offline_workflow_service(llm_provider=_DemoLangGraphLLM())
        svc = InterviewWorkflowService(base._deps, checkpointer=InMemorySaver(), persistence=repos)
        orig_analyze = svc._deps.answer_analyzer.analyze
        state = {"fail_once": True, "calls": 0}

        async def _flaky_analyze(req: Any) -> Any:
            state["calls"] += 1
            if state["fail_once"]:
                state["fail_once"] = False
                raise LLMTransientError("Gemini service temporarily unavailable (HTTP 503).", provider="gemini", status_code=503)
            return await orig_analyze(req)

        svc._deps.answer_analyzer.analyze = _flaky_analyze  # type: ignore[method-assign]
        start_snap = await svc.start_interview(interview_id="int_retry_1", job_description="Looking for a Generative AI Developer with pgvector and Python experience.", total_rounds=8)
        qid1 = start_snap["prompt"]["candidate_question"]["question_id"]
        ans1 = UnifiedCandidateAnswer(session_id="int_retry_1", question_id=qid1, input_mode=AnswerInputMode.TEXT, final_transcript_text="HNSW builds a proximity graph while IVFFlat uses k-means lists with no training step for HNSW and improves latency in production.")
        with pytest.raises(LLMTransientError):
            await svc.submit_answer(interview_id="int_retry_1", answer=ans1, submission_id="sub-retry-1")
        assert (await svc.get_state("int_retry_1"))["current_round"] == 0
        assert len(await repos.turns.get_conversation_history("int_retry_1")) == 0

        res1 = await svc.submit_answer(interview_id="int_retry_1", answer=ans1, submission_id="sub-retry-1")
        assert res1["current_round"] == 1 and len(await repos.turns.get_conversation_history("int_retry_1")) == 1

        qid2 = res1["prompt"]["candidate_question"]["question_id"]
        ans2 = UnifiedCandidateAnswer(session_id="int_retry_1", question_id=qid2, input_mode=AnswerInputMode.TEXT, final_transcript_text="HNSW builds a proximity graph while IVFFlat uses k-means lists with no training step for HNSW and improves latency in production.")
        calls_before_dup = state["calls"]
        r_a, r_b = await asyncio.gather(
            svc.submit_answer(interview_id="int_retry_1", answer=ans2, submission_id="sub-dup-2"),
            svc.submit_answer(interview_id="int_retry_1", answer=ans2, submission_id="sub-dup-2"),
        )
        assert state["calls"] == calls_before_dup + 1
        assert r_a["current_round"] == 2 and r_b["current_round"] == 2
        assert len(await repos.turns.get_conversation_history("int_retry_1")) == 2
        await svc.close()

    asyncio.run(_run())
