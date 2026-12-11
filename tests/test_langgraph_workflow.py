"""Focused 3-test LangGraph adaptive interview workflow suite for Phase 8."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from pydantic import ValidationError
import pytest

from app.ai.llm.exceptions import LLMTransientError
from app.schemas.core_ai import AnswerInputMode, UnifiedCandidateAnswer
from scripts.demo_interview_workflow import _DemoLangGraphLLM, build_offline_workflow_service

os.environ["LANGCHAIN_TRACING_V2"] = "false"


def _make_answer(session_id: str, qid: str, text: str, *, finalized: bool = True) -> UnifiedCandidateAnswer:
    return UnifiedCandidateAnswer(
        session_id=session_id,
        question_id=qid,
        input_mode=AnswerInputMode.TEXT,
        final_transcript_text=text,
        is_finalized=finalized,
    )


def test_successful_adaptive_interview() -> None:
    async def _run() -> None:
        svc = build_offline_workflow_service()
        try:
            snap = await svc.start_interview(
                interview_id="lg_test_1",
                job_description="Looking for a Generative AI Developer with pgvector and Python experience.",
                total_rounds=8,
            )
            assert snap["status"] == "awaiting_answer"
            assert snap["current_round"] == 0
            assert "REF_" not in json.dumps(snap)

            for r in range(8):
                q = snap["prompt"]["candidate_question"]
                text = "Strong technical explanation with clear trade-offs." if r % 2 == 0 else "Partial explanation of the core idea."
                snap = await svc.submit_answer(
                    interview_id="lg_test_1",
                    answer=_make_answer("lg_test_1", q["question_id"], text),
                )
                assert "REF_" not in json.dumps(snap)

            assert snap["is_completed"] is True
            report = snap["final_report"]
            assert report["valid_scored_rounds"] == 8
            assert report["completion_status"] == "completed"
            assert 0.0 <= report["overall_score"] <= 100.0
            assert len(report["recommended_resources"]) >= 1
        finally:
            await svc.close()

    asyncio.run(_run())


def test_off_topic_and_adaptive_routing() -> None:
    async def _run() -> None:
        with pytest.raises(ValidationError, match="is_finalized"):
            _make_answer("lg_test_2", "q_demo_1", "partial...", finalized=False)

        svc = build_offline_workflow_service()
        try:
            s0 = await svc.start_interview(
                interview_id="lg_test_2",
                job_description="Looking for a Generative AI Developer with pgvector and Python experience.",
                total_rounds=8,
            )
            q0 = s0["prompt"]["candidate_question"]

            # Off-topic turn: must redirect without consuming a round or changing question
            s_off = await svc.submit_answer(
                interview_id="lg_test_2",
                answer=_make_answer("lg_test_2", q0["question_id"], "Can you tell me today's cricket score?"),
            )
            assert s_off["current_round"] == 0
            assert s_off["prompt"]["redirect_message"] is not None
            assert s_off["prompt"]["candidate_question"]["question_id"] == q0["question_id"]

            # Strong -> increases difficulty; Moderate -> probes gap; Explicit unknown -> valid weak score
            turns = [
                "Strong technical explanation with clear trade-offs.",
                "Partial explanation of the core idea.",
                "I don't know.",
            ]
            curr = s_off
            for ans_text in turns:
                cq = curr["prompt"]["candidate_question"]
                curr = await svc.submit_answer(
                    interview_id="lg_test_2",
                    answer=_make_answer("lg_test_2", cq["question_id"], ans_text),
                )

            state = await svc.get_state("lg_test_2")
            assert state["current_round"] == 3
            assert len(state["asked_question_ids"]) == len(set(state["asked_question_ids"])) == 3
            assert state["competency_scores"]["comp_rag"][-1] == 0.0
        finally:
            await svc.close()

    asyncio.run(_run())


def test_failure_recovery_and_session_isolation() -> None:
    class _FailControlledLLM(_DemoLangGraphLLM):
        def __init__(self) -> None:
            super().__init__()
            self.fail_remaining = 0

        async def generate_structured(self, request: Any) -> Any:
            if request.response_schema.__name__ != "JobDescriptionAnalysisResult" and self.fail_remaining > 0:
                self.fail_remaining -= 1
                raise LLMTransientError("503 temporary outage", status_code=503)
            return await super().generate_structured(request)

    async def _run() -> None:
        llm = _FailControlledLLM()
        svc = build_offline_workflow_service(llm_provider=llm)
        try:
            s_a = await svc.start_interview(
                interview_id="thread_A",
                job_description="Looking for a Generative AI Developer with pgvector and Python experience.",
            )
            s_b = await svc.start_interview(
                interview_id="thread_B",
                job_description="Looking for a Generative AI Developer with pgvector and Python experience.",
            )
            q_a = s_a["prompt"]["candidate_question"]
            q_b = s_b["prompt"]["candidate_question"]

            # Exhaust retries -> infrastructure failure must NOT advance round or score
            llm.fail_remaining = 5
            with pytest.raises(LLMTransientError):
                await svc.submit_answer(
                    interview_id="thread_A",
                    answer=_make_answer("thread_A", q_a["question_id"], "Strong technical explanation with clear trade-offs."),
                )
            state_a_failed = await svc.get_state("thread_A")
            assert state_a_failed["current_round"] == 0

            # Safe retry/resume succeeds cleanly without duplicate scoring
            llm.fail_remaining = 0
            res_a = await svc.submit_answer(
                interview_id="thread_A",
                answer=_make_answer("thread_A", q_a["question_id"], "Strong technical explanation with clear trade-offs."),
            )
            assert res_a["current_round"] == 1
            assert "REF_" not in json.dumps(res_a)

            state_b = await svc.get_state("thread_B")
            assert state_b["current_round"] == 0
            assert state_b["current_question"]["question_id"] == q_b["question_id"]
        finally:
            await svc.close()

    asyncio.run(_run())
