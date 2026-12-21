"""Phase 15.5.2 — Candidate-safe feedback separation tests (2 backend test functions)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.api.routes.interviews import submit_answer
from app.schemas.core_ai import AnswerInputMode
from app.schemas.interview import InterviewRecord, InterviewStatus
from app.schemas.interview_api import SubmitAnswerRequest
from app.services.interview_workflow_service import build_candidate_safe_feedback


@pytest.mark.parametrize(
    ("band", "relevance", "expected_fragment"),
    [
        ("strong", "on_topic", "Strong answer"),
        ("partial", "on_topic", "Partially complete answer"),
        ("weak", "on_topic", "Brief or incomplete answer"),
        ("weak", "explicit_unknown", "Thank you for your honesty"),
    ],
)
def test_scored_answer_produces_distinct_candidate_safe_feedback(
    band: str, relevance: str, expected_fragment: str
) -> None:
    """Test 1: Scored answers produce evaluation-grounded feedback distinct from adaptive explanation."""
    state: dict[str, Any] = {
        "answer_analysis": {"answer_relevance": relevance},
        "rubric_evaluation": {
            "performance_band": band,
            "normalized_score": 88.0,
            "rubric_id": "rubric_secret_1",
            "strengths": ["Clear explanation of MRO"],
        },
        "knowledge_gaps": {
            "demonstrated_concepts": ["method resolution order"],
            "recommended_focus": "super() cooperative inheritance" if band == "partial" else None,
        },
        "decision_explanation": {
            "decision_type": "adaptive_follow_up",
            "reason_code": "internal_step_up",
            "explanation": "Advancing to medium difficulty for Python OOP.",
        },
    }
    feedback = build_candidate_safe_feedback(state, consumed=True)
    assert expected_fragment in feedback
    assert feedback != "Advancing to medium difficulty for Python OOP."
    assert "88.0" not in feedback and "rubric_secret_1" not in feedback and "internal_step_up" not in feedback


@pytest.mark.parametrize(
    ("state", "consumed", "expected_feedback"),
    [
        ({}, True, "Your answer has been evaluated and recorded."),
        (
            {
                "rubric_evaluation": {
                    "performance_band": "invalid_band",
                    "strengths": ["rubric_id=99 score 92/100", "{secret: dict}"],
                },
                "knowledge_gaps": {"recommended_focus": "weighted_score=0.5"},
            },
            True,
            "Your answer has been evaluated and recorded.",
        ),
        (
            {
                "off_topic_result": {
                    "is_off_topic": True,
                    "redirect_message": "Please answer the Python concurrency question.",
                }
            },
            False,
            "Please answer the Python concurrency question.",
        ),
    ],
)
def test_invalid_security_boundaries_and_api_separation(
    state: dict[str, Any], consumed: bool, expected_feedback: str
) -> None:
    """Test 2: Malformed/off-topic boundaries are safe and submit_answer separates feedback from explanation."""
    assert build_candidate_safe_feedback(state, consumed=consumed) == expected_feedback

    record = InterviewRecord(
        interview_id="int_fb_01",
        thread_id="int_fb_01",
        job_description="Python Engineer",
        target_role="Python Engineer",
        seniority="junior",
        interview_status=InterviewStatus.IN_PROGRESS,
        planned_rounds=8,
        completed_scored_rounds=0,
        current_difficulty="easy",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    repos = SimpleNamespace(interviews=SimpleNamespace(get_interview=AsyncMock(return_value=record)))
    snap = {
        "current_round": 1,
        "consumed_scored_round": True,
        "candidate_safe_feedback": "Solid answer covering the key concepts of the question.",
        "prompt": {
            "question_id": "q_2",
            "question_text": "Explain generators.",
            "difficulty": "medium",
            "competency_id": "comp_py",
            "round_number": 2,
            "decision_explanation": None,
        },
        "is_completed": False,
    }
    wf = SimpleNamespace(submit_answer=AsyncMock(return_value=snap))
    req = SubmitAnswerRequest(
        submission_id="sub_fb_01",
        question_id="q_1",
        candidate_answer="A decorator wraps a function.",
        input_mode=AnswerInputMode("text_to_text"),
    )
    resp = asyncio.run(submit_answer("int_fb_01", req, "int_fb_01", repos, wf))
    assert resp.candidate_safe_feedback == "Solid answer covering the key concepts of the question."
    assert resp.adaptive_decision_explanation == ""
