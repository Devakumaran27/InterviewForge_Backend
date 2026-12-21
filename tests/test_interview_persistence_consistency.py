"""Phase 15.5.1 — Three essential offline tests for turn persistence consistency."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.api.routes.interviews import get_interview_status
from app.schemas.core_ai import AnswerInputMode, UnifiedCandidateAnswer
from app.schemas.interview import InterviewRecord, InterviewStatus, InterviewTurnRecord
from app.services.interview_workflow_service import (
    InterviewWorkflowService,
    extract_candidate_safe_explanation,
    extract_canonical_evaluation_score,
)


def _sample_answer() -> UnifiedCandidateAnswer:
    return UnifiedCandidateAnswer(
        session_id="int_persist_01",
        question_id="q_1",
        final_transcript_text="Dicts preserve insertion order in Python 3.7+.",
        input_mode=AnswerInputMode("text_to_text"),
        is_finalized=True,
    )


def _build_mock_workflow(turns_store: list[InterviewTurnRecord]) -> InterviewWorkflowService:
    persistence = SimpleNamespace(
        turns=SimpleNamespace(
            get_conversation_history=AsyncMock(side_effect=lambda _: list(turns_store)),
            persist_turn=AsyncMock(side_effect=lambda t: turns_store.append(t)),
        ),
        submissions=SimpleNamespace(
            mark_submission_completed=AsyncMock(),
            mark_submission_failed=AsyncMock(),
        ),
    )
    svc = InterviewWorkflowService.__new__(InterviewWorkflowService)
    svc._persistence = persistence
    svc._recovery = MagicMock()
    svc._graph = MagicMock()
    svc._deps = MagicMock()
    return svc


def test_scored_turn_persists_readable_explanation_and_canonical_score() -> None:
    """Test 1: Scored turns persist candidate-readable text and canonical normalized_score."""
    turns_store: list[InterviewTurnRecord] = []
    svc = _build_mock_workflow(turns_store)
    new_state: dict[str, Any] = {
        "current_round": 1,
        "current_difficulty": "medium",
        "next_action": "adaptive_follow_up",
        "rubric_evaluation": {"normalized_score": 87.5, "internal_notes": "secret"},
        "decision_explanation": {
            "decision_type": "adaptive_follow_up",
            "explanation": "Strong answer, stepping up.",
            "internal_rubric_secret": "do_not_leak",
        },
    }
    asyncio.run(
        svc._persist_turn_record(
            "int_persist_01", _sample_answer(), "sub_1", 0, {"current_difficulty": "easy"}, new_state
        )
    )
    assert len(turns_store) == 1
    turn = turns_store[0]
    assert turn.candidate_safe_explanation == "Strong answer, stepping up."
    assert "internal_rubric_secret" not in turn.candidate_safe_explanation
    assert turn.evaluation_score == 87.5 and turn.consumed_scored_round is True


@pytest.mark.parametrize(
    ("raw_expl", "expected_expl"),
    [
        (None, ""),
        ("{bad-python-dict", ""),
        ({"decision_type": "internal_only", "reason_code": "secret"}, ""),
        ("  Clear off-topic redirect.  ", "Clear off-topic redirect."),
    ],
)
def test_unscored_zero_score_and_malformed_explanation_boundaries(
    raw_expl: Any, expected_expl: str
) -> None:
    """Test 2: Zero score is preserved, unscored turns stay None, and malformed explanations are safe."""
    assert extract_canonical_evaluation_score({"rubric_evaluation": {"normalized_score": 0.0}}, consumed=True) == 0.0
    assert extract_canonical_evaluation_score({"rubric_evaluation": {"normalized_score": 95.0}}, consumed=False) is None
    assert extract_canonical_evaluation_score({"rubric_evaluation": {"normalized_score": float("nan")}}, consumed=True) is None
    assert extract_canonical_evaluation_score({"rubric_evaluation": {"normalized_score": 105.0}}, consumed=True) is None
    assert extract_canonical_evaluation_score(
        {"current_round": 2, "conversation_history": [{"round": 1, "question_id": "q_prev", "score": 90.0}]},
        consumed=True,
        expected_round=2,
        question_id="q_curr",
    ) is None
    assert extract_canonical_evaluation_score({}, consumed=True) is None
    assert extract_candidate_safe_explanation(raw_expl) == expected_expl


def test_historical_dict_explanation_normalization_and_replay_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 3: Historical raw dict strings normalize safely and candidate projection hides scores."""
    historical = (
        "{'decision_type': 'adaptive_follow_up', 'reason_code': 'strong_performance_step_up', "
        "'explanation': 'Good grasp of Python dicts.'}"
    )
    assert extract_candidate_safe_explanation(historical) == "Good grasp of Python dicts."

    turn = InterviewTurnRecord(
        turn_id="00000000-0000-0000-0000-000000000001",
        interview_id="int_persist_01",
        question_id="q_1",
        submission_id="sub_1",
        round_number=1,
        candidate_answer="hidden",
        answer_input_mode="text_to_text",
        difficulty="easy",
        evaluation_score=100.0,
        adaptive_decision="adaptive_follow_up",
        candidate_safe_explanation=historical,
        consumed_scored_round=True,
    )
    record = InterviewRecord(
        interview_id="int_persist_01",
        thread_id="int_persist_01",
        job_description="Python Engineer",
        target_role="Python Engineer",
        seniority="junior",
        interview_status=InterviewStatus.IN_PROGRESS,
        planned_rounds=8,
        completed_scored_rounds=1,
        current_difficulty="medium",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    repos = SimpleNamespace(
        interviews=SimpleNamespace(get_interview=AsyncMock(return_value=record)),
        turns=SimpleNamespace(get_conversation_history=AsyncMock(return_value=[turn])),
        assessments=SimpleNamespace(get_assessment_report=AsyncMock(return_value=None)),
    )
    monkeypatch.setattr(
        "app.api.routes.interviews.InterviewRecoveryService",
        lambda _g, _r: SimpleNamespace(recover_interview=AsyncMock(return_value={})),
    )
    wf = SimpleNamespace(graph=MagicMock())
    status_resp = asyncio.run(get_interview_status("int_persist_01", "int_persist_01", repos, wf))
    proj = status_resp.conversation_history[0]
    assert proj.candidate_safe_explanation == "Good grasp of Python dicts."
    assert not hasattr(proj, "evaluation_score")
