"""Phase 16.6.2 regression tests for hierarchical question selection and interview recovery."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
import pytest

from app.ai.agents.nodes import _CROSS_COMP_EXPLANATION, generate_follow_up_node
from app.schemas.interview import InterviewStatus
from app.services.interview_workflow_service import InterviewWorkflowService


def _make_decision(next_diff: str = "medium", action: str = "increase_difficulty", rounds: int = 5) -> dict[str, Any]:
    return {
        "previous_difficulty": "easy",
        "next_difficulty": next_diff,
        "next_action": action,
        "target_competency_id": "comp_langchain",
        "reason_code": "strong_answer",
        "decision_summary": "Adaptive progression.",
        "completed_scored_rounds": rounds,
    }


def _make_profile() -> dict[str, Any]:
    return {
        "job_title": "Senior Python Engineer",
        "seniority": "hard",
        "total_weight": 1.0,
        "competencies": [
            {"competency_id": "comp_langchain", "skill": "langchain", "domain": "ai_engineering", "weight": 0.2, "priority": "required", "initial_difficulty": "easy"},
            {"competency_id": "comp_rest_apis", "skill": "rest_apis", "domain": "backend", "weight": 0.25, "priority": "required", "initial_difficulty": "easy"},
            {"competency_id": "comp_sql", "skill": "sql", "domain": "backend", "weight": 0.15, "priority": "preferred", "initial_difficulty": "easy"},
            {"competency_id": "comp_rag", "skill": "rag", "domain": "ai_engineering", "weight": 0.2, "priority": "preferred", "initial_difficulty": "medium"},
            {"competency_id": "comp_python", "skill": "python", "domain": "backend", "weight": 0.2, "priority": "required", "initial_difficulty": "easy"},
        ],
    }


def _make_deps(bank: dict[str, list[dict[str, Any]]], *, fail_skill: str | None = None) -> SimpleNamespace:
    async def search_questions(inp: Any) -> SimpleNamespace:
        if fail_skill and inp.competency_or_skill == fail_skill:
            raise RuntimeError("Transient MCP database timeout")
        items = [
            SimpleNamespace(**q)
            for q in bank.get(inp.competency_or_skill, [])
            if q["question_id"] not in inp.excluded_question_ids and (inp.difficulty is None or q["difficulty"] == inp.difficulty)
        ]
        return SimpleNamespace(questions=items)

    async def check_duplicate_question(inp: Any) -> SimpleNamespace:
        is_dup = inp.question_id in inp.asked_question_ids or inp.question_text in inp.previous_question_texts
        return SimpleNamespace(is_duplicate=is_dup)

    async def get_rubric(inp: Any) -> SimpleNamespace:
        return SimpleNamespace(
            status="found",
            rubric_id=f"rub_{inp.question_id}",
            question_id=inp.question_id,
            maximum_score=100,
            criteria=[SimpleNamespace(concept="core_concept", max_score=100, scoring_guidance="Clear technical explanation required.", partial_credit_rules="Half credit for partial answer.")],
        )

    return SimpleNamespace(
        mcp_gateway=SimpleNamespace(search_questions=search_questions, check_duplicate_question=check_duplicate_question, get_rubric=get_rubric)
    )


def test_cross_competency_fallback_orders_unassessed_weighted_and_updates_explanation() -> None:
    """Test 1: Select unassessed highest-weight competency deterministically when target is exhausted."""
    bank = {
        "langchain": [],
        "rest_apis": [{"question_id": "q_rest_1", "skill": "rest_apis", "question_text": "Explain idempotency in HTTP PUT vs POST.", "difficulty": "easy"}],
        "sql": [{"question_id": "q_sql_1", "skill": "sql", "question_text": "Explain B-tree indexes.", "difficulty": "easy"}],
    }
    state = {
        "current_round": 5,
        "asked_question_ids": ["q_lc_1"],
        "previous_question_texts": ["What is LCEL?"],
        "competency_profile": _make_profile(),
        "competency_scores": {"comp_langchain": [100.0], "comp_python": [100.0, 100.0], "comp_rest_apis": [], "comp_sql": []},
        "adaptive_decision": _make_decision("medium", "increase_difficulty", 5),
        "decision_explanation": {"explanation": "Difficulty increased to medium."},
    }
    out = asyncio.run(generate_follow_up_node(state, _make_deps(bank)))  # type: ignore[arg-type]
    assert out["current_competency_id"] == "comp_rest_apis"
    assert out["current_skill"] == "rest_apis"
    assert out["current_difficulty"] == "easy"
    assert out["current_question"]["question_id"] == "q_rest_1"
    assert out["current_rubric"]["rubric_id"] == "rub_q_rest_1"
    assert out["follow_up_reason"] == "cross_competency_fallback"
    assert out["decision_explanation"]["explanation"] == _CROSS_COMP_EXPLANATION


def test_eight_round_sparse_interview_and_transient_error_boundary() -> None:
    """Test 2: Complete 8 rounds across sparse competencies/aliases and distinguish transient errors."""
    bank = {
        "langchain": [{"question_id": "q_1", "skill": "langchain", "question_text": "Q1 LCEL?", "difficulty": "easy"}],
        "rest_apis": [{"question_id": "q_2", "skill": "rest_apis", "question_text": "Q2 REST?", "difficulty": "easy"}],
        "sql": [{"question_id": "q_3", "skill": "sql", "question_text": "Q3 SQL?", "difficulty": "easy"}],
        "embeddings": [{"question_id": "q_4", "skill": "embeddings", "question_text": "Q4 Embeddings?", "difficulty": "medium"}],
        "chunking": [{"question_id": "q_5", "skill": "chunking", "question_text": "Q5 Chunking?", "difficulty": "easy"}],
        "pgvector": [{"question_id": "q_6", "skill": "pgvector", "question_text": "Q6 pgvector?", "difficulty": "medium"}],
        "python": [
            {"question_id": "q_7", "skill": "python", "question_text": "Q7 GIL?", "difficulty": "easy"},
            {"question_id": "q_8", "skill": "python", "question_text": "Q8 Asyncio?", "difficulty": "medium"},
        ],
    }
    deps = _make_deps(bank)
    asked: list[str] = []
    texts: list[str] = []
    for rnd in range(8):
        state = {
            "current_round": rnd,
            "asked_question_ids": list(asked),
            "previous_question_texts": list(texts),
            "competency_profile": _make_profile(),
            "competency_scores": {"comp_langchain": [100.0]},
            "adaptive_decision": _make_decision("easy", "maintain_difficulty", rnd),
            "decision_explanation": {"explanation": "Continue."},
        }
        out = asyncio.run(generate_follow_up_node(state, deps))  # type: ignore[arg-type]
        assert out.get("next_action") != "questions_exhausted"
        asked.append(out["current_question"]["question_id"])
        texts.append(out["current_question"]["question_text"])
    assert len(set(asked)) == 8

    exhausted = asyncio.run(generate_follow_up_node({**state, "asked_question_ids": asked, "previous_question_texts": texts}, deps))  # type: ignore[arg-type]
    assert exhausted["next_action"] == "questions_exhausted"

    with pytest.raises(RuntimeError, match="Transient MCP"):
        asyncio.run(generate_follow_up_node(state, _make_deps(bank, fail_skill="langchain")))  # type: ignore[arg-type]


def test_controlled_recovery_of_exhausted_interview_is_idempotent_and_preserves_turns() -> None:
    """Test 3: Recover 5/8 exhausted interview idempotently without modifying previous turns."""
    bank = {
        "rest_apis": [{"question_id": "q_6", "skill": "rest_apis", "question_text": "Explain HTTP 429 retry-after.", "difficulty": "easy"}],
    }
    rec = SimpleNamespace(interview_status=InterviewStatus.QUESTIONS_EXHAUSTED, completed_scored_rounds=5, planned_rounds=8)
    ckpt: dict[str, Any] = {
        "current_round": 5,
        "asked_question_ids": ["q_1", "q_2", "q_3", "q_4", "q_5"],
        "previous_question_texts": ["Q1", "Q2", "Q3", "Q4", "Q5"],
        "current_question": None,
        "competency_profile": _make_profile(),
        "competency_scores": {"comp_langchain": [100.0], "comp_python": [100.0, 100.0], "comp_rest_apis": []},
        "adaptive_decision": _make_decision("medium", "increase_difficulty", 5),
        "decision_explanation": {"explanation": "Old"},
        "next_action": "questions_exhausted",
        "completion_status": "questions_exhausted",
    }

    @asynccontextmanager
    async def _lock(_iid: str):
        yield

    async def _get_iv(_iid: str) -> Any:
        return rec

    async def _aget_state(_cfg: Any) -> SimpleNamespace:
        return SimpleNamespace(values=dict(ckpt))

    async def _aupdate_state(_cfg: Any, patch: dict[str, Any], as_node: str = "") -> None:
        assert as_node == "generate_follow_up"
        ckpt.update(patch)

    async def _reconcile(_iid: str) -> dict[str, Any]:
        rec.interview_status = InterviewStatus.IN_PROGRESS
        return dict(ckpt)

    svc = InterviewWorkflowService.__new__(InterviewWorkflowService)
    svc._deps = _make_deps(bank)  # type: ignore[assignment]
    svc._graph = SimpleNamespace(aget_state=_aget_state, aupdate_state=_aupdate_state)
    svc._persistence = SimpleNamespace(interviews=SimpleNamespace(acquire_interview_lock=_lock, get_interview=_get_iv))  # type: ignore[assignment]
    svc._recovery = SimpleNamespace(reconcile_from_checkpoint=_reconcile)  # type: ignore[assignment]

    first = asyncio.run(svc.recover_exhausted_interview("int_rec_01"))
    assert rec.interview_status == InterviewStatus.IN_PROGRESS
    assert first["current_question"]["question_id"] == "q_6"
    assert first["asked_question_ids"] == ["q_1", "q_2", "q_3", "q_4", "q_5"]

    second = asyncio.run(svc.recover_exhausted_interview("int_rec_01"))
    assert second["current_question"]["question_id"] == "q_6"
