"""Phase 15.5.3 — Three essential tests for question quality validation and dataset consistency."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ai.core.question_generator import InterviewQuestionGenerator
from app.ai.rag.data_validator import DataValidator, validate_question_quality
from app.mcp.tools.question_tools import _project_question_items
from app.schemas.core_ai import QuestionGenerationRequest
from app.schemas.mcp_tools import SearchQuestionsInput
from app.schemas.retrieval import RetrievedQuestion


@pytest.mark.parametrize(
    "question_text",
    [
        "How does a regular Python dictionary handle insertion order during iteration?",
        "Explain the concept of triplet loss in the context of embedding learning.",
        "Describe how a circuit breaker transitions through half-open state.",
        "Compare horizontal and vertical scaling trade-offs in stateless APIs.",
        "Implement an LRU cache with O(1) get and put operations.",
        "Discuss regularization techniques used during embedding training.",
        "In scenarios with out-of-vocabulary tokens, propose strategies for handling them.",
    ],
)
def test_valid_interrogative_and_instructional_questions_accepted(question_text: str) -> None:
    """Test 1: Interrogative and instructional prompts are accepted without requiring a '?'."""
    ok, reason = validate_question_quality(question_text, reference_answer="Detailed technical explanation.")
    assert ok is True and reason is None


@pytest.mark.parametrize(
    ("question_text", "reference_answer", "expected_reason"),
    [
        ("", "Some reference", "empty_or_malformed_question"),
        ("Too short", "Some reference", "empty_or_malformed_question"),
        (
            "As of Python 3.7, a regular `dict` preserves insertion order when iterated.",
            "Ordered iteration became guaranteed in Python 3.7.",
            "declarative_statement_not_question",
        ),
        (
            "A `500 Internal Server Error` status code indicates a problem on the client side.",
            "5xx codes are server errors.",
            "declarative_statement_not_question",
        ),
        (
            "How does Python handle dict ordering?",
            '{"value": true}\n\nExplanation: Ordered iteration.',
            "answer_leakage_true_false_marker",
        ),
        (
            "Explain why ordered iteration became a guaranteed language feature in python 3.7.",
            "Ordered iteration became a guaranteed language feature in Python 3.7.",
            "answer_leakage_reference_in_question",
        ),
        (
            "What does this print?",
            "Code:\nprint(1)\n\nExplanation: Prints 1.",
            "incomplete_missing_code_snippet",
        ),
    ],
)
def test_invalid_declarative_malformed_and_leaking_questions_rejected(
    question_text: str, reference_answer: str, expected_reason: str
) -> None:
    """Test 2: Declarative, malformed, missing-code, and answer-leaking prompts are rejected."""
    ok, reason = validate_question_quality(question_text, reference_answer=reference_answer)
    assert ok is False and reason == expected_reason


def _sample_retrieved_questions() -> tuple[RetrievedQuestion, RetrievedQuestion]:
    bad_q = RetrievedQuestion(
        chunk_id="chk_bad",
        document_id="doc_bad",
        question_id="q_bad_decl",
        title="Bad Decl",
        question_text="As of Python 3.7, a regular dict preserves insertion order.",
        reference_answer="Ordered iteration.",
        domain="python",
        skill="python",
        difficulty="easy",
        review_status="reviewed",
        similarity=0.95,
    )
    good_q = RetrievedQuestion(
        chunk_id="chk_good",
        document_id="doc_good",
        question_id="q_good_01",
        title="Good Question",
        question_text="How does a Python dict handle insertion order?",
        reference_answer="Ordered iteration since Python 3.7.",
        domain="python",
        skill="python",
        difficulty="easy",
        review_status="reviewed",
        similarity=0.90,
    )
    return bad_q, good_q


def test_dataset_consistency_and_selection_guard() -> None:
    """Test 3: All 100 MVP questions/rubrics validate and runtime selection skips defective prompts."""
    questions = json.loads(Path("data/processed/mvp_questions.json").read_text(encoding="utf-8"))
    rubrics = json.loads(Path("data/processed/mvp_rubrics.json").read_text(encoding="utf-8"))
    report = DataValidator().validate_all(questions=questions, rubrics=rubrics)
    assert report["is_valid"] is True and len(questions) == 100 and len(rubrics) == 100
    target = next(q for q in questions if q["question_id"] == "q_cp_200dd4b0a59d")
    assert target["question_text"].endswith("?") and '{"value":' not in target["reference_answer"]

    bad_q, good_q = _sample_retrieved_questions()
    retrieval_svc = SimpleNamespace(
        retrieve=AsyncMock(return_value=SimpleNamespace(questions=[bad_q, good_q]))
    )
    gen = InterviewQuestionGenerator(
        retrieval_service=retrieval_svc,
        rubric_resolver=AsyncMock(return_value="rub_01"),
    )
    req = QuestionGenerationRequest(
        interview_id="int_q_01",
        competency_id="comp_py",
        skill="python",
        difficulty="easy",
        domain="python",
        seniority="medium",
        round_number=1,
    )
    selected, rubric_id, diff, _ = asyncio.run(
        gen._select_candidate_with_fallback(
            req,
            canonical_domain="python",
            query_text="python dict",
            conn=MagicMock(),
            embedding_provider=None,
            embedding_quota_manager=None,
            precomputed_query_vector=[0.1, 0.2],
        )
    )
    assert selected is not None and selected.question_id == "q_good_01" and rubric_id == "rub_01" and diff == "easy"

    mcp_deps = SimpleNamespace(rubric_lookup=AsyncMock(return_value={"rubric_id": "rub_01"}))
    mcp_items = asyncio.run(
        _project_question_items(
            [bad_q, good_q], SearchQuestionsInput(competency_or_skill="python", limit=5), mcp_deps
        )
    )
    assert [item.question_id for item in mcp_items] == ["q_good_01"]
