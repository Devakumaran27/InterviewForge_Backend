"""Phase 13B.5.3 — Three essential regression tests for adaptive decision explanation mapping."""

from __future__ import annotations

import json

from app.api.routes.interviews import _extract_explanation_text
from app.schemas.core_ai import DecisionExplanationResult
from tests.test_interview_api import _api_test_client


def test_extract_meaningful_adaptive_explanation() -> None:
    """Test 1: _extract_explanation_text returns the candidate-safe explanation instead of decision_type."""
    payload = {
        "decision_type": "adaptive_follow_up",
        "reason_code": "strong_performance_step_up",
        "explanation": "You demonstrated a strong understanding of the current topic, so the next question will be more advanced.",
        "previous_difficulty": "easy",
        "next_difficulty": "medium",
        "target_competency_id": "comp_python",
    }
    extracted = _extract_explanation_text(payload)
    assert extracted == "You demonstrated a strong understanding of the current topic, so the next question will be more advanced."
    assert extracted != "adaptive_follow_up"

    model = DecisionExplanationResult.model_validate(payload)
    assert _extract_explanation_text(model) == payload["explanation"]


def test_missing_or_malformed_explanation_fallback() -> None:
    """Test 2: Missing or malformed explanation values fall back safely without raising."""
    assert _extract_explanation_text(None) == ""
    assert _extract_explanation_text({}) == ""
    assert _extract_explanation_text({"explanation": 12345}) == ""
    assert _extract_explanation_text(12345) == ""
    assert _extract_explanation_text(["unexpected"]) == ""
    assert _extract_explanation_text({"decision_type": "adaptive_follow_up"}) == "adaptive_follow_up"


def test_answer_api_projects_meaningful_explanation_without_leakage() -> None:
    """Test 3: POST /answer returns meaningful adaptive explanation without rubric or reference leakage."""
    with _api_test_client() as client:
        c_res = client.post(
            "/interviews",
            headers={"X-API-Key": "hm-secret-key-test"},
            json={
                "job_description": "Looking for a Generative AI Developer with pgvector and Python experience.",
                "target_role": "Generative AI Engineer",
                "seniority": "mid",
                "planned_rounds": 8,
            },
        )
        assert c_res.status_code == 201
        iid, token = c_res.json()["interview_id"], c_res.json()["access_token"]
        hdr = {"Authorization": f"Bearer {token}"}

        s_res = client.post(f"/interviews/{iid}/start", headers=hdr)
        assert s_res.status_code == 200
        q = s_res.json()["current_question"]

        a_res = client.post(
            f"/interviews/{iid}/answer",
            headers=hdr,
            json={
                "question_id": q["question_id"],
                "submission_id": "sub_expl_01",
                "candidate_answer": "Strong technical explanation with clear trade-offs.",
                "input_mode": "text_to_text",
                "is_finalized": True,
                "was_manual_completion": False,
            },
        )
        assert a_res.status_code == 200
        body = a_res.json()
        assert body["adaptive_decision_explanation"]
        assert body["adaptive_decision_explanation"] != "adaptive_follow_up"
        assert body["candidate_safe_feedback"]
        assert body["candidate_safe_feedback"] != body["adaptive_decision_explanation"]
        serialized = json.dumps(body).lower()
        assert "rubric" not in serialized
        assert "reference_answer" not in serialized
        assert "reason_code" not in serialized
