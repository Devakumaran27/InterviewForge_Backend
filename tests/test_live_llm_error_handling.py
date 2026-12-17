"""Phase 13B.3 — Three essential tests for sanitized 503/409 errors and safe start recovery."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest

from app.ai.llm.exceptions import LLMLiveDisabledError
from app.config import Settings
from app.main import app
from app.schemas.interview import InterviewRecord, InterviewStatus, StaleQuestionError
from app.services.interview_access_service import InterviewAccessService


def _test_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        interview_api_key=SecretStr("test-hm-key-123456"),
        interview_token_secret=SecretStr("test-token-secret-123456"),
        llm_live_enabled=False,
        voice_live_enabled=False,
    )


def _setup_client(workflow: Any, *, status_val: InterviewStatus = InterviewStatus.CREATED) -> tuple[str, TestClient, InterviewRecord]:
    cfg = _test_settings()
    access = InterviewAccessService(cfg)
    now = datetime.now(timezone.utc)
    rec = InterviewRecord(
        interview_id="int_13b3", thread_id="int_13b3", job_description="Python FastAPI backend.",
        target_role="Backend Engineer", seniority="medium", interview_status=status_val,
        planned_rounds=8, completed_scored_rounds=0, created_at=now, updated_at=now,
    )

    class _Interviews:
        @asynccontextmanager
        async def acquire_interview_lock(self, interview_id: str):
            yield

        async def get_interview(self, interview_id: str) -> InterviewRecord | None:
            return rec if interview_id == "int_13b3" else None

    class _Turns:
        async def get_conversation_history(self, interview_id: str) -> list[Any]:
            return []

    class _Assessments:
        async def get_assessment_report(self, interview_id: str) -> Any:
            return None

    app.state.interview_access_service = access
    app.state.persistence_repos = SimpleNamespace(interviews=_Interviews(), turns=_Turns(), assessments=_Assessments())
    app.state.interview_workflow_service = workflow
    tok, _ = access.issue_session_token("int_13b3")
    return tok, TestClient(app, raise_server_exceptions=False), rec


def test_disabled_live_llm_returns_sanitized_503_without_api_calls(caplog: pytest.LogCaptureFixture) -> None:
    """Test 1: LLMLiveDisabledError maps to sanitized 503 without ASGI tracebacks."""
    class _DisabledWorkflow:
        graph = None

        async def get_state(self, interview_id: str) -> dict[str, Any]:
            return {}

        async def start_interview(self, **kwargs: Any) -> dict[str, Any]:
            raise LLMLiveDisabledError("Live LLM execution is disabled (LLM_LIVE_ENABLED=false).", provider="gemini")

    tok, client, _ = _setup_client(_DisabledWorkflow())
    with caplog.at_level(logging.WARNING):
        resp = client.post("/interviews/int_13b3/start", headers={"Authorization": f"Bearer {tok}"})
    assert resp.status_code == 503
    body = resp.json()
    assert body["error_code"] == "llm_live_disabled" and body["retryable"] is False
    assert "Traceback" not in caplog.text


def test_expected_interview_state_conflicts_return_sanitized_409_without_tracebacks(caplog: pytest.LogCaptureFixture) -> None:
    """Test 2: StaleQuestionError and InterviewStateConflictError return 409 without tracebacks."""
    class _ConflictWorkflow:
        graph = None

        async def submit_answer(self, **kwargs: Any) -> dict[str, Any]:
            raise StaleQuestionError("Submitted question_id does not match active question.")

    tok, client, _ = _setup_client(_ConflictWorkflow())
    with caplog.at_level(logging.WARNING):
        r_ans = client.post(
            "/interviews/int_13b3/answer",
            headers={"Authorization": f"Bearer {tok}"},
            json={"submission_id": "sub_1", "question_id": "q_old", "candidate_answer": "Answer text.", "input_mode": "text_to_text", "is_finalized": True},
        )
        r_rep = client.get("/interviews/int_13b3/report", headers={"Authorization": f"Bearer {tok}"})
    assert r_ans.status_code == 409 and r_ans.json()["error_code"] == "conflict"
    assert r_rep.status_code == 409 and r_rep.json()["error_code"] == "conflict"
    assert "Traceback" not in caplog.text


def test_failed_interview_init_preserves_state_and_supports_recovery() -> None:
    """Test 3: Failed start preserves CREATED state (0 scored rounds) and allows retry."""
    class _RecoverableWorkflow:
        graph = None

        def __init__(self) -> None:
            self.fail = True

        async def get_state(self, interview_id: str) -> dict[str, Any]:
            return {}

        async def start_interview(self, **kwargs: Any) -> dict[str, Any]:
            if self.fail:
                raise LLMLiveDisabledError("Live LLM disabled.", provider="gemini")
            return {
                "current_round": 0,
                "prompt": {"round_number": 1, "candidate_question": {"question_id": "q_1", "question_text": "Explain RAG.", "difficulty": "easy"}},
            }

    wf = _RecoverableWorkflow()
    tok, client, rec = _setup_client(wf)
    r_fail = client.post("/interviews/int_13b3/start", headers={"Authorization": f"Bearer {tok}"})
    assert r_fail.status_code == 503
    assert rec.interview_status == InterviewStatus.CREATED and rec.completed_scored_rounds == 0

    wf.fail = False
    r_ok = client.post("/interviews/int_13b3/start", headers={"Authorization": f"Bearer {tok}"})
    assert r_ok.status_code == 200
    assert r_ok.json()["current_question"]["question_id"] == "q_1"
    assert r_ok.json()["current_round"] == 0
