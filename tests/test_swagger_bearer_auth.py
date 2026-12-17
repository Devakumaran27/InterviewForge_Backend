"""Phase 13B.2.1 — Three essential regression tests for Swagger HTTPBearer auth."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest

from app.config import Settings
from app.main import app
from app.schemas.interview import InterviewRecord, InterviewStatus
from app.services.interview_access_service import InterviewAccessService


def _auth_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        interview_api_key=SecretStr("test-hm-key-123456"),
        interview_token_secret=SecretStr("test-token-secret-123456"),
    )


def _configure_mock_app(cfg: Settings) -> tuple[InterviewAccessService, TestClient]:
    access = InterviewAccessService(cfg)
    now = datetime.now(timezone.utc)
    rec = InterviewRecord(
        interview_id="int_sw_1",
        thread_id="int_sw_1",
        job_description="Python FastAPI backend.",
        target_role="Backend Engineer",
        seniority="medium",
        interview_status=InterviewStatus.CREATED,
        planned_rounds=8,
        completed_scored_rounds=0,
        created_at=now,
        updated_at=now,
    )

    class _MockInterviews:
        async def get_interview(self, interview_id: str) -> InterviewRecord | None:
            return rec if interview_id == "int_sw_1" else None

        async def create_interview(self, record: InterviewRecord) -> InterviewRecord:
            return record

        async def get_by_idempotency_key(self, key: str) -> InterviewRecord | None:
            return None

    class _MockTurns:
        async def get_conversation_history(self, interview_id: str) -> list[Any]:
            return []

    class _MockAssessments:
        async def get_assessment_report(self, interview_id: str) -> Any:
            return None

    class _MockWorkflow:
        async def get_state(self, interview_id: str) -> dict[str, Any]:
            return {"current_question": None, "current_round": 0, "is_completed": False}

    app.state.interview_access_service = access
    app.state.persistence_repos = SimpleNamespace(
        interviews=_MockInterviews(), turns=_MockTurns(), assessments=_MockAssessments()
    )
    app.state.interview_workflow_service = _MockWorkflow()
    return access, TestClient(app, raise_server_exceptions=False)


def test_valid_bearer_authentication_succeeds() -> None:
    """Test 1: Valid X-API-Key creation and HTTPBearer candidate access succeed."""
    cfg = _auth_settings()
    access, client = _configure_mock_app(cfg)
    token, _ = access.issue_session_token("int_sw_1")
    resp = client.get("/interviews/int_sw_1", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert resp.json()["interview_id"] == "int_sw_1"


def test_missing_invalid_expired_and_cross_interview_tokens_rejected(caplog: pytest.LogCaptureFixture) -> None:
    """Test 2: Missing, invalid, expired, and cross-interview tokens fail cleanly without tracebacks."""
    cfg = _auth_settings()
    access, client = _configure_mock_app(cfg)
    expired_cfg = SimpleNamespace(
        interview_token_ttl_seconds=-10,
        interview_token_secret=cfg.interview_token_secret,
        interview_api_key=cfg.interview_api_key,
    )
    expired_tok, _ = InterviewAccessService(expired_cfg).issue_session_token("int_sw_1")
    other_tok, _ = access.issue_session_token("int_other")

    with caplog.at_level(logging.WARNING):
        r_missing = client.get("/interviews/int_sw_1")
        r_bad = client.get("/interviews/int_sw_1", headers={"Authorization": "Bearer invalid.token.sig"})
        r_exp = client.get("/interviews/int_sw_1", headers={"Authorization": f"Bearer {expired_tok}"})
        r_cross = client.get("/interviews/int_sw_1", headers={"Authorization": f"Bearer {other_tok}"})

    assert r_missing.status_code == 401 and r_missing.json()["error_code"] == "unauthorized"
    assert r_bad.status_code == 401 and r_bad.json()["error_code"] == "unauthorized"
    assert r_exp.status_code == 401 and r_exp.json()["error_code"] == "unauthorized"
    assert r_cross.status_code == 403 and r_cross.json()["error_code"] == "forbidden"
    assert "Traceback" not in caplog.text


def test_openapi_declares_http_bearer_on_all_candidate_endpoints() -> None:
    """Test 3: OpenAPI declares CandidateBearerAuth HTTPBearer on all 5 candidate endpoints."""
    _, client = _configure_mock_app(_auth_settings())
    schema = client.get("/openapi.json").json()
    schemes = schema["components"]["securitySchemes"]
    assert "CandidateBearerAuth" in schemes
    assert schemes["CandidateBearerAuth"]["type"] == "http"
    assert schemes["CandidateBearerAuth"]["scheme"] == "bearer"

    protected = (
        ("/interviews/{interview_id}/start", "post"),
        ("/interviews/{interview_id}/answer", "post"),
        ("/interviews/{interview_id}", "get"),
        ("/interviews/{interview_id}/report", "get"),
        ("/interviews/{interview_id}/report/pdf", "get"),
    )
    for path, method in protected:
        op = schema["paths"][path][method]
        assert {"CandidateBearerAuth": []} in op.get("security", [])
        param_names = {p["name"].lower() for p in op.get("parameters", [])}
        assert "authorization" not in param_names
