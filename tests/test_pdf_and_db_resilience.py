"""Phase 13B.5.4 Batch A — Three essential regression tests for PDF and DB pool resilience."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pypdf import PdfReader
import pytest

from app.ai.agents.checkpoint import PostgresCheckpointManager
from app.api.routes import interviews_router
from app.config import Settings
from app.database import connection as db_conn
from app.schemas.interview import (
    AssessmentReportRecord,
    InterviewRecord,
    InterviewStatus,
    InterviewTurnRecord,
)
from app.services.interview_access_service import InterviewAccessService
from app.services.pdf_report_service import PDFReportService


def _sample_records() -> tuple[InterviewRecord, AssessmentReportRecord, list[InterviewTurnRecord]]:
    now = datetime.now(timezone.utc)
    interview = InterviewRecord(
        interview_id="int_pdf_null_test",
        thread_id="int_pdf_null_test",
        job_description="Generative AI Developer",
        target_role="Generative AI Developer",
        seniority="mid",
        interview_status=InterviewStatus.COMPLETED,
        planned_rounds=8,
        completed_scored_rounds=8,
        created_at=now,
        updated_at=now,
    )
    report = AssessmentReportRecord(
        report_id=uuid4(),
        interview_id="int_pdf_null_test",
        overall_score=79.38,
        competency_breakdown=[
            {"competency_id": "comp_fastapi", "skill": "fastapi", "rounds_assessed": 2, "average_score": 100.0, "assessed": True},
            {"competency_id": "comp_python", "skill": "python", "rounds_assessed": 1, "average_score": 0.0, "assessed": True},
            {"competency_id": "comp_rag", "skill": "rag", "rounds_assessed": 0, "average_score": None, "assessed": False},
        ],
        strengths=[],
        knowledge_gaps=[{"concept_name": "Truthiness — depth", "severity": "high", "improvement_focus": "Clarify bool/int."}],
        recommended_resources=[{"title": "Python Docs", "url": "https://docs.python.org/3/", "recommendation_reason": "Core reference"}],
        completion_status="completed",
        structured_payload={},
        created_at=now,
    )
    turns = [
        InterviewTurnRecord(
            turn_id=uuid4(),
            interview_id="int_pdf_null_test",
            submission_id="sub_1",
            round_number=1,
            question_id="q_1",
            difficulty="medium",
            candidate_answer="Depends injects dependencies cleanly.",
            answer_input_mode="text_to_text",
            consumed_scored_round=True,
            adaptive_decision="adaptive_follow_up",
            candidate_safe_explanation="Good explanation.",
            created_at=now,
        )
    ]
    return interview, report, turns


def test_pdf_rendering_with_null_zero_and_empty_strengths() -> None:
    """Test 1: PDFReportService renders unassessed None as 'Not assessed', 0.0 as '0.0', and empty strengths."""
    interview, report, turns = _sample_records()
    svc = PDFReportService()
    try:
        pdf_bytes = asyncio.run(svc.render_report_pdf(interview=interview, report=report, turns=turns))
    finally:
        svc.close()

    assert pdf_bytes.startswith(b"%PDF-")
    extracted = "\n".join((page.extract_text() or "") for page in PdfReader(BytesIO(pdf_bytes)).pages)
    assert "79.4 / 100" in extracted
    assert "Not assessed" in extracted
    assert "0.0" in extracted
    assert "100.0" in extracted


def test_pdf_api_returns_valid_pdf_headers_and_candidate_safe_content() -> None:
    """Test 2: GET /interviews/{id}/report/pdf returns valid PDF bytes, headers, and candidate-safe text."""
    interview, report, turns = _sample_records()

    class _FakeRepos:
        interviews = SimpleNamespace(get_interview=lambda _iid: asyncio.sleep(0, result=interview))
        assessments = SimpleNamespace(get_assessment_report=lambda _iid: asyncio.sleep(0, result=report))
        turns = SimpleNamespace(get_conversation_history=lambda _iid: asyncio.sleep(0, result=turns))

    settings = Settings(_env_file=None, database_url="postgresql://user:pass@localhost:5432/db", gemini_api_key="test-key", interview_api_key="hm-key", interview_token_secret="tok-secret")
    app = FastAPI()
    app.include_router(interviews_router)
    app.state.persistence_repos = _FakeRepos()
    app.state.interview_access_service = InterviewAccessService(settings)
    pdf_svc = PDFReportService()
    app.state.pdf_report_service = pdf_svc
    token, _ = app.state.interview_access_service.issue_session_token(interview.interview_id)

    try:
        with TestClient(app) as client:
            res = client.get(f"/interviews/{interview.interview_id}/report/pdf", headers={"Authorization": f"Bearer {token}"})
        assert res.status_code == 200
        assert res.headers["content-type"] == "application/pdf"
        assert "InterviewForge_Assessment_int_pdf_null_test.pdf" in res.headers["content-disposition"]
        assert res.content.startswith(b"%PDF-")
        text = "\n".join((p.extract_text() or "") for p in PdfReader(BytesIO(res.content)).pages)
        assert "Not assessed" in text
        assert "reference_answer" not in text.lower()
    finally:
        pdf_svc.close()


def test_stale_pooled_connection_validation_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 3: Both DB and checkpoint pools configure check_connection and max_idle for stale connections."""
    captured: list[dict[str, Any]] = []

    class _FakePool:
        check_connection = object()

        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

        async def open(self, **_kw: Any) -> None:
            return None

        async def close(self, **_kw: Any) -> None:
            return None

    monkeypatch.setattr(db_conn, "AsyncConnectionPool", _FakePool)
    monkeypatch.setattr(db_conn, "_pool", None)
    monkeypatch.setattr(db_conn, "get_settings", lambda: Settings(_env_file=None, database_url="postgresql://user:pass@localhost:5432/db", gemini_api_key="test-key"))

    async def _run() -> None:
        await db_conn.init_db_pool()
        await db_conn.close_db_pool()
        mgr = PostgresCheckpointManager(conninfo="postgresql://user:pass@localhost:5432/db")
        import app.ai.agents.checkpoint as cp_mod
        monkeypatch.setattr(cp_mod, "AsyncConnectionPool", _FakePool)
        monkeypatch.setattr(cp_mod, "AsyncPostgresSaver", lambda conn: SimpleNamespace(conn=conn))
        await mgr.open()

    asyncio.run(_run())
    assert len(captured) == 2
    for kwargs in captured:
        assert kwargs["check"] is _FakePool.check_connection
        assert kwargs["max_idle"] == 180.0
