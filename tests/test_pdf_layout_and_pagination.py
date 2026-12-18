"""Phase 13B.5.5 — Three essential regression tests for PDF layout, wrapping, and pagination."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.api.routes import interviews_router
from app.config import Settings
from app.schemas.interview import (
    AssessmentReportRecord,
    InterviewRecord,
    InterviewStatus,
    InterviewTurnRecord,
)
from app.services.interview_access_service import InterviewAccessService
from app.services.pdf_report_service import PDFReportService


def _build_realistic_bundle(round_count: int = 8) -> tuple[InterviewRecord, AssessmentReportRecord, list[InterviewTurnRecord]]:
    now = datetime.now(timezone.utc)
    interview = InterviewRecord(
        interview_id="int_layout_test",
        thread_id="int_layout_test",
        job_description="Generative AI Developer",
        target_role="Generative AI Developer",
        seniority="mid",
        interview_status=InterviewStatus.COMPLETED,
        planned_rounds=8,
        completed_scored_rounds=8,
        created_at=now,
        updated_at=now,
    )
    comps = [
        {"competency_id": "comp_python", "skill": "python", "rounds_assessed": 3, "average_score": 51.67, "assessed": True},
        {"competency_id": "comp_fastapi", "skill": "fastapi", "rounds_assessed": 2, "average_score": 100.0, "assessed": True},
        {"competency_id": "comp_embeddings", "skill": "embeddings", "rounds_assessed": 2, "average_score": 90.0, "assessed": True},
        {"competency_id": "comp_langchain", "skill": "langchain", "rounds_assessed": 1, "average_score": 100.0, "assessed": True},
    ] + [
        {"competency_id": f"comp_{s}", "skill": s, "rounds_assessed": 0, "average_score": None, "assessed": False}
        for s in ("rag", "langgraph", "mcp", "rest_apis", "sql", "prompt_engineering")
    ]
    gaps = [{"concept_name": f"Concept {i}", "severity": "high", "improvement_focus": f"Practice concept {i}."} for i in range(1, 7)]
    recs = [{"title": f"Python Doc {i}", "url": f"https://docs.python.org/3/{i}", "recommendation_reason": "Core docs"} for i in range(1, 4)]
    report = AssessmentReportRecord(
        report_id=uuid4(),
        interview_id="int_layout_test",
        overall_score=79.38,
        competency_breakdown=comps,
        strengths=[],
        knowledge_gaps=gaps,
        recommended_resources=recs,
        completion_status="completed",
        structured_payload={},
        created_at=now,
    )
    diffs = ("easy", "medium", "hard")
    turns = [
        InterviewTurnRecord(
            turn_id=uuid4(),
            interview_id="int_layout_test",
            submission_id=f"sub_{i}",
            round_number=i,
            question_id=f"q_{i}",
            difficulty=diffs[i % 3],
            candidate_answer="Detailed answer.",
            answer_input_mode="text_to_text",
            consumed_scored_round=True,
            adaptive_decision="adaptive_follow_up",
            candidate_safe_explanation="Good.",
            created_at=now,
        )
        for i in range(1, round_count + 1)
    ]
    return interview, report, turns


def test_long_difficulty_path_wraps_without_overlapping_generated_at() -> None:
    """Test 1: Long difficulty paths wrap cleanly on their own row separate from Generated At."""
    interview, report, turns = _build_realistic_bundle(round_count=16)
    svc = PDFReportService()
    try:
        pdf_bytes = asyncio.run(svc.render_report_pdf(interview=interview, report=report, turns=turns))
    finally:
        svc.close()

    assert pdf_bytes.startswith(b"%PDF-")
    text = "\n".join((p.extract_text() or "") for p in PdfReader(BytesIO(pdf_bytes)).pages)
    gen_lines = [ln for ln in text.splitlines() if "Generated At" in ln]
    assert len(gen_lines) == 1
    assert "->" not in gen_lines[0]
    assert "Difficulty Path" in text


def test_pdf_pagination_and_unassessed_competency_formatting() -> None:
    """Test 2: Realistic 10-competency report avoids a disclaimer-only page and shows 0 / Not assessed."""
    interview, report, turns = _build_realistic_bundle(round_count=8)
    svc = PDFReportService()
    try:
        pdf_bytes = asyncio.run(svc.render_report_pdf(interview=interview, report=report, turns=turns))
    finally:
        svc.close()

    reader = PdfReader(BytesIO(pdf_bytes))
    assert len(reader.pages) == 1
    page_text = reader.pages[0].extract_text() or ""
    assert "Assessment Disclaimer:" in page_text
    assert "rag 0 Not assessed" in page_text


def test_pdf_api_integration_and_score_consistency() -> None:
    """Test 3: GET /interviews/{id}/report/pdf returns 200 PDF with consistent 79.4 / 100 and Not assessed."""
    interview, report, turns = _build_realistic_bundle(round_count=8)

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
        text = "\n".join((p.extract_text() or "") for p in PdfReader(BytesIO(res.content)).pages)
        assert "79.4 / 100" in text
        assert "Not assessed" in text
        assert "reference_answer" not in text.lower()
    finally:
        pdf_svc.close()
