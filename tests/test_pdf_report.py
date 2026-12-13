"""Phase 11 PDF Assessment Report tests (3 essential test cases)."""

from __future__ import annotations

import asyncio
from io import BytesIO
from typing import Any
from uuid import uuid4

from pypdf import PdfReader

from app.schemas.interview import (
    AssessmentReportRecord,
    InterviewRecord,
    InterviewStatus,
    InterviewTurnRecord,
)
from app.services.pdf_report_service import PDFRenderError, PDFReportService
from tests.test_interview_api import _api_test_client


def _complete_interview(client: Any) -> tuple[str, str]:
    hm = {"X-API-Key": "hm-secret-key-test"}
    c = client.post(
        "/interviews",
        headers=hm,
        json={
            "job_description": "Looking for a Generative AI Developer with pgvector and Python experience.",
            "target_role": "Generative AI Developer",
            "seniority": "mid",
            "planned_rounds": 8,
        },
    ).json()
    iid, hdr = c["interview_id"], {"Authorization": f"Bearer {c['access_token']}"}
    q = client.post(f"/interviews/{iid}/start", headers=hdr).json()["current_question"]
    for r in range(8):
        txt = "Strong technical explanation with clear trade-offs." if r % 2 == 0 else "Partial explanation of the core idea."
        res = client.post(
            f"/interviews/{iid}/answer",
            headers=hdr,
            json={"question_id": q["question_id"], "submission_id": f"pdf_sub_{r + 1}", "candidate_answer": txt, "input_mode": "text_to_text", "is_finalized": True},
        ).json()
        q = res["next_question"]
    return iid, c["access_token"]


def test_pdf_download_structure_and_scores() -> None:
    with _api_test_client() as client:
        paths = client.get("/openapi.json").json()["paths"]
        assert "/interviews/{interview_id}/report/pdf" in paths
        iid, token = _complete_interview(client)
        hdr = {"Authorization": f"Bearer {token}"}
        rep = client.get(f"/interviews/{iid}/report", headers=hdr).json()
        pdf_res = client.get(f"/interviews/{iid}/report/pdf", headers=hdr)
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"].startswith("application/pdf")
        assert f"InterviewForge_Assessment_{iid}.pdf" in pdf_res.headers["content-disposition"]
        assert pdf_res.headers["cache-control"] == "no-store"
        assert pdf_res.content.startswith(b"%PDF-")

        reader = PdfReader(BytesIO(pdf_res.content))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        assert "InterviewForge AI" in text
        assert "Generative AI Developer" in text
        assert f"{rep['overall_score']:.1f} / 100" in text
        assert "8 / 8" in text
        assert "Assessment Disclaimer" in text
        assert "Page 1" in text


def test_pdf_auth_incomplete_and_security() -> None:
    with _api_test_client() as client:
        hm = {"X-API-Key": "hm-secret-key-test"}
        c1 = client.post("/interviews", headers=hm, json={"job_description": "Looking for a Generative AI Developer with pgvector and Python experience."}).json()
        c2 = client.post("/interviews", headers=hm, json={"job_description": "Looking for a Generative AI Developer with pgvector and Python experience."}).json()
        iid1, tok1, tok2 = c1["interview_id"], c1["access_token"], c2["access_token"]

        assert client.get(f"/interviews/{iid1}/report/pdf").status_code == 401
        assert client.get(f"/interviews/{iid1}/report/pdf", headers={"Authorization": f"Bearer {tok2}"}).status_code == 403
        assert client.get(f"/interviews/{iid1}/report/pdf", headers={"Authorization": f"Bearer {tok1}"}).status_code == 409

    rec = InterviewRecord(
        interview_id="int_sec_1", thread_id="int_sec_1",
        job_description="Generative AI Developer", target_role="<script>alert(1)</script> & Role",
        seniority="senior", interview_status=InterviewStatus.COMPLETED, planned_rounds=8, completed_scored_rounds=8,
    )
    rep = AssessmentReportRecord(
        report_id=uuid4(), interview_id="int_sec_1", overall_score=77.5,
        competency_breakdown=[{"skill": "rag", "rounds_assessed": 4, "average_score": 80.0}],
        strengths=[{"summary": "<b onmouseover=evil()>Clear</b>"}],
        knowledge_gaps=[{"concept_name": "HNSW", "severity": "medium", "improvement_focus": "Review <unsafe> & tuning"}],
        recommended_resources=[
            {"title": "Bad JS", "url": "javascript:alert(1)", "recommendation_reason": "blocked"},
            {"title": "Localhost", "url": "http://127.0.0.1/internal", "recommendation_reason": "blocked"},
            {"title": "pgvector", "url": "https://github.com/pgvector/pgvector", "recommendation_reason": "safe"},
        ],
        completion_status="completed", structured_payload={},
    )
    pdf_bytes = asyncio.run(PDFReportService().render_report_pdf(interview=rec, report=rep, turns=[]))
    text = "\n".join((p.extract_text() or "") for p in PdfReader(BytesIO(pdf_bytes)).pages)
    assert "<script>alert(1)</script>" in text
    assert "javascript:alert(1)" not in text and "127.0.0.1" not in text
    assert "https://github.com/pgvector/pgvector" in text
    assert "REF_" not in text


def test_pdf_render_failure_multipage_unicode_and_empty_fields() -> None:
    class _BrokenPDF(PDFReportService):
        def _render_sync(self, interview: Any, report: Any, turns: Any) -> bytes:
            raise RuntimeError("simulated reportlab failure")

    with _api_test_client() as client:
        iid, token = _complete_interview(client)
        broken = _BrokenPDF()
        client.app.state.pdf_report_service = broken
        fail_res = client.get(f"/interviews/{iid}/report/pdf", headers={"Authorization": f"Bearer {token}"})
        assert fail_res.status_code == 500 and fail_res.json()["error_code"] == "pdf_render_error"
        assert fail_res.json()["retryable"] is False
        broken.close()

    rec = InterviewRecord(
        interview_id="int_uni_1", thread_id="int_uni_1",
        job_description="Generative AI Developer", target_role="Engineer — José",
        seniority="mid", interview_status=InterviewStatus.COMPLETED, planned_rounds=8, completed_scored_rounds=8,
    )
    empty_rep = AssessmentReportRecord(
        report_id=uuid4(), interview_id="int_uni_1", overall_score=80.0,
        competency_breakdown=[], strengths=[], knowledge_gaps=[], recommended_resources=[],
        completion_status="completed", structured_payload={},
    )
    svc_uni = PDFReportService(max_concurrency=1, timeout_seconds=15.0)
    empty_pdf = asyncio.run(svc_uni.render_report_pdf(interview=rec, report=empty_rep, turns=[]))
    assert "No competency scores recorded." in (PdfReader(BytesIO(empty_pdf)).pages[0].extract_text() or "")
    svc_uni.close()

    many_gaps = [{"concept_name": f"Concept {i}", "severity": "medium", "improvement_focus": "Practice architectural trade-offs and indexing."} for i in range(45)]
    multi_rep = empty_rep.model_copy(update={"knowledge_gaps": many_gaps})
    turns = [
        InterviewTurnRecord(
            turn_id=uuid4(), interview_id="int_uni_1", question_id=f"q_{i}", submission_id=f"s_{i}",
            round_number=i + 1, candidate_answer="ans", answer_input_mode="text_to_text",
            difficulty="medium", evaluation_score=80.0, adaptive_decision="continue",
            candidate_safe_explanation="ok", consumed_scored_round=True,
        )
        for i in range(8)
    ]
    multi_pdf = asyncio.run(PDFReportService().render_report_pdf(interview=rec, report=multi_rep, turns=turns))
    reader = PdfReader(BytesIO(multi_pdf))
    assert len(reader.pages) >= 2
    assert "Page 2" in (reader.pages[1].extract_text() or "")
