"""Phase 11 Synthetic Sample PDF Demonstration Script."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
import sys
from uuid import uuid4

from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.schemas.interview import (  # noqa: E402
    AssessmentReportRecord,
    InterviewRecord,
    InterviewStatus,
    InterviewTurnRecord,
)
from app.services.pdf_report_service import PDFReportService  # noqa: E402

SAMPLE_PDF_PATH = ROOT_DIR / "data" / "reports" / "samples" / "interviewforge_sample_assessment.pdf"


def _build_synthetic_data() -> tuple[InterviewRecord, AssessmentReportRecord, list[InterviewTurnRecord]]:
    iid = "synthetic_sample_001"
    interview = InterviewRecord(
        interview_id=iid,
        thread_id=iid,
        job_description="Synthetic sample JD for Generative AI Developer.",
        target_role="Generative AI Developer (Synthetic Sample)",
        seniority="mid",
        interview_status=InterviewStatus.COMPLETED,
        planned_rounds=8,
        completed_scored_rounds=8,
    )
    report = AssessmentReportRecord(
        report_id=uuid4(),
        interview_id=iid,
        overall_score=80.0,
        competency_breakdown=[
            {"skill": "rag", "rounds_assessed": 4, "average_score": 82.5},
            {"skill": "python", "rounds_assessed": 4, "average_score": 77.5},
        ],
        strengths=[
            {"summary": "Clear vector indexing intuition"},
            {"summary": "Solid async Python fundamentals"},
        ],
        knowledge_gaps=[
            {"concept_name": "HNSW Tuning", "severity": "medium", "improvement_focus": "Review ef_search vs recall trade-offs."},
        ],
        recommended_resources=[
            {"title": "pgvector Documentation", "url": "https://github.com/pgvector/pgvector", "recommendation_reason": "Official index tuning reference."},
        ],
        completion_status="completed",
        structured_payload={"synthetic": True},
    )
    diffs = ("medium", "hard", "medium", "hard", "easy", "medium", "hard", "hard")
    turns = [
        InterviewTurnRecord(
            turn_id=uuid4(), interview_id=iid, question_id=f"q_syn_{i + 1}", submission_id=f"sub_syn_{i + 1}",
            round_number=i + 1, candidate_answer="Synthetic sample answer", answer_input_mode="text_to_text",
            difficulty=diffs[i], evaluation_score=80.0, adaptive_decision="continue",
            candidate_safe_explanation="Synthetic sample explanation.", consumed_scored_round=True,
        )
        for i in range(8)
    ]
    return interview, report, turns


async def generate_sample_pdf() -> dict[str, object]:
    """Render and verify the synthetic sample assessment PDF."""
    interview, report, turns = _build_synthetic_data()
    pdf_bytes = await PDFReportService().render_report_pdf(interview=interview, report=report, turns=turns)
    SAMPLE_PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_PDF_PATH.write_bytes(pdf_bytes)
    reader = PdfReader(BytesIO(pdf_bytes))
    extracted = "\n".join((p.extract_text() or "") for p in reader.pages)
    return {
        "sample_pdf_path": str(SAMPLE_PDF_PATH),
        "bytes": len(pdf_bytes),
        "page_count": len(reader.pages),
        "contains_overall_score": "80.0 / 100" in extracted,
        "contains_synthetic_label": "Synthetic Sample" in extracted,
    }


def main() -> int:
    info = asyncio.run(generate_sample_pdf())
    print(info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
