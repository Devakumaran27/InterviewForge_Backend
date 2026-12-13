"""Phase 12 Offline End-to-End Backend Integration Demonstration."""

from __future__ import annotations

import asyncio
from io import BytesIO
import json
from pathlib import Path
import sys
from typing import Any

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.test_backend_integration import _build_test_app  # noqa: E402
from tests.test_persistent_memory import _MemoryRepoBundle  # noqa: E402


async def run_offline_demo() -> dict[str, Any]:
    """Run an offline mocked end-to-end backend interview with restart recovery."""
    saver = InMemorySaver()
    repos = _MemoryRepoBundle().as_persistence()
    app1, wf1, pdf1 = _build_test_app(saver=saver, repos=repos)
    try:
        with TestClient(app1, raise_server_exceptions=False) as c1:
            created = c1.post(
                "/interviews",
                headers={"X-API-Key": "hm-secret-key-test"},
                json={"job_description": "Looking for a Generative AI Developer with pgvector and Python experience.", "target_role": "Generative AI Developer", "seniority": "mid", "planned_rounds": 8, "idempotency_key": "demo_bi_001"},
            ).json()
            iid, hdr = created["interview_id"], {"Authorization": f"Bearer {created['access_token']}"}
            q = c1.post(f"/interviews/{iid}/start", headers=hdr).json()["current_question"]
            off = c1.post(f"/interviews/{iid}/answer", headers=hdr, json={"question_id": q["question_id"], "submission_id": "d_off", "candidate_answer": "Can you tell me today's cricket score?", "input_mode": "text_to_text", "is_finalized": True}).json()
            q = off["next_question"]
            for r in range(3):
                txt = "Strong technical explanation with clear trade-offs." if r % 2 == 0 else "Partial explanation of the core idea."
                res = c1.post(f"/interviews/{iid}/answer", headers=hdr, json={"question_id": q["question_id"], "submission_id": f"d_r_{r + 1}", "candidate_answer": txt, "input_mode": "text_to_text", "is_finalized": True}).json()
                q = res["next_question"]
    finally:
        await wf1.close()
        pdf1.close()

    app2, wf2, pdf2 = _build_test_app(saver=saver, repos=repos)
    try:
        with TestClient(app2, raise_server_exceptions=False) as c2:
            recovered = c2.get(f"/interviews/{iid}", headers=hdr).json()
            q = recovered["current_question"]
            for r in range(3, 8):
                txt = "Strong technical explanation with clear trade-offs." if r % 2 == 0 else "Partial explanation of the core idea."
                res = c2.post(f"/interviews/{iid}/answer", headers=hdr, json={"question_id": q["question_id"], "submission_id": f"d_r_{r + 1}", "candidate_answer": txt, "input_mode": "voice_to_text", "is_finalized": True}).json()
                q = res["next_question"]
            rep = c2.get(f"/interviews/{iid}/report", headers=hdr).json()
            pdf_res = c2.get(f"/interviews/{iid}/report/pdf", headers=hdr)
            pages = len(PdfReader(BytesIO(pdf_res.content)).pages)
            return {
                "execution_mode": "offline_mocked_backend_integration",
                "external_gemini_requests": 0,
                "database_writes": 0,
                "recovered_round": recovered["completed_scored_rounds"],
                "final_scored_rounds": rep["completed_scored_rounds"],
                "overall_score": rep["overall_score"],
                "pdf_bytes": len(pdf_res.content),
                "pdf_pages": pages,
            }
    finally:
        await wf2.close()
        pdf2.close()


def main() -> int:
    print(json.dumps(asyncio.run(run_offline_demo()), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
