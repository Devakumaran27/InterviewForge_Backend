"""Phase 12 Backend Integration Tests (3 essential test cases)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
import json
import os
import sys
from typing import Any
from uuid import uuid4

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
import httpx
from langgraph.checkpoint.memory import InMemorySaver
from pypdf import PdfReader

from app.ai.agents.checkpoint import PostgresCheckpointManager
from app.ai.agents.mcp_client import MCPToolInvocationError
from app.ai.llm.exceptions import LLMTimeoutError, LLMTransientError
from app.api.routes import interviews_router
from app.config import Settings
from app.database.connection import close_db_pool, init_db_pool
from app.main import (
    database_health_check,
    health_check,
    root,
    unhandled_exception_handler,
    validation_exception_handler,
)
from app.services.interview_access_service import InterviewAccessService
from app.services.interview_recovery_service import PersistenceRepositories
from app.services.interview_workflow_service import InterviewWorkflowService
from app.services.pdf_report_service import PDFReportService
from scripts.demo_interview_workflow import _DemoLangGraphLLM, build_offline_workflow_service
from tests.test_persistent_memory import _FailingLLM, _MemoryRepoBundle, _cleanup_pg_ids

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def _integration_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="offline-test-key",
        llm_provider="mock",
        llm_model="mock-offline-v1",
        llm_live_enabled=False,
        interview_api_key="hm-secret-key-test",
        interview_token_secret="token-hmac-secret-test",
    )


def _build_test_app(
    *,
    saver: Any,
    repos: PersistenceRepositories,
    llm: Any | None = None,
    pdf_svc: PDFReportService | None = None,
) -> tuple[FastAPI, InterviewWorkflowService, PDFReportService]:
    app = FastAPI(title="InterviewForge AI Integration Test")
    app.include_router(interviews_router)
    app.get("/")(root)
    app.get("/health")(health_check)
    app.get("/health/db")(database_health_check)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    base = build_offline_workflow_service(llm_provider=llm or _DemoLangGraphLLM())
    wf_svc = InterviewWorkflowService(
        base._deps, checkpointer=saver, persistence=repos, require_persistent_checkpointer=True
    )
    active_pdf = pdf_svc or PDFReportService()
    app.state.persistence_repos = repos
    app.state.interview_access_service = InterviewAccessService(_integration_settings())
    app.state.interview_workflow_service = wf_svc
    app.state.pdf_report_service = active_pdf
    return app, wf_svc, active_pdf


@asynccontextmanager
async def _backend_client(llm: Any | None = None, pdf_svc: PDFReportService | None = None) -> Any:
    use_pg = os.getenv("INTERVIEWFORGE_RUN_BACKEND_PG_INTEGRATION") == "1"
    created_ids: list[str] = []
    mgr = PostgresCheckpointManager() if use_pg else None
    if use_pg:
        await init_db_pool()
        assert mgr is not None
        saver = await mgr.open()
        repos = PersistenceRepositories.default()
    else:
        saver = InMemorySaver()
        repos = _MemoryRepoBundle().as_persistence()
    app, wf_svc, active_pdf = _build_test_app(saver=saver, repos=repos, llm=llm, pdf_svc=pdf_svc)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://testserver",
        ) as client:
            yield client, wf_svc, repos, saver, use_pg, created_ids
    finally:
        await wf_svc.close()
        active_pdf.close()
        if mgr is not None:
            await mgr.close()
            await _cleanup_pg_ids(created_ids)
            await close_db_pool()


def test_complete_backend_interview_lifecycle() -> None:
    async def _run() -> None:
        async with _backend_client() as (client, wf_svc, _, _, _, created_ids):
            assert (await client.get("/")).status_code == 200
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/docs")).status_code == 200
            paths = (await client.get("/openapi.json")).json()["paths"]
            assert len([p for p in paths if p.startswith("/interviews")]) == 6

            called_tools: list[str] = []
            orig_invoke = wf_svc._deps.mcp_gateway._invoke

            async def _spy_invoke(name: str, req: Any, resp: Any) -> Any:
                called_tools.append(name)
                return await orig_invoke(name, req, resp)

            wf_svc._deps.mcp_gateway._invoke = _spy_invoke  # type: ignore[method-assign]
            idem = f"test_bi_life_{uuid4().hex[:8]}"
            c = (await client.post("/interviews", headers={"X-API-Key": "hm-secret-key-test"}, json={"job_description": "Looking for a Generative AI Developer with pgvector and Python experience.", "target_role": "Generative AI Developer", "seniority": "mid", "planned_rounds": 8, "idempotency_key": idem})).json()
            created_ids.append(c["interview_id"])
            hdr = {"Authorization": f"Bearer {c['access_token']}"}
            q = (await client.post(f"/interviews/{c['interview_id']}/start", headers=hdr)).json()["current_question"]

            off = (await client.post(f"/interviews/{c['interview_id']}/answer", headers=hdr, json={"question_id": q["question_id"], "submission_id": "bi_off", "candidate_answer": "Can you tell me today's cricket score?", "input_mode": "text_to_text", "is_finalized": True})).json()
            assert off["consumed_scored_round"] is False and off["completed_scored_rounds"] == 0
            q = off["next_question"]

            answers = [
                ("Strong technical explanation with clear trade-offs.", "text_to_text", False),
                ("Partial explanation of the core idea.", "voice_to_text", True),
                ("I don't know.", "voice_to_voice", True),
                ("Strong technical explanation with clear trade-offs.", "text_to_text", False),
                ("Weak generic mention.", "voice_to_text", False),
                ("Partial explanation of the core idea.", "voice_to_voice", True),
                ("Strong technical explanation with clear trade-offs.", "text_to_text", False),
                ("Strong technical explanation with clear trade-offs.", "voice_to_text", True),
            ]
            for idx, (txt, mode, manual) in enumerate(answers):
                res = (await client.post(f"/interviews/{c['interview_id']}/answer", headers=hdr, json={"question_id": q["question_id"], "submission_id": f"bi_r_{idx + 1}", "candidate_answer": txt, "input_mode": mode, "is_finalized": True, "was_manual_completion": manual})).json()
                assert res["consumed_scored_round"] is True
                q = res["next_question"]
            assert res["is_completed"] is True and res["completed_scored_rounds"] == 8
            assert {"search_questions", "get_rubric", "calculate_score", "check_duplicate_question", "analyze_skill_gap", "recommend_resources"}.issubset(set(called_tools))

            rep = (await client.get(f"/interviews/{c['interview_id']}/report", headers=hdr)).json()
            pdf_res = await client.get(f"/interviews/{c['interview_id']}/report/pdf", headers=hdr)
            assert pdf_res.status_code == 200 and "REF_" not in json.dumps(rep)
            pdf_text = "\n".join((p.extract_text() or "") for p in PdfReader(BytesIO(pdf_res.content)).pages)
            assert f"{rep['overall_score']:.1f} / 100" in pdf_text

    asyncio.run(_run())


async def _finish_recovered_rounds(c_rec: httpx.AsyncClient, iid: str, hdr: dict[str, str], st: dict[str, Any]) -> None:
    q = st["current_question"]
    start_r = int(st["completed_scored_rounds"])
    for r in range(start_r, 8):
        txt = "Strong technical explanation with clear trade-offs." if r % 2 == 0 else "Partial explanation of the core idea."
        res = (await c_rec.post(f"/interviews/{iid}/answer", headers=hdr, json={"question_id": q["question_id"], "submission_id": f"sub_rec_{r + 1}", "candidate_answer": txt, "input_mode": "text_to_text", "is_finalized": True})).json()
        q = res["next_question"]
    assert res["is_completed"] is True and res["completed_scored_rounds"] == 8
    assert (await c_rec.get(f"/interviews/{iid}/report/pdf", headers=hdr)).status_code == 200


def test_persistence_concurrency_and_authorization() -> None:
    async def _run() -> None:
        async with _backend_client() as (client, _, repos, saver, use_pg, created_ids):
            hm, idem = {"X-API-Key": "hm-secret-key-test"}, f"bi_idem_{uuid4().hex[:8]}"
            jd = "Looking for a Generative AI Developer with pgvector and Python experience."
            c_pair = await asyncio.gather(
                client.post("/interviews", headers=hm, json={"job_description": jd, "idempotency_key": idem}),
                client.post("/interviews", headers=hm, json={"job_description": jd, "idempotency_key": idem}),
            )
            c1, c1_dup = c_pair[0].json(), c_pair[1].json()
            created_ids.append(c1["interview_id"])
            assert c1["interview_id"] == c1_dup["interview_id"]
            assert (await client.post("/interviews", headers=hm, json={"job_description": "Different JD for pgvector and Python.", "idempotency_key": idem})).status_code == 409

            c2 = (await client.post("/interviews", headers=hm, json={"job_description": jd})).json()
            created_ids.append(c2["interview_id"])
            iid, tok1, tok2 = c1["interview_id"], c1["access_token"], c2["access_token"]
            hdr1 = {"Authorization": f"Bearer {tok1}"}
            assert (await client.post("/interviews", headers={"X-API-Key": tok1}, json={"job_description": jd})).status_code == 401
            assert (await client.post(f"/interviews/{iid}/start", headers={"Authorization": f"Bearer {tok2}"})).status_code == 403

            s_pair = await asyncio.gather(
                client.post(f"/interviews/{iid}/start", headers=hdr1),
                client.post(f"/interviews/{iid}/start", headers=hdr1),
            )
            q1 = s_pair[0].json()["current_question"]
            assert q1["question_id"] == s_pair[1].json()["current_question"]["question_id"]

            assert (await client.post(f"/interviews/{iid}/answer", headers=hdr1, json={"question_id": q1["question_id"], "submission_id": "sub_p", "candidate_answer": "partial", "input_mode": "voice_to_text", "is_finalized": False})).status_code == 422
            a1_body = {"question_id": q1["question_id"], "submission_id": "sub_1", "candidate_answer": "Strong technical explanation with clear trade-offs.", "input_mode": "text_to_text", "is_finalized": True}
            r1 = await client.post(f"/interviews/{iid}/answer", headers=hdr1, json=a1_body)
            r1_dup = await client.post(f"/interviews/{iid}/answer", headers=hdr1, json=a1_body)
            assert r1.status_code == 200 and r1.json() == r1_dup.json()
            assert (await client.post(f"/interviews/{iid}/answer", headers=hdr1, json={**a1_body, "candidate_answer": "Conflicting text"})).status_code == 409
            assert (await client.post(f"/interviews/{iid}/answer", headers=hdr1, json={**a1_body, "submission_id": "sub_stale"})).status_code == 409
            q2 = r1.json()["next_question"]
            c_ans = await asyncio.gather(
                client.post(f"/interviews/{iid}/answer", headers=hdr1, json={"question_id": q2["question_id"], "submission_id": "sub_ca", "candidate_answer": "Partial explanation of the core idea.", "input_mode": "text_to_text", "is_finalized": True}),
                client.post(f"/interviews/{iid}/answer", headers=hdr1, json={"question_id": q2["question_id"], "submission_id": "sub_cb", "candidate_answer": "Partial explanation of the core idea.", "input_mode": "text_to_text", "is_finalized": True}),
            )
            assert sorted(r.status_code for r in c_ans) == [200, 409]

            mgr2 = PostgresCheckpointManager() if use_pg else None
            saver2 = await mgr2.open() if mgr2 is not None else saver
            try:
                app2, wf2, pdf2 = _build_test_app(saver=saver2, repos=repos)
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app2, raise_app_exceptions=False),
                    base_url="http://testserver",
                ) as c_rec:
                    st = (await c_rec.get(f"/interviews/{iid}", headers=hdr1)).json()
                    assert st["completed_scored_rounds"] == 2
                    await _finish_recovered_rounds(c_rec, iid, hdr1, st)
                await wf2.close()
                pdf2.close()
            finally:
                if mgr2 is not None:
                    await mgr2.close()

    asyncio.run(_run())


def test_dependency_failure_and_safe_recovery() -> None:
    async def _run() -> None:
        llm = _FailingLLM()
        async with _backend_client(llm=llm) as (client, wf_svc, _, _, _, created_ids):
            c = (await client.post("/interviews", headers={"X-API-Key": "hm-secret-key-test"}, json={"job_description": "Looking for a Generative AI Developer with pgvector and Python experience."})).json()
            created_ids.append(c["interview_id"])
            iid, hdr = c["interview_id"], {"Authorization": f"Bearer {c['access_token']}"}
            q1 = (await client.post(f"/interviews/{iid}/start", headers=hdr)).json()["current_question"]

            llm.fail_left = 5
            r503 = await client.post(f"/interviews/{iid}/answer", headers=hdr, json={"question_id": q1["question_id"], "submission_id": "sub_503", "candidate_answer": "Strong technical explanation with clear trade-offs.", "input_mode": "text_to_text", "is_finalized": True})
            assert r503.status_code == 503 and r503.json()["retryable"] is True
            assert "hm-secret-key-test" not in r503.text and "Traceback" not in r503.text
            assert (await client.get(f"/interviews/{iid}", headers=hdr)).json()["completed_scored_rounds"] == 0

            llm.fail_left = 0
            r_ok = await client.post(f"/interviews/{iid}/answer", headers=hdr, json={"question_id": q1["question_id"], "submission_id": "sub_503", "candidate_answer": "Strong technical explanation with clear trade-offs.", "input_mode": "text_to_text", "is_finalized": True})
            assert r_ok.status_code == 200 and r_ok.json()["completed_scored_rounds"] == 1
            q2 = r_ok.json()["next_question"]

            async def _timeout_gen(_req: Any) -> Any:
                raise LLMTimeoutError("Timed out")

            orig_gen = llm.generate_structured
            llm.generate_structured = _timeout_gen  # type: ignore[method-assign]
            r504 = await client.post(f"/interviews/{iid}/answer", headers=hdr, json={"question_id": q2["question_id"], "submission_id": "sub_504", "candidate_answer": "Strong technical explanation with clear trade-offs.", "input_mode": "text_to_text", "is_finalized": True})
            assert r504.status_code == 504 and r504.json()["retryable"] is True
            llm.generate_structured = orig_gen  # type: ignore[method-assign]

            orig_calc = wf_svc._deps.mcp_gateway.calculate_score

            async def _fail_mcp(_req: Any) -> Any:
                raise MCPToolInvocationError("MCP failure")

            wf_svc._deps.mcp_gateway.calculate_score = _fail_mcp  # type: ignore[method-assign]
            r_mcp = await client.post(f"/interviews/{iid}/answer", headers=hdr, json={"question_id": q2["question_id"], "submission_id": "sub_mcp", "candidate_answer": "Strong technical explanation with clear trade-offs.", "input_mode": "text_to_text", "is_finalized": True})
            assert r_mcp.status_code == 503
            wf_svc._deps.mcp_gateway.calculate_score = orig_calc  # type: ignore[method-assign]
            assert (await client.get(f"/interviews/{iid}", headers=hdr)).json()["completed_scored_rounds"] == 1

    asyncio.run(_run())
