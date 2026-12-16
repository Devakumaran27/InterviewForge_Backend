"""Phase 13 n8n Cloud Workflow Contract and Restricted Gateway Tests (3 essential tests)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
import httpx
from langgraph.checkpoint.memory import InMemorySaver

from app.api.tunnel_gateway import create_restricted_n8n_gateway
from app.schemas.interview_api import CreateInterviewRequest
from tests.test_backend_integration import _build_test_app
from tests.test_persistent_memory import _MemoryRepoBundle

SETUP_PATH = Path("n8n/workflows/interview_setup.json")
ERROR_PATH = Path("n8n/workflows/error_handler.json")


def _load_workflow(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


async def _run_setup_loop(
    client: httpx.AsyncClient,
    request_body: dict[str, Any],
    *,
    headers: dict[str, str],
    max_retries: int = 2,
) -> tuple[dict[str, Any], int]:
    """Simulate n8n execution-local $runIndex across HTTP Request loop iterations."""
    run_index = 0
    while True:
        resp = await client.post("/interviews", headers=headers, json=request_body)
        curr_body = resp.json() if resp.content else {}
        retry_count = run_index
        sc = resp.status_code
        if sc in (200, 201) and curr_body.get("interview_id") and curr_body.get("access_token"):
            return {"outcome": "success", "interview_id": curr_body["interview_id"]}, run_index + 1
        if sc in (400, 401, 403, 404, 409, 422):
            return {"outcome": "permanent_failure", "error_category": f"http_{sc}"}, run_index + 1
        if (sc == 0 or sc == 429 or sc >= 500) and retry_count < max_retries:
            run_index += 1
            continue
        return {"outcome": "retry_exhausted", "error_category": f"http_{sc}_exhausted"}, run_index + 1


def test_n8n_successful_interview_setup() -> None:
    raw_text = SETUP_PATH.read_text(encoding="utf-8")
    setup = _load_workflow(SETUP_PATH)
    assert "localhost" not in raw_text and "127.0.0.1" not in raw_text
    assert setup["settings"]["saveDataErrorExecution"] == "none"
    assert setup["settings"]["saveDataSuccessExecution"] == "none"
    assert setup["settings"]["saveManualExecutions"] is False

    nodes = {n["name"]: n for n in setup["nodes"]}
    http_node = nodes["Create Interview (FastAPI)"]
    classify_js = nodes["Classify HTTP Response"]["parameters"]["jsCode"]
    assert http_node["parameters"]["url"] == "https://REPLACE-WITH-YOUR-TUNNEL-URL.trycloudflare.com/interviews"
    assert "$('Validate and Normalize Input').first().json.request_body" in http_node["parameters"]["jsonBody"]
    assert "$getWorkflowStaticData" not in classify_js and "$runIndex" in classify_js
    assert http_node["onError"] == "continueErrorOutput"
    assert len(setup["connections"]["Create Interview (FastAPI)"]["main"]) == 2
    assert "hm-secret-key-test" not in raw_text

    async def _run() -> None:
        app, wf, pdf = _build_test_app(saver=InMemorySaver(), repos=_MemoryRepoBundle().as_persistence())
        gw = create_restricted_n8n_gateway(app)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw, raise_app_exceptions=False), base_url="https://test.trycloudflare.com") as client:
                req = CreateInterviewRequest(
                    job_description="Looking for a Generative AI Developer with pgvector and Python experience.",
                    target_role="Generative AI Developer", seniority="mid", planned_rounds=8, idempotency_key="n8n-cloud-req-001",
                ).model_dump()
                out1, att1 = await _run_setup_loop(client, req, headers={"X-API-Key": "hm-secret-key-test"})
                out2, att2 = await _run_setup_loop(client, req, headers={"X-API-Key": "hm-secret-key-test"})
                out3, att3 = await _run_setup_loop(client, {**req, "idempotency_key": "n8n-cloud-req-002"}, headers={"X-API-Key": "hm-secret-key-test"})
                assert att1 == 1 and att2 == 1 and att3 == 1
                assert out1["outcome"] == "success" and out1["interview_id"] == out2["interview_id"]
                assert out3["interview_id"] != out1["interview_id"]
        finally:
            await wf.close()
            pdf.close()

    asyncio.run(_run())


def test_n8n_invalid_input_and_permanent_failures() -> None:
    setup_text = SETUP_PATH.read_text(encoding="utf-8")
    assert "Job description must be between 20 and 12000" in setup_text
    assert "['junior', 'mid', 'senior']" in setup_text

    async def _run() -> None:
        app, wf, pdf = _build_test_app(saver=InMemorySaver(), repos=_MemoryRepoBundle().as_persistence())
        gw = create_restricted_n8n_gateway(app, max_body_bytes=4096)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw, raise_app_exceptions=False), base_url="https://test.trycloudflare.com") as client:
                for blocked in ("/docs", "/openapi.json", "/health/db", "/interviews/abc/start", "/interviews/abc/answer", "/interviews/abc/report"):
                    assert (await client.get(blocked)).status_code == 403
                assert (await client.post("/interviews", headers={"X-API-Key": "hm-secret-key-test"}, content=b"x" * 5000)).status_code == 413

                jd = "Looking for a Generative AI Developer with pgvector and Python experience."
                out401, att401 = await _run_setup_loop(client, {"job_description": jd, "idempotency_key": "n8n-401"}, headers={"X-API-Key": "wrong-key"})
                assert out401 == {"outcome": "permanent_failure", "error_category": "http_401"} and att401 == 1

                out422, att422 = await _run_setup_loop(client, {"job_description": "short", "seniority": "principal", "planned_rounds": 4}, headers={"X-API-Key": "hm-secret-key-test"})
                assert out422 == {"outcome": "permanent_failure", "error_category": "http_422"} and att422 == 1

                ok_body = {"job_description": jd, "seniority": "mid", "planned_rounds": 8, "idempotency_key": "n8n-conflict-1"}
                assert (await client.post("/interviews", headers={"X-API-Key": "hm-secret-key-test"}, json=ok_body)).status_code == 201
                out409, att409 = await _run_setup_loop(client, {**ok_body, "job_description": "Different JD for pgvector and Python experience."}, headers={"X-API-Key": "hm-secret-key-test"})
                assert out409 == {"outcome": "permanent_failure", "error_category": "http_409"} and att409 == 1
        finally:
            await wf.close()
            pdf.close()

    asyncio.run(_run())


def test_n8n_temporary_failure_and_fallback() -> None:
    err_wf = _load_workflow(ERROR_PATH)
    err_nodes = {n["name"]: n for n in err_wf["nodes"]}
    js_code = err_nodes["Sanitize Error Context"]["parameters"]["jsCode"]
    assert all(k in js_code for k in ("workflow_name", "execution_id", "error_category", "safe_timestamp", "request_id"))
    assert "job_description" not in js_code and "access_token" not in js_code

    seen_keys: list[str] = []
    mock_app = FastAPI()

    @mock_app.post("/interviews")
    async def _always_502(request: Request) -> JSONResponse:
        seen_keys.append((await request.json()).get("idempotency_key", ""))
        return JSONResponse(status_code=502, content={"error": "bad_gateway"})

    async def _run() -> None:
        body = {"job_description": "Looking for a Generative AI Developer with pgvector and Python experience.", "seniority": "senior", "planned_rounds": 8, "idempotency_key": "n8n-retry-502"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app, raise_app_exceptions=False), base_url="https://mock.trycloudflare.com") as m_client:
            out, attempts = await _run_setup_loop(m_client, body, headers={"X-API-Key": "hm-secret-key-test"})
            assert attempts == 3 and seen_keys == ["n8n-retry-502"] * 3
            assert out == {"outcome": "retry_exhausted", "error_category": "http_502_exhausted"}

    asyncio.run(_run())
