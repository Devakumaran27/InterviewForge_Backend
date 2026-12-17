"""Phase 13B.5.2 — Three essential regression tests for live provider quota authorization."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, ConfigDict, SecretStr
import pytest

from app.ai.core.answer_analyzer import CandidateAnswerAnalyzer
from app.ai.core.jd_analyzer import JobDescriptionAnalyzer
from app.ai.llm.exceptions import LLMLiveDisabledError
from app.ai.llm.factory import LLMProviderFactory
from app.ai.llm.providers.gemini import GeminiLLMProvider
from app.api.routes import interviews_router
from app.api.runtime import _PersistentBudgetLLMProvider, build_authorized_live_llm_service
from app.config import Settings
from app.main import unhandled_exception_handler, validation_exception_handler
from app.schemas.llm import LLMMessage, LLMProviderName, LLMStructuredRequest
from app.services.interview_access_service import InterviewAccessService
from app.services.interview_workflow_service import InterviewWorkflowService
from scripts.demo_interview_workflow import build_offline_workflow_service
from tests.test_persistent_memory import _MemoryRepoBundle


class _SampleOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str


def _live_settings(ledger_dir: Path, *, explicit_auth: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        gemini_api_key=SecretStr("test-gemini-placeholder-key"),
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        llm_live_enabled=True,
        llm_live_explicit_authorized=explicit_auth,
        llm_free_tier_only=True,
        llm_free_tier_confirmed=True,
        llm_no_paid_billing_confirmed=True,
        llm_auto_fallback_enabled=False,
        llm_generation_quota_verified=True,
        llm_generation_rpm_limit=15,
        llm_generation_rpd_limit=500,
        llm_live_max_requests=20,
        llm_max_retries=0,
        llm_usage_ledger_path=str(ledger_dir),
        embedding_quota_verified=True,
        embedding_live_max_requests=12,
        interview_api_key=SecretStr("hm-secret-key-test"),
        interview_token_secret=SecretStr("token-hmac-secret-test"),
    )


def _mock_genai_client(payloads: list[dict[str, Any] | Exception]) -> Any:
    idx = {"i": 0}

    async def _generate_content(**kwargs: Any) -> Any:
        item = payloads[min(idx["i"], len(payloads) - 1)]
        idx["i"] += 1
        if isinstance(item, Exception):
            raise item
        usage = SimpleNamespace(prompt_token_count=120, candidates_token_count=45, total_token_count=165)
        cand = SimpleNamespace(
            finish_reason="STOP",
            content=SimpleNamespace(parts=[SimpleNamespace(text=json.dumps(item))]),
        )
        return SimpleNamespace(text=json.dumps(item), usage_metadata=usage, candidates=[cand])

    models = SimpleNamespace(generate_content=_generate_content)
    return SimpleNamespace(aio=SimpleNamespace(models=models))


@contextmanager
def _recovery_api_client(settings: Settings, monkeypatch: pytest.MonkeyPatch, payloads: list[Any]) -> Any:
    monkeypatch.setattr("app.ai.llm.providers.gemini.genai.Client", lambda **_: _mock_genai_client(payloads))
    llm_svc = build_authorized_live_llm_service(settings)
    base_deps = build_offline_workflow_service()._deps
    base_deps.jd_analyzer = JobDescriptionAnalyzer(llm_service=llm_svc)
    base_deps.answer_analyzer = CandidateAnswerAnalyzer(llm_service=llm_svc)
    bundle = _MemoryRepoBundle()
    repos = bundle.as_persistence()
    wf_svc = InterviewWorkflowService(base_deps, checkpointer=InMemorySaver(), persistence=repos, require_persistent_checkpointer=True)

    app = FastAPI(title="InterviewForge Recovery Test")
    app.include_router(interviews_router)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
    app.state.persistence_repos = repos
    app.state.interview_access_service = InterviewAccessService(settings)
    app.state.interview_workflow_service = wf_svc
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, bundle
    finally:
        asyncio.run(llm_svc.close())


def test_authorized_factory_path_reaches_sdk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test 1: Authorized runtime creates GeminiLLMProvider via factory with quota auth and reaches mocked SDK."""
    monkeypatch.setattr("app.ai.llm.providers.gemini.genai.Client", lambda **_: _mock_genai_client([{"topic": "RAG"}]))
    svc = build_authorized_live_llm_service(_live_settings(tmp_path))
    try:
        assert isinstance(svc._provider, _PersistentBudgetLLMProvider)
        assert isinstance(svc._provider._inner, GeminiLLMProvider)
        assert svc._provider._inner._live_quota_authorized is True
        req = LLMStructuredRequest(
            messages=[LLMMessage(role="user", content="Extract topic.")],
            response_schema=_SampleOutput,
            schema_name="_SampleOutput",
            model="gemini-3.5-flash-lite",
            purpose="jd_analysis",
        )
        resp = asyncio.run(svc.generate_structured(req, response_model=_SampleOutput))
        assert resp.parsed == _SampleOutput(topic="RAG")
        budget = json.loads((tmp_path / "live_acceptance_budget.json").read_text(encoding="utf-8"))
        assert budget["generation_consumed"] == 1
    finally:
        asyncio.run(svc.close())


def test_unauthorized_factory_path_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test 2: Default factory construction and invalid runtime auth fail closed with zero SDK calls."""
    def _fail_if_called(**kwargs: Any) -> Any:
        raise AssertionError("External SDK must not be initialized or called.")

    monkeypatch.setattr("app.ai.llm.providers.gemini.genai.Client", _fail_if_called)
    cfg = _live_settings(tmp_path)
    provider = LLMProviderFactory().create_provider(cfg)
    assert isinstance(provider, GeminiLLMProvider)
    assert provider._live_quota_authorized is False
    req = LLMStructuredRequest(
        messages=[LLMMessage(role="user", content="Test")],
        response_schema=_SampleOutput,
        schema_name="_SampleOutput",
        model="gemini-3.5-flash-lite",
        purpose="jd_analysis",
    )
    with pytest.raises(LLMLiveDisabledError):
        asyncio.run(provider.generate_structured(req, response_model=_SampleOutput))

    with pytest.raises(LLMLiveDisabledError):
        build_authorized_live_llm_service(_live_settings(tmp_path, explicit_auth=False))
    assert provider.provider_name == LLMProviderName.GEMINI


def test_authorized_interview_start_and_failed_start_recovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test 3: POST /start recovers from an earlier failed start without duplicating records or leaking rubrics."""
    jd_payload = {
        "role_title": "Generative AI Developer",
        "seniority": "medium",
        "required_skills": ["RAG", "Python"],
        "preferred_skills": ["FastAPI"],
        "responsibilities": ["Build agentic RAG workflows"],
        "evidence_quotes": ["Need Generative AI Developer with RAG and LangGraph."],
        "conflicting_signals": [],
    }
    cfg = _live_settings(tmp_path)
    with _recovery_api_client(cfg, monkeypatch, [RuntimeError("transient failure"), jd_payload]) as (client, bundle):
        c_res = client.post(
            "/interviews",
            headers={"X-API-Key": "hm-secret-key-test"},
            json={"job_description": "Need Generative AI Developer with RAG and LangGraph.", "target_role": "Generative AI Developer", "seniority": "mid", "planned_rounds": 8},
        )
        assert c_res.status_code == 201
        iid, token = c_res.json()["interview_id"], c_res.json()["access_token"]
        hdr = {"Authorization": f"Bearer {token}"}

        first_start = client.post(f"/interviews/{iid}/start", headers=hdr)
        assert first_start.status_code == 500
        assert bundle.interviews_map[iid].interview_status == "created"

        recovered = client.post(f"/interviews/{iid}/start", headers=hdr)
        assert recovered.status_code == 200
        body = recovered.json()
        assert body["interview_status"] == "in_progress"
        assert bundle.interviews_map[iid].completed_scored_rounds == 0
        assert body["current_question"]["question_text"]
        assert "rubric" not in json.dumps(body).lower()
        assert "reference_answer" not in json.dumps(body).lower()
        assert len(bundle.interviews_map) == 1
        budget = json.loads((tmp_path / "live_acceptance_budget.json").read_text(encoding="utf-8"))
        assert budget["generation_consumed"] == 2
