"""Phase 17A.4 — Three essential tests for manager n8n creation & WS 5s cache."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import time
from typing import Any
from uuid import UUID

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr
import pytest
from starlette.websockets import WebSocketDisconnect

from app.api.routes import interviews_router, ownership_router, voice_router
from app.api.routes.ownership import get_ownership_service
from app.config import Settings
from app.main import _EXPECTED_API_EXCEPTIONS, _expected_api_error_handler, unhandled_exception_handler, validation_exception_handler
from app.schemas.interview import InterviewRecord
from app.schemas.ownership import InterviewOwnershipRecord, UserAccountRecord, UserRole
from app.services.interview_access_service import InterviewAccessService, _b64url_encode
from app.services.interview_workflow_service import InterviewWorkflowService
from app.services.ownership_service import OwnershipService
from app.services.voice_interview_bridge import VoiceInterviewBridge
from app.services.voice_session_service import VoiceSessionManager, VoiceSessionState
from app.ai.speech.audio_buffer import BoundedAudioBuffer
from app.ai.speech.providers import MockStreamingSTTProvider
from scripts.demo_interview_workflow import _DemoLangGraphLLM, build_offline_workflow_service
from tests.test_persistent_memory import _MemoryRepoBundle

HM_ID = UUID("11111111-1111-1111-1111-111111111111")
CAND_ID = UUID("22222222-2222-2222-2222-222222222222")


class _ManagedFakeRepo:
    def __init__(self, bundle: _MemoryRepoBundle, *, manager_role: UserRole = UserRole.HIRING_MANAGER, fail_bundle: bool = False) -> None:
        self.bundle = bundle
        now = datetime.now(timezone.utc)
        self.users: dict[str, UserAccountRecord] = {
            "mdkumaran27@gmail.com": UserAccountRecord(user_id=HM_ID, email="mdkumaran27@gmail.com", role=manager_role, created_at=now, updated_at=now)
        }
        self.ownership: dict[str, InterviewOwnershipRecord] = {}
        self.invites: dict[str, dict[str, Any]] = {}
        self.get_ownership_calls = 0
        self.fail_ownership_lookup = False
        self.fail_bundle = fail_bundle

    async def get_user_by_email(self, email: str) -> UserAccountRecord | None:
        return self.users.get(email.strip().lower())

    async def get_ownership(self, interview_id: str) -> InterviewOwnershipRecord | None:
        self.get_ownership_calls += 1
        if self.fail_ownership_lookup:
            raise ConnectionError("DB outage")
        return self.ownership.get(interview_id)

    async def create_invitation(self, invitation_id: UUID, interview_id: str, invite_hash: str, intended_email: str, expires_at: datetime) -> None:
        self.invites[invite_hash] = {"id": invitation_id, "interview_id": interview_id, "intended_email": intended_email, "expires_at": expires_at}

    async def create_managed_interview_bundle(
        self, record: InterviewRecord, *, hiring_manager_user_id: UUID, invitation_id: UUID, invite_hash: str, intended_email: str, expires_at: datetime
    ) -> InterviewRecord:
        if self.fail_bundle:
            raise RuntimeError("Simulated atomic insert failure")
        await self.bundle.as_persistence().interviews.create_interview(record)
        self.ownership[record.interview_id] = InterviewOwnershipRecord(
            interview_id=record.interview_id, candidate_user_id=None, hiring_manager_user_id=hiring_manager_user_id, assigned_at=datetime.now(timezone.utc)
        )
        self.invites[invite_hash] = {"id": invitation_id, "interview_id": record.interview_id, "intended_email": intended_email, "expires_at": expires_at}
        return record


def _settings(*, manager_email: str | None = "mdkumaran27@gmail.com") -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://user:pass@localhost:5432/db"),
        gemini_api_key=SecretStr("offline-test-key"),
        llm_provider="mock",
        llm_model="mock-offline-v1",
        llm_live_enabled=False,
        interview_api_key=SecretStr("hm-secret-key-test"),
        interview_token_secret=SecretStr("token-hmac-secret-test"),
        n8n_authorized_manager_email=manager_email,
    )


@contextmanager
def _app_ctx(*, manager_email: str | None = "mdkumaran27@gmail.com", manager_role: UserRole = UserRole.HIRING_MANAGER, fail_bundle: bool = False) -> Any:
    app = FastAPI()
    app.include_router(interviews_router)
    app.include_router(ownership_router)
    app.include_router(voice_router)
    for exc_cls in _EXPECTED_API_EXCEPTIONS:
        app.add_exception_handler(exc_cls, _expected_api_error_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)

    settings = _settings(manager_email=manager_email)
    bundle = _MemoryRepoBundle()
    repos = bundle.as_persistence()
    own_repo = _ManagedFakeRepo(bundle, manager_role=manager_role, fail_bundle=fail_bundle)
    wf = InterviewWorkflowService(build_offline_workflow_service(llm_provider=_DemoLangGraphLLM())._deps, checkpointer=InMemorySaver(), persistence=repos, require_persistent_checkpointer=True)
    access = InterviewAccessService(settings)
    own_svc = OwnershipService(repo=own_repo, access_service=access, settings=settings)  # type: ignore[arg-type]
    ws_mgr = VoiceSessionManager(settings=settings, access_service=access, emit_transcript_events=True, bridge=VoiceInterviewBridge(workflow_service=wf), ownership_repo=own_repo)
    app.state.persistence_repos = repos
    app.state.ownership_repository = own_repo
    app.state.interview_access_service = access
    app.state.interview_workflow_service = wf
    app.state.voice_session_manager = ws_mgr
    app.dependency_overrides[get_ownership_service] = lambda: own_svc
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, own_repo, bundle, access, ws_mgr


def test_manager_n8n_creation_and_ws_5s_ownership_cache() -> None:
    """Authorized n8n creation yields hashed invite (no legacy token); WS caches binary checks for 5s."""
    with _app_ctx() as (client, own_repo, _bundle, access, ws_mgr):
        res = client.post(
            "/interviews",
            headers={"X-API-Key": "hm-secret-key-test"},
            json={"job_description": "Looking for a Generative AI Developer with pgvector and Python experience.", "target_role": "AI Eng", "seniority": "mid", "planned_rounds": 8, "idempotency_key": "n8n-req-1", "candidate_email": "cand@example.com"},
        )
        assert res.status_code == 201
        data = res.json()
        assert data["ownership_managed"] is True and data["access_token"] is None and data["invitation_token"]
        assert hashlib.sha256(data["invitation_token"].encode()).hexdigest() in own_repo.invites

        iid = data["interview_id"]
        own_repo.ownership[iid] = InterviewOwnershipRecord(interview_id=iid, candidate_user_id=CAND_ID, hiring_manager_user_id=HM_ID, assigned_at=datetime.now(timezone.utc))
        tok, _ = access.issue_session_token(iid, subject_user_id=str(CAND_ID))
        state = VoiceSessionState(interview_id=iid, token=tok, buffer=BoundedAudioBuffer(max_queue_items=32, max_frame_bytes=65536, max_audio_seconds=180), stt_provider=MockStreamingSTTProvider())
        own_repo.get_ownership_calls = 0
        for _ in range(20):
            asyncio.run(ws_mgr._verify_binary_frame_auth(state))
        assert own_repo.get_ownership_calls == 1


@pytest.mark.parametrize("case", ["spoofed_manager", "candidate_role_manager", "missing_manager_cfg", "ws_cache_expired_changed", "ws_token_expired", "ws_db_failure"])
def test_unauthorized_manager_spoofing_and_ws_cache_revocation(case: str) -> None:
    """Reject spoofed/unprovisioned managers and revoke WS recording on cache expiry, expiry, or DB fail."""
    mgr_email = None if case == "missing_manager_cfg" else "mdkumaran27@gmail.com"
    mgr_role = UserRole.CANDIDATE if case == "candidate_role_manager" else UserRole.HIRING_MANAGER
    with _app_ctx(manager_email=mgr_email, manager_role=mgr_role) as (client, own_repo, _b, access, ws_mgr):
        if case in ("spoofed_manager", "candidate_role_manager", "missing_manager_cfg"):
            payload: dict[str, Any] = {"job_description": "Looking for a Generative AI Developer with pgvector and Python experience.", "seniority": "mid", "planned_rounds": 8, "candidate_email": "cand@example.com"}
            if case == "spoofed_manager":
                payload["manager_email"] = "evil@example.com"
            assert client.post("/interviews", headers={"X-API-Key": "hm-secret-key-test"}, json=payload).status_code == 403
            return
        iid = "int_ws_cache_1"
        own_repo.ownership[iid] = InterviewOwnershipRecord(interview_id=iid, candidate_user_id=CAND_ID, hiring_manager_user_id=HM_ID, assigned_at=datetime.now(timezone.utc))
        tok = access.issue_session_token(iid, subject_user_id=str(CAND_ID))[0]
        if case == "ws_token_expired":
            b = _b64url_encode(json.dumps({"iid": iid, "sub": str(CAND_ID), "exp": int(time.time()) - 5, "jti": "x"}, separators=(",", ":"), sort_keys=True).encode())
            tok = f"{b}.{_b64url_encode(hmac.new(b'token-hmac-secret-test', b.encode('ascii'), hashlib.sha256).digest())}"
        state = VoiceSessionState(interview_id=iid, token=tok, buffer=BoundedAudioBuffer(max_queue_items=32, max_frame_bytes=65536, max_audio_seconds=180), stt_provider=MockStreamingSTTProvider(), recording=True, last_ownership_verified_monotonic=time.monotonic() - 10.0)
        if case == "ws_cache_expired_changed":
            own_repo.ownership[iid] = InterviewOwnershipRecord(interview_id=iid, candidate_user_id=HM_ID, hiring_manager_user_id=HM_ID, assigned_at=datetime.now(timezone.utc))
        if case == "ws_db_failure":
            own_repo.fail_ownership_lookup = True
        with pytest.raises(Exception):
            asyncio.run(ws_mgr._verify_binary_frame_auth(state))
        assert state.recording is False and state.recording_cancelled is True and state.last_ownership_verified_monotonic is None


def test_managed_interview_idempotency_and_partial_failure_recovery() -> None:
    """Idempotent retries do not duplicate interviews; atomic bundle failure leaves zero unmanaged rows."""
    with _app_ctx() as (client, own_repo, bundle, _a, _ws):
        payload = {"job_description": "Looking for a Generative AI Developer with pgvector and Python experience.", "seniority": "mid", "planned_rounds": 8, "idempotency_key": "n8n-idem-1", "candidate_email": "cand@example.com"}
        r1 = client.post("/interviews", headers={"X-API-Key": "hm-secret-key-test"}, json=payload)
        r2 = client.post("/interviews", headers={"X-API-Key": "hm-secret-key-test"}, json=payload)
        assert r1.status_code == 201 and r2.status_code == 201
        assert r1.json()["interview_id"] == r2.json()["interview_id"]
        assert len(bundle.interviews_map) == 1 and len(own_repo.ownership) == 1
        assert client.post("/interviews", headers={"X-API-Key": "hm-secret-key-test"}, json={**payload, "planned_rounds": 10}).status_code == 409

    with _app_ctx(fail_bundle=True) as (client, own_repo, bundle, _a, _ws):
        r_fail = client.post("/interviews", headers={"X-API-Key": "hm-secret-key-test"}, json={"job_description": "Looking for a Generative AI Developer with pgvector and Python experience.", "seniority": "mid", "planned_rounds": 8, "idempotency_key": "n8n-fail-1", "candidate_email": "cand@example.com"})
        assert r_fail.status_code == 503
        assert len(bundle.interviews_map) == 0 and len(own_repo.ownership) == 0
