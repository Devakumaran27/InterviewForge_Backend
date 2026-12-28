"""Phase 17A.3.1 — Three essential tests for subject-bound REST & WS ownership enforcement."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import contextmanager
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

from app.ai.speech.streaming_events import ProviderEvent
from app.api.routes import interviews_router, voice_router
from app.config import Settings
from app.main import _EXPECTED_API_EXCEPTIONS, _expected_api_error_handler, unhandled_exception_handler, validation_exception_handler
from app.schemas.ownership import InterviewOwnershipRecord
from app.services.interview_access_service import InterviewAccessService, _b64url_encode
from app.services.interview_workflow_service import InterviewWorkflowService
from app.services.voice_interview_bridge import VoiceInterviewBridge
from app.services.voice_session_service import VoiceSessionManager
from scripts.demo_interview_workflow import _DemoLangGraphLLM, build_offline_workflow_service
from tests.test_persistent_memory import _MemoryRepoBundle

CAND_ID = UUID("22222222-2222-2222-2222-222222222222")
OTHER_ID = UUID("33333333-3333-3333-3333-333333333333")
HM_ID = UUID("11111111-1111-1111-1111-111111111111")


class _OwnershipMapRepo:
    def __init__(self, initial: dict[str, InterviewOwnershipRecord] | None = None, *, fail: bool = False) -> None:
        self.records: dict[str, InterviewOwnershipRecord] = initial or {}
        self.fail = fail

    async def get_ownership(self, interview_id: str) -> InterviewOwnershipRecord | None:
        if self.fail:
            raise ConnectionError("Simulated PostgreSQL outage")
        return self.records.get(interview_id)


def _expired_token(iid: str) -> str:
    body = _b64url_encode(json.dumps({"iid": iid, "sub": str(CAND_ID), "exp": int(time.time()) - 30, "jti": "exp1"}, separators=(",", ":"), sort_keys=True).encode())
    sig = _b64url_encode(hmac.new(b"token-hmac-secret-test", body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def _settings(*, oauth_enabled: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://user:pass@localhost:5432/db"),
        gemini_api_key=SecretStr("offline-test-key"),
        llm_provider="mock",
        llm_model="mock-offline-v1",
        llm_live_enabled=False,
        auth_oauth_enabled=oauth_enabled,
        supabase_url="https://projref.supabase.co" if oauth_enabled else None,
        interview_api_key=SecretStr("hm-secret-key-test"),
        interview_token_secret=SecretStr("token-hmac-secret-test"),
    )


class _StubStreamingSTT:
    async def open_session(self, *, interview_id: str, question_id: str) -> None:
        return None

    async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None:
        return None

    async def receive_events(self) -> AsyncIterator[ProviderEvent]:
        if False:  # pragma: no cover
            yield ProviderEvent(event_type="turn_complete")  # type: ignore[arg-type]

    async def finalize_turn(self, *, was_manual: bool = False) -> str:
        return ""

    async def close(self) -> None:
        return None


@contextmanager
def _auth_test_app(ownership_repo: _OwnershipMapRepo, *, oauth_enabled: bool = True) -> Any:
    test_app = FastAPI(title="OwnershipAuthTest")
    test_app.include_router(interviews_router)
    test_app.include_router(voice_router)
    for exc_cls in _EXPECTED_API_EXCEPTIONS:
        test_app.add_exception_handler(exc_cls, _expected_api_error_handler)
    test_app.add_exception_handler(RequestValidationError, validation_exception_handler)
    test_app.add_exception_handler(Exception, unhandled_exception_handler)

    settings = _settings(oauth_enabled=oauth_enabled)
    repos = _MemoryRepoBundle().as_persistence()
    base = build_offline_workflow_service(llm_provider=_DemoLangGraphLLM())
    wf_svc = InterviewWorkflowService(base._deps, checkpointer=InMemorySaver(), persistence=repos, require_persistent_checkpointer=True)
    access = InterviewAccessService(settings)
    bridge = VoiceInterviewBridge(workflow_service=wf_svc, synthesis_service=None)
    test_app.state.persistence_repos = repos
    test_app.state.ownership_repository = ownership_repo
    test_app.state.interview_access_service = access
    test_app.state.interview_workflow_service = wf_svc
    test_app.state.voice_session_manager = VoiceSessionManager(
        settings=settings,
        access_service=access,
        stt_provider_factory=_StubStreamingSTT,
        emit_transcript_events=True,
        bridge=bridge,
        ownership_repo=ownership_repo,
    )
    with TestClient(test_app, raise_server_exceptions=False) as client:
        yield client, access


def _create_interview(client: TestClient) -> tuple[str, str]:
    res = client.post(
        "/interviews",
        headers={"X-API-Key": "hm-secret-key-test"},
        json={"job_description": "Looking for a Generative AI Developer with pgvector and Python experience.", "target_role": "Generative AI Engineer", "seniority": "mid", "planned_rounds": 8},
    )
    assert res.status_code == 201
    return res.json()["interview_id"], res.json()["access_token"]


def test_subject_bound_rest_ws_authorized_and_legacy_unmanaged() -> None:
    """Subject-bound tokens authorize managed REST & WS; legacy tokens still work when unmanaged."""
    repo = _OwnershipMapRepo()
    with _auth_test_app(repo) as (client, access):
        managed_id, _ = _create_interview(client)
        unmanaged_id, legacy_tok = _create_interview(client)
        repo.records[managed_id] = InterviewOwnershipRecord(
            interview_id=managed_id, candidate_user_id=CAND_ID, hiring_manager_user_id=HM_ID, assigned_at=datetime.now(timezone.utc)
        )
        bound_tok, _ = access.issue_session_token(managed_id, subject_user_id=str(CAND_ID))
        assert client.get(f"/interviews/{managed_id}", headers={"Authorization": f"Bearer {bound_tok}"}).status_code == 200
        assert client.get(f"/interviews/{unmanaged_id}", headers={"Authorization": f"Bearer {legacy_tok}"}).status_code == 200

        with client.websocket_connect(f"/interviews/{managed_id}/voice") as ws:
            ws.send_json({"type": "auth", "token": bound_tok})
            assert ws.receive_json()["type"] == "session_ready"
        with client.websocket_connect(f"/interviews/{unmanaged_id}/voice") as ws:
            ws.send_json({"type": "auth", "token": legacy_tok})
            assert ws.receive_json()["type"] == "session_ready"


@pytest.mark.parametrize(
    ("scenario", "expected_http"),
    [
        ("legacy_on_managed", 403),
        ("wrong_subject", 403),
        ("unassigned_managed", 403),
        ("tampered", 401),
        ("expired", 401),
        ("cross_interview", 403),
        ("db_failure", 503),
        ("oauth_disabled_managed", 403),
    ],
)
def test_ownership_authorization_rejections_rest_and_ws(scenario: str, expected_http: int) -> None:
    """Reject legacy/wrong-sub/unassigned/tampered/cross-interview tokens and fail closed on DB errors."""
    repo = _OwnershipMapRepo(fail=(scenario == "db_failure"))
    with _auth_test_app(repo, oauth_enabled=(scenario != "oauth_disabled_managed")) as (client, access):
        iid, legacy_tok = _create_interview(client) if scenario != "db_failure" else ("int_db_fail", "")
        cand = None if scenario == "unassigned_managed" else CAND_ID
        repo.records[iid] = InterviewOwnershipRecord(interview_id=iid, candidate_user_id=cand, hiring_manager_user_id=HM_ID, assigned_at=datetime.now(timezone.utc))
        tok_map = {
            "legacy_on_managed": legacy_tok,
            "wrong_subject": access.issue_session_token(iid, subject_user_id=str(OTHER_ID))[0],
            "unassigned_managed": access.issue_session_token(iid, subject_user_id=str(CAND_ID))[0],
            "tampered": access.issue_session_token(iid, subject_user_id=str(CAND_ID))[0][:-4] + "AAAA",
            "expired": _expired_token(iid),
            "cross_interview": access.issue_session_token("int_other", subject_user_id=str(CAND_ID))[0],
            "db_failure": access.issue_session_token(iid, subject_user_id=str(CAND_ID))[0],
            "oauth_disabled_managed": legacy_tok,
        }
        tok = tok_map[scenario]
        assert client.get(f"/interviews/{iid}", headers={"Authorization": f"Bearer {tok}"}).status_code == expected_http
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/interviews/{iid}/voice") as ws:
                ws.send_json({"type": "auth", "token": tok})
                err = ws.receive_json()
                assert err["type"] == "error"
                ws.receive_json()


def test_ownership_transition_blocks_existing_legacy_tokens_and_ws() -> None:
    """Assigning ownership immediately invalidates prior legacy REST tokens and open legacy WS."""
    repo = _OwnershipMapRepo()
    with _auth_test_app(repo) as (client, access):
        iid, legacy_tok = _create_interview(client)
        assert client.get(f"/interviews/{iid}", headers={"Authorization": f"Bearer {legacy_tok}"}).status_code == 200
        start_res = client.post(f"/interviews/{iid}/start", headers={"Authorization": f"Bearer {legacy_tok}"})
        assert start_res.status_code == 200
        qid = start_res.json()["current_question"]["question_id"]

        with client.websocket_connect(f"/interviews/{iid}/voice") as ws:
            ws.send_json({"type": "auth", "token": legacy_tok})
            assert ws.receive_json()["type"] == "session_ready"
            assert ws.receive_json()["type"] == "current_question"
            ws.send_json({"type": "start_recording", "question_id": qid, "input_mode": "voice_to_text", "consent_accepted": True, "require_recording_ready": True})
            assert ws.receive_json()["type"] == "recording_ready"

            repo.records[iid] = InterviewOwnershipRecord(
                interview_id=iid, candidate_user_id=CAND_ID, hiring_manager_user_id=HM_ID, assigned_at=datetime.now(timezone.utc)
            )
            assert client.get(f"/interviews/{iid}", headers={"Authorization": f"Bearer {legacy_tok}"}).status_code == 403
            ws.send_json({"type": "manual_complete", "recording_id": "rec_1", "question_id": qid})
            err = ws.receive_json()
            assert err["type"] == "error" and err["error_code"] == "invalid_token"

        bound_tok, _ = access.issue_session_token(iid, subject_user_id=str(CAND_ID))
        assert client.get(f"/interviews/{iid}", headers={"Authorization": f"Bearer {bound_tok}"}).status_code == 200
