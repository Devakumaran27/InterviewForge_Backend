"""Phase 17A.3 — Three essential tests for ownership, invitations, and token exchange."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
from typing import Any
from uuid import UUID

from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest

from app.api.errors import InterviewStateConflictError, ResourceNotFoundError
from app.api.routes.auth import require_verified_oauth_user
from app.api.routes.ownership import get_ownership_service
from app.config import Settings
from app.main import app
from app.schemas.ownership import (
    InterviewOwnershipRecord,
    OwnedInterviewSummary,
    UserAccountRecord,
    UserRole,
)
from app.services.interview_access_service import AuthorizationError, InterviewAccessService
from app.services.ownership_service import OwnershipService
from app.services.supabase_auth_service import AuthoritativeSupabaseIdentity

HM_ID = UUID("11111111-1111-1111-1111-111111111111")
CAND_ID = UUID("22222222-2222-2222-2222-222222222222")
OTHER_ID = UUID("33333333-3333-3333-3333-333333333333")


class _InMemoryOwnershipRepo:
    def __init__(self) -> None:
        now = datetime.now(timezone.utc)
        self.users: dict[UUID, UserAccountRecord] = {
            HM_ID: UserAccountRecord(user_id=HM_ID, email="hm@example.com", role=UserRole.HIRING_MANAGER, created_at=now, updated_at=now)
        }
        self.ownership: dict[str, InterviewOwnershipRecord] = {
            "int_owned_1": InterviewOwnershipRecord(interview_id="int_owned_1", candidate_user_id=None, hiring_manager_user_id=HM_ID, assigned_at=now)
        }
        self.invites: dict[str, dict[str, Any]] = {}

    async def upsert_user_account(self, user_id: UUID, email: str) -> UserAccountRecord:
        now = datetime.now(timezone.utc)
        existing = self.users.get(user_id)
        if existing:
            updated = existing.model_copy(update={"email": email, "updated_at": now})
            self.users[user_id] = updated
            return updated
        created = UserAccountRecord(user_id=user_id, email=email, role=UserRole.CANDIDATE, created_at=now, updated_at=now)
        self.users[user_id] = created
        return created

    async def get_ownership(self, interview_id: str) -> InterviewOwnershipRecord | None:
        return self.ownership.get(interview_id)

    async def list_user_interviews(self, user_id: UUID) -> list[OwnedInterviewSummary]:
        now = datetime.now(timezone.utc)
        return [
            OwnedInterviewSummary(
                interview_id=o.interview_id,
                target_role="Backend Engineer",
                seniority="mid",
                interview_status="created",
                planned_rounds=8,
                completed_scored_rounds=0,
                ownership_role=UserRole.HIRING_MANAGER if o.hiring_manager_user_id == user_id else UserRole.CANDIDATE,
                created_at=now,
                updated_at=now,
            )
            for o in self.ownership.values()
            if o.candidate_user_id == user_id or o.hiring_manager_user_id == user_id
        ]

    async def create_invitation(
        self, invitation_id: UUID, interview_id: str, invite_hash: str, intended_email: str, expires_at: datetime
    ) -> None:
        self.invites[invite_hash] = {
            "invitation_id": invitation_id,
            "interview_id": interview_id,
            "intended_email": intended_email,
            "expires_at": expires_at,
            "accepted_at": None,
        }

    async def accept_invitation_atomic(
        self, invite_hash: str, accepting_user_id: UUID, accepting_email: str, now: datetime
    ) -> InterviewOwnershipRecord:
        inv = self.invites.get(invite_hash)
        if not inv:
            raise ResourceNotFoundError("Invitation not found.")
        if inv["accepted_at"] is not None:
            raise InterviewStateConflictError("Invitation has already been accepted.")
        if inv["expires_at"] <= now:
            raise InterviewStateConflictError("Invitation has expired.")
        if inv["intended_email"].lower() != accepting_email.lower():
            raise AuthorizationError("Invitation is not intended for this account.")
        own = self.ownership.get(inv["interview_id"])
        if not own:
            raise ResourceNotFoundError("Interview ownership record not found.")
        if own.candidate_user_id is not None:
            raise InterviewStateConflictError("Interview is already assigned to a candidate.")
        if own.hiring_manager_user_id == accepting_user_id:
            raise InterviewStateConflictError("Hiring manager cannot accept a candidate invitation.")
        inv["accepted_at"] = now
        updated = InterviewOwnershipRecord(interview_id=own.interview_id, candidate_user_id=accepting_user_id, hiring_manager_user_id=own.hiring_manager_user_id, assigned_at=now)
        self.ownership[own.interview_id] = updated
        return updated


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        interview_api_key=SecretStr("test-hm-key-123456"),
        interview_token_secret=SecretStr("test-token-secret-123456"),
        auth_oauth_enabled=True,
        supabase_url="https://projref.supabase.co",
    )


def _identity(uid: UUID, email: str) -> AuthoritativeSupabaseIdentity:
    return AuthoritativeSupabaseIdentity(user_id=str(uid), email=email, email_verified=True, role="authenticated")


def test_invitation_acceptance_ownership_and_token_exchange_success() -> None:
    """Verified HM invites candidate, candidate accepts, lists interviews, and exchanges HMAC token."""
    repo = _InMemoryOwnershipRepo()
    access = InterviewAccessService(_settings())
    svc = OwnershipService(repo=repo, access_service=access, settings=_settings())  # type: ignore[arg-type]
    current = {"id": _identity(HM_ID, "hm@example.com")}
    app.dependency_overrides[get_ownership_service] = lambda: svc
    app.dependency_overrides[require_verified_oauth_user] = lambda: current["id"]
    try:
        client = TestClient(app)
        inv = client.post("/interviews/int_owned_1/invitations", json={"intended_email": "cand@example.com"})
        assert inv.status_code == 201
        raw_tok = inv.json()["invitation_token"]
        assert hashlib.sha256(raw_tok.encode()).hexdigest() in repo.invites

        current["id"] = _identity(CAND_ID, "cand@example.com")
        acc = client.post("/invitations/accept", json={"invitation_token": raw_tok})
        assert acc.status_code == 200 and acc.json()["interview_id"] == "int_owned_1"

        listed = client.get("/me/interviews")
        assert listed.status_code == 200 and listed.json()["interviews"][0]["ownership_role"] == "candidate"

        exch = client.post("/interviews/int_owned_1/session-token")
        assert exch.status_code == 200 and exch.headers.get("cache-control") == "no-store"
        assert access.verify_session_token(exch.json()["access_token"], expected_interview_id="int_owned_1") == "int_owned_1"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize(
    ("actor", "method", "path", "body", "expected_status"),
    [
        (_identity(CAND_ID, "cand@example.com"), "POST", "/interviews/int_owned_1/invitations", {"intended_email": "x@example.com"}, 403),
        (_identity(OTHER_ID, "other@example.com"), "POST", "/interviews/int_owned_1/invitations", {"intended_email": "x@example.com"}, 403),
        (_identity(OTHER_ID, "wrong@example.com"), "POST", "/invitations/accept", {"invitation_token": "tok_valid_1234567890"}, 403),
        (_identity(CAND_ID, "cand@example.com"), "POST", "/invitations/accept", {"invitation_token": "tok_expired_12345678"}, 409),
        (_identity(OTHER_ID, "other@example.com"), "POST", "/interviews/int_owned_1/session-token", None, 403),
        (_identity(HM_ID, "hm@example.com"), "POST", "/interviews/int_owned_1/session-token", None, 403),
        (_identity(CAND_ID, "cand@example.com"), "POST", "/interviews/int_legacy_unmanaged/session-token", None, 403),
    ],
)
def test_ownership_and_invitation_security_rejections(
    actor: AuthoritativeSupabaseIdentity, method: str, path: str, body: dict[str, Any] | None, expected_status: int
) -> None:
    """Reject privilege escalation, wrong email, expired invites, cross-user & HM token exchange."""
    repo = _InMemoryOwnershipRepo()
    now = datetime.now(timezone.utc)
    repo.invites[hashlib.sha256(b"tok_valid_1234567890").hexdigest()] = {
        "invitation_id": UUID("44444444-4444-4444-4444-444444444444"),
        "interview_id": "int_owned_1",
        "intended_email": "cand@example.com",
        "expires_at": now + timedelta(hours=1),
        "accepted_at": None,
    }
    repo.invites[hashlib.sha256(b"tok_expired_12345678").hexdigest()] = {
        "invitation_id": UUID("55555555-5555-5555-5555-555555555555"),
        "interview_id": "int_owned_1",
        "intended_email": "cand@example.com",
        "expires_at": now - timedelta(minutes=5),
        "accepted_at": None,
    }
    svc = OwnershipService(repo=repo, access_service=InterviewAccessService(_settings()), settings=_settings())  # type: ignore[arg-type]
    app.dependency_overrides[get_ownership_service] = lambda: svc
    app.dependency_overrides[require_verified_oauth_user] = lambda: actor
    try:
        res = TestClient(app).request(method, path, json=body)
        assert res.status_code == expected_status
    finally:
        app.dependency_overrides.clear()
    unauth = TestClient(app, raise_server_exceptions=False).get("/me/interviews")
    assert unauth.status_code in (401, 503)


def test_atomic_replay_protection_and_legacy_hmac_compatibility() -> None:
    """Prevent invitation replay/reassignment while preserving legacy HMAC session tokens."""
    repo = _InMemoryOwnershipRepo()
    access = InterviewAccessService(_settings())
    svc = OwnershipService(repo=repo, access_service=access, settings=_settings())  # type: ignore[arg-type]
    current = {"id": _identity(HM_ID, "hm@example.com")}
    app.dependency_overrides[get_ownership_service] = lambda: svc
    app.dependency_overrides[require_verified_oauth_user] = lambda: current["id"]
    try:
        client = TestClient(app)
        raw_tok = client.post("/interviews/int_owned_1/invitations", json={"intended_email": "cand@example.com"}).json()["invitation_token"]
        current["id"] = _identity(CAND_ID, "cand@example.com")
        assert client.post("/invitations/accept", json={"invitation_token": raw_tok}).status_code == 200
        assert client.post("/invitations/accept", json={"invitation_token": raw_tok}).status_code == 409
    finally:
        app.dependency_overrides.clear()

    legacy_tok, _ = access.issue_session_token("int_6069796eaa94f36f")
    assert access.verify_session_token(legacy_tok, expected_interview_id="int_6069796eaa94f36f") == "int_6069796eaa94f36f"
