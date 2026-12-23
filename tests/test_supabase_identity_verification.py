"""Phase 17A.2.3 — Three essential tests for authoritative /auth/me verification."""

from __future__ import annotations

import json
import time
from typing import Any

from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient
import httpx
import jwt
from jwt.algorithms import ECAlgorithm
from pydantic import SecretStr
import pytest

from app.api.routes.auth import get_supabase_identity_service
from app.config import Settings
from app.main import app
from app.services.interview_access_service import InterviewAccessService
from app.services.supabase_auth_service import (
    AuthoritativeSupabaseUserClient,
    SupabaseIdentityService,
    SupabaseJWTVerifier,
    TrustedJWKSClient,
    serialize_jwk_set,
)


def _settings(*, enabled: bool = True) -> Settings:
    return Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        interview_api_key=SecretStr("test-hm-key-123456"),
        interview_token_secret=SecretStr("test-token-secret-123456"),
        auth_oauth_enabled=enabled,
        supabase_url="https://projref.supabase.co",
        supabase_publishable_key=SecretStr("sb_publishable_test_key_12345"),
    )


def _make_es256_token(sub: str = "user-uuid-123", email: str = "cand@example.com") -> tuple[str, dict[str, Any]]:
    priv = ec.generate_private_key(ec.SECP256R1())
    jwk = json.loads(ECAlgorithm.to_jwk(priv.public_key()))
    jwk.update({"kid": "ec-1", "use": "sig", "alg": "ES256"})
    now = int(time.time())
    payload = {
        "sub": sub,
        "email": email,
        "role": "authenticated",
        "iss": "https://projref.supabase.co/auth/v1",
        "aud": "authenticated",
        "iat": now,
        "exp": now + 600,
    }
    return jwt.encode(payload, priv, algorithm="ES256", headers={"kid": "ec-1"}), jwk


def _build_service(
    settings: Settings,
    jwk: dict[str, Any],
    user_handler: Any,
) -> SupabaseIdentityService:
    jwks = TrustedJWKSClient(
        "https://projref.supabase.co/auth/v1/.well-known/jwks.json",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=serialize_jwk_set([jwk]))),
    )
    verifier = SupabaseJWTVerifier(settings, jwks_client=jwks)
    user_client = AuthoritativeSupabaseUserClient(
        "https://projref.supabase.co",
        "sb_publishable_test_key_12345",
        transport=httpx.MockTransport(user_handler),
    )
    return SupabaseIdentityService(settings, jwt_verifier=verifier, user_client=user_client)


@pytest.mark.parametrize("confirmed_at", ["2026-12-23T06:00:00Z", "2026-12-23T11:30:00+05:30"])
def test_auth_me_valid_jwt_and_authoritative_confirmed_user(confirmed_at: str) -> None:
    """Valid JWT without top-level email_verified succeeds when /auth/v1/user confirms email."""
    token, jwk = _make_es256_token()
    captured_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "id": "user-uuid-123",
                "email": "cand@example.com",
                "email_confirmed_at": confirmed_at,
                "app_metadata": {"role": "hiring_manager"},
            },
        )

    app.dependency_overrides[get_supabase_identity_service] = lambda: _build_service(_settings(), jwk, handler)
    try:
        res = TestClient(app).get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    finally:
        app.dependency_overrides.clear()
    assert res.status_code == 200
    assert res.headers.get("cache-control") == "no-store"
    assert captured_headers.get("apikey") == "sb_publishable_test_key_12345"
    assert res.json() == {
        "user_id": "user-uuid-123",
        "email": "cand@example.com",
        "email_verified": True,
        "role": "authenticated",
        "auth_provider": "supabase_oauth",
    }


@pytest.mark.parametrize(
    ("header_override", "user_status", "user_body"),
    [
        ({}, 200, {}),
        ({"Authorization": "Bearer not-a-jwt"}, 200, {}),
        (None, 401, {"msg": "invalid"}),
        (None, 200, {"id": "user-uuid-123", "email": "cand@example.com", "email_confirmed_at": None, "user_metadata": {"email_verified": True}}),
        (None, 200, {"id": "user-uuid-123", "email": "cand@example.com", "email_confirmed_at": "false"}),
        (None, 200, {"id": "user-uuid-123", "email": "cand@example.com", "email_confirmed_at": "invalid"}),
        (None, 200, {"id": "user-uuid-123", "email": "cand@example.com", "email_confirmed_at": "2026-02-30T06:00:00Z"}),
        (None, 200, {"id": "user-uuid-123", "email": "cand@example.com", "email_confirmed_at": "2026-12-23"}),
        (None, 200, {"id": "user-uuid-123", "email": "cand@example.com", "email_confirmed_at": "2026-12-23T06:00:00"}),
        (None, 200, {"id": "user-uuid-123", "email": "cand@example.com", "email_confirmed_at": ""}),
        (None, 200, {"id": "user-uuid-123", "email": "cand@example.com", "email_confirmed_at": True}),
        (None, 200, {"id": "user-uuid-123", "email": "cand@example.com", "email_confirmed_at": 1734933600}),
        (None, 200, {"id": "other-user", "email": "cand@example.com", "email_confirmed_at": "2026-12-23T06:00:00Z"}),
        (None, 200, {"id": "user-uuid-123", "email": "wrong@example.com", "email_confirmed_at": "2026-12-23T06:00:00Z"}),
        (None, 200, ["malformed"]),
    ],
)
def test_auth_me_rejects_invalid_unconfirmed_mismatched_and_malformed(
    header_override: dict[str, str] | None,
    user_status: int,
    user_body: Any,
) -> None:
    """Reject missing/invalid tokens, unconfirmed emails, mismatches, and malformed payloads."""
    token, jwk = _make_es256_token()
    svc = _build_service(_settings(), jwk, lambda _r: httpx.Response(user_status, json=user_body))
    headers = {"Authorization": f"Bearer {token}"} if header_override is None else header_override
    app.dependency_overrides[get_supabase_identity_service] = lambda: svc
    try:
        res = TestClient(app).get("/auth/me", headers=headers)
    finally:
        app.dependency_overrides.clear()
    assert res.status_code == 401
    assert res.headers.get("cache-control") == "no-store"
    assert res.json()["error_code"] == "unauthorized"


def test_auth_me_oauth_disabled_dependency_failure_and_hmac_preserved() -> None:
    """Verify OAuth disabled (503), Supabase 503/timeout handling, and legacy HMAC auth."""
    token, jwk = _make_es256_token()
    disabled_svc = _build_service(_settings(enabled=False), jwk, lambda _r: httpx.Response(200, json={}))
    app.dependency_overrides[get_supabase_identity_service] = lambda: disabled_svc
    try:
        disabled_res = TestClient(app).get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    finally:
        app.dependency_overrides.clear()
    assert disabled_res.status_code == 503
    assert disabled_res.json()["error_code"] == "oauth_disabled"

    unavailable_svc = _build_service(_settings(enabled=True), jwk, lambda _r: httpx.Response(503, json={"msg": "down"}))
    app.dependency_overrides[get_supabase_identity_service] = lambda: unavailable_svc
    try:
        unavail_res = TestClient(app).get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    finally:
        app.dependency_overrides.clear()
    assert unavail_res.status_code == 503
    assert unavail_res.json()["error_code"] == "service_unavailable"
    assert unavail_res.json()["retryable"] is True

    access = InterviewAccessService(_settings(enabled=False))
    hmac_tok, _ = access.issue_session_token("int_6069796eaa94f36f")
    assert access.verify_session_token(hmac_tok, expected_interview_id="int_6069796eaa94f36f") == "int_6069796eaa94f36f"
