"""Phase 17A.1 — Three essential tests for isolated Supabase Google OAuth foundation."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from cryptography.hazmat.primitives.asymmetric import ec, rsa
import httpx
import jwt
from jwt.algorithms import ECAlgorithm, RSAAlgorithm
from pydantic import SecretStr
import pytest

from app.config import Settings
from app.services.interview_access_service import AuthorizationError, InterviewAccessService
from app.services.supabase_auth_service import (
    OAuthConfigurationError,
    OAuthVerificationError,
    SupabaseJWTVerifier,
    TrustedJWKSClient,
    serialize_jwk_set,
)


def _oauth_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "database_url": SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        "interview_api_key": SecretStr("test-hm-key-123456"),
        "interview_token_secret": SecretStr("test-token-secret-123456"),
        "auth_oauth_enabled": True,
        "supabase_url": "https://projref.supabase.co",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _ec_keypair(kid: str) -> tuple[Any, dict[str, Any]]:
    priv = ec.generate_private_key(ec.SECP256R1())
    jwk = json.loads(ECAlgorithm.to_jwk(priv.public_key()))
    jwk["kid"] = kid
    jwk["use"] = "sig"
    jwk["alg"] = "ES256"
    return priv, jwk


def _rsa_keypair(kid: str) -> tuple[Any, dict[str, Any]]:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(RSAAlgorithm.to_jwk(priv.public_key()))
    jwk["kid"] = kid
    jwk["use"] = "sig"
    jwk["alg"] = "RS256"
    return priv, jwk


def _sign_claims(priv: Any, alg: str, kid: str, omit: tuple[str, ...] = (), **claims: object) -> str:
    now = int(time.time())
    payload: dict[str, object] = {
        "sub": "user-uuid-123",
        "email": "candidate@example.com",
        "email_verified": True,
        "role": "authenticated",
        "iss": "https://projref.supabase.co/auth/v1",
        "aud": "authenticated",
        "iat": now,
        "exp": now + 600,
    }
    payload.update(claims)
    for key in omit:
        payload.pop(key, None)
    return jwt.encode(payload, priv, algorithm=alg, headers={"kid": kid})


def test_valid_supabase_jwt_verification_and_jwks_rotation() -> None:
    """Verify ES256/RS256 signatures, claims projection, and controlled JWKS rotation."""
    ec_priv, ec_jwk = _ec_keypair("ec-1")
    rsa_priv, rsa_jwk = _rsa_keypair("rsa-2")
    active_keys = [ec_jwk]
    fetches = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal fetches
        fetches += 1
        return httpx.Response(200, text=serialize_jwk_set(active_keys))

    jwks = TrustedJWKSClient(
        "https://projref.supabase.co/auth/v1/.well-known/jwks.json",
        rotation_cooldown_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    verifier = SupabaseJWTVerifier(_oauth_settings(), jwks_client=jwks)
    tok1 = _sign_claims(ec_priv, "ES256", "ec-1")
    id1 = asyncio.run(verifier.verify_token(tok1))
    assert id1.sub == "user-uuid-123" and id1.email_verified is True and fetches == 1

    active_keys = [ec_jwk, rsa_jwk]
    tok2 = _sign_claims(rsa_priv, "RS256", "rsa-2", sub="user-uuid-456")
    id2 = asyncio.run(verifier.verify_token(tok2))
    assert id2.sub == "user-uuid-456" and fetches == 2


@pytest.mark.parametrize(
    ("omit", "claims"),
    [
        ((), {"email_verified": False}),
        ((), {"email_verified": "false"}),
        ((), {"email_verified": "true"}),
        ((), {"email_verified": 1}),
        (("email_verified",), {}),
        (("email_verified",), {"user_metadata": {"email_verified": True}}),
        ((), {"email_verified": False, "user_metadata": {"email_verified": True}}),
        (("email_verified",), {"app_metadata": {"email_verified": True}}),
        ((), {"email_verified": False, "app_metadata": {"email_verified": True}}),
        ((), {"iss": "https://evil.example.com/auth/v1"}),
        ((), {"aud": "wrong-audience"}),
        ((), {"sub": ""}),
    ],
)
def test_invalid_supabase_jwt_rejection_matrix(
    omit: tuple[str, ...], claims: dict[str, object]
) -> None:
    """Verify fail-closed rejection of untrusted email claims and invalid JWTs."""
    ec_priv, ec_jwk = _ec_keypair("ec-1")
    other_priv, _ = _ec_keypair("ec-untrusted")
    jwks = TrustedJWKSClient(
        "https://projref.supabase.co/auth/v1/.well-known/jwks.json",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=serialize_jwk_set([ec_jwk]))),
    )
    verifier = SupabaseJWTVerifier(_oauth_settings(), jwks_client=jwks)
    now = int(time.time())
    bad_tokens = [
        _sign_claims(ec_priv, "ES256", "ec-1", omit=omit, **claims),
        _sign_claims(ec_priv, "ES256", "ec-1", exp=now - 30),
        _sign_claims(ec_priv, "ES256", "ec-1")[:-4] + "AAAA",
        jwt.encode({"sub": "u1", "exp": now + 300, "iss": "https://projref.supabase.co/auth/v1", "aud": "authenticated"}, "secret", algorithm="HS256", headers={"kid": "ec-1"}),
        "eyJhbGciOiJub25lIn0.eyJzdWIiOiJ1MSJ9.",
        "not-a-jwt",
        _sign_claims(other_priv, "ES256", "ec-untrusted"),
    ]
    for bad in bad_tokens:
        with pytest.raises(OAuthVerificationError):
            asyncio.run(verifier.verify_token(bad))


def test_oauth_disabled_backward_compatibility_and_legacy_hmac() -> None:
    """Verify OAuth is disabled by default and legacy HMAC interview auth is unchanged."""
    settings = Settings(
        _env_file=None,
        database_url=SecretStr("postgresql://postgres:test@localhost:5432/postgres"),
        interview_api_key=SecretStr("test-hm-key-123456"),
        interview_token_secret=SecretStr("test-token-secret-123456"),
    )
    assert settings.auth_oauth_enabled is False
    verifier = SupabaseJWTVerifier(settings)
    with pytest.raises(OAuthConfigurationError):
        asyncio.run(verifier.verify_token("a.b.c"))

    access = InterviewAccessService(settings)
    token, ttl = access.issue_session_token("int_6069796eaa94f36f")
    assert ttl == settings.interview_token_ttl_seconds
    assert access.verify_session_token(token, expected_interview_id="int_6069796eaa94f36f") == "int_6069796eaa94f36f"
    with pytest.raises(AuthorizationError):
        access.verify_session_token(token, expected_interview_id="int_other")
