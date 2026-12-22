"""Phase 17A.1 Isolated Supabase Auth JWT verification service (asymmetric JWKS)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import httpx
import jwt
from jwt import PyJWK
from pydantic import BaseModel, ConfigDict

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)
_ALLOWED_ASYMMETRIC_ALGS = frozenset({"ES256", "RS256"})


class OAuthConfigurationError(RuntimeError):
    """Raised when OAuth is disabled or misconfigured (fail-closed)."""


class OAuthVerificationError(PermissionError):
    """Raised when a Supabase identity JWT fails validation."""


class VerifiedSupabaseIdentity(BaseModel):
    """Sanitized verified identity projection from a Supabase Auth JWT."""

    model_config = ConfigDict(extra="forbid")

    sub: str
    email: str | None = None
    email_verified: bool = False
    role: str = "authenticated"
    aal: str | None = None
    issuer: str
    audience: str
    expires_at: int


class TrustedJWKSClient:
    """Bounded, single-flight async JWKS fetcher with TTL and rotation cooldown."""

    def __init__(
        self,
        jwks_url: str,
        *,
        timeout_seconds: float = 5.0,
        cache_ttl_seconds: int = 3600,
        rotation_cooldown_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not jwks_url.startswith("https://"):
            raise OAuthConfigurationError("Trusted JWKS URL must use HTTPS.")
        self._jwks_url = jwks_url
        self._timeout = timeout_seconds
        self._ttl = cache_ttl_seconds
        self._cooldown = rotation_cooldown_seconds
        self._transport = transport
        self._keys: dict[str, Any] = {}
        self._expires_mono: float = 0.0
        self._last_refresh_mono: float = 0.0
        self._lock = asyncio.Lock()

    async def get_signing_key(self, kid: str) -> Any:
        """Return a trusted public key for ``kid``, refreshing once on rotation."""
        now = time.monotonic()
        if now < self._expires_mono and kid in self._keys:
            return self._keys[kid]
        async with self._lock:
            now = time.monotonic()
            if now < self._expires_mono and kid in self._keys:
                return self._keys[kid]
            should_refresh = now >= self._expires_mono or (now - self._last_refresh_mono) >= self._cooldown
            if should_refresh:
                await self._refresh_keys()
            key = self._keys.get(kid)
            if key is None:
                raise OAuthVerificationError("Signing key is not trusted or unavailable.")
            return key

    async def _refresh_keys(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
                resp = await client.get(self._jwks_url, headers={"Accept": "application/json"})
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:
            logger.warning("JWKS fetch failed: %s", type(exc).__name__)
            raise OAuthVerificationError("Unable to retrieve trusted signing keys.") from exc
        raw_keys = payload.get("keys") if isinstance(payload, dict) else None
        if not isinstance(raw_keys, list):
            raise OAuthVerificationError("Malformed JWKS response.")
        parsed: dict[str, Any] = {}
        for jwk_dict in raw_keys:
            if isinstance(jwk_dict, dict) and isinstance(jwk_dict.get("kid"), str):
                parsed[jwk_dict["kid"]] = PyJWK.from_dict(jwk_dict).key
        self._keys = parsed
        now = time.monotonic()
        self._last_refresh_mono = now
        self._expires_mono = now + self._ttl


class SupabaseJWTVerifier:
    """Verifies Supabase-issued identity JWTs against trusted JWKS and claims."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        jwks_client: TrustedJWKSClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._jwks = jwks_client

    def _ensure_enabled(self) -> tuple[str, str, list[str]]:
        if not self._settings.auth_oauth_enabled:
            raise OAuthConfigurationError("Google OAuth authentication is disabled.")
        issuer = self._settings.supabase_jwt_issuer
        jwks_url = self._settings.supabase_jwks_url
        algs = [a for a in self._settings.supabase_jwt_algorithms if a in _ALLOWED_ASYMMETRIC_ALGS]
        if not issuer or not jwks_url or not algs:
            raise OAuthConfigurationError("OAuth JWT verification is not configured.")
        if self._jwks is None:
            self._jwks = TrustedJWKSClient(
                jwks_url,
                timeout_seconds=self._settings.supabase_jwks_timeout_seconds,
                cache_ttl_seconds=self._settings.supabase_jwks_cache_ttl_seconds,
            )
        return issuer, self._settings.supabase_jwt_audience, algs

    def _extract_header(self, token: str, allowed_algs: list[str]) -> tuple[str, str]:
        if not token or token.count(".") != 2:
            raise OAuthVerificationError("Malformed authentication token.")
        try:
            header = jwt.get_unverified_header(token)
        except Exception as exc:
            raise OAuthVerificationError("Malformed authentication token header.") from exc
        alg = header.get("alg")
        kid = header.get("kid")
        if not isinstance(alg, str) or alg not in allowed_algs or alg == "none":
            raise OAuthVerificationError("Unsupported token signing algorithm.")
        if not isinstance(kid, str) or not kid.strip():
            raise OAuthVerificationError("Token missing trusted key identifier.")
        return alg, kid.strip()

    async def verify_token(self, token: str) -> VerifiedSupabaseIdentity:
        """Verify signature, claims, and email status; never trust unverified claims."""
        issuer, audience, algs = self._ensure_enabled()
        alg, kid = self._extract_header(token.strip(), algs)
        assert self._jwks is not None
        signing_key = await self._jwks.get_signing_key(kid)
        try:
            claims = jwt.decode(
                token.strip(),
                signing_key,
                algorithms=[alg],
                issuer=issuer,
                audience=audience,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise OAuthVerificationError("Authentication token has expired.") from exc
        except jwt.InvalidTokenError as exc:
            logger.warning("Supabase JWT rejected: %s", type(exc).__name__)
            raise OAuthVerificationError("Invalid authentication token.") from exc
        return self._project_identity(claims, issuer, audience)

    def _project_identity(
        self, claims: dict[str, Any], issuer: str, audience: str
    ) -> VerifiedSupabaseIdentity:
        """Project verified JWT claims; live OAuth requires future /auth/v1/user confirmation."""
        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            raise OAuthVerificationError("Authentication token missing subject.")
        # Never trust user_metadata, untrusted app_metadata, or truthy non-booleans.
        # Live OAuth compatibility remains pending until future token exchange
        # verifies user ID and email confirmation via Supabase /auth/v1/user.
        email_verified = claims.get("email_verified") is True
        if self._settings.supabase_require_verified_email and not email_verified:
            raise OAuthVerificationError("Verified email identity is required.")
        email = claims.get("email") if isinstance(claims.get("email"), str) else None
        role = claims.get("role") if isinstance(claims.get("role"), str) else "authenticated"
        aal = claims.get("aal") if isinstance(claims.get("aal"), str) else None
        return VerifiedSupabaseIdentity(
            sub=sub.strip(),
            email=email,
            email_verified=email_verified,
            role=role,
            aal=aal,
            issuer=issuer,
            audience=audience,
            expires_at=int(claims["exp"]),
        )


def serialize_jwk_set(keys: list[dict[str, Any]]) -> str:
    """Serialize a list of JWK dicts into a JWKS JSON string."""
    return json.dumps({"keys": keys})
