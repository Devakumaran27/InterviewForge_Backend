"""Phase 17A.1 Isolated Supabase Auth JWT verification service (asymmetric JWKS)."""

from __future__ import annotations

import asyncio
from datetime import datetime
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


class OAuthDependencyUnavailableError(RuntimeError):
    """Raised when Supabase identity verification endpoint is temporarily unavailable."""


class AuthoritativeSupabaseIdentity(BaseModel):
    """Minimal verified user identity confirmed by Supabase /auth/v1/user."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    email: str
    email_verified: bool
    role: str = "authenticated"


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

    async def verify_jwt_claims(self, token: str) -> VerifiedSupabaseIdentity:
        """Verify JWT signature and claims without requiring top-level email_verified."""
        return await self._decode_and_project(token, require_email_claim=False)

    async def verify_token(self, token: str) -> VerifiedSupabaseIdentity:
        """Verify signature, claims, and email status; never trust unverified claims."""
        return await self._decode_and_project(
            token, require_email_claim=self._settings.supabase_require_verified_email
        )

    async def _decode_and_project(
        self, token: str, *, require_email_claim: bool
    ) -> VerifiedSupabaseIdentity:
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
        return self._project_identity(claims, issuer, audience, require_email_claim)

    def _project_identity(
        self,
        claims: dict[str, Any],
        issuer: str,
        audience: str,
        require_email_claim: bool = True,
    ) -> VerifiedSupabaseIdentity:
        """Project verified JWT claims; never trust user_metadata or untrusted app_metadata."""
        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub.strip():
            raise OAuthVerificationError("Authentication token missing subject.")
        email_verified = claims.get("email_verified") is True
        if require_email_claim and not email_verified:
            raise OAuthVerificationError("Verified email identity is required.")
        email = claims.get("email") if isinstance(claims.get("email"), str) else None
        aal = claims.get("aal") if isinstance(claims.get("aal"), str) else None
        return VerifiedSupabaseIdentity(
            sub=sub.strip(),
            email=email,
            email_verified=email_verified,
            role="authenticated",
            aal=aal,
            issuer=issuer,
            audience=audience,
            expires_at=int(claims["exp"]),
        )


class AuthoritativeSupabaseUserClient:
    """Verifies user identity and email confirmation via Supabase GET /auth/v1/user."""

    def __init__(
        self,
        supabase_url: str,
        publishable_key: str,
        *,
        timeout_seconds: float = 5.0,
        require_verified_email: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        base = supabase_url.strip().rstrip("/")
        key = publishable_key.strip()
        if not base.startswith("https://"):
            raise OAuthConfigurationError("Trusted Supabase URL must use HTTPS.")
        if not key:
            raise OAuthConfigurationError("Supabase publishable key is not configured.")
        self._user_url = f"{base}/auth/v1/user"
        self._publishable_key = key
        self._timeout = timeout_seconds
        self._require_verified_email = require_verified_email
        self._transport = transport

    async def verify_user(
        self, access_token: str, jwt_identity: VerifiedSupabaseIdentity
    ) -> AuthoritativeSupabaseIdentity:
        """Query /auth/v1/user and validate subject, email, and confirmation status."""
        payload = await self._fetch_user_payload(access_token)
        return self._validate_user_payload(payload, jwt_identity)

    async def _fetch_user_payload(self, access_token: str) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {access_token.strip()}",
            "apikey": self._publishable_key,
            "Accept": "application/json",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, follow_redirects=False, transport=self._transport
            ) as client:
                resp = await client.get(self._user_url, headers=headers)
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            logger.warning("Supabase user lookup failed: %s", type(exc).__name__)
            raise OAuthDependencyUnavailableError(
                "Authentication provider is temporarily unavailable."
            ) from exc
        if resp.status_code in (401, 403):
            raise OAuthVerificationError("Invalid or expired authentication token.")
        if resp.status_code == 429 or resp.status_code >= 500:
            logger.warning("Supabase user lookup returned status %s", resp.status_code)
            raise OAuthDependencyUnavailableError(
                "Authentication provider is temporarily unavailable."
            )
        if resp.status_code != 200:
            raise OAuthVerificationError("Authentication verification failed.")
        try:
            data = resp.json()
        except ValueError as exc:
            raise OAuthVerificationError("Malformed authentication provider response.") from exc
        if not isinstance(data, dict):
            raise OAuthVerificationError("Malformed authentication provider response.")
        return data

    def _validate_user_payload(
        self, payload: dict[str, Any], jwt_identity: VerifiedSupabaseIdentity
    ) -> AuthoritativeSupabaseIdentity:
        user_id = payload.get("id")
        if not isinstance(user_id, str) or user_id.strip() != jwt_identity.sub:
            raise OAuthVerificationError("Authenticated user identity mismatch.")
        email = payload.get("email")
        if not isinstance(email, str) or "@" not in email.strip():
            raise OAuthVerificationError("Verified email identity is required.")
        norm_email = email.strip()
        if jwt_identity.email and jwt_identity.email.strip().lower() != norm_email.lower():
            raise OAuthVerificationError("Authenticated email identity mismatch.")
        is_confirmed = _is_valid_confirmed_timestamp(payload.get("email_confirmed_at"))
        if self._require_verified_email and not is_confirmed:
            raise OAuthVerificationError("Email address is not confirmed.")
        return AuthoritativeSupabaseIdentity(
            user_id=user_id.strip(),
            email=norm_email,
            email_verified=is_confirmed,
            role="authenticated",
        )


class SupabaseIdentityService:
    """Coordinates cryptographic JWT verification with authoritative /auth/v1/user check."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        jwt_verifier: SupabaseJWTVerifier | None = None,
        user_client: AuthoritativeSupabaseUserClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._jwt_verifier = jwt_verifier or SupabaseJWTVerifier(self._settings)
        self._user_client = user_client

    def _get_user_client(self) -> AuthoritativeSupabaseUserClient:
        if self._user_client is not None:
            return self._user_client
        if not self._settings.auth_oauth_enabled:
            raise OAuthConfigurationError("Google OAuth authentication is disabled.")
        base = self._settings.supabase_url or ""
        pub_key = (
            self._settings.supabase_publishable_key.get_secret_value()
            if self._settings.supabase_publishable_key is not None
            else ""
        )
        self._user_client = AuthoritativeSupabaseUserClient(
            base,
            pub_key,
            timeout_seconds=self._settings.supabase_user_timeout_seconds,
            require_verified_email=self._settings.supabase_require_verified_email,
        )
        return self._user_client

    @property
    def oauth_enabled(self) -> bool:
        """Return whether OAuth authentication is enabled in settings."""
        return self._settings.auth_oauth_enabled

    async def verify_user(self, access_token: str) -> AuthoritativeSupabaseIdentity:
        """Verify JWT cryptographically, then confirm user & email via /auth/v1/user."""
        if not self._settings.auth_oauth_enabled:
            raise OAuthConfigurationError("Google OAuth authentication is disabled.")
        jwt_identity = await self._jwt_verifier.verify_jwt_claims(access_token)
        client = self._get_user_client()
        return await client.verify_user(access_token, jwt_identity)


def _is_valid_confirmed_timestamp(value: Any) -> bool:
    """Require a timezone-aware ISO-8601 datetime string; reject dates, naive, and non-strings."""
    if not isinstance(value, str):
        return False
    raw = value.strip()
    if not raw or ("T" not in raw and " " not in raw):
        return False
    normalized = f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


def serialize_jwk_set(keys: list[dict[str, Any]]) -> str:
    """Serialize a list of JWK dicts into a JWKS JSON string."""
    return json.dumps({"keys": keys})
