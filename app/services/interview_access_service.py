"""Phase 10.7 Interview-bound HMAC session token and hiring-manager key service."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from uuid import uuid4

from app.config import Settings, get_settings


class AuthenticationError(PermissionError):
    """Raised when credentials or session tokens are missing, malformed, or expired."""


class AuthorizationError(PermissionError):
    """Raised when a valid token does not grant access to the target interview."""


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


class InterviewAccessService:
    """Issues and verifies interview-bound access tokens and hiring-manager keys."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def _get_api_key(self) -> str:
        if self._settings.interview_api_key is None:
            raise RuntimeError("INTERVIEW_API_KEY is not configured.")
        val = self._settings.interview_api_key.get_secret_value().strip()
        if not val or val.startswith("replace-with-"):
            raise RuntimeError("INTERVIEW_API_KEY is missing or uses a placeholder value.")
        return val

    def _get_token_secret(self) -> bytes:
        if self._settings.interview_token_secret is None:
            raise RuntimeError("INTERVIEW_TOKEN_SECRET is not configured.")
        val = self._settings.interview_token_secret.get_secret_value().strip()
        if not val or val.startswith("replace-with-"):
            raise RuntimeError("INTERVIEW_TOKEN_SECRET is missing or uses a placeholder value.")
        api_key = self._settings.interview_api_key
        if api_key is not None and hmac.compare_digest(val, api_key.get_secret_value().strip()):
            raise RuntimeError("INTERVIEW_TOKEN_SECRET must be independent from INTERVIEW_API_KEY.")
        return val.encode("utf-8")

    def verify_hiring_manager_key(self, provided_key: str | None) -> None:
        """Verify X-API-Key with constant-time comparison."""
        if not provided_key:
            raise AuthenticationError("Missing X-API-Key header.")
        expected = self._get_api_key()
        if not hmac.compare_digest(provided_key.strip(), expected):
            raise AuthenticationError("Invalid X-API-Key credential.")

    def issue_session_token(
        self, interview_id: str, *, subject_user_id: str | None = None
    ) -> tuple[str, int]:
        """Issue a short-lived HMAC-SHA256 token bound to an interview and optional user subject."""
        ttl = self._settings.interview_token_ttl_seconds
        payload: dict[str, object] = {
            "iid": interview_id,
            "exp": int(time.time()) + ttl,
            "jti": uuid4().hex,
        }
        if subject_user_id is not None:
            sub = subject_user_id.strip()
            if not sub:
                raise ValueError("subject_user_id must not be blank.")
            payload["sub"] = sub
        body = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        sig = hmac.new(self._get_token_secret(), body.encode("ascii"), hashlib.sha256).digest()
        return f"{body}.{_b64url_encode(sig)}", ttl

    def verify_session_token_claims(
        self, token: str, *, expected_interview_id: str
    ) -> tuple[str, str | None]:
        """Verify token signature, expiry, interview_id binding, and optional subject claim."""
        if not token or "." not in token:
            raise AuthenticationError("Malformed session access token.")
        body, sig_b64 = token.split(".", 1)
        expected_sig = _b64url_encode(
            hmac.new(self._get_token_secret(), body.encode("ascii"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(sig_b64, expected_sig):
            raise AuthenticationError("Invalid session access token signature.")
        try:
            claims = json.loads(_b64url_decode(body).decode("utf-8"))
        except Exception as exc:
            raise AuthenticationError("Invalid session access token payload.") from exc
        if int(claims.get("exp", 0)) <= int(time.time()):
            raise AuthenticationError("Session access token has expired.")
        if claims.get("iid") != expected_interview_id:
            raise AuthorizationError("Access token is not authorized for this interview.")
        raw_sub = claims.get("sub")
        if raw_sub is not None and (not isinstance(raw_sub, str) or not raw_sub.strip()):
            raise AuthenticationError("Invalid session access token subject.")
        return str(claims["iid"]), raw_sub.strip() if isinstance(raw_sub, str) else None

    def verify_session_token(self, token: str, *, expected_interview_id: str) -> str:
        """Verify token signature, expiry, and interview_id binding."""
        interview_id, _ = self.verify_session_token_claims(
            token, expected_interview_id=expected_interview_id
        )
        return interview_id

    @staticmethod
    def hash_token(token: str) -> str:
        """Return a non-reversible SHA-256 hash for safe auditing."""
        return hashlib.sha256(token.encode("utf-8")).hexdigest()
