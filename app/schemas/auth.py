"""Phase 17A.2.3 Isolated authentication response schemas."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class AuthenticatedUserResponse(BaseModel):
    """Minimal verified identity returned by GET /auth/me."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    email: str
    email_verified: bool
    role: str = "authenticated"
    auth_provider: str = "supabase_oauth"
