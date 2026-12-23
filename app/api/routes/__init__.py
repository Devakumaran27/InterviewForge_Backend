"""API route modules."""

from app.api.routes.auth import router as auth_router
from app.api.routes.interviews import router as interviews_router
from app.api.routes.ownership import router as ownership_router
from app.api.routes.voice import router as voice_router

__all__ = ["auth_router", "interviews_router", "ownership_router", "voice_router"]
