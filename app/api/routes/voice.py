"""Authenticated WebSocket route for Phase 13A voice streaming."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket

from app.ai.speech.exceptions import VoiceAuthenticationError
from app.config import get_settings
from app.services.interview_access_service import InterviewAccessService
from app.services.voice_session_service import VoiceSessionManager

router = APIRouter(prefix="/interviews", tags=["voice"])


def _get_voice_manager(websocket: WebSocket) -> VoiceSessionManager:
    manager = getattr(websocket.app.state, "voice_session_manager", None)
    if manager is not None:
        return manager
    settings = get_settings()
    access = getattr(websocket.app.state, "interview_access_service", None) or InterviewAccessService(settings)
    manager = VoiceSessionManager(settings=settings, access_service=access)
    websocket.app.state.voice_session_manager = manager
    return manager


@router.websocket("/{interview_id}/voice")
async def interview_voice_stream(websocket: WebSocket, interview_id: str) -> None:
    """Authenticated WebSocket endpoint for candidate voice streaming."""
    manager = _get_voice_manager(websocket)
    try:
        await manager.run_session(websocket, interview_id)
    except VoiceAuthenticationError:
        await websocket.close(code=4403)
