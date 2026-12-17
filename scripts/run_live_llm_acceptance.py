"""Bounded Windows-compatible launcher for manual live LLM acceptance (Phase 13B.4)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api.runtime import validate_live_runtime_authorization  # noqa: E402
from app.config import get_settings  # noqa: E402


def main() -> int:
    """Validate explicit live authorization and launch single-worker FastAPI server."""
    settings = get_settings()
    if not settings.llm_live_enabled:
        print("ERROR: LLM_LIVE_ENABLED=true must be set in temporary process-local environment.")
        return 1
    if settings.voice_live_enabled:
        print("ERROR: VOICE_LIVE_ENABLED must remain false during Phase 13B.4 live LLM acceptance.")
        return 1
    validate_live_runtime_authorization(settings)
    print(
        f"Authorized live runtime: model={settings.llm_model} "
        f"embedding_model={settings.embedding_model} "
        f"llm_max_requests={settings.llm_live_max_requests} "
        f"embedding_max_requests={settings.embedding_live_max_requests} "
        f"voice_live_enabled={settings.voice_live_enabled}"
    )
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False, loop="none" if sys.platform == "win32" else "auto")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
