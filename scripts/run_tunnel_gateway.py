"""Windows-compatible launcher for the restricted n8n Cloud gateway (127.0.0.1:8001)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import selectors
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import uvicorn  # noqa: E402

from app.api.tunnel_gateway import create_runtime_gateway  # noqa: E402


async def _serve() -> None:
    config = uvicorn.Config(
        create_runtime_gateway(),
        host="127.0.0.1",
        port=8001,
        log_level="info",
    )
    server = uvicorn.Server(config)
    await server.serve()


def main() -> int:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        asyncio.run(_serve(), loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()))
    else:
        asyncio.run(_serve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
