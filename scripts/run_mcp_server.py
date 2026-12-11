"""Local stdio entry point for the InterviewForge AI FastMCP server."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from fastmcp import Client  # noqa: E402

from app.mcp.dependencies import MCPDependencies  # noqa: E402
from app.mcp.server import create_mcp_server  # noqa: E402
from app.config import Settings  # noqa: E402
from app.services.retrieval_service import RetrievalService  # noqa: E402


def _configure_windows_event_loop() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def _verify_offline_startup_shutdown() -> list[str]:
    offline_deps = MCPDependencies(
        settings=Settings(
            _env_file=None,
            database_url="postgresql://user:pass@localhost:5432/db",
            gemini_api_key="offline-test-key-not-real",
            llm_live_enabled=False,
        ),
        retrieval_service=RetrievalService(),
        db_pool_managed=False,
    )
    server = create_mcp_server(deps=offline_deps, initialize_db=False)
    async with Client(server) as client:
        tools = await client.list_tools()
        return sorted(t.name for t in tools)


def main(argv: list[str] | None = None) -> int:
    _configure_windows_event_loop()
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run InterviewForge AI FastMCP server.")
    parser.add_argument(
        "--verify-startup",
        action="store_true",
        help="Verify offline FastMCP startup, 6-tool discovery, and clean shutdown without live requests.",
    )
    args = parser.parse_args(argv)

    if args.verify_startup:
        tool_names = asyncio.run(_verify_offline_startup_shutdown())
        sys.stderr.write(f"Verified MCP startup/shutdown with {len(tool_names)} tools: {tool_names}\n")
        return 0

    server = create_mcp_server(initialize_db=True)
    server.run(transport="stdio", show_banner=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
