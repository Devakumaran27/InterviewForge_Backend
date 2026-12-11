"""Phase 7 FastMCP server package for InterviewForge AI."""

from app.mcp.dependencies import (
    MCPDependencies,
    close_mcp_dependencies,
    create_mcp_dependencies,
)
from app.mcp.server import MCP_SERVER_NAME, create_mcp_server

__all__ = [
    "MCPDependencies",
    "MCP_SERVER_NAME",
    "close_mcp_dependencies",
    "create_mcp_dependencies",
    "create_mcp_server",
]
