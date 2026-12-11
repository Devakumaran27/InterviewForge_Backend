"""FastMCP server initialization and registration of the 6 InterviewForge MCP tools."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import sys
from typing import Any

from fastmcp import FastMCP

from app.mcp.dependencies import (
    ConnectionContextFn,
    MCPDependencies,
    close_mcp_dependencies,
    create_mcp_dependencies,
    default_db_connection,
)
from app.mcp.tools import (
    run_analyze_skill_gap,
    run_calculate_score,
    run_check_duplicate_question,
    run_get_rubric,
    run_recommend_resources,
    run_search_questions,
)
from app.schemas.mcp_tools import (
    AnalyzeSkillGapInput,
    AnalyzeSkillGapOutput,
    CalculateScoreInput,
    CalculateScoreOutput,
    CheckDuplicateQuestionInput,
    CheckDuplicateQuestionOutput,
    GetRubricInput,
    GetRubricOutput,
    RecommendResourcesInput,
    RecommendResourcesOutput,
    SearchQuestionsInput,
    SearchQuestionsOutput,
)

MCP_SERVER_NAME = "InterviewForge AI MCP Server"
logger = logging.getLogger("app.mcp.server")


def _configure_stderr_logging() -> None:
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def _register_mcp_tools(
    mcp: FastMCP,
    get_deps: Any,
    conn_ctx: ConnectionContextFn,
) -> None:
    @mcp.tool(
        name="search_questions",
        description="Retrieve relevant internal interview questions using the RAG retrieval pipeline.",
    )
    async def search_questions(request: SearchQuestionsInput) -> SearchQuestionsOutput:
        return await run_search_questions(request, get_deps(), conn_ctx=conn_ctx)

    @mcp.tool(
        name="get_rubric",
        description="Retrieve the internal evaluation rubric associated with an interview question.",
    )
    async def get_rubric(request: GetRubricInput) -> GetRubricOutput:
        return await run_get_rubric(request, get_deps())

    @mcp.tool(
        name="calculate_score",
        description="Deterministically calculate a normalized 0-100 rubric score and performance band.",
    )
    async def calculate_score(request: CalculateScoreInput) -> CalculateScoreOutput:
        return await run_calculate_score(request, get_deps())

    @mcp.tool(
        name="check_duplicate_question",
        description="Check whether a candidate question duplicates previously asked session questions.",
    )
    async def check_duplicate_question(
        request: CheckDuplicateQuestionInput,
    ) -> CheckDuplicateQuestionOutput:
        return run_check_duplicate_question(request)

    @mcp.tool(
        name="analyze_skill_gap",
        description="Identify and prioritize technical knowledge gaps from validated assessment results.",
    )
    async def analyze_skill_gap(request: AnalyzeSkillGapInput) -> AnalyzeSkillGapOutput:
        return run_analyze_skill_gap(request, get_deps())

    @mcp.tool(
        name="recommend_resources",
        description="Recommend verified, candidate-safe learning resources for identified knowledge gaps.",
    )
    async def recommend_resources(
        request: RecommendResourcesInput,
    ) -> RecommendResourcesOutput:
        return await run_recommend_resources(request, get_deps(), conn_ctx=conn_ctx)


def create_mcp_server(
    *,
    deps: MCPDependencies | None = None,
    conn_ctx: ConnectionContextFn = default_db_connection,
    initialize_db: bool = True,
) -> FastMCP:
    """Create and configure the InterviewForge AI FastMCP server instance."""
    _configure_stderr_logging()
    state: dict[str, MCPDependencies | None] = {"deps": deps}

    @asynccontextmanager
    async def _lifespan(_server: FastMCP) -> AsyncIterator[dict[str, Any]]:
        managed = state["deps"] is None
        if managed:
            state["deps"] = await create_mcp_dependencies(initialize_db=initialize_db)
        logger.info("MCP server lifecycle started | managed_deps=%s", managed)
        try:
            yield {"deps": state["deps"]}
        finally:
            if managed and state["deps"] is not None:
                await close_mcp_dependencies(state["deps"])
                state["deps"] = None
            logger.info("MCP server lifecycle closed")

    def _get_deps() -> MCPDependencies:
        active = state["deps"]
        if active is None:
            raise RuntimeError("MCP dependencies are not initialized.")
        return active

    mcp = FastMCP(
        name=MCP_SERVER_NAME,
        instructions=(
            "Internal InterviewForge AI MCP server exposing 6 assessment, retrieval, "
            "rubric, duplicate-check, skill-gap, and candidate-safe resource tools."
        ),
        lifespan=_lifespan,
        mask_error_details=True,
        strict_input_validation=True,
    )
    _register_mcp_tools(mcp, _get_deps, conn_ctx)
    return mcp
