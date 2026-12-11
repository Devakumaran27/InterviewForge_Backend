"""Phase 8.3 Reusable FastMCP Client Gateway for LangGraph nodes."""

from __future__ import annotations

import asyncio
import json
from typing import Any, TypeVar

from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ValidationError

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

OutputModelT = TypeVar("OutputModelT", bound=BaseModel)


class MCPToolInvocationError(RuntimeError):
    """Raised when an MCP tool call times out, fails, or returns invalid output."""


def _extract_payload(result: Any) -> dict[str, Any]:
    if getattr(result, "structured_content", None):
        return dict(result.structured_content)
    if getattr(result, "data", None) is not None:
        data = result.data
        return data.model_dump() if hasattr(data, "model_dump") else dict(data)
    content = getattr(result, "content", None) or []
    if content and hasattr(content[0], "text"):
        return json.loads(content[0].text)
    raise MCPToolInvocationError("MCP tool returned an empty or unsupported payload.")


class MCPClientGateway:
    """Shared in-process FastMCP Client gateway for deterministic graph tool calls."""

    def __init__(self, server: FastMCP, *, timeout_seconds: float = 15.0) -> None:
        self._server = server
        self._timeout_seconds = timeout_seconds
        self._client: Client | None = None

    async def open(self) -> None:
        """Open the shared FastMCP client session once per workflow/service lifecycle."""
        if self._client is None:
            client = Client(self._server)
            await client.__aenter__()
            self._client = client

    async def close(self) -> None:
        """Close the shared FastMCP client session gracefully."""
        if self._client is not None:
            client = self._client
            self._client = None
            await client.__aexit__(None, None, None)

    async def _invoke(
        self,
        tool_name: str,
        request_model: BaseModel,
        response_model: type[OutputModelT],
    ) -> OutputModelT:
        if self._client is None:
            await self.open()
        assert self._client is not None
        try:
            raw = await asyncio.wait_for(
                self._client.call_tool(tool_name, {"request": request_model.model_dump()}),
                timeout=self._timeout_seconds,
            )
            return response_model.model_validate(_extract_payload(raw))
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise MCPToolInvocationError(f"MCP tool '{tool_name}' timed out.") from exc
        except (ToolError, ValidationError, json.JSONDecodeError) as exc:
            raise MCPToolInvocationError(
                f"MCP tool '{tool_name}' failed: {type(exc).__name__}."
            ) from exc

    async def search_questions(self, req: SearchQuestionsInput) -> SearchQuestionsOutput:
        return await self._invoke("search_questions", req, SearchQuestionsOutput)

    async def get_rubric(self, req: GetRubricInput) -> GetRubricOutput:
        return await self._invoke("get_rubric", req, GetRubricOutput)

    async def calculate_score(self, req: CalculateScoreInput) -> CalculateScoreOutput:
        return await self._invoke("calculate_score", req, CalculateScoreOutput)

    async def check_duplicate_question(
        self, req: CheckDuplicateQuestionInput
    ) -> CheckDuplicateQuestionOutput:
        return await self._invoke("check_duplicate_question", req, CheckDuplicateQuestionOutput)

    async def analyze_skill_gap(self, req: AnalyzeSkillGapInput) -> AnalyzeSkillGapOutput:
        return await self._invoke("analyze_skill_gap", req, AnalyzeSkillGapOutput)

    async def recommend_resources(
        self, req: RecommendResourcesInput
    ) -> RecommendResourcesOutput:
        return await self._invoke("recommend_resources", req, RecommendResourcesOutput)
