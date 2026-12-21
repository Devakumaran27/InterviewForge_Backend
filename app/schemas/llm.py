"""Provider-independent LLM request, response, usage, and metadata schemas."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

ParsedModelT = TypeVar("ParsedModelT")


class LLMProviderName(StrEnum):
    """Supported LLM provider identifiers."""

    GEMINI = "gemini"
    GROQ = "groq"
    NVIDIA = "nvidia"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    MOCK = "mock"


class LLMMessageRole(StrEnum):
    """Normalized chat message roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class LLMFinishReason(StrEnum):
    """Normalized generation termination reasons."""

    STOP = "stop"
    MAX_TOKENS = "max_tokens"
    TOOL_CALLS = "tool_calls"
    SAFETY = "safety"
    RECITATION = "recitation"
    ERROR = "error"
    UNKNOWN = "unknown"


class LLMGenerationPurpose(StrEnum):
    """InterviewForge domain purposes for LLM generation requests."""

    JD_ANALYSIS = "jd_analysis"
    COMPETENCY_EXTRACTION = "competency_extraction"
    QUESTION_GENERATION = "question_generation"
    FOLLOWUP_QUESTION = "followup_question"
    ANSWER_EVALUATION = "answer_evaluation"
    FEEDBACK_SYNTHESIS = "feedback_synthesis"
    GENERAL = "general"


class LLMTaskType(StrEnum):
    """Trusted routing classification for multi-LLM provider selection."""

    GENERAL = "general"
    TOOL_CALLING = "tool_calling"
    MCP_REASONING = "mcp_reasoning"


class LLMMessage(BaseModel):
    """Single message in an LLM conversation."""

    model_config = ConfigDict(extra="forbid")

    role: LLMMessageRole
    content: str = Field(..., min_length=1)

    @field_validator("content")
    @classmethod
    def validate_content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("LLMMessage.content must not be blank.")
        return value


class LLMRequest(BaseModel):
    """Provider-independent text generation request."""

    model_config = ConfigDict(extra="forbid")

    messages: list[LLMMessage] = Field(..., min_length=1)
    system_instruction: str | None = None
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, ge=1, le=65536)
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=600.0)
    purpose: LLMGenerationPurpose = LLMGenerationPurpose.GENERAL
    task_type: LLMTaskType = LLMTaskType.GENERAL
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("model", "system_instruction")
    @classmethod
    def strip_optional_non_empty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None


class LLMStructuredRequest(LLMRequest):
    """Provider-independent structured JSON generation request."""

    response_schema: dict[str, Any] | type[BaseModel]
    schema_name: str | None = None
    require_strict_schema: bool = True

    @field_validator("response_schema")
    @classmethod
    def validate_response_schema(
        cls, value: dict[str, Any] | type[BaseModel]
    ) -> dict[str, Any] | type[BaseModel]:
        if isinstance(value, dict) and not value:
            raise ValueError("response_schema dict must not be empty.")
        return value


class LLMUsage(BaseModel):
    """Normalized token usage reported by an LLM provider.

    Missing token counts remain None rather than being coerced to 0 or fabricated.
    """

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)


class LLMResponse(BaseModel):
    """Provider-independent text generation response."""

    model_config = ConfigDict(extra="forbid")

    content: str
    provider: LLMProviderName
    model: str = Field(..., min_length=1)
    requested_model: str | None = None
    finish_reason: LLMFinishReason = LLMFinishReason.UNKNOWN
    usage: LLMUsage = Field(default_factory=LLMUsage)
    latency_ms: float | None = Field(default=None, ge=0.0)
    request_id: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class LLMStructuredResponse(BaseModel, Generic[ParsedModelT]):
    """Provider-independent structured generation response."""

    model_config = ConfigDict(extra="forbid")

    parsed: ParsedModelT
    raw_text: str | None = None
    provider: LLMProviderName
    model: str = Field(..., min_length=1)
    requested_model: str | None = None
    schema_name: str | None = None
    finish_reason: LLMFinishReason = LLMFinishReason.UNKNOWN
    usage: LLMUsage = Field(default_factory=LLMUsage)
    latency_ms: float | None = Field(default=None, ge=0.0)
    request_id: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class LLMToolDefinition(BaseModel):
    """Provider-independent function/tool declaration."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field(default="", max_length=2048)
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class LLMToolCall(BaseModel):
    """Normalized tool call returned by a provider without automatic execution."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None


class LLMToolRequest(LLMRequest):
    """Provider-independent native tool-calling request."""

    tools: list[LLMToolDefinition] = Field(..., min_length=1)
    tool_choice: str | dict[str, Any] = "auto"


class LLMToolResponse(LLMResponse):
    """Normalized native tool-calling response."""

    tool_calls: list[LLMToolCall] = Field(default_factory=list)


class LLMModelInfo(BaseModel):
    """Descriptive capabilities for a configured LLM provider and model."""

    model_config = ConfigDict(extra="forbid")

    provider: LLMProviderName
    model: str = Field(..., min_length=1)
    supports_structured_output: bool = True
    supports_json_object: bool = True
    supports_strict_json_schema: bool = False
    supports_function_calling: bool = False
    supports_tool_calling: bool = False
    supports_system_instruction: bool = True
    supports_async: bool = True
    is_live_capable: bool = False
    context_window: int | None = Field(default=None, ge=1)
    max_output_tokens: int | None = Field(default=None, ge=1)
