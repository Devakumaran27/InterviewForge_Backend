from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.document import DocumentVisibility, ReviewStatus
from app.schemas.question import DifficultyLevel

RetrievalPurpose = Literal["internal_assessment", "candidate_question", "candidate_resource"]
RetrievalDocumentType = Literal["question_document", "resource_document"]
RetrievalExecutionMode = Literal["offline_mocked", "live"]

CANONICAL_DOMAINS: frozenset[str] = frozenset(
    {
        "dsa",
        "generative_ai",
        "git_docker_deployment",
        "java_oop",
        "langchain_langgraph_mcp",
        "python",
        "rag_vector_db",
        "rest_apis_fastapi",
        "spring_boot",
        "sql_postgresql",
        "system_design",
    }
)

DOMAIN_ALIASES: dict[str, str] = {
    "generative ai": "generative_ai",
    "genai": "generative_ai",
    "generative_ai": "generative_ai",
    "rag vector db": "rag_vector_db",
    "rag and vector db": "rag_vector_db",
    "rag & vector db": "rag_vector_db",
    "rag_vector_db": "rag_vector_db",
    "langchain langgraph mcp": "langchain_langgraph_mcp",
    "langchain_langgraph_mcp": "langchain_langgraph_mcp",
    "rest apis fastapi": "rest_apis_fastapi",
    "rest apis & fastapi": "rest_apis_fastapi",
    "rest_apis_fastapi": "rest_apis_fastapi",
    "sql postgresql": "sql_postgresql",
    "sql & postgresql": "sql_postgresql",
    "sql_postgresql": "sql_postgresql",
    "java oop": "java_oop",
    "java & oop": "java_oop",
    "java_oop": "java_oop",
    "spring boot": "spring_boot",
    "spring_boot": "spring_boot",
    "system design": "system_design",
    "system_design": "system_design",
    "git docker deployment": "git_docker_deployment",
    "git_docker_deployment": "git_docker_deployment",
    "python": "python",
    "dsa": "dsa",
}


def normalize_domain_filter(domain: str | None) -> str | None:
    """Map validated human-readable domain aliases to canonical snake_case; preserve unknown values."""
    if domain is None:
        return None
    cleaned = " ".join(domain.strip().split())
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[lowered]
    snake = lowered.replace("&", " ").replace("-", "_")
    snake = "_".join(snake.split())
    if snake in CANONICAL_DOMAINS:
        return snake
    return cleaned


class RetrievalConfiguration(BaseModel):
    """Validated runtime configuration for semantic RAG retrieval."""

    model_config = ConfigDict(extra="forbid")

    top_k: int = Field(default=5, ge=1, le=20)
    max_top_k: int = Field(default=20, ge=1, le=100)
    min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    query_cache_enabled: bool = True
    query_cache_max_entries: int = Field(default=256, ge=1, le=10000)
    query_cache_ttl_seconds: int = Field(default=3600, ge=1, le=86400)
    context_token_budget: int = Field(default=2048, ge=128, le=32768)
    timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    embedding_provider: Literal["gemini"] = "gemini"
    embedding_model: str = Field(default="gemini-embedding-001", min_length=1)
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)
    query_task_type: Literal["RETRIEVAL_QUERY"] = "RETRIEVAL_QUERY"
    document_task_type: Literal["RETRIEVAL_DOCUMENT"] = "RETRIEVAL_DOCUMENT"
    normalization_strategy: str = Field(default="l2_unit_norm", min_length=1)
    schema_version: str = Field(default="1.0.0", min_length=1)
    max_query_api_requests: int | None = Field(default=None, ge=0)
    execution_mode: RetrievalExecutionMode = "offline_mocked"

    @model_validator(mode="after")
    def validate_top_k_bounds(self) -> "RetrievalConfiguration":
        if self.top_k > self.max_top_k:
            raise ValueError("top_k must not exceed max_top_k.")
        return self


class RetrievalFilters(BaseModel):
    """Allowlisted metadata filters applied before Top-K selection."""

    model_config = ConfigDict(extra="forbid")

    domain: str | None = Field(default=None, max_length=100)
    skill: str | None = Field(default=None, max_length=100)
    difficulty: DifficultyLevel | None = None
    role_tags: list[str] = Field(default_factory=list, max_length=10)
    document_type: RetrievalDocumentType | None = None
    review_status: ReviewStatus | None = None
    excluded_question_ids: list[str] = Field(default_factory=list, max_length=200)
    top_k: int = Field(default=5, ge=1, le=20)
    min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)

    @field_validator("domain")
    @classmethod
    def normalize_domain(cls, value: str | None) -> str | None:
        return normalize_domain_filter(value)

    @field_validator("role_tags", "excluded_question_ids")
    @classmethod
    def sanitize_string_list(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in values:
            val = item.strip()
            if val and val not in cleaned:
                cleaned.append(val[:100])
        return cleaned


class RetrievalQuery(BaseModel):
    """Deterministic semantic query representation (never raw PII or transcripts)."""

    model_config = ConfigDict(extra="forbid")

    query_text: str = Field(..., min_length=3, max_length=1000)
    query_text_hash: str = Field(..., min_length=64, max_length=64)
    job_role: str | None = Field(default=None, max_length=120)
    required_competency: str | None = Field(default=None, max_length=200)
    target_skill: str | None = Field(default=None, max_length=120)
    difficulty: DifficultyLevel | None = None
    knowledge_gap: str | None = Field(default=None, max_length=300)
    retrieval_purpose: RetrievalPurpose


class RetrievalRequest(BaseModel):
    """Validated input request to RetrievalService (visibility is server-enforced)."""

    model_config = ConfigDict(extra="forbid")

    retrieval_purpose: RetrievalPurpose
    job_role: str | None = Field(default=None, max_length=120)
    required_competency: str | None = Field(default=None, max_length=200)
    target_skill: str | None = Field(default=None, max_length=120)
    difficulty: DifficultyLevel | None = None
    knowledge_gap: str | None = Field(default=None, max_length=300)
    explicit_query: str | None = Field(default=None, max_length=500)
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)


class RetrievedChunk(BaseModel):
    """Sanitized chunk match from pgvector (raw vector omitted)."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=5)
    document_id: str = Field(..., min_length=5)
    source_record_id: str = Field(..., min_length=3)
    document_type: RetrievalDocumentType
    title: str = Field(..., min_length=1)
    domain: str = Field(..., min_length=1)
    skill: str = Field(..., min_length=1)
    difficulty: DifficultyLevel
    role_tags: list[str] = Field(default_factory=list)
    review_status: ReviewStatus
    visibility: DocumentVisibility
    similarity: float = Field(..., ge=-1.0, le=1.0)
    cosine_distance: float = Field(..., ge=0.0, le=2.0)
    token_count: int = Field(..., ge=0)
    embedding_model: str = Field(..., min_length=1)
    embedding_dimensions: int = Field(..., ge=128, le=3072)


class RetrievedQuestion(BaseModel):
    """Internal assessment question record (never exposed to candidate-facing responses)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=3)
    chunk_id: str = Field(..., min_length=5)
    document_id: str = Field(..., min_length=5)
    title: str = Field(..., min_length=1)
    question_text: str = Field(..., min_length=1)
    reference_answer: str = Field(..., min_length=1)
    expected_concepts: list[str] = Field(default_factory=list)
    follow_up_hints: list[str] = Field(default_factory=list)
    domain: str = Field(..., min_length=1)
    skill: str = Field(..., min_length=1)
    difficulty: DifficultyLevel
    role_tags: list[str] = Field(default_factory=list)
    review_status: ReviewStatus
    visibility: Literal["internal_assessment_only"] = "internal_assessment_only"
    similarity: float = Field(..., ge=-1.0, le=1.0)


class CandidateQuestionItem(BaseModel):
    """Candidate-safe question projection (excludes reference answers & assessment metadata)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=3)
    title: str = Field(..., min_length=1)
    question_text: str = Field(..., min_length=1)
    domain: str = Field(..., min_length=1)
    skill: str = Field(..., min_length=1)
    difficulty: DifficultyLevel
    similarity: float = Field(..., ge=-1.0, le=1.0)


class RetrievedResource(BaseModel):
    """Candidate-safe learning resource projection."""

    model_config = ConfigDict(extra="forbid")

    resource_id: str = Field(..., min_length=3)
    title: str = Field(..., min_length=1)
    url: str = Field(..., min_length=1)
    skill: str = Field(..., min_length=1)
    difficulty: DifficultyLevel
    resource_type: str = Field(..., min_length=1)
    cost: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    review_status: ReviewStatus
    similarity: float = Field(..., ge=-1.0, le=1.0)


class RetrievalContext(BaseModel):
    """Bounded prompt context assembled within heuristic token budget."""

    model_config = ConfigDict(extra="forbid")

    retrieval_purpose: RetrievalPurpose
    context_text: str = ""
    estimated_tokens: int = Field(default=0, ge=0)
    token_budget: int = Field(..., ge=1)
    token_count_is_heuristic: bool = True
    included_count: int = Field(default=0, ge=0)
    dropped_count: int = Field(default=0, ge=0)
    is_empty: bool = False
    budget_exhaustion_reason: str | None = None
    included_record_ids: list[str] = Field(default_factory=list)
    dropped_record_ids: list[str] = Field(default_factory=list)
    boundary_preserved: bool = True


class RetrievalMetrics(BaseModel):
    """Sanitized performance and filter metrics for retrieval telemetry."""

    model_config = ConfigDict(extra="forbid")

    query_embedding_duration_ms: float = Field(default=0.0, ge=0.0)
    cache_hit: bool = False
    external_api_requests: int = Field(default=0, ge=0)
    db_search_duration_ms: float = Field(default=0.0, ge=0.0)
    context_build_duration_ms: float = Field(default=0.0, ge=0.0)
    total_duration_ms: float = Field(default=0.0, ge=0.0)
    requested_top_k: int = Field(..., ge=1)
    returned_count: int = Field(default=0, ge=0)
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    min_similarity_score: float | None = None
    max_similarity_score: float | None = None
    mean_similarity_score: float | None = None
    excluded_duplicate_count: int = Field(default=0, ge=0)
    estimated_context_tokens: int = Field(default=0, ge=0)


class RetrievalResult(BaseModel):
    """End-to-end retrieval service output (raw vectors and secrets never included)."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "empty", "failed"]
    execution_mode: RetrievalExecutionMode
    retrieval_purpose: RetrievalPurpose
    query: RetrievalQuery
    questions: list[RetrievedQuestion] = Field(default_factory=list)
    candidate_questions: list[CandidateQuestionItem] = Field(default_factory=list)
    resources: list[RetrievedResource] = Field(default_factory=list)
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    context: RetrievalContext
    metrics: RetrievalMetrics
    errors: list[str] = Field(default_factory=list)
