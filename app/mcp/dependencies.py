"""Dependency container and lifecycle management for the InterviewForge MCP server."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from psycopg import AsyncConnection

from app.ai.core.knowledge_gap_analyzer import KnowledgeGapAnalyzer
from app.ai.core.rubric_evaluator import RubricEvaluator
from app.ai.rag.embeddings.embedding_service import EmbeddingProvider, GeminiEmbeddingService
from app.ai.rag.embeddings.quota_manager import QuotaConfiguration, QuotaManager
from app.ai.security.input_validator import InputSecurityValidator
from app.ai.security.output_validator import OutputSecurityValidator
from app.config import Settings, get_settings
from app.database.connection import close_db_pool, get_db_connection, init_db_pool, read_only_transaction
from app.database.repositories import CatalogRepository
from app.services.retrieval_service import RetrievalService

RubricLookupFn = Callable[[str, str | None], Awaitable[dict[str, Any] | None]]
ResourceListFn = Callable[[str | None], Awaitable[list[dict[str, Any]]]]
ConnectionContextFn = Callable[[], AsyncIterator[AsyncConnection[Any]]]


@dataclass
class MCPDependencies:
    """Explicit dependency container injected into MCP tool handlers."""

    settings: Settings
    retrieval_service: RetrievalService
    embedding_provider: EmbeddingProvider | None = None
    embedding_quota_manager: QuotaManager | None = None
    rubric_evaluator: RubricEvaluator = field(default_factory=RubricEvaluator)
    knowledge_gap_analyzer: KnowledgeGapAnalyzer = field(default_factory=KnowledgeGapAnalyzer)
    input_validator: InputSecurityValidator = field(
        default_factory=lambda: InputSecurityValidator(max_query_length=2000)
    )
    output_validator: OutputSecurityValidator = field(default_factory=OutputSecurityValidator)
    rubric_lookup: RubricLookupFn | None = None
    resource_lookup: ResourceListFn | None = None
    db_pool_managed: bool = False


async def default_rubric_lookup(question_id: str, rubric_id: str | None = None) -> dict[str, Any] | None:
    """Read-only rubric lookup using the shared PostgreSQL connection pool."""
    async with get_db_connection() as conn:
        async with read_only_transaction(conn):
            return await CatalogRepository.get_rubric_by_question(conn, question_id, rubric_id)


async def default_resource_lookup(skill: str | None = None) -> list[dict[str, Any]]:
    """Read-only candidate-safe learning resource lookup."""
    async with get_db_connection() as conn:
        async with read_only_transaction(conn):
            return await CatalogRepository.list_candidate_safe_resources(conn, skill=skill)


@asynccontextmanager
async def default_db_connection() -> AsyncIterator[AsyncConnection[Any]]:
    """Yield a read-only PostgreSQL connection from the shared pool."""
    async with get_db_connection() as conn:
        async with read_only_transaction(conn):
            yield conn


async def create_mcp_dependencies(*, initialize_db: bool = True) -> MCPDependencies:
    """Initialize MCP server dependencies once per server lifecycle."""
    settings = get_settings()
    if initialize_db:
        await init_db_pool()
    embedding_provider = (
        GeminiEmbeddingService(settings=settings)
        if settings.gemini_api_key is not None
        else None
    )
    quota_mgr = QuotaManager(
        config=QuotaConfiguration(
            rpm_limit=settings.embedding_rpm_limit,
            tpm_limit=settings.embedding_tpm_limit,
            rpd_limit=settings.embedding_rpd_limit,
            safety_margin=settings.embedding_quota_safety_margin,
        ),
        quota_dir=settings.embedding_quota_dir,
    )
    return MCPDependencies(
        settings=settings,
        retrieval_service=RetrievalService(),
        embedding_provider=embedding_provider,
        embedding_quota_manager=quota_mgr,
        rubric_lookup=default_rubric_lookup,
        resource_lookup=default_resource_lookup,
        db_pool_managed=initialize_db,
    )


async def close_mcp_dependencies(deps: MCPDependencies) -> None:
    """Gracefully close shared MCP resources on server shutdown."""
    if deps.db_pool_managed:
        await close_db_pool()
