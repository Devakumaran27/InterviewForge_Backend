import asyncio
import logging
import time
from typing import Any

from psycopg import AsyncConnection

from app.ai.rag.context_builder import RetrievalContextBuilder
from app.ai.rag.embeddings.embedding_service import EmbeddingProvider
from app.ai.rag.embeddings.models import DailyQuotaExhaustedError, sanitize_sensitive_data
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.ai.rag.query_builder import RetrievalQueryBuilder
from app.ai.rag.query_cache import QueryCacheIdentity, QueryEmbeddingCache
from app.ai.rag.retriever import SemanticRetriever
from app.ai.rag.token_counter import TokenCounter
from app.schemas.embedding import validate_embedding_vector
from app.schemas.retrieval import (
    CandidateQuestionItem,
    RetrievalConfiguration,
    RetrievalContext,
    RetrievalMetrics,
    RetrievalRequest,
    RetrievalResult,
    RetrievedChunk,
    RetrievedQuestion,
    RetrievedResource,
)

logger = logging.getLogger(__name__)


class RetrievalService:
    """Orchestrates query construction, caching, embedding, pgvector search, and context building."""

    def __init__(
        self,
        config: RetrievalConfiguration | None = None,
        query_cache: QueryEmbeddingCache | None = None,
        context_builder: RetrievalContextBuilder | None = None,
    ) -> None:
        self.config = config or RetrievalConfiguration()
        self.retriever = SemanticRetriever(self.config)
        self.token_counter = TokenCounter()
        self.context_builder = context_builder or RetrievalContextBuilder(self.token_counter)
        self.query_cache = query_cache or (
            QueryEmbeddingCache(
                max_entries=self.config.query_cache_max_entries,
                ttl_seconds=self.config.query_cache_ttl_seconds,
            )
            if self.config.query_cache_enabled
            else None
        )
        self._api_requests_used = 0
        self._budget_lock = asyncio.Lock()

    async def _consume_api_budget(self) -> None:
        if self.config.max_query_api_requests is None:
            return
        async with self._budget_lock:
            if self._api_requests_used >= self.config.max_query_api_requests:
                raise DailyQuotaExhaustedError(
                    f"Query API request budget exhausted ({self._api_requests_used}/{self.config.max_query_api_requests})."
                )
            self._api_requests_used += 1

    async def _resolve_query_vector(
        self,
        query: Any,
        *,
        provider: EmbeddingProvider | None,
        quota_manager: QuotaManager | None,
        precomputed_query_vector: list[float] | None,
    ) -> tuple[list[float], bool, int]:
        if precomputed_query_vector is not None:
            vec = list(precomputed_query_vector)
            validate_embedding_vector(vec, self.config.embedding_dimensions)
            return vec, False, 0

        identity = QueryCacheIdentity(
            execution_mode=self.config.execution_mode,
            provider=self.config.embedding_provider,
            model=self.config.embedding_model,
            dimensions=self.config.embedding_dimensions,
            task_type=self.config.query_task_type,
            normalization_strategy=self.config.normalization_strategy,
            schema_version=self.config.schema_version,
            query_text_hash=query.query_text_hash,
        )
        external_api_requests = 0

        async def _compute_query_vec() -> list[float]:
            nonlocal external_api_requests
            if provider is None:
                raise ValueError("EmbeddingProvider is required when query vector is not cached or precomputed.")
            await self._consume_api_budget()
            reservation = None
            if quota_manager is not None:
                est_tokens = max(1, self.token_counter.count_tokens(query.query_text))
                reservation = await quota_manager.acquire(request_units=1, estimated_tokens=est_tokens)
            try:
                resp = await asyncio.wait_for(
                    provider.embed_query(query.query_text),
                    timeout=self.config.timeout_seconds,
                )
                if (
                    resp.embedding_provider != self.config.embedding_provider
                    or resp.embedding_model != self.config.embedding_model
                    or resp.embedding_dimensions != self.config.embedding_dimensions
                    or resp.task_type != self.config.query_task_type
                ):
                    raise ValueError("Query embedding response metadata mismatch with retrieval configuration.")
                vec = list(resp.embedding)
                if self.config.execution_mode == "live":
                    external_api_requests += 1
                if quota_manager is not None and reservation is not None:
                    await quota_manager.record_outcome(reservation, uncertain=False)
                return vec
            except Exception:
                if quota_manager is not None and reservation is not None:
                    await quota_manager.record_outcome(reservation, uncertain=True)
                raise

        if self.query_cache is not None and self.config.query_cache_enabled:
            query_vector, cache_hit = await self.query_cache.get_or_compute(identity, _compute_query_vec)
        else:
            query_vector, cache_hit = await _compute_query_vec(), False
        validate_embedding_vector(query_vector, self.config.embedding_dimensions)
        return query_vector, cache_hit, external_api_requests

    async def _run_db_search(
        self,
        request: RetrievalRequest,
        conn: AsyncConnection,
        query_vector: list[float],
    ) -> tuple[list[RetrievedQuestion], list[CandidateQuestionItem], list[RetrievedResource], list[RetrievedChunk], int]:
        questions: list[RetrievedQuestion] = []
        candidate_questions: list[CandidateQuestionItem] = []
        resources: list[RetrievedResource] = []
        chunks: list[RetrievedChunk] = []
        excluded_dup_count = 0

        if request.retrieval_purpose in ("internal_assessment", "candidate_question"):
            questions, candidate_questions, chunks, excluded_dup_count = await asyncio.wait_for(
                self.retriever.retrieve_questions(
                    conn=conn,
                    query_vector=query_vector,
                    filters=request.filters,
                    candidate_safe=(request.retrieval_purpose == "candidate_question"),
                ),
                timeout=self.config.timeout_seconds,
            )
        elif request.retrieval_purpose == "candidate_resource":
            resources, chunks, excluded_dup_count = await asyncio.wait_for(
                self.retriever.retrieve_resources(
                    conn=conn,
                    query_vector=query_vector,
                    filters=request.filters,
                ),
                timeout=self.config.timeout_seconds,
            )
        return questions, candidate_questions, resources, chunks, excluded_dup_count

    def _build_failed_result(
        self,
        *,
        request: RetrievalRequest,
        query: Any,
        requested_top_k: int,
        applied_filters: dict[str, Any],
        emb_duration_ms: float,
        cache_hit: bool,
        external_api_requests: int,
        db_duration_ms: float,
        ctx_duration_ms: float,
        t_total_start: float,
        exc: Exception,
    ) -> RetrievalResult:
        sanitized = sanitize_sensitive_data(str(exc)) or type(exc).__name__
        return RetrievalResult(
            status="failed",
            execution_mode=self.config.execution_mode,
            retrieval_purpose=request.retrieval_purpose,
            query=query,
            context=RetrievalContext(
                retrieval_purpose=request.retrieval_purpose,
                context_text="",
                estimated_tokens=0,
                token_budget=self.config.context_token_budget,
            ),
            metrics=RetrievalMetrics(
                query_embedding_duration_ms=emb_duration_ms,
                cache_hit=cache_hit,
                external_api_requests=external_api_requests,
                db_search_duration_ms=db_duration_ms,
                context_build_duration_ms=ctx_duration_ms,
                total_duration_ms=round((time.perf_counter() - t_total_start) * 1000.0, 2),
                requested_top_k=requested_top_k,
                returned_count=0,
                applied_filters=applied_filters,
            ),
            errors=[f"{type(exc).__name__}: {sanitized}"],
        )

    async def retrieve(
        self,
        request: RetrievalRequest,
        conn: AsyncConnection,
        provider: EmbeddingProvider | None = None,
        quota_manager: QuotaManager | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> RetrievalResult:
        """Execute end-to-end retrieval without holding DB transactions open during external API calls."""
        t_total_start = time.perf_counter()
        query = RetrievalQueryBuilder.build(request)
        requested_top_k = min(request.filters.top_k, self.config.max_top_k)
        applied_filters: dict[str, Any] = {
            "domain": request.filters.domain, "skill": request.filters.skill,
            "difficulty": request.filters.difficulty, "role_tags": list(request.filters.role_tags),
            "document_type": request.filters.document_type, "review_status": request.filters.review_status,
            "excluded_question_count": len(request.filters.excluded_question_ids),
            "min_similarity": request.filters.min_similarity if request.filters.min_similarity is not None else self.config.min_similarity,
        }
        cache_hit = False
        external_api_requests = 0
        emb_duration_ms = db_duration_ms = ctx_duration_ms = 0.0

        try:
            t_emb = time.perf_counter()
            query_vector, cache_hit, external_api_requests = await self._resolve_query_vector(
                query, provider=provider, quota_manager=quota_manager, precomputed_query_vector=precomputed_query_vector,
            )
            emb_duration_ms = round((time.perf_counter() - t_emb) * 1000.0, 2)
            t_db = time.perf_counter()
            questions, candidate_questions, resources, chunks, excluded_dup_count = await self._run_db_search(
                request, conn, query_vector
            )
            db_duration_ms = round((time.perf_counter() - t_db) * 1000.0, 2)
            t_ctx = time.perf_counter()
            context = self.context_builder.build(
                retrieval_purpose=request.retrieval_purpose, token_budget=self.config.context_token_budget,
                questions=questions, candidate_questions=candidate_questions, resources=resources,
            )
            ctx_duration_ms = round((time.perf_counter() - t_ctx) * 1000.0, 2)
            sims = [c.similarity for c in chunks]
            metrics = RetrievalMetrics(
                query_embedding_duration_ms=emb_duration_ms, cache_hit=cache_hit,
                external_api_requests=external_api_requests, db_search_duration_ms=db_duration_ms,
                context_build_duration_ms=ctx_duration_ms,
                total_duration_ms=round((time.perf_counter() - t_total_start) * 1000.0, 2),
                requested_top_k=requested_top_k, returned_count=len(chunks), applied_filters=applied_filters,
                min_similarity_score=min(sims) if sims else None, max_similarity_score=max(sims) if sims else None,
                mean_similarity_score=round(sum(sims) / len(sims), 6) if sims else None,
                excluded_duplicate_count=excluded_dup_count, estimated_context_tokens=context.estimated_tokens,
            )
            return RetrievalResult(
                status="completed" if chunks else "empty", execution_mode=self.config.execution_mode,
                retrieval_purpose=request.retrieval_purpose, query=query, questions=questions,
                candidate_questions=candidate_questions, resources=resources, chunks=chunks,
                context=context, metrics=metrics,
            )
        except Exception as exc:  # noqa: BLE001
            return self._build_failed_result(
                request=request, query=query, requested_top_k=requested_top_k, applied_filters=applied_filters,
                emb_duration_ms=emb_duration_ms, cache_hit=cache_hit, external_api_requests=external_api_requests,
                db_duration_ms=db_duration_ms, ctx_duration_ms=ctx_duration_ms, t_total_start=t_total_start, exc=exc,
            )
