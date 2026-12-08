import asyncio
import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.query_cache import QueryCacheIdentity, QueryEmbeddingCache
from app.config import Settings
from app.database.vector_store import VectorStore
from app.schemas.retrieval import RetrievalConfiguration, RetrievalFilters, RetrievalRequest
from app.services.retrieval_service import RetrievalService


def _unit_vec(seed: float = 1.0) -> list[float]:
    raw = [seed + (i * 0.001) for i in range(768)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


class _FakeModels:
    def __init__(self, delay: float = 0.0, bad_dims: bool = False) -> None:
        self.calls = 0
        self.last_config = None
        self.delay = delay
        self.bad_dims = bad_dims

    async def embed_content(self, model: str, contents: list[str] | str, config: object) -> SimpleNamespace:
        self.calls += 1
        self.last_config = config
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        if self.bad_dims:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5, 0.5])])
        return SimpleNamespace(embeddings=[SimpleNamespace(values=_unit_vec())])


class _FakeClient:
    def __init__(self, models: _FakeModels) -> None:
        self.aio = SimpleNamespace(models=models)


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="AIzaOfflineMockKey123456789012345678",
    )


def test_query_cache_isolation_ttl_lru_and_concurrency() -> None:
    now = [100.0]
    cache = QueryEmbeddingCache(max_entries=2, ttl_seconds=10, monotonic_clock=lambda: now[0])
    id_offline = QueryCacheIdentity("offline_mocked", "gemini", "gemini-embedding-001", 768, "RETRIEVAL_QUERY", "l2_unit_norm", "1.0.0", "a" * 64)
    id_live = QueryCacheIdentity("live", "gemini", "gemini-embedding-001", 768, "RETRIEVAL_QUERY", "l2_unit_norm", "1.0.0", "a" * 64)

    async def _run() -> None:
        await cache.put(id_offline, [1.0, 2.0])
        assert await cache.get(id_offline) == [1.0, 2.0]
        assert await cache.get(id_live) is None  # offline vs live isolated

        now[0] += 11.0
        assert await cache.get(id_offline) is None  # TTL expired

        # Concurrent single-flight coalescing
        calls = 0

        async def _compute() -> list[float]:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.02)
            return [3.0, 4.0]

        res = await asyncio.gather(
            cache.get_or_compute(id_live, _compute),
            cache.get_or_compute(id_live, _compute),
        )
        assert calls == 1
        assert res[0][0] == [3.0, 4.0] and res[1][0] == [3.0, 4.0]

    asyncio.run(_run())


def test_retrieval_service_task_type_budget_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    models = _FakeModels()
    provider = GeminiEmbeddingService(settings=_settings(), client=_FakeClient(models))
    svc = RetrievalService(
        RetrievalConfiguration(
            execution_mode="live",
            max_query_api_requests=1,
            timeout_seconds=0.5,
        )
    )
    monkeypatch.setattr(VectorStore, "search_similar_chunks", AsyncMock(return_value=[]))

    req1 = RetrievalRequest(retrieval_purpose="internal_assessment", explicit_query="Explain RAG embeddings")
    res1 = asyncio.run(svc.retrieve(req1, conn=MagicMock(), provider=provider))
    assert res1.status == "empty"
    assert res1.metrics.external_api_requests == 1
    assert getattr(models.last_config, "task_type", None) == "RETRIEVAL_QUERY"

    # Second distinct query exceeds max_query_api_requests=1
    req2 = RetrievalRequest(retrieval_purpose="internal_assessment", explicit_query="Explain FastAPI DI")
    res2 = asyncio.run(svc.retrieve(req2, conn=MagicMock(), provider=provider))
    assert res2.status == "failed"
    assert "DailyQuotaExhaustedError" in res2.errors[0]
    assert models.calls == 1

    # DB timeout handling
    async def _slow_search(*_args, **_kwargs):
        await asyncio.sleep(0.2)
        return []

    monkeypatch.setattr(VectorStore, "search_similar_chunks", _slow_search)
    timeout_svc = RetrievalService(RetrievalConfiguration(execution_mode="offline_mocked", timeout_seconds=0.05))
    res3 = asyncio.run(
        timeout_svc.retrieve(
            RetrievalRequest(retrieval_purpose="candidate_resource", filters=RetrievalFilters(skill="Python")),
            conn=MagicMock(),
            precomputed_query_vector=_unit_vec(),
        )
    )
    assert res3.status == "failed"
    assert "TimeoutError" in res3.errors[0]


def test_retrieval_service_rejects_bad_vector_dimensions() -> None:
    models = _FakeModels(bad_dims=True)
    provider = GeminiEmbeddingService(settings=_settings(), client=_FakeClient(models))
    svc = RetrievalService(RetrievalConfiguration(execution_mode="offline_mocked"))
    res = asyncio.run(
        svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", explicit_query="bad dims test"),
            conn=MagicMock(),
            provider=provider,
        )
    )
    assert res.status == "failed"
    assert res.errors
