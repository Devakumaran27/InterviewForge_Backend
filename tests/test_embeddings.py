import asyncio
import math
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from app.ai.rag.chunking import DocumentChunker
from app.ai.rag.document_generator import DocumentGenerator
from app.ai.rag.embeddings.embedding_service import (
    GeminiEmbeddingService,
    embed_chunk_record,
    l2_normalize,
)
from app.ai.rag.embeddings.models import (
    AuthenticationError,
    InvalidRequestError,
    RateLimitError,
    TransientServerError,
)
from app.config import Settings


def _test_settings(api_key: str | None = "AIzaTestDummyKey12345678901234567890") -> Settings:
    return Settings(
        database_url="postgresql://user:pass@localhost:5432/interviewforge",
        gemini_api_key=api_key,
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=768,
        embedding_timeout_seconds=5.0,
    )


class _SpyModels:
    def __init__(self, values: list[float] | None = None, exc: Exception | None = None, delay: float = 0.0) -> None:
        self.calls: list[dict] = []
        self._values = values if values is not None else [2.0] + [1.0] * 767
        self._exc = exc
        self._delay = delay

    async def embed_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(embeddings=[SimpleNamespace(values=self._values)])


class _SpyClient:
    def __init__(self, models: _SpyModels) -> None:
        self.aio = SimpleNamespace(models=models)


def test_valid_document_and_query_embedding_with_normalization() -> None:
    spy = _SpyModels()
    service = GeminiEmbeddingService(settings=_test_settings(), client=_SpyClient(spy))

    doc_resp = asyncio.run(service.embed_document("What is FastAPI lifespan?"))
    query_resp = asyncio.run(service.embed_query("FastAPI startup shutdown"))

    assert doc_resp.task_type == "RETRIEVAL_DOCUMENT"
    assert query_resp.task_type == "RETRIEVAL_QUERY"
    assert doc_resp.embedding_dimensions == 768
    assert doc_resp.embedding_model == "gemini-embedding-001"
    assert doc_resp.is_normalized is True
    norm = math.sqrt(sum(v * v for v in doc_resp.embedding))
    assert abs(norm - 1.0) < 1e-6
    assert spy.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert spy.calls[1]["config"].task_type == "RETRIEVAL_QUERY"


def test_missing_api_key_raises_authentication_error() -> None:
    service = GeminiEmbeddingService(settings=_test_settings(api_key=None))
    with pytest.raises(AuthenticationError) as exc_info:
        asyncio.run(service.embed_document("Test text"))
    assert exc_info.value.retryable is False


def test_empty_input_and_invalid_vectors_rejected() -> None:
    spy_ok = _SpyModels()
    service_ok = GeminiEmbeddingService(settings=_test_settings(), client=_SpyClient(spy_ok))
    with pytest.raises(InvalidRequestError):
        asyncio.run(service_ok.embed_document("   "))

    # Wrong dimensions
    service_dim = GeminiEmbeddingService(
        settings=_test_settings(),
        client=_SpyClient(_SpyModels(values=[1.0, 2.0, 3.0])),
    )
    with pytest.raises(InvalidRequestError):
        asyncio.run(service_dim.embed_document("Valid text"))

    # NaN / Inf
    bad_nan = [float("nan")] + [1.0] * 767
    service_nan = GeminiEmbeddingService(
        settings=_test_settings(),
        client=_SpyClient(_SpyModels(values=bad_nan)),
    )
    with pytest.raises(InvalidRequestError):
        asyncio.run(service_nan.embed_document("Valid text"))

    # Zero vector
    service_zero = GeminiEmbeddingService(
        settings=_test_settings(),
        client=_SpyClient(_SpyModels(values=[0.0] * 768)),
    )
    with pytest.raises(InvalidRequestError):
        asyncio.run(service_zero.embed_document("Valid text"))


def test_l2_normalize_helper() -> None:
    normed = l2_normalize([3.0, 4.0])
    assert abs(normed[0] - 0.6) < 1e-6
    assert abs(normed[1] - 0.8) < 1e-6


def test_error_classification_timeout_rate_limit_and_auth() -> None:
    # Timeout
    slow_settings = _test_settings()
    slow_settings.embedding_timeout_seconds = 0.05
    service_timeout = GeminiEmbeddingService(
        settings=slow_settings,
        client=_SpyClient(_SpyModels(delay=0.3)),
    )
    with pytest.raises(TransientServerError) as t_exc:
        asyncio.run(service_timeout.embed_query("hello"))
    assert t_exc.value.retryable is True

    # Rate limit (429)
    err_429 = genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})
    service_429 = GeminiEmbeddingService(
        settings=_test_settings(),
        client=_SpyClient(_SpyModels(exc=err_429)),
    )
    with pytest.raises(RateLimitError) as r_exc:
        asyncio.run(service_429.embed_document("hello"))
    assert r_exc.value.retryable is True

    # Auth error (401)
    err_401 = genai_errors.APIError(401, {"error": {"message": "Invalid key"}})
    service_401 = GeminiEmbeddingService(
        settings=_test_settings(),
        client=_SpyClient(_SpyModels(exc=err_401)),
    )
    with pytest.raises(AuthenticationError) as a_exc:
        asyncio.run(service_401.embed_document("hello"))
    assert a_exc.value.retryable is False


def test_embed_chunk_record_uses_only_embedding_text_and_preserves_metadata() -> None:
    gen = DocumentGenerator("data/processed")
    gen.load_curated_datasets()
    doc = gen.build_question_document(gen.questions[0])
    chunks, _ = DocumentChunker().chunk_document(doc)
    chunk = chunks[0]

    spy = _SpyModels()
    service = GeminiEmbeddingService(settings=_test_settings(), client=_SpyClient(spy))
    emb_record = asyncio.run(embed_chunk_record(service, chunk))

    assert spy.calls[0]["contents"] == chunk["embedding_text"]
    assert "DO NOT EXPOSE TO CANDIDATE" not in spy.calls[0]["contents"]
    assert emb_record.chunk_id == chunk["chunk_id"]
    assert emb_record.embedding_text_hash == chunk["embedding_text_hash"]
    assert emb_record.visibility == chunk["visibility"]
    assert emb_record.review_status == chunk["review_status"]
    assert emb_record.embedding_model == "gemini-embedding-001"


def test_phase2_database_settings_compatible_without_gemini_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    s = Settings(_env_file=None, database_url="postgresql://user:pass@localhost:5432/postgres")
    assert s.gemini_api_key is None
    assert s.embedding_dimensions == 768
