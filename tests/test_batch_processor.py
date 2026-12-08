import asyncio
import copy
from types import SimpleNamespace

import pytest

from app.ai.rag.chunking import compute_sha256
from app.ai.rag.embeddings.batch_processor import BatchProcessor
from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.embeddings.models import (
    AuthenticationError,
    DailyQuotaExhaustedError,
    RateLimitError,
)
from app.config import Settings
from app.schemas.batch import BatchConfiguration


def _make_chunk(idx: int, text: str | None = None, chunk_id: str | None = None) -> dict:
    emb_text = text or f"Domain: python | Skill: python | Difficulty: easy\nQuestion: Sample {idx}?"
    chash = compute_sha256(emb_text)
    cid = chunk_id or f"doc_q_test_{idx:03d}_c000"
    return {
        "chunk_id": cid,
        "document_id": f"doc_q_test_{idx:03d}",
        "source_record_id": f"q_test_{idx:03d}",
        "document_type": "question_document",
        "chunk_index": 0,
        "total_chunks": 1,
        "content": emb_text,
        "embedding_text": emb_text,
        "token_count": 12,
        "token_count_method": "heuristic_subword_bpe_regex_v1",
        "char_start": 0,
        "char_end": len(emb_text),
        "injected_context_prefix": "",
        "domain": "python",
        "skill": "python",
        "difficulty": "easy",
        "role_tags": ["Python Developer"],
        "source": {
            "source_file": "data/processed/mvp_questions.json",
            "source_name": "Test",
            "source_url": "https://docs.python.org",
            "license": "MIT",
            "attribution": "Test",
        },
        "review_status": "requires_human_review",
        "visibility": "internal_assessment_only",
        "contains_reference_answer": True,
        "content_hash": chash,
        "embedding_text_hash": chash,
        "parent_document_hash": chash,
        "chunking_strategy": "atomic_record",
        "schema_version": "1.0.0",
    }


def _test_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="AIzaTestDummyKey12345678901234567890",
    )


class _ConfigurableMockModels:
    def __init__(self, behavior_fn=None) -> None:
        self.calls: list[list[str]] = []
        self.active = 0
        self.max_active = 0
        self._behavior_fn = behavior_fn

    async def embed_content(self, model: str, contents: list[str] | str, config: object) -> SimpleNamespace:
        texts = [contents] if isinstance(contents, str) else list(contents)
        self.calls.append(texts)
        self.active += 1
        if self.active > self.max_active:
            self.max_active = self.active
        try:
            await asyncio.sleep(0.01)
            if self._behavior_fn is not None:
                return self._behavior_fn(len(self.calls), texts)
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[float(i + 1)] + [0.1] * 767) for i, _ in enumerate(texts)]
            )
        finally:
            self.active -= 1


class _MockClient:
    def __init__(self, models: _ConfigurableMockModels) -> None:
        self.aio = SimpleNamespace(models=models)


def test_empty_input_and_single_record() -> None:
    models = _ConfigurableMockModels()
    service = GeminiEmbeddingService(settings=_test_settings(), client=_MockClient(models))
    proc = BatchProcessor(service, BatchConfiguration(batch_size=16, max_concurrency=2, initial_retry_delay=0.01))

    recs, fails, rep = asyncio.run(proc.process_chunks([]))
    assert recs == [] and fails == [] and rep.total_input_chunks == 0 and rep.is_valid is True

    recs1, fails1, rep1 = asyncio.run(proc.process_chunks([_make_chunk(1)]))
    assert len(recs1) == 1 and len(fails1) == 0
    assert rep1.total_planned_batches == 1
    assert rep1.actual_api_request_count == 0
    assert rep1.mock_provider_request_count == 1
    assert rep1.total_provider_invocation_count == 1


def test_exact_and_partial_batch_boundaries_and_stable_ids() -> None:
    models = _ConfigurableMockModels()
    service = GeminiEmbeddingService(settings=_test_settings(), client=_MockClient(models))
    proc = BatchProcessor(service, BatchConfiguration(batch_size=4, max_concurrency=2, initial_retry_delay=0.01))

    chunks_exact = [_make_chunk(i) for i in range(8)]
    recs_e, _, rep_e = asyncio.run(proc.process_chunks(chunks_exact))
    assert len(recs_e) == 8 and rep_e.total_planned_batches == 2

    chunks_partial = [_make_chunk(i) for i in range(10)]
    recs_p, _, rep_p = asyncio.run(proc.process_chunks(chunks_partial))
    assert len(recs_p) == 10 and rep_p.total_planned_batches == 3
    assert [r.chunk_id for r in recs_p] == [c["chunk_id"] for c in chunks_partial]

    # Stable batch IDs
    items, _, _ = proc._prepare_items(chunks_exact)
    assert [b.batch_id for b in proc.plan_batches(items)] == [b.batch_id for b in proc.plan_batches(items)]


def test_response_mismatch_and_invalid_dimensions() -> None:
    def mismatch(_call_no: int, texts: list[str]) -> SimpleNamespace:
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5] * 768)])  # only 1 for 2 inputs

    proc_m = BatchProcessor(
        GeminiEmbeddingService(settings=_test_settings(), client=_MockClient(_ConfigurableMockModels(mismatch))),
        BatchConfiguration(batch_size=2, max_retries=1, initial_retry_delay=0.01),
    )
    recs, fails, rep = asyncio.run(proc_m.process_chunks([_make_chunk(1), _make_chunk(2)]))
    assert len(recs) == 0 and len(fails) == 2 and rep.is_valid is False and rep.retry_attempts == 0

    def bad_dim(_call_no: int, texts: list[str]) -> SimpleNamespace:
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5] * 10) for _ in texts])

    proc_d = BatchProcessor(
        GeminiEmbeddingService(settings=_test_settings(), client=_MockClient(_ConfigurableMockModels(bad_dim))),
        BatchConfiguration(batch_size=2, max_retries=1, initial_retry_delay=0.01),
    )
    recs_d, fails_d, _ = asyncio.run(proc_d.process_chunks([_make_chunk(1)]))
    assert len(recs_d) == 0 and len(fails_d) == 1


def test_duplicate_chunk_id_and_identical_text_reuse() -> None:
    models = _ConfigurableMockModels()
    service = GeminiEmbeddingService(settings=_test_settings(), client=_MockClient(models))
    proc = BatchProcessor(service, BatchConfiguration(batch_size=16, max_concurrency=2))

    c1 = _make_chunk(1)
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        asyncio.run(proc.process_chunks([c1, copy.deepcopy(c1)]))

    # Distinct chunk_ids with identical embedding_text -> embedded once, 2 records returned
    c2 = _make_chunk(2, text=c1["embedding_text"], chunk_id="doc_q_test_002_c000")
    recs, fails, rep = asyncio.run(proc.process_chunks([c1, c2]))
    assert len(recs) == 2 and len(fails) == 0
    assert rep.unique_embedding_inputs == 1
    assert rep.reused_embedding_inputs == 1
    assert rep.actual_api_request_count == 0
    assert rep.mock_provider_request_count == 1
    assert recs[0].chunk_id != recs[1].chunk_id
    assert recs[0].review_status == c1["review_status"]
    assert recs[0].visibility == c1["visibility"]


def test_concurrency_limit_and_retry_success_and_exhaustion() -> None:
    models = _ConfigurableMockModels()
    service = GeminiEmbeddingService(settings=_test_settings(), client=_MockClient(models))
    proc = BatchProcessor(service, BatchConfiguration(batch_size=2, max_concurrency=2, initial_retry_delay=0.01))
    recs, _, rep = asyncio.run(proc.process_chunks([_make_chunk(i) for i in range(10)]))
    assert len(recs) == 10
    assert models.max_active <= 2
    assert rep.max_observed_concurrency <= 2

    # Retry succeeds on 2nd attempt
    class _FlakyProvider(GeminiEmbeddingService):
        def __init__(self) -> None:
            super().__init__(settings=_test_settings(), client=_MockClient(models))
            self.calls = 0

        async def embed_documents(self, texts: list[str]):
            self.calls += 1
            if self.calls == 1:
                raise RateLimitError("Temporary 429", status_code=429, retry_after_seconds=0.01)
            return await super().embed_documents(texts)

    proc_flaky = BatchProcessor(
        _FlakyProvider(),
        BatchConfiguration(batch_size=2, max_retries=2, initial_retry_delay=0.01, max_retry_delay=0.05),
    )
    recs_f, fails_f, rep_f = asyncio.run(proc_flaky.process_chunks([_make_chunk(1)]))
    assert len(recs_f) == 1 and len(fails_f) == 0 and rep_f.retry_attempts == 1

    # Retry exhaustion
    class _AlwaysRateLimited(GeminiEmbeddingService):
        async def embed_documents(self, texts: list[str]):
            raise RateLimitError("Persistent 429", status_code=429)

    proc_exhaust = BatchProcessor(
        _AlwaysRateLimited(settings=_test_settings(), client=_MockClient(models)),
        BatchConfiguration(batch_size=2, max_retries=2, initial_retry_delay=0.01, max_retry_delay=0.02),
    )
    recs_ex, fails_ex, rep_ex = asyncio.run(proc_exhaust.process_chunks([_make_chunk(1)]))
    assert len(recs_ex) == 0 and len(fails_ex) == 1 and fails_ex[0].attempt_count == 3 and rep_ex.retry_attempts == 2


def test_permanent_error_quota_abort_partial_failure_and_cancellation() -> None:
    models = _ConfigurableMockModels()

    # Auth error -> 0 retries
    class _AuthFailProvider(GeminiEmbeddingService):
        def __init__(self) -> None:
            super().__init__(settings=_test_settings(), client=_MockClient(models))
            self.calls = 0

        async def embed_documents(self, texts: list[str]):
            self.calls += 1
            raise AuthenticationError("Bad key", status_code=401)

    auth_p = _AuthFailProvider()
    proc_auth = BatchProcessor(auth_p, BatchConfiguration(batch_size=2, max_retries=3, initial_retry_delay=0.01))
    _, fails_a, rep_a = asyncio.run(proc_auth.process_chunks([_make_chunk(1)]))
    assert auth_p.calls == 1 and len(fails_a) == 1 and rep_a.aborted_due_to_quota_or_billing is True

    # Partial batch failure + daily quota abort
    class _PartialQuotaProvider(GeminiEmbeddingService):
        def __init__(self) -> None:
            super().__init__(settings=_test_settings(), client=_MockClient(models))
            self.calls = 0

        async def embed_documents(self, texts: list[str]):
            self.calls += 1
            if self.calls == 2:
                raise DailyQuotaExhaustedError("Daily RPD exhausted", status_code=429)
            return await super().embed_documents(texts)

    proc_pq = BatchProcessor(
        _PartialQuotaProvider(),
        BatchConfiguration(batch_size=2, max_concurrency=1, max_retries=2, initial_retry_delay=0.01),
    )
    recs_pq, fails_pq, rep_pq = asyncio.run(proc_pq.process_chunks([_make_chunk(i) for i in range(6)]))
    assert len(recs_pq) == 2
    assert len(fails_pq) == 4
    assert rep_pq.aborted_due_to_quota_or_billing is True
    assert rep_pq.skipped_records == 4

    # Cancellation propagation
    class _SlowProvider(GeminiEmbeddingService):
        async def embed_documents(self, texts: list[str]):
            await asyncio.sleep(5.0)
            return []

    async def cancel_test() -> None:
        proc_slow = BatchProcessor(_SlowProvider(settings=_test_settings(), client=_MockClient(models)))
        task = asyncio.create_task(proc_slow.process_chunks([_make_chunk(1)]))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_test())


def test_live_mode_statistics_and_shared_request_budget() -> None:
    models = _ConfigurableMockModels()
    service = GeminiEmbeddingService(settings=_test_settings(), client=_MockClient(models))
    proc = BatchProcessor(
        service,
        BatchConfiguration(batch_size=2, max_concurrency=1, max_retries=0, max_api_requests=1),
        execution_mode="live",
    )
    recs, fails, rep = asyncio.run(proc.process_chunks([_make_chunk(i) for i in range(4)]))
    assert len(recs) == 2
    assert len(fails) == 2
    assert rep.actual_api_request_count == 1
    assert rep.mock_provider_request_count == 0
    assert rep.total_provider_invocation_count == 1
    assert rep.aborted_due_to_quota_or_billing is True
