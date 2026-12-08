import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import ValidationError

from app.database.repositories import CatalogRepository
from app.database.vector_store import VectorStore, compute_embedding_config_hash
from app.schemas.embedding import EmbeddingRecord


def _valid_record(chunk_id: str = "doc_q_001_c000") -> EmbeddingRecord:
    return EmbeddingRecord(
        chunk_id=chunk_id,
        document_id="doc_q_001",
        source_record_id="q_001",
        embedding_text_hash="a" * 64,
        embedding=[1.0] + [0.0] * 767,
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=768,
        task_type="RETRIEVAL_DOCUMENT",
        token_count=42,
        token_count_method="heuristic_subword_bpe_regex_v1",
        review_status="requires_human_review",
        visibility="internal_assessment_only",
    )


class _SpyCursor:
    def __init__(self, fetchone_val=None, fetchall_val=None) -> None:
        self.executed: list[tuple[str, object]] = []
        self._fetchone_val = fetchone_val
        self._fetchall_val = fetchall_val or []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def execute(self, sql: str, params=None) -> None:
        self.executed.append((sql, params))

    async def fetchone(self):
        return self._fetchone_val

    async def fetchall(self):
        return self._fetchall_val


class _SpyConn:
    def __init__(self, cursor: _SpyCursor) -> None:
        self._cursor = cursor

    def cursor(self, row_factory=None):
        return self._cursor


def test_vector_validation_rejects_bad_dims_nan_inf_and_zero() -> None:
    rec = _valid_record()
    assert VectorStore.validate_record(rec).chunk_id == "doc_q_001_c000"

    bad_dim = rec.model_dump()
    bad_dim["embedding"] = [1.0, 2.0]
    with pytest.raises(ValidationError):
        VectorStore.validate_record(bad_dim)

    bad_nan = rec.model_dump()
    bad_nan["embedding"] = [float("nan")] + [0.0] * 767
    with pytest.raises(ValidationError):
        VectorStore.validate_record(bad_nan)

    bad_zero = rec.model_dump()
    bad_zero["embedding"] = [0.0] * 768
    with pytest.raises(ValidationError):
        VectorStore.validate_record(bad_zero)


def test_parameterized_upsert_and_stale_detection() -> None:
    cur = _SpyCursor(fetchone_val=("11111111-1111-1111-1111-111111111111",))
    conn = _SpyConn(cur)

    with patch("app.database.vector_store.register_pgvector_adapter", new=AsyncMock()):
        emb_id = asyncio.run(VectorStore.upsert_embedding(conn, _valid_record()))
    assert emb_id == "11111111-1111-1111-1111-111111111111"
    sql, params = cur.executed[0]
    assert "ON CONFLICT (chunk_id, embedding_config_hash)" in sql
    assert "%s" in sql
    assert params[0] == "doc_q_001_c000"

    cfg_hash = compute_embedding_config_hash("gemini", "gemini-embedding-001", 768, "RETRIEVAL_DOCUMENT")
    cur_stale = _SpyCursor(fetchall_val=[("doc_q_002_c000",)])
    stale_ids = asyncio.run(VectorStore.detect_stale_embeddings(_SpyConn(cur_stale), cfg_hash))
    assert stale_ids == ["doc_q_002_c000"]


def test_candidate_safe_resource_projection() -> None:
    cur = _SpyCursor(fetchall_val=[{"resource_id": "res_01", "skill": "python", "title": "Docs"}])
    rows = asyncio.run(CatalogRepository.list_candidate_safe_resources(_SpyConn(cur), skill="python"))
    assert len(rows) == 1
    sql, params = cur.executed[0]
    assert "visibility = 'candidate_safe'" in sql
    assert "reference_answer" not in sql
    assert "embedding_text" not in sql
    assert params == ("python",)
