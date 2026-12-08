import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ai.rag.retriever import SemanticRetriever
from app.database.vector_store import VectorStore, compute_embedding_config_hash
from app.schemas.retrieval import RetrievalConfiguration, RetrievalFilters


def _unit_vec(val: float = 1.0) -> list[float]:
    v = [0.0] * 768
    v[0] = val
    return v


def _fake_conn(rows: list[dict]) -> tuple[MagicMock, MagicMock]:
    cur = MagicMock()
    cur.execute = AsyncMock()
    cur.fetchall = AsyncMock(return_value=rows)
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=cur)
    ctx.__aexit__ = AsyncMock(return_value=False)
    conn = MagicMock()
    conn.cursor = MagicMock(return_value=ctx)
    return conn, cur


def test_pgvector_parameterized_search_filters_and_similarity_clamping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.database.vector_store.register_vector_async", AsyncMock())
    rows = [
        {
            "chunk_id": "chk_q_001_00",
            "document_id": "doc_q_001",
            "source_record_id": "q_001",
            "document_type": "question_document",
            "title": "RAG Basics",
            "content": "content",
            "domain": "Generative AI",
            "skill": "RAG",
            "difficulty": "medium",
            "role_tags": ["Generative AI Developer"],
            "review_status": "reviewed",
            "visibility": "internal_assessment_only",
            "token_count": 80,
            "embedding_model": "gemini-embedding-001",
            "embedding_dimensions": 768,
            "cosine_distance": 0.0,
            "similarity": 1.000001,  # tests clamping to 1.0
            "question_id": "q_001",
            "resource_id": None,
            "qb_question_text": "What is RAG?",
            "qb_reference_answer": "Internal ref answer",
            "qb_expected_concepts": ["retrieval"],
            "qb_follow_up_hints": ["Ask about chunking"],
        }
    ]
    conn, cur = _fake_conn(rows)
    cfg_hash = compute_embedding_config_hash("gemini", "gemini-embedding-001", 768, "RETRIEVAL_DOCUMENT")

    res = asyncio.run(
        VectorStore.search_similar_chunks(
            conn=conn,
            query_vector=_unit_vec(),
            embedding_provider="gemini",
            embedding_model="gemini-embedding-001",
            embedding_dimensions=768,
            document_config_hash=cfg_hash,
            required_visibility="internal_assessment_only",
            top_k=5,
            domain="Generative AI",
            skill="RAG",
            difficulty="medium",
            role_tags=["Generative AI Developer"],
            excluded_question_ids=["q_999"],
        )
    )
    assert len(res) == 1
    assert res[0]["similarity"] == 1.0
    sql, params = cur.execute.call_args[0]
    assert "e.embedding_text_hash = c.embedding_text_hash" in sql
    assert "c.source_record_id NOT LIKE 'eval_%%'" in sql
    assert "extensions.vector_dims(e.embedding)" in sql
    assert "jsonb_array_elements_text(c.role_tags)" in sql
    assert "ORDER BY cosine_distance ASC, c.chunk_id ASC" in sql
    assert params["required_visibility"] == "internal_assessment_only"
    assert params["excluded_question_ids"] == ["q_999"]
    assert params["role_tags_lower"] == ["generative ai developer"]


def test_retriever_deduplicates_multi_chunk_questions_and_excludes_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "chunk_id": "chk_q_001_00",
            "document_id": "doc_q_001",
            "source_record_id": "q_001",
            "document_type": "question_document",
            "title": "Q1",
            "content": "c1",
            "domain": "GenAI",
            "skill": "RAG",
            "difficulty": "medium",
            "role_tags": [],
            "review_status": "reviewed",
            "visibility": "internal_assessment_only",
            "token_count": 50,
            "embedding_model": "gemini-embedding-001",
            "embedding_dimensions": 768,
            "cosine_distance": 0.1,
            "similarity": 0.9,
            "question_id": "q_001",
            "qb_question_text": "Question 1?",
            "qb_reference_answer": "SECRET_1",
        },
        {
            "chunk_id": "chk_q_001_01",
            "document_id": "doc_q_001",
            "source_record_id": "q_001",
            "document_type": "question_document",
            "title": "Q1",
            "content": "c2",
            "domain": "GenAI",
            "skill": "RAG",
            "difficulty": "medium",
            "role_tags": [],
            "review_status": "reviewed",
            "visibility": "internal_assessment_only",
            "token_count": 50,
            "embedding_model": "gemini-embedding-001",
            "embedding_dimensions": 768,
            "cosine_distance": 0.15,
            "similarity": 0.85,
            "question_id": "q_001",
            "qb_question_text": "Question 1?",
            "qb_reference_answer": "SECRET_1",
        },
        {
            "chunk_id": "chk_q_002_00",
            "document_id": "doc_q_002",
            "source_record_id": "q_002",
            "document_type": "question_document",
            "title": "Q2",
            "content": "c3",
            "domain": "GenAI",
            "skill": "RAG",
            "difficulty": "medium",
            "role_tags": [],
            "review_status": "reviewed",
            "visibility": "internal_assessment_only",
            "token_count": 50,
            "embedding_model": "gemini-embedding-001",
            "embedding_dimensions": 768,
            "cosine_distance": 0.2,
            "similarity": 0.8,
            "question_id": "q_002",
            "qb_question_text": "Question 2?",
            "qb_reference_answer": "SECRET_2",
        },
    ]
    monkeypatch.setattr(VectorStore, "search_similar_chunks", AsyncMock(return_value=rows))
    retriever = SemanticRetriever(RetrievalConfiguration())
    internal_qs, cand_qs, chunks, dup_count = asyncio.run(
        retriever.retrieve_questions(
            conn=MagicMock(),
            query_vector=_unit_vec(),
            filters=RetrievalFilters(excluded_question_ids=["q_002"], top_k=5),
            candidate_safe=True,
        )
    )
    assert internal_qs == []
    assert [q.question_id for q in cand_qs] == ["q_001"]
    assert len(chunks) == 1
    assert dup_count == 2  # duplicate chunk for q_001 + excluded q_002
    assert not hasattr(cand_qs[0], "reference_answer")
