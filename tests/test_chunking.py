import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.ai.rag.chunking import DocumentChunker, compute_sha256
from app.ai.rag.document_generator import DocumentGenerator
from app.ai.rag.token_counter import TokenCounter
from app.schemas.chunk import ChunkRecord


def _sample_question_doc() -> dict:
    gen = DocumentGenerator("data/processed")
    gen.load_curated_datasets()
    return gen.build_question_document(gen.questions[0])


def _sample_resource_doc() -> dict:
    gen = DocumentGenerator("data/processed")
    gen.load_curated_datasets()
    return gen.build_resource_document(gen.resources[0])


def test_atomic_question_and_resource_chunking() -> None:
    chunker = DocumentChunker(target_chunk_tokens=512, soft_max_chunk_tokens=1024)
    q_doc = _sample_question_doc()
    r_doc = _sample_resource_doc()

    q_chunks, q_oversized = chunker.chunk_document(q_doc)
    r_chunks, r_oversized = chunker.chunk_document(r_doc)

    assert not q_oversized and not r_oversized
    assert len(q_chunks) == 1
    assert len(r_chunks) == 1
    assert q_chunks[0]["chunking_strategy"] == "atomic_record"
    assert r_chunks[0]["chunking_strategy"] == "atomic_record"
    assert q_chunks[0]["visibility"] == "internal_assessment_only"
    assert r_chunks[0]["visibility"] == "candidate_safe"
    assert q_chunks[0]["review_status"] == q_doc["review_status"]
    assert q_chunks[0]["parent_document_hash"] == q_doc["content_hash"]


def test_oversized_document_splitting_and_code_block_preservation() -> None:
    long_code = "\n".join(f"def fn_{i}(x):\n    return x + {i}" for i in range(40))
    long_content = (
        "# INTERVIEW QUESTION: q_big_01\n\n"
        "## Candidate Prompt\nExplain Python closures and decorators in detail.\n\n"
        "## Internal Assessment Context (DO NOT EXPOSE TO CANDIDATE)\n"
        "### Reference Answer\n"
        + ("Closures capture lexical variables across nested function scopes. " * 25)
        + f"\n\n```python\n{long_code}\n```\n\n"
        + "### Expected Concepts\n- lexical scope\n- cell objects\n"
    )
    doc = {
        "document_id": "doc_q_big_01",
        "document_type": "question_document",
        "source_record_id": "q_big_01",
        "title": "[python/python] Explain Python closures",
        "content": long_content,
        "domain": "python",
        "skill": "python",
        "difficulty": "medium",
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
        "content_hash": compute_sha256(long_content),
        "schema_version": "1.0.0",
    }

    chunker = DocumentChunker(target_chunk_tokens=150, soft_max_chunk_tokens=200, fallback_overlap_tokens=16)
    chunks, _oversized = chunker.chunk_document(doc)
    assert len(chunks) > 1
    assert all(c["chunking_strategy"] == "structure_aware_fallback" for c in chunks)
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))

    # Verify char_start/char_end slice exact source text and code fences remain balanced
    for c in chunks:
        sliced = long_content[c["char_start"]:c["char_end"]].strip()
        assert sliced in c["content"]
        assert c["content"].count("```") % 2 == 0
        if c["chunk_index"] > 0:
            assert c["injected_context_prefix"]


def test_token_counter_unicode_code_and_empty() -> None:
    tc = TokenCounter()
    assert tc.count_tokens("") == 0
    assert tc.count_tokens("   \n\t ") == 0
    assert tc.count_tokens("def hello_world(x: int) -> int: return x + 1") > 5
    assert tc.count_tokens("PostgreSQL + pgvector 🚀 — unicode test") > 3
    stats = tc.batch_stats(["hello world", "SELECT 1;"])
    assert stats["count"] == 2
    assert stats["is_exact_api_count"] is False


def test_empty_content_and_unsafe_visibility_rejected() -> None:
    q_doc = _sample_question_doc()
    chunker = DocumentChunker()
    chunks, _ = chunker.chunk_document(q_doc)
    bad = dict(chunks[0])
    bad["visibility"] = "candidate_safe"
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate(bad)

    bad_empty = dict(chunks[0])
    bad_empty["content"] = "   "
    with pytest.raises(ValidationError):
        ChunkRecord.model_validate(bad_empty)


def test_embedding_text_excludes_reference_answer_and_urls() -> None:
    q_doc = _sample_question_doc()
    r_doc = _sample_resource_doc()
    chunker = DocumentChunker()

    q_chunks, _ = chunker.chunk_document(q_doc)
    r_chunks, _ = chunker.chunk_document(r_doc)

    assert "DO NOT EXPOSE TO CANDIDATE" not in q_chunks[0]["embedding_text"]
    assert "### Reference Answer" not in q_chunks[0]["embedding_text"]
    assert "https://" not in r_chunks[0]["embedding_text"]


def test_idempotent_chunking_and_validation_on_full_corpus() -> None:
    q_docs = json.loads(Path("data/documents/question_documents.json").read_text(encoding="utf-8"))
    r_docs = json.loads(Path("data/documents/resource_documents.json").read_text(encoding="utf-8"))

    chunker = DocumentChunker()
    q1, _ = chunker.chunk_documents(q_docs)
    r1, _ = chunker.chunk_documents(r_docs)
    q2, _ = chunker.chunk_documents(q_docs)
    r2, _ = chunker.chunk_documents(r_docs)

    assert q1 == q2
    assert r1 == r2

    report = chunker.validate_chunks(q1 + r1, q_docs + r_docs)
    assert report["is_valid"] is True
    assert report["duplicate_chunk_count"] == 0
    assert report["error_count"] == 0
    assert report["visibility_distribution"] == {"internal_assessment_only": 100, "candidate_safe": 30}
