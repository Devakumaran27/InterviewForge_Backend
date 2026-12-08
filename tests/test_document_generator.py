import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.ai.rag.data_preprocessor import DataPreprocessor
from app.ai.rag.document_generator import DocumentGenerator, compute_sha256


def _sample_question(qid: str = "q_cur_test00000001") -> dict:
    q_text = "How does pgvector HNSW differ from IVFFlat?"
    return {
        "question_id": qid,
        "domain": "rag_vector_db",
        "skill": "pgvector",
        "role_tags": ["Generative AI Developer"],
        "difficulty": "medium",
        "question_type": "conceptual",
        "question_text": q_text,
        "reference_answer": "HNSW builds a proximity graph with no training step; IVFFlat uses k-means lists.",
        "expected_concepts": ["HNSW graph", "IVFFlat lists"],
        "follow_up_hints": ["Which operator class is used for cosine distance?"],
        "source": {
            "source_name": "Official Docs Curated (pgvector)",
            "source_url": "https://github.com/pgvector/pgvector",
            "license": "Original (Project-Authored, Docs-Grounded)",
            "attribution": "InterviewForge AI",
            "requires_human_review": True,
            "review_status": "requires_human_review",
            "content_hash": DataPreprocessor.compute_content_hash(q_text),
        },
    }


def _sample_resource(rid: str = "res_test_01") -> dict:
    return {
        "resource_id": rid,
        "skill": "pgvector",
        "difficulty": "medium",
        "title": "pgvector Official Docs",
        "url": "https://github.com/pgvector/pgvector",
        "resource_type": "documentation",
        "cost": "free",
    }


def test_valid_question_document_generation() -> None:
    gen = DocumentGenerator("data/processed")
    doc = gen.build_question_document(_sample_question())
    assert doc["document_id"] == "doc_q_cur_test00000001"
    assert doc["document_type"] == "question_document"
    assert doc["visibility"] == "internal_assessment_only"
    assert doc["contains_reference_answer"] is True
    assert doc["review_status"] == "requires_human_review"
    assert doc["source_record_id"] == "q_cur_test00000001"
    assert doc["source"]["source_file"] == "data/processed/mvp_questions.json"
    assert doc["content_hash"] == compute_sha256(doc["content"])


def test_valid_resource_document_generation() -> None:
    gen = DocumentGenerator("data/processed")
    doc = gen.build_resource_document(_sample_resource())
    assert doc["document_id"] == "doc_res_test_01"
    assert doc["document_type"] == "resource_document"
    assert doc["visibility"] == "candidate_safe"
    assert doc["contains_reference_answer"] is False
    assert doc["domain"] == "rag_vector_db"
    assert doc["skill"] == "pgvector"
    assert doc["content_hash"] == compute_sha256(doc["content"])


def test_missing_required_fields_raises() -> None:
    gen = DocumentGenerator("data/processed")
    bad_q = _sample_question()
    del bad_q["reference_answer"]
    with pytest.raises(ValidationError):
        gen.build_question_document(bad_q)

    bad_res = _sample_resource()
    del bad_res["url"]
    with pytest.raises(ValidationError):
        gen.build_resource_document(bad_res)


def test_stable_identifiers_and_deterministic_hashes() -> None:
    gen = DocumentGenerator("data/processed")
    q = _sample_question()
    doc1 = gen.build_question_document(q)
    doc2 = gen.build_question_document(q)
    assert doc1["document_id"] == doc2["document_id"]
    assert doc1["content_hash"] == doc2["content_hash"]
    assert doc1 == doc2


def test_duplicate_document_detection() -> None:
    gen = DocumentGenerator("data/processed")
    doc = gen.build_question_document(_sample_question())
    report = gen.validate_documents([doc, doc], [])
    assert report["is_valid"] is False
    assert report["duplicate_id_count"] == 1
    assert report["duplicate_hash_count"] == 1


def test_evaluation_dataset_excluded_and_review_preserved() -> None:
    gen = DocumentGenerator("data/processed")
    gen.load_curated_datasets()
    q_docs = gen.generate_question_documents()
    r_docs = gen.generate_resource_documents()
    report = gen.validate_documents(q_docs, r_docs)

    assert report["is_valid"] is True
    assert report["question_documents_count"] == 100
    assert report["resource_documents_count"] == 30
    assert report["total_documents_count"] == 130
    assert report["evaluation_documents_count"] == 0
    assert any(d["review_status"] == "requires_human_review" for d in q_docs)
    assert all(d["visibility"] == "internal_assessment_only" for d in q_docs)
    assert all(d["visibility"] == "candidate_safe" for d in r_docs)


def test_idempotent_regeneration_and_raw_preservation(tmp_path: Path) -> None:
    raw_dir = Path("data/raw")
    raw_before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(raw_dir.iterdir())
        if p.is_file()
    }

    docs_dir = tmp_path / "documents"
    reports_dir = tmp_path / "reports"

    gen = DocumentGenerator("data/processed")
    r1 = gen.generate_and_save(docs_dir, reports_dir)
    q_bytes_1 = (docs_dir / "question_documents.json").read_bytes()
    res_bytes_1 = (docs_dir / "resource_documents.json").read_bytes()

    r2 = gen.generate_and_save(docs_dir, reports_dir)
    q_bytes_2 = (docs_dir / "question_documents.json").read_bytes()
    res_bytes_2 = (docs_dir / "resource_documents.json").read_bytes()

    assert r1 == r2
    assert q_bytes_1 == q_bytes_2
    assert res_bytes_1 == res_bytes_2

    raw_after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(raw_dir.iterdir())
        if p.is_file()
    }
    assert raw_before == raw_after
