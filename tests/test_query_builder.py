import pytest

from app.ai.rag.query_builder import RetrievalQueryBuilder
from app.schemas.retrieval import RetrievalFilters, RetrievalRequest


def test_deterministic_query_construction_and_hash() -> None:
    req = RetrievalRequest(
        retrieval_purpose="internal_assessment",
        job_role="Generative AI Developer",
        required_competency="Vector Search",
        target_skill="RAG",
        difficulty="medium",
        knowledge_gap="vector similarity and semantic search",
    )
    q1 = RetrievalQueryBuilder.build(req)
    q2 = RetrievalQueryBuilder.build(req)

    assert q1.query_text == q2.query_text
    assert q1.query_text_hash == q2.query_text_hash
    assert "Role: Generative AI Developer" in q1.query_text
    assert "Skill: RAG" in q1.query_text
    assert "Difficulty: medium" in q1.query_text


def test_pii_and_secret_redaction_in_query_builder() -> None:
    req = RetrievalRequest(
        retrieval_purpose="candidate_resource",
        explicit_query="Help candidate alice@example.com phone 555-123-4567 key AIzaSyAbCdEf1234567890",
    )
    q = RetrievalQueryBuilder.build(req)
    assert "alice@example.com" not in q.query_text
    assert "555-123-4567" not in q.query_text
    assert "AIzaSy" not in q.query_text
    assert "[redacted]" in q.query_text


def test_query_builder_rejects_empty_context() -> None:
    with pytest.raises(ValueError):
        RetrievalQueryBuilder.build(
            RetrievalRequest(retrieval_purpose="candidate_question", explicit_query="  ", filters=RetrievalFilters())
        )
