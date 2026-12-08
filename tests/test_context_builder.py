from app.ai.rag.context_builder import RetrievalContextBuilder
from app.schemas.retrieval import CandidateQuestionItem, RetrievedQuestion, RetrievedResource


def _sample_question(idx: int) -> RetrievedQuestion:
    return RetrievedQuestion(
        question_id=f"q_{idx:03d}",
        chunk_id=f"chk_q_{idx:03d}_00",
        document_id=f"doc_q_{idx:03d}",
        title=f"Question {idx}",
        question_text=f"Explain concept {idx} in retrieval augmented generation pipelines in detail.",
        reference_answer=f"SECRET_REF_ANSWER_{idx}: Detailed internal assessment answer with scoring points.",
        expected_concepts=["embeddings", "cosine similarity"],
        follow_up_hints=["How does normalization help?"],
        domain="Generative AI",
        skill="RAG",
        difficulty="medium",
        role_tags=["Generative AI Developer"],
        review_status="reviewed",
        similarity=0.9 - idx * 0.05,
    )


def test_internal_vs_candidate_question_context_isolation() -> None:
    builder = RetrievalContextBuilder()
    internal = builder.build("internal_assessment", token_budget=2048, questions=[_sample_question(1)])
    assert "SECRET_REF_ANSWER_1" in internal.context_text
    assert "Expected Concepts:" in internal.context_text
    assert internal.token_count_is_heuristic is True

    candidate = builder.build(
        "candidate_question",
        token_budget=2048,
        candidate_questions=[
            CandidateQuestionItem(
                question_id="q_001",
                title="Question 1",
                question_text="Explain concept 1 in retrieval augmented generation pipelines.",
                domain="Generative AI",
                skill="RAG",
                difficulty="medium",
                similarity=0.9,
            )
        ],
    )
    assert "SECRET_REF_ANSWER_1" not in candidate.context_text
    assert "Reference Answer" not in candidate.context_text
    assert "Expected Concepts" not in candidate.context_text


def test_candidate_resource_context_and_token_budget_boundaries() -> None:
    builder = RetrievalContextBuilder()
    resources = [
        RetrievedResource(
            resource_id=f"res_{i:03d}",
            title=f"Resource {i}",
            url=f"https://example.com/r/{i}",
            skill="Python",
            difficulty="easy",
            resource_type="documentation",
            cost="free",
            description="A comprehensive free learning guide covering Python fundamentals and async IO.",
            review_status="reviewed",
            similarity=0.85,
        )
        for i in range(1, 6)
    ]
    ctx = builder.build("candidate_resource", token_budget=120, resources=resources)
    assert ctx.estimated_tokens <= 120
    assert ctx.boundary_preserved is True
    assert ctx.included_count >= 1
    assert ctx.dropped_count >= 1
    assert ctx.is_empty is False
    assert ctx.budget_exhaustion_reason == "token_budget_reached_partial_drop"

    exhausted = builder.build("candidate_resource", token_budget=10, resources=resources)
    assert exhausted.included_count == 0
    assert exhausted.dropped_count == 5
    assert exhausted.is_empty is True
    assert exhausted.budget_exhaustion_reason == "token_budget_exceeded_for_all_records"
