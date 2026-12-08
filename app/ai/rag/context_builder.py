from app.ai.rag.token_counter import TokenCounter
from app.schemas.retrieval import (
    CandidateQuestionItem,
    RetrievalContext,
    RetrievalPurpose,
    RetrievedQuestion,
    RetrievedResource,
)


class RetrievalContextBuilder:
    """Constructs token-bounded, boundary-preserved prompt contexts with strict visibility separation."""

    def __init__(self, token_counter: TokenCounter | None = None) -> None:
        self.token_counter = token_counter or TokenCounter()

    @staticmethod
    def _format_internal_question(q: RetrievedQuestion) -> str:
        concepts = ", ".join(q.expected_concepts) if q.expected_concepts else "None"
        hints = "; ".join(q.follow_up_hints) if q.follow_up_hints else "None"
        return (
            f"[Question {q.question_id} | source={q.document_id}/{q.chunk_id} | "
            f"skill={q.skill} | difficulty={q.difficulty} | review={q.review_status} | "
            f"similarity={q.similarity:.4f}]\n"
            f"Prompt: {q.question_text}\n"
            f"Reference Answer: {q.reference_answer}\n"
            f"Expected Concepts: {concepts}\n"
            f"Follow-up Hints: {hints}"
        )

    @staticmethod
    def _format_candidate_question(q: CandidateQuestionItem) -> str:
        return (
            f"[Question {q.question_id} | domain={q.domain} | skill={q.skill} | "
            f"difficulty={q.difficulty}]\n"
            f"Title: {q.title}\n"
            f"Prompt: {q.question_text}"
        )

    @staticmethod
    def _format_candidate_resource(r: RetrievedResource) -> str:
        return (
            f"[Resource {r.resource_id} | skill={r.skill} | difficulty={r.difficulty} | "
            f"type={r.resource_type} | cost={r.cost}]\n"
            f"Title: {r.title}\n"
            f"URL: {r.url}\n"
            f"Summary: {r.description}"
        )

    def build(
        self,
        retrieval_purpose: RetrievalPurpose,
        token_budget: int,
        questions: list[RetrievedQuestion] | None = None,
        candidate_questions: list[CandidateQuestionItem] | None = None,
        resources: list[RetrievedResource] | None = None,
    ) -> RetrievalContext:
        """Assemble bounded context preserving whole-record boundaries (heuristic token estimate)."""
        blocks: list[tuple[str, str]] = []
        if retrieval_purpose == "internal_assessment":
            for q in questions or []:
                blocks.append((q.question_id, self._format_internal_question(q)))
        elif retrieval_purpose == "candidate_question":
            for cq in candidate_questions or []:
                blocks.append((cq.question_id, self._format_candidate_question(cq)))
        elif retrieval_purpose == "candidate_resource":
            for r in resources or []:
                blocks.append((r.resource_id, self._format_candidate_resource(r)))

        included_ids: list[str] = []
        dropped_ids: list[str] = []
        included_texts: list[str] = []

        for record_id, block_text in blocks:
            candidate_text = "\n\n---\n\n".join(included_texts + [block_text])
            est_tokens = self.token_counter.count_tokens(candidate_text)
            if est_tokens <= token_budget:
                included_ids.append(record_id)
                included_texts.append(block_text)
            else:
                dropped_ids.append(record_id)

        final_text = "\n\n---\n\n".join(included_texts)
        final_tokens = self.token_counter.count_tokens(final_text) if final_text else 0
        if not blocks:
            reason: str | None = "no_matching_records"
        elif not included_ids:
            reason = "token_budget_exceeded_for_all_records"
        elif dropped_ids:
            reason = "token_budget_reached_partial_drop"
        else:
            reason = None
        return RetrievalContext(
            retrieval_purpose=retrieval_purpose,
            context_text=final_text,
            estimated_tokens=final_tokens,
            token_budget=token_budget,
            token_count_is_heuristic=True,
            included_count=len(included_ids),
            dropped_count=len(dropped_ids),
            is_empty=(len(included_ids) == 0),
            budget_exhaustion_reason=reason,
            included_record_ids=included_ids,
            dropped_record_ids=dropped_ids,
            boundary_preserved=True,
        )
