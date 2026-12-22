"""Phase 6.4 RAG-powered InterviewQuestionGenerator with LangChain and rubric consistency."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
import hashlib
from typing import Any

from langchain_core.runnables import RunnableLambda
from psycopg import AsyncConnection

from app.ai.core.langchain_adapter import create_structured_prompt_chain
from app.ai.prompts.registry import PromptRegistry
from app.ai.prompts.templates.core_ai import (
    QUESTION_GENERATION_PROMPT_ID,
    QUESTION_GENERATION_PROMPT_VERSION,
    register_core_ai_templates,
)
from app.ai.rag.data_validator import validate_question_quality
from app.ai.rag.embeddings.embedding_service import EmbeddingProvider
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.ai.security.output_validator import OutputSecurityValidator
from app.schemas.core_ai import (
    InternalGeneratedQuestion,
    LLMQuestionFormulationOutput,
    QuestionGenerationRequest,
)
from app.schemas.question import DifficultyLevel
from app.schemas.retrieval import (
    RetrievalFilters,
    RetrievalRequest,
    RetrievedQuestion,
    normalize_domain_filter,
)
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService

RubricResolver = Callable[[str], Awaitable[str | None]]

_DIFFICULTY_FALLBACK_ORDER: dict[DifficultyLevel, tuple[DifficultyLevel, ...]] = {
    "easy": ("easy", "medium"),
    "medium": ("medium", "easy", "hard"),
    "hard": ("hard", "medium"),
}


def normalize_question_text(text: str) -> str:
    """Normalize question text for deterministic duplicate detection."""
    return " ".join(text.strip().lower().split())


def is_duplicate_question(
    *,
    question_id: str | None,
    question_text: str,
    asked_question_ids: list[str],
    previous_question_texts: list[str],
) -> bool:
    """Reusable duplicate check compatible with future MCP check_duplicate_question tool."""
    if question_id is not None and question_id in set(asked_question_ids):
        return True
    normalized_candidate = normalize_question_text(question_text)
    if not normalized_candidate:
        return True
    normalized_history = {normalize_question_text(t) for t in previous_question_texts}
    return normalized_candidate in normalized_history


def _validate_reformulation(
    original: RetrievedQuestion,
    reformulated: LLMQuestionFormulationOutput,
    *,
    asked_question_ids: list[str],
    previous_question_texts: list[str],
    output_validator: OutputSecurityValidator,
) -> tuple[bool, str | None]:
    """Validate that an LLM-reformulated question is safe, non-duplicate, and scope-preserving."""
    if not reformulated.preserves_original_scope:
        return False, "llm_reformulation_scope_mismatch"

    if is_duplicate_question(
        question_id=None,
        question_text=reformulated.question_text,
        asked_question_ids=asked_question_ids,
        previous_question_texts=[*previous_question_texts],
    ):
        return False, "llm_reformulation_duplicate"

    # Prevent reference-answer leakage into candidate-facing question
    q_ok, q_reason = validate_question_quality(
        reformulated.question_text, reference_answer=original.reference_answer
    )
    if not q_ok:
        return False, f"llm_reformulation_{q_reason}"

    sec_result = output_validator.validate(texts=(reformulated.question_text,))
    if not sec_result.passed or sec_result.leakage_detected:
        return False, "llm_reformulation_security_rejected"

    if original.expected_concepts:
        orig_tokens = {
            tok.strip(".,:;?!()[]{}").lower()
            for concept in original.expected_concepts
            for tok in concept.split()
            if len(tok.strip(".,:;?!()[]{}")) >= 3
        }
        q_tokens = {
            tok.strip(".,:;?!()[]{}").lower()
            for tok in reformulated.question_text.split()
        }
        target_tokens = {
            tok.strip(".,:;?!()[]{}").lower()
            for c in reformulated.target_concepts
            for tok in c.split()
        }
        if orig_tokens and not (orig_tokens & (q_tokens | target_tokens)):
            return False, "llm_reformulation_concept_drift"

    return True, None


class InterviewQuestionGenerator:
    """RAG-powered question generator with rubric validation, duplicate guard, and LLM adaptation."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        rubric_resolver: RubricResolver,
        llm_service: LLMService | None = None,
        prompt_registry: PromptRegistry | None = None,
        output_validator: OutputSecurityValidator | None = None,
        top_k: int = 5,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._rubric_resolver = rubric_resolver
        self._llm_service = llm_service
        self._prompt_registry = register_core_ai_templates(prompt_registry)
        self._output_validator = output_validator or OutputSecurityValidator()
        self._top_k = top_k

    async def _select_candidate_with_fallback(
        self,
        request: QuestionGenerationRequest,
        *,
        canonical_domain: str,
        query_text: str,
        conn: AsyncConnection[Any],
        embedding_provider: EmbeddingProvider | None,
        embedding_quota_manager: QuotaManager | None,
        precomputed_query_vector: list[float] | None,
    ) -> tuple[RetrievedQuestion | None, str | None, DifficultyLevel, str | None]:
        for candidate_diff in _DIFFICULTY_FALLBACK_ORDER[request.difficulty]:
            retrieval_req = RetrievalRequest(
                retrieval_purpose="internal_assessment",
                target_skill=request.skill,
                difficulty=candidate_diff,
                knowledge_gap=request.knowledge_gap,
                explicit_query=query_text,
                filters=RetrievalFilters(
                    domain=canonical_domain,
                    difficulty=candidate_diff,
                    document_type="question_document",
                    excluded_question_ids=list(request.asked_question_ids),
                    top_k=self._top_k,
                ),
            )
            retrieval_result = await self._retrieval_service.retrieve(
                retrieval_req,
                conn=conn,
                provider=embedding_provider,
                quota_manager=embedding_quota_manager,
                precomputed_query_vector=precomputed_query_vector,
            )
            for q in retrieval_result.questions:
                if is_duplicate_question(
                    question_id=q.question_id,
                    question_text=q.question_text,
                    asked_question_ids=request.asked_question_ids,
                    previous_question_texts=request.previous_question_texts,
                ):
                    continue
                if not q.reference_answer or not q.reference_answer.strip():
                    continue
                if not validate_question_quality(q.question_text, reference_answer=q.reference_answer)[0]:
                    continue
                rubric_id = await self._rubric_resolver(q.question_id)
                if not rubric_id or not rubric_id.strip():
                    continue
                fallback = (
                    f"No eligible question at '{request.difficulty}'; selected '{candidate_diff}'."
                    if candidate_diff != request.difficulty
                    else None
                )
                return q, rubric_id.strip(), candidate_diff, fallback
        return None, None, request.difficulty, None

    async def _try_formulate_with_llm(
        self,
        request: QuestionGenerationRequest,
        selected: RetrievedQuestion,
        *,
        selected_difficulty: DifficultyLevel,
    ) -> tuple[str | None, str | None]:
        assert self._llm_service is not None
        chain = create_structured_prompt_chain(
            self._prompt_registry,
            self._llm_service,
            prompt_id=QUESTION_GENERATION_PROMPT_ID,
            version=QUESTION_GENERATION_PROMPT_VERSION,
            response_model=LLMQuestionFormulationOutput,
        )
        llm_resp = await chain.ainvoke(
            {
                "skill": request.skill,
                "seniority": request.seniority,
                "difficulty": selected_difficulty,
                "knowledge_gap": request.knowledge_gap or "none",
                "source_question_context": (
                    f"Question: {selected.question_text}\n"
                    f"Expected Concepts: {', '.join(selected.expected_concepts)}"
                ),
                "previous_question_history": "\n".join(request.previous_question_texts) or "none",
            }
        )
        parsed = llm_resp.parsed
        is_valid, reject_reason = _validate_reformulation(
            selected,
            parsed,
            asked_question_ids=request.asked_question_ids,
            previous_question_texts=request.previous_question_texts,
            output_validator=self._output_validator,
        )
        return (parsed.question_text, None) if is_valid else (None, reject_reason)

    async def generate(
        self,
        request: QuestionGenerationRequest,
        *,
        conn: AsyncConnection[Any],
        embedding_provider: EmbeddingProvider | None = None,
        embedding_quota_manager: QuotaManager | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> InternalGeneratedQuestion:
        """Retrieve, validate rubric linkage, optionally formulate, and return internal question."""
        canonical_domain = normalize_domain_filter(request.domain) or request.domain
        query_parts = [request.skill, canonical_domain, request.difficulty]
        if request.knowledge_gap:
            query_parts.append(request.knowledge_gap)
        query_text = " ".join(part.strip() for part in query_parts if part.strip())

        selected, rubric_id, selected_diff, fallback = await self._select_candidate_with_fallback(
            request,
            canonical_domain=canonical_domain,
            query_text=query_text,
            conn=conn,
            embedding_provider=embedding_provider,
            embedding_quota_manager=embedding_quota_manager,
            precomputed_query_vector=precomputed_query_vector,
        )
        if selected is None or rubric_id is None:
            return InternalGeneratedQuestion(
                question_id=f"exhausted_{request.competency_id}_r{request.round_number}",
                source_question_id=None,
                competency_id=request.competency_id,
                skill=request.skill,
                question_text=f"No eligible non-duplicate questions remain for {request.skill}.",
                difficulty=request.difficulty,
                question_type="exhausted",
                reference_answer=None,
                expected_concepts=[],
                rubric_id=None,
                source_ids=[],
                generation_method="exhausted",
                fallback_reason="retrieval_exhausted",
            )

        if request.use_llm_formulation and self._llm_service is not None:
            formulated_text, reject_reason = await self._try_formulate_with_llm(
                request,
                selected,
                selected_difficulty=selected_diff,
            )
            if formulated_text is not None:
                digest = hashlib.sha256(formulated_text.encode("utf-8")).hexdigest()[:8]
                return InternalGeneratedQuestion(
                    question_id=f"{selected.question_id}_llm_{digest}",
                    source_question_id=selected.question_id,
                    competency_id=request.competency_id,
                    skill=request.skill,
                    question_text=formulated_text,
                    difficulty=selected_diff,
                    question_type="technical",
                    reference_answer=selected.reference_answer,
                    expected_concepts=list(selected.expected_concepts),
                    rubric_id=rubric_id,
                    source_ids=[selected.question_id, selected.document_id],
                    generation_method="llm_reformulated",
                    fallback_reason=fallback,
                )
            fallback = f"{fallback}; {reject_reason}" if fallback else reject_reason

        return InternalGeneratedQuestion(
            question_id=selected.question_id,
            source_question_id=selected.question_id,
            competency_id=request.competency_id,
            skill=request.skill,
            question_text=selected.question_text,
            difficulty=selected_diff,
            question_type="technical",
            reference_answer=selected.reference_answer,
            expected_concepts=list(selected.expected_concepts),
            rubric_id=rubric_id,
            source_ids=[selected.question_id, selected.document_id],
            generation_method="retrieval_selected",
            fallback_reason=fallback,
        )

    def as_runnable(
        self,
        *,
        conn: AsyncConnection[Any],
        embedding_provider: EmbeddingProvider | None = None,
        embedding_quota_manager: QuotaManager | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> RunnableLambda[QuestionGenerationRequest, InternalGeneratedQuestion]:
        """Expose async question generation as a langchain-core RunnableLambda."""

        async def _invoke(req: QuestionGenerationRequest) -> InternalGeneratedQuestion:
            return await self.generate(
                req,
                conn=conn,
                embedding_provider=embedding_provider,
                embedding_quota_manager=embedding_quota_manager,
                precomputed_query_vector=precomputed_query_vector,
            )

        return RunnableLambda(_invoke, name="interview_question_generator")
