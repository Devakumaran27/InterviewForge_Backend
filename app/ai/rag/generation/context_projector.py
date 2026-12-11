"""Authorized context validation, purpose-specific projection, and fingerprinting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from app.ai.rag.generation.access_policy import ContextAccessPolicy
from app.ai.rag.generation.exceptions import (
    RAGAccessPolicyError,
    RAGContextValidationError,
)
from app.ai.rag.generation.source_registry import GroundingSourceRegistry
from app.ai.rag.token_counter import TokenCounter
from app.schemas.rag_generation import (
    GroundedContext,
    GroundingSource,
    RAGGenerationPurpose,
)
from app.schemas.retrieval import (
    CandidateQuestionItem,
    RetrievalConfiguration,
    RetrievalResult,
    RetrievedChunk,
    RetrievedQuestion,
    RetrievedResource,
)

CONTEXT_CONSTRUCTION_VERSION = "1.0.0"


@dataclass(frozen=True)
class ProjectedBlock:
    """Single authorized, projected context block before budget selection."""

    source_record_id: str
    document_id: str
    chunk_id: str
    document_type: str
    visibility: str
    similarity: float
    review_status: str
    title: str
    approved_url: str | None
    content_hash: str
    block_body: str
    safe_metadata: dict[str, str]
    source_alias: str | None = None


class GroundedContextProjector:
    """Validates retrieval outputs and constructs purpose-isolated grounded context."""

    def __init__(
        self,
        *,
        token_counter: TokenCounter | None = None,
        retrieval_config: RetrievalConfiguration | None = None,
    ) -> None:
        self._token_counter = token_counter or TokenCounter()
        self._retrieval_config = retrieval_config or RetrievalConfiguration()

    def _build_chunk_map(self, chunks: list[RetrievedChunk]) -> dict[str, RetrievedChunk]:
        chunk_map: dict[str, RetrievedChunk] = {}
        for chunk in chunks:
            if chunk.source_record_id in chunk_map:
                raise RAGContextValidationError(
                    f"Duplicate source_record_id '{chunk.source_record_id}' in retrieved chunks."
                )
            if (
                chunk.embedding_model != self._retrieval_config.embedding_model
                or chunk.embedding_dimensions != self._retrieval_config.embedding_dimensions
            ):
                raise RAGContextValidationError(
                    f"Stale or mismatched embedding metadata on chunk '{chunk.chunk_id}'."
                )
            chunk_map[chunk.source_record_id] = chunk
        return chunk_map

    def _project_internal_questions(
        self, retrieval_result: RetrievalResult
    ) -> tuple[list[ProjectedBlock], int]:
        blocks: list[ProjectedBlock] = []
        rejected = 0
        for q in retrieval_result.questions:
            if ContextAccessPolicy.is_evaluation_or_heldout_id(q.question_id) or q.visibility != "internal_assessment_only":
                rejected += 1
                continue
            body = self._format_internal_question(q)
            blocks.append(
                ProjectedBlock(
                    source_record_id=q.question_id,
                    document_id=q.document_id,
                    chunk_id=q.chunk_id,
                    document_type="question_document",
                    visibility=q.visibility,
                    similarity=q.similarity,
                    review_status=q.review_status,
                    title=q.title,
                    approved_url=None,
                    content_hash=self._hash_text(body),
                    block_body=body,
                    safe_metadata={"skill": q.skill, "difficulty": q.difficulty},
                )
            )
        return blocks, rejected

    def _project_candidate_questions(
        self, retrieval_result: RetrievalResult, chunk_map: dict[str, RetrievedChunk]
    ) -> tuple[list[ProjectedBlock], int]:
        if retrieval_result.questions:
            raise RAGAccessPolicyError("Internal question records are forbidden in candidate_question retrieval results.")
        blocks: list[ProjectedBlock] = []
        rejected = 0
        for cq in retrieval_result.candidate_questions:
            chunk = chunk_map.get(cq.question_id)
            if ContextAccessPolicy.is_evaluation_or_heldout_id(cq.question_id) or (
                chunk is not None and chunk.document_type != "question_document"
            ):
                rejected += 1
                continue
            body = self._format_candidate_question(cq)
            blocks.append(
                ProjectedBlock(
                    source_record_id=cq.question_id,
                    document_id=chunk.document_id if chunk else f"doc_{cq.question_id}",
                    chunk_id=chunk.chunk_id if chunk else f"chk_{cq.question_id}",
                    document_type="question_document",
                    visibility="candidate_safe",
                    similarity=cq.similarity,
                    review_status=chunk.review_status if chunk else "requires_human_review",
                    title=cq.title,
                    approved_url=None,
                    content_hash=self._hash_text(body),
                    block_body=body,
                    safe_metadata={"domain": cq.domain, "skill": cq.skill, "difficulty": cq.difficulty},
                )
            )
        return blocks, rejected

    def _project_candidate_resources(
        self, retrieval_result: RetrievalResult, chunk_map: dict[str, RetrievedChunk]
    ) -> tuple[list[ProjectedBlock], int]:
        if retrieval_result.questions:
            raise RAGAccessPolicyError("Internal question records are forbidden in candidate_resource retrieval results.")
        blocks: list[ProjectedBlock] = []
        rejected = 0
        for res in retrieval_result.resources:
            chunk = chunk_map.get(res.resource_id)
            if ContextAccessPolicy.is_evaluation_or_heldout_id(res.resource_id) or (
                chunk is not None and (chunk.visibility != "candidate_safe" or chunk.document_type != "resource_document")
            ):
                rejected += 1
                continue
            body = self._format_candidate_resource(res)
            blocks.append(
                ProjectedBlock(
                    source_record_id=res.resource_id,
                    document_id=chunk.document_id if chunk else f"doc_{res.resource_id}",
                    chunk_id=chunk.chunk_id if chunk else f"chk_{res.resource_id}",
                    document_type="resource_document",
                    visibility="candidate_safe",
                    similarity=res.similarity,
                    review_status=res.review_status,
                    title=res.title,
                    approved_url=res.url,
                    content_hash=self._hash_text(body),
                    block_body=body,
                    safe_metadata={
                        "skill": res.skill,
                        "difficulty": res.difficulty,
                        "resource_type": res.resource_type,
                        "cost": res.cost,
                    },
                )
            )
        return blocks, rejected

    def validate_and_project(
        self,
        retrieval_result: RetrievalResult,
        *,
        purpose: RAGGenerationPurpose,
    ) -> tuple[list[ProjectedBlock], int]:
        """Validate retrieved records and project only purpose-authorized fields."""
        if retrieval_result.retrieval_purpose != purpose.value:
            raise RAGAccessPolicyError(
                f"RetrievalResult purpose '{retrieval_result.retrieval_purpose}' does not match '{purpose.value}'."
            )
        chunk_map = self._build_chunk_map(retrieval_result.chunks)
        blocks: list[ProjectedBlock] = []
        rejected_count = 0
        if purpose == RAGGenerationPurpose.INTERNAL_ASSESSMENT:
            blocks, rejected_count = self._project_internal_questions(retrieval_result)
        elif purpose == RAGGenerationPurpose.CANDIDATE_QUESTION:
            blocks, rejected_count = self._project_candidate_questions(retrieval_result, chunk_map)
        elif purpose == RAGGenerationPurpose.CANDIDATE_RESOURCE:
            blocks, rejected_count = self._project_candidate_resources(retrieval_result, chunk_map)
        blocks.sort(key=lambda b: (-b.similarity, b.source_record_id))
        return blocks, rejected_count

    @staticmethod
    def assign_stable_aliases(blocks: list[ProjectedBlock]) -> list[ProjectedBlock]:
        """Assign immutable per-request S1..Sn aliases prior to filtering or budget reduction."""
        assigned: list[ProjectedBlock] = []
        for idx, blk in enumerate(blocks, start=1):
            alias = blk.source_alias or f"S{idx}"
            assigned.append(
                ProjectedBlock(
                    source_record_id=blk.source_record_id,
                    document_id=blk.document_id,
                    chunk_id=blk.chunk_id,
                    document_type=blk.document_type,
                    visibility=blk.visibility,
                    similarity=blk.similarity,
                    review_status=blk.review_status,
                    title=blk.title,
                    approved_url=blk.approved_url,
                    content_hash=blk.content_hash,
                    block_body=blk.block_body,
                    safe_metadata=blk.safe_metadata,
                    source_alias=alias,
                )
            )
        return assigned

    def build_context(
        self,
        blocks: list[ProjectedBlock],
        *,
        purpose: RAGGenerationPurpose,
        token_budget: int,
        prompt_version: str,
        max_blocks: int | None = None,
        excluded_blocks: list[ProjectedBlock] | None = None,
        request_id: str | None = None,
    ) -> tuple[GroundedContext, GroundingSourceRegistry]:
        """Build token-bounded GroundedContext and GroundingSourceRegistry with stable S1..Sk aliases."""
        registry = GroundingSourceRegistry(request_id=request_id)
        included_sources: list[GroundingSource] = []
        included_texts: list[str] = []
        dropped_ids: list[str] = []
        budget_reason: str | None = None

        for idx_ex, ex_blk in enumerate(excluded_blocks or (), start=1):
            ex_alias = ex_blk.source_alias or f"S_EX_{idx_ex}"
            registry.register_initial_alias(ex_alias)
            registry.mark_excluded_alias(ex_alias)
            dropped_ids.append(ex_blk.source_record_id)

        candidate_blocks = blocks[:max_blocks] if max_blocks is not None else blocks
        overflow_blocks = blocks[max_blocks:] if max_blocks is not None else []

        for idx, blk in enumerate(candidate_blocks, start=1):
            alias = blk.source_alias or f"S{idx}"
            registry.register_initial_alias(alias)
            formatted = f"[{alias}]\n{blk.block_body}"
            candidate_text = "\n\n---\n\n".join(included_texts + [formatted])
            est_tokens = self._token_counter.count_tokens(candidate_text)
            if est_tokens <= token_budget:
                src = GroundingSource(
                    alias=alias,
                    source_record_id=blk.source_record_id,
                    document_id=blk.document_id,
                    chunk_id=blk.chunk_id,
                    document_type=blk.document_type,  # type: ignore[arg-type]
                    visibility=blk.visibility,  # type: ignore[arg-type]
                    similarity=blk.similarity,
                    content_hash=blk.content_hash,
                    review_status=blk.review_status,  # type: ignore[arg-type]
                    title=blk.title,
                    approved_url=blk.approved_url,
                    safe_metadata=blk.safe_metadata,
                )
                registry.register_included(src)
                included_sources.append(src)
                included_texts.append(formatted)
            else:
                registry.mark_dropped_alias(alias)
                dropped_ids.append(blk.source_record_id)
                budget_reason = (
                    f"Context token budget ({token_budget}) reached; dropped remaining block(s)."
                )

        for idx_extra, blk in enumerate(
            overflow_blocks, start=len(candidate_blocks) + 1
        ):
            extra_alias = blk.source_alias or f"S{idx_extra}"
            registry.register_initial_alias(extra_alias)
            registry.mark_dropped_alias(extra_alias)
            dropped_ids.append(blk.source_record_id)
            if budget_reason is None:
                budget_reason = "Combined generation token budget reduced included source count."

        context_text = "\n\n---\n\n".join(included_texts)
        est_tokens = self._token_counter.count_tokens(context_text) if context_text else 0
        fingerprint = self.compute_context_fingerprint(
            purpose=purpose,
            included_sources=included_sources,
            prompt_version=prompt_version,
        )

        return (
            GroundedContext(
                purpose=purpose,
                context_text=context_text,
                context_fingerprint=fingerprint,
                estimated_context_tokens=est_tokens,
                included_sources=tuple(included_sources),
                dropped_source_ids=tuple(dropped_ids),
                budget_exhaustion_reason=budget_reason,
            ),
            registry,
        )

    @staticmethod
    def compute_context_fingerprint(
        *,
        purpose: RAGGenerationPurpose,
        included_sources: list[GroundingSource],
        prompt_version: str,
    ) -> str:
        payload = {
            "purpose": purpose.value,
            "prompt_version": prompt_version,
            "context_construction_version": CONTEXT_CONSTRUCTION_VERSION,
            "sources": [
                {
                    "alias": s.alias,
                    "source_record_id": s.source_record_id,
                    "content_hash": s.content_hash,
                }
                for s in included_sources
            ],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _hash_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _format_internal_question(q: RetrievedQuestion) -> str:
        concepts = ", ".join(q.expected_concepts) if q.expected_concepts else "None"
        hints = "; ".join(q.follow_up_hints) if q.follow_up_hints else "None"
        return (
            f"Type: Internal Question ({q.question_id}) | skill={q.skill} | difficulty={q.difficulty}\n"
            f"Title: {q.title}\n"
            f"Prompt: {q.question_text}\n"
            f"Reference Answer: {q.reference_answer}\n"
            f"Expected Concepts: {concepts}\n"
            f"Follow-up Hints: {hints}"
        )

    @staticmethod
    def _format_candidate_question(cq: CandidateQuestionItem) -> str:
        return (
            f"Type: Candidate Question | domain={cq.domain} | skill={cq.skill} | difficulty={cq.difficulty}\n"
            f"Title: {cq.title}\n"
            f"Prompt: {cq.question_text}"
        )

    @staticmethod
    def _format_candidate_resource(r: RetrievedResource) -> str:
        return (
            f"Type: Learning Resource | skill={r.skill} | difficulty={r.difficulty} | "
            f"resource_type={r.resource_type} | cost={r.cost}\n"
            f"Title: {r.title}\n"
            f"Summary: {r.description}"
        )
