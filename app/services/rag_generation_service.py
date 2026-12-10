"""Asynchronous RAG-grounded generation orchestration service (Phase 5.7)."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any

from psycopg import AsyncConnection
from pydantic import BaseModel

from app.ai.llm.exceptions import LLMServiceError, LLMTokenBudgetExceededError
from app.ai.llm.token_budget import TokenBudgetManager
from app.ai.prompts.exceptions import PromptServiceError
from app.ai.prompts.integration import rendered_prompt_to_structured_request
from app.ai.prompts.registry import PromptRegistry
from app.ai.prompts.templates.grounded_generation import (
    register_grounded_generation_templates,
)
from app.ai.rag.embeddings.embedding_service import EmbeddingProvider
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.ai.rag.generation.access_policy import (
    ContextAccessPolicy,
    TrustedPurposeAuthorization,
)
from app.ai.rag.generation.context_projector import GroundedContextProjector
from app.ai.rag.generation.exceptions import (
    RAGGenerationError,
    RAGPromptResolutionError,
)
from app.ai.rag.generation.grounding_validator import GroundingValidator
from app.ai.rag.generation.source_registry import GroundingSourceRegistry
from app.ai.security import (
    InputSecurityValidator,
    OutputSecurityError,
    OutputSecurityValidator,
    PromptInjectionBlockedError,
    RetrievedContextSecurityScanner,
    SecurityEventLogger,
    SecurityPolicyEngine,
)
from app.schemas.llm_security import (
    SecurityAction,
    SecurityAuditEvent,
    SecurityCategory,
    SecuritySeverity,
)
from app.schemas.prompt import PromptRenderRequest
from app.schemas.rag_generation import (
    CandidateQuestionLLMOutput,
    CandidateResourceLLMOutput,
    CandidateSafeGenerationResult,
    CandidateSafeResourceAttribution,
    GroundingValidationResult,
    InternalGroundedGenerationResult,
    InternalGroundedLLMOutput,
    RAGGenerationConfiguration,
    RAGGenerationMetrics,
    RAGGenerationPurpose,
    RAGGenerationRequest,
    RAGGenerationStatus,
)
from app.schemas.retrieval import RetrievalFilters, RetrievalRequest
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

_DEFAULT_PROMPT_BY_PURPOSE: dict[RAGGenerationPurpose, tuple[str, str, type[BaseModel]]] = {
    RAGGenerationPurpose.INTERNAL_ASSESSMENT: (
        "rag.internal_assessment_context",
        "1.1.0",
        InternalGroundedLLMOutput,
    ),
    RAGGenerationPurpose.CANDIDATE_QUESTION: (
        "rag.candidate_question_context",
        "1.1.0",
        CandidateQuestionLLMOutput,
    ),
    RAGGenerationPurpose.CANDIDATE_RESOURCE: (
        "rag.candidate_resource_context",
        "1.1.0",
        CandidateResourceLLMOutput,
    ),
}


class RAGGenerationService:
    """Orchestrates retrieval, isolation, prompt rendering, LLM generation, and grounding."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        llm_service: LLMService,
        config: RAGGenerationConfiguration | None = None,
        prompt_registry: PromptRegistry | None = None,
        token_budget_manager: TokenBudgetManager | None = None,
        context_projector: GroundedContextProjector | None = None,
        grounding_validator: GroundingValidator | None = None,
        input_validator: InputSecurityValidator | None = None,
        security_policy: SecurityPolicyEngine | None = None,
        context_scanner: RetrievedContextSecurityScanner | None = None,
        output_validator: OutputSecurityValidator | None = None,
        security_logger: SecurityEventLogger | None = None,
        security_enabled: bool | None = None,
    ) -> None:
        self._config = config or RAGGenerationConfiguration()
        self._retrieval_service = retrieval_service
        self._llm_service = llm_service
        settings = getattr(llm_service, "_settings", None)
        self._security_enabled = (
            security_enabled
            if security_enabled is not None
            else getattr(settings, "llm_security_enabled", True)
        )
        self._prompt_registry = register_grounded_generation_templates(
            prompt_registry or PromptRegistry()
        )
        self._token_budget_manager = token_budget_manager or TokenBudgetManager(
            max_input_tokens=llm_service._settings.llm_max_input_tokens,
            max_output_tokens=llm_service._settings.llm_max_output_tokens,
            estimation_margin=llm_service._settings.llm_token_estimation_margin,
        )
        self._context_projector = context_projector or GroundedContextProjector(
            token_counter=retrieval_service.token_counter,
            retrieval_config=retrieval_service.config,
        )
        self._grounding_validator = grounding_validator or GroundingValidator()
        self._input_validator = input_validator or InputSecurityValidator(
            max_query_length=getattr(settings, "llm_security_max_query_length", 1500),
            max_filter_length=getattr(settings, "llm_security_max_filter_length", 100),
        )
        self._security_policy = security_policy or SecurityPolicyEngine(
            enabled=self._security_enabled,
            warn_threshold=getattr(settings, "llm_security_warn_threshold", 0.35),
            block_threshold=getattr(settings, "llm_security_block_threshold", 0.70),
        )
        self._context_scanner = context_scanner or RetrievedContextSecurityScanner(
            exclude_suspicious=getattr(settings, "llm_security_exclude_suspicious_context_blocks", True),
            max_block_chars=getattr(settings, "llm_security_max_context_block_chars", 4000),
        )
        self._output_validator = output_validator or OutputSecurityValidator(
            require_https=getattr(settings, "llm_security_require_https_resource_urls", True),
            reject_private_networks=getattr(settings, "llm_security_reject_private_network_urls", True),
        )
        self._security_logger = security_logger or SecurityEventLogger(
            enabled=getattr(settings, "llm_security_log_sanitized_events", True)
        )
        self._scan_retrieved_context = getattr(settings, "llm_security_scan_retrieved_context", True)
        self._validate_output_enabled = getattr(settings, "llm_security_validate_output", True)

    def _build_retrieval_request(
        self,
        request: RAGGenerationRequest,
        purpose: RAGGenerationPurpose,
    ) -> RetrievalRequest:
        effective_top_k = min(
            request.top_k if request.top_k is not None else self._config.default_top_k,
            self._config.max_top_k,
        )
        doc_type = (
            "resource_document"
            if purpose == RAGGenerationPurpose.CANDIDATE_RESOURCE
            else "question_document"
        )
        filters = RetrievalFilters(
            domain=request.domain,
            skill=request.skill,
            difficulty=request.difficulty,
            role_tags=[request.role] if request.role else [],
            document_type=doc_type,
            review_status=request.review_status_filters,
            excluded_question_ids=list(request.excluded_question_ids),
            top_k=effective_top_k,
        )
        return RetrievalRequest(
            retrieval_purpose=purpose.value,  # type: ignore[arg-type]
            job_role=request.role,
            required_competency=request.competency,
            target_skill=request.skill,
            difficulty=request.difficulty,
            explicit_query=request.query,
            filters=filters,
        )

    async def generate(
        self,
        request: RAGGenerationRequest,
        *,
        purpose: RAGGenerationPurpose,
        conn: AsyncConnection,
        authorization: TrustedPurposeAuthorization | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        embedding_quota_manager: QuotaManager | None = None,
        precomputed_query_vector: list[float] | None = None,
        hard_token_ceiling: int | None = None,
    ) -> InternalGroundedGenerationResult | CandidateSafeGenerationResult:
        """Execute end-to-end RAG-grounded generation with strict isolation."""
        t_start = time.perf_counter()
        if not self._config.enabled:
            raise RAGGenerationError("RAG-grounded generation is disabled.")

        validated_req = (
            request
            if isinstance(request, RAGGenerationRequest)
            else RAGGenerationRequest.model_validate(request)
        )
        req_id = validated_req.request_id or f"ragg-{uuid.uuid4().hex[:12]}"
        ContextAccessPolicy.authorize_purpose(purpose, authorization)

        effective_query = validated_req.query
        if self._security_enabled:
            input_val = self._input_validator.validate(
                query=validated_req.query,
                domain=validated_req.domain,
                skill_focus=validated_req.skill,
                role_tag=validated_req.role,
                difficulty=validated_req.difficulty,
            )
            decision = self._security_policy.evaluate_input(input_val.scan_result)
            if not decision.allowed or decision.action == SecurityAction.WARN:
                self._security_logger.record(
                    SecurityAuditEvent(
                        request_id=req_id,
                        stage="input",
                        action=decision.action,
                        severity=decision.severity,
                        category=decision.category,
                        risk_score=decision.risk_score,
                        reason_code=decision.reason_code,
                        rule_ids=tuple(s.rule_id for s in input_val.scan_result.matched_signals),
                        input_sha256_prefix=SecurityEventLogger.hash_prefix(validated_req.query),
                    )
                )
            if not decision.allowed:
                raise PromptInjectionBlockedError(
                    decision.user_safe_message,
                    reason_code=decision.reason_code,
                    risk_score=decision.risk_score,
                )
            effective_query = input_val.sanitized_query
            validated_req = validated_req.model_copy(
                update={
                    "query": effective_query,
                    "domain": input_val.sanitized_domain,
                    "skill": input_val.sanitized_skill_focus,
                    "role": input_val.sanitized_role_tag,
                    "difficulty": input_val.sanitized_difficulty,
                }
            )

        default_pid, default_ver, response_model = _DEFAULT_PROMPT_BY_PURPOSE[purpose]
        prompt_id = validated_req.prompt_id or default_pid
        prompt_version = validated_req.prompt_version or default_ver

        try:
            template = self._prompt_registry.get(prompt_id, version=prompt_version)
        except PromptServiceError as exc:
            raise RAGPromptResolutionError(
                f"Failed to resolve grounded prompt '{prompt_id}@{prompt_version}': {exc}",
                request_id=req_id,
            ) from exc

        retrieval_req = self._build_retrieval_request(validated_req, purpose)
        try:
            retrieval_result = await self._retrieval_service.retrieve(
                retrieval_req,
                conn=conn,
                provider=embedding_provider,
                quota_manager=embedding_quota_manager,
                precomputed_query_vector=precomputed_query_vector,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise RAGGenerationError(
                f"Retrieval failed during RAG-grounded generation: {type(exc).__name__}.",
                request_id=req_id,
            ) from exc

        if retrieval_result.status == "failed":
            raise RAGGenerationError(
                "Retrieval returned failed status.",
                request_id=req_id,
            )

        exec_mode = retrieval_result.execution_mode
        blocks, _rejected = self._context_projector.validate_and_project(
            retrieval_result, purpose=purpose
        )
        blocks = GroundedContextProjector.assign_stable_aliases(blocks)
        retrieved_count = (
            len(retrieval_result.questions)
            + len(retrieval_result.candidate_questions)
            + len(retrieval_result.resources)
        )
        authorized_count = len(blocks)

        excluded_blocks = []
        if self._security_enabled and self._scan_retrieved_context and blocks:
            blocks, excluded_blocks, ctx_scan = self._context_scanner.scan_blocks(blocks)
            if ctx_scan.excluded_blocks > 0:
                self._security_logger.record(
                    SecurityAuditEvent(
                        request_id=req_id,
                        stage="context",
                        action=SecurityAction.EXCLUDE,
                        severity=SecuritySeverity.HIGH,
                        category=SecurityCategory.INDIRECT_PROMPT_INJECTION,
                        risk_score=max(
                            (r.risk_score for r in ctx_scan.block_results if r.excluded),
                            default=0.7,
                        ),
                        reason_code="retrieved_context_blocks_excluded",
                        excluded_aliases=ctx_scan.excluded_aliases,
                    )
                )

        if not blocks:
            return self._build_insufficient_result(
                req_id=req_id,
                purpose=purpose,
                exec_mode=exec_mode,
                retrieval_result=retrieval_result,
                retrieved_count=retrieved_count,
                authorized_count=authorized_count,
                dropped_count=len(excluded_blocks),
                prompt_id=template.prompt_id,
                prompt_version=template.version,
                reason=(
                    "All retrieved context blocks were excluded by security scanning."
                    if excluded_blocks
                    else "No authorized matching records available for grounded generation."
                ),
                t_start=t_start,
            )

        # Iteratively reduce lowest-priority context blocks if combined LLM request exceeds budget.
        t_render_start = time.perf_counter()
        max_blocks = len(blocks)
        chosen_ctx = None
        chosen_registry: GroundingSourceRegistry | None = None
        chosen_rendered = None
        chosen_structured_req = None
        chosen_budget = None
        hard_ceiling_exceeded_err: LLMTokenBudgetExceededError | None = None

        while max_blocks >= 1:
            ctx, reg = self._context_projector.build_context(
                blocks,
                purpose=purpose,
                token_budget=self._config.context_token_budget,
                prompt_version=template.version,
                max_blocks=max_blocks,
                excluded_blocks=excluded_blocks,
                request_id=req_id,
            )
            if not ctx.included_sources:
                break
            try:
                rendered = self._prompt_registry.render(
                    PromptRenderRequest(
                        prompt_id=template.prompt_id,
                        version=template.version,
                        variables={
                            "query": validated_req.query,
                            "context": ctx.context_text,
                        },
                    )
                )
                structured_req = rendered_prompt_to_structured_request(
                    rendered,
                    response_model,
                    request_id=req_id,
                )
                output_budget = self._config.resolve_output_token_budget(purpose)
                structured_req = structured_req.model_copy(
                    update={"max_output_tokens": output_budget}
                )
                llm_budget = self._token_budget_manager.estimate_budget(
                    structured_req,
                    default_max_output_tokens=output_budget,
                )
                if hard_token_ceiling is not None and llm_budget.reserved_tokens > hard_token_ceiling:
                    hard_ceiling_exceeded_err = LLMTokenBudgetExceededError(
                        f"Reserved tokens ({llm_budget.reserved_tokens}) exceed hard ceiling ({hard_token_ceiling})."
                    )
                    max_blocks -= 1
                    continue
            except PromptServiceError:
                max_blocks -= 1
                continue
            except LLMTokenBudgetExceededError as exc:
                hard_ceiling_exceeded_err = exc
                max_blocks -= 1
                continue

            chosen_ctx = ctx
            chosen_registry = reg
            chosen_rendered = rendered
            chosen_structured_req = structured_req
            chosen_budget = llm_budget
            break

        render_ms = round((time.perf_counter() - t_render_start) * 1000.0, 3)

        if (
            chosen_ctx is None
            or chosen_registry is None
            or chosen_rendered is None
            or chosen_structured_req is None
            or chosen_budget is None
        ):
            if hard_ceiling_exceeded_err is not None:
                raise hard_ceiling_exceeded_err
            return self._build_insufficient_result(
                req_id=req_id,
                purpose=purpose,
                exec_mode=exec_mode,
                retrieval_result=retrieval_result,
                retrieved_count=retrieved_count,
                authorized_count=authorized_count,
                dropped_count=authorized_count,
                prompt_id=template.prompt_id,
                prompt_version=template.version,
                reason="All authorized context blocks exceeded context or combined generation token budgets.",
                t_start=t_start,
            )

        t_gen_start = time.perf_counter()
        try:
            llm_resp = await self._llm_service.generate_structured(
                chosen_structured_req, response_model=response_model
            )
        except asyncio.CancelledError:
            raise
        except LLMServiceError:
            raise
        gen_ms = round((time.perf_counter() - t_gen_start) * 1000.0, 3)

        t_gv_start = time.perf_counter()
        parsed_output = llm_resp.parsed
        gv_result = self._grounding_validator.validate(
            parsed_output,  # type: ignore[arg-type]
            registry=chosen_registry,
            purpose=purpose,
            require_sources=self._config.require_sources,
            max_source_references=self._config.max_source_references,
        )
        gv_ms = round((time.perf_counter() - t_gv_start) * 1000.0, 3)

        if self._security_enabled and self._validate_output_enabled:
            texts_to_check: list[str] = []
            for attr in ("summary", "prompt_summary", "guidance_summary", "insufficient_evidence_reason"):
                val = getattr(parsed_output, attr, None)
                if isinstance(val, str) and val:
                    texts_to_check.append(val)
            for claim in getattr(parsed_output, "claims", ()):
                claim_txt = getattr(claim, "claim_text", None)
                if isinstance(claim_txt, str) and claim_txt:
                    texts_to_check.append(claim_txt)

            urls_to_check: list[str] = []
            if purpose == RAGGenerationPurpose.CANDIDATE_RESOURCE:
                for alias in gv_result.validated_source_ids:
                    src = chosen_registry.get(alias)
                    if src is not None and src.approved_url:
                        urls_to_check.append(src.approved_url)

            out_check = self._output_validator.validate(
                texts=tuple(texts_to_check),
                resource_urls=tuple(urls_to_check),
            )
            if not out_check.passed:
                self._security_logger.record(
                    SecurityAuditEvent(
                        request_id=req_id,
                        stage="output",
                        action=SecurityAction.BLOCK,
                        severity=SecuritySeverity.CRITICAL,
                        category=(
                            SecurityCategory.OUTPUT_LEAKAGE
                            if out_check.leakage_detected
                            else SecurityCategory.UNSAFE_URL
                        ),
                        risk_score=out_check.risk_score,
                        reason_code="output_security_validation_failed",
                        rule_ids=out_check.matched_rule_ids,
                    )
                )
                raise OutputSecurityError(
                    "Generated output failed security validation.",
                    reason_code="output_security_validation_failed",
                    risk_score=out_check.risk_score,
                )

        final_status = (
            RAGGenerationStatus.INSUFFICIENT_CONTEXT
            if getattr(parsed_output, "status", "grounded") == "insufficient_evidence"
            else RAGGenerationStatus.COMPLETED
        )

        e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        metrics = RAGGenerationMetrics(
            request_id=req_id,
            execution_mode=exec_mode,
            generation_purpose=purpose,
            retrieval_latency_ms=retrieval_result.metrics.total_duration_ms,
            query_cache_hit=retrieval_result.metrics.cache_hit,
            retrieved_source_count=retrieved_count,
            authorized_source_count=authorized_count,
            included_source_count=len(chosen_ctx.included_sources),
            dropped_source_count=len(chosen_ctx.dropped_source_ids),
            estimated_context_tokens=chosen_ctx.estimated_context_tokens,
            estimated_complete_request_tokens=chosen_budget.estimated_input_tokens,
            reserved_generation_tokens=chosen_budget.reserved_tokens,
            actual_provider_tokens=llm_resp.usage.total_tokens,
            prompt_rendering_latency_ms=render_ms,
            generation_latency_ms=llm_resp.latency_ms if llm_resp.latency_ms is not None else gen_ms,
            structured_validation_latency_ms=None,
            grounding_validation_latency_ms=gv_ms,
            end_to_end_latency_ms=e2e_ms,
            prompt_id=template.prompt_id,
            prompt_version=template.version,
            grounding_validation_status="passed",
            final_generation_status=final_status,
        )

        logger.info(
            "RAG generation completed | request_id=%s purpose=%s mode=%s status=%s included=%d dropped=%d prompt=%s@%s e2e_ms=%.2f",
            req_id,
            purpose.value,
            exec_mode,
            final_status.value,
            len(chosen_ctx.included_sources),
            len(chosen_ctx.dropped_source_ids),
            template.prompt_id,
            template.version,
            e2e_ms,
        )

        if purpose == RAGGenerationPurpose.INTERNAL_ASSESSMENT:
            assert isinstance(parsed_output, InternalGroundedLLMOutput)
            return InternalGroundedGenerationResult(
                request_id=req_id,
                generation_status=final_status,
                generated_content=parsed_output,
                validated_source_ids=gv_result.validated_source_ids,
                resolved_sources=chosen_ctx.included_sources,
                grounding_validation=gv_result,
                metrics=metrics,
                prompt_id=template.prompt_id,
                prompt_version=template.version,
                template_fingerprint=template.template_fingerprint,
                context_fingerprint=chosen_ctx.context_fingerprint,
                insufficient_evidence_reason=parsed_output.insufficient_evidence_reason,
            )

        if purpose == RAGGenerationPurpose.CANDIDATE_QUESTION:
            assert isinstance(parsed_output, CandidateQuestionLLMOutput)
            return CandidateSafeGenerationResult(
                request_id=req_id,
                generation_status=final_status,
                purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
                candidate_text=parsed_output.prompt_summary,
                recommended_resources=(),
                grounding_validation_passed=True,
                insufficient_evidence_reason=parsed_output.insufficient_evidence_reason,
                metrics=metrics,
                prompt_id=template.prompt_id,
                prompt_version=template.version,
                context_fingerprint=chosen_ctx.context_fingerprint,
            )

        assert isinstance(parsed_output, CandidateResourceLLMOutput)
        approved_resources: list[CandidateSafeResourceAttribution] = []
        for alias in gv_result.validated_source_ids:
            src = chosen_registry.get(alias)
            if src is not None and src.approved_url:
                approved_resources.append(
                    CandidateSafeResourceAttribution(
                        title=src.title,
                        url=src.approved_url,
                        skill=src.safe_metadata.get("skill"),
                        difficulty=src.safe_metadata.get("difficulty"),
                        resource_type=src.safe_metadata.get("resource_type"),
                        cost=src.safe_metadata.get("cost"),
                    )
                )

        return CandidateSafeGenerationResult(
            request_id=req_id,
            generation_status=final_status,
            purpose=RAGGenerationPurpose.CANDIDATE_RESOURCE,
            candidate_text=parsed_output.guidance_summary,
            recommended_resources=tuple(approved_resources),
            grounding_validation_passed=True,
            insufficient_evidence_reason=parsed_output.insufficient_evidence_reason,
            metrics=metrics,
            prompt_id=template.prompt_id,
            prompt_version=template.version,
            context_fingerprint=chosen_ctx.context_fingerprint,
        )

    def _build_insufficient_result(
        self,
        *,
        req_id: str,
        purpose: RAGGenerationPurpose,
        exec_mode: str,
        retrieval_result: Any,
        retrieved_count: int,
        authorized_count: int,
        dropped_count: int,
        prompt_id: str,
        prompt_version: str,
        reason: str,
        t_start: float,
    ) -> InternalGroundedGenerationResult | CandidateSafeGenerationResult:
        e2e_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        metrics = RAGGenerationMetrics(
            request_id=req_id,
            execution_mode=exec_mode,  # type: ignore[arg-type]
            generation_purpose=purpose,
            retrieval_latency_ms=retrieval_result.metrics.total_duration_ms,
            query_cache_hit=retrieval_result.metrics.cache_hit,
            retrieved_source_count=retrieved_count,
            authorized_source_count=authorized_count,
            included_source_count=0,
            dropped_source_count=dropped_count,
            estimated_context_tokens=0,
            estimated_complete_request_tokens=0,
            end_to_end_latency_ms=e2e_ms,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            grounding_validation_status="skipped_insufficient_context",
            final_generation_status=RAGGenerationStatus.INSUFFICIENT_CONTEXT,
        )
        if purpose == RAGGenerationPurpose.INTERNAL_ASSESSMENT:
            return InternalGroundedGenerationResult(
                request_id=req_id,
                generation_status=RAGGenerationStatus.INSUFFICIENT_CONTEXT,
                grounding_validation=GroundingValidationResult(is_valid=True),
                metrics=metrics,
                prompt_id=prompt_id,
                prompt_version=prompt_version,
                insufficient_evidence_reason=reason,
            )
        return CandidateSafeGenerationResult(
            request_id=req_id,
            generation_status=RAGGenerationStatus.INSUFFICIENT_CONTEXT,
            purpose=purpose,  # type: ignore[arg-type]
            grounding_validation_passed=True,
            insufficient_evidence_reason=reason,
            metrics=metrics,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
        )
