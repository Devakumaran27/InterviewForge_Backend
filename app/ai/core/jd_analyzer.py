"""Job Description Analyzer built on PromptRegistry, LLMService, and langchain-core."""

from __future__ import annotations

import re

from langchain_core.runnables import RunnableLambda

from app.ai.core.langchain_adapter import create_structured_prompt_chain
from app.ai.prompts.registry import PromptRegistry
from app.ai.prompts.templates.core_ai import (
    JD_ANALYSIS_PROMPT_ID,
    JD_ANALYSIS_PROMPT_VERSION,
    register_core_ai_templates,
)
from app.ai.security.exceptions import OutputSecurityError, PromptInjectionBlockedError
from app.ai.security.input_validator import InputSecurityValidator
from app.ai.security.output_validator import OutputSecurityValidator
from app.schemas.core_ai import JobDescriptionAnalysisRequest, JobDescriptionAnalysisResult
from app.schemas.llm_security import SecurityAction
from app.services.llm_service import LLMService

_WHITESPACE_RE = re.compile(r"\s+")
_JUNIOR_SIGNALS = ("junior", "entry-level", "entry level", "intern", "fresher", "graduate")
_SENIOR_SIGNALS = ("senior", "staff", "principal", "lead", "architect")


class JobDescriptionExtractionError(ValueError):
    """Raised when extracted JD structure fails grounding or evidence verification."""


def _normalize_for_match(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def _is_supported_in_jd(item: str, normalized_jd: str) -> bool:
    candidate = _normalize_for_match(item)
    if not candidate:
        return False
    if candidate in normalized_jd:
        return True
    # Allow multi-word skill tokens (e.g. "Python 3" vs "Python") if core token matches
    tokens = [t for t in re.split(r"[^a-z0-9+#.]+", candidate) if len(t) >= 2]
    return bool(tokens) and all(tok in normalized_jd for tok in tokens)


class JobDescriptionAnalyzer:
    """Analyzes raw job descriptions into structured skill and evidence profiles."""

    def __init__(
        self,
        llm_service: LLMService,
        *,
        prompt_registry: PromptRegistry | None = None,
        input_validator: InputSecurityValidator | None = None,
        output_validator: OutputSecurityValidator | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._llm_service = llm_service
        self._registry = register_core_ai_templates(prompt_registry)
        self._input_validator = input_validator or InputSecurityValidator(
            max_query_length=15000
        )
        self._output_validator = output_validator or OutputSecurityValidator()
        self._chain = create_structured_prompt_chain(
            self._registry,
            self._llm_service,
            prompt_id=JD_ANALYSIS_PROMPT_ID,
            version=JD_ANALYSIS_PROMPT_VERSION,
            response_model=JobDescriptionAnalysisResult,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )

    @property
    def prompt_registry(self) -> PromptRegistry:
        return self._registry

    async def analyze(
        self, request: JobDescriptionAnalysisRequest
    ) -> JobDescriptionAnalysisResult:
        """Validate, analyze, ground-check, and security-check a job description."""
        validated_request = (
            request
            if isinstance(request, JobDescriptionAnalysisRequest)
            else JobDescriptionAnalysisRequest.model_validate(request)
        )

        input_check = self._input_validator.validate(
            query=validated_request.raw_jd_text,
            role_tag=validated_request.target_role,
        )
        if input_check.action == SecurityAction.BLOCK:
            raise PromptInjectionBlockedError(
                "Job description input rejected by security policy.",
                reason_code="jd_prompt_injection_blocked",
                risk_score=input_check.scan_result.risk_score,
            )

        llm_response = await self._chain.ainvoke(
            {
                "raw_jd_text": input_check.sanitized_query,
                "target_role": input_check.sanitized_role_tag or "None specified",
            }
        )
        parsed = (
            llm_response.parsed
            if isinstance(llm_response.parsed, JobDescriptionAnalysisResult)
            else JobDescriptionAnalysisResult.model_validate(llm_response.parsed)
        )

        texts_to_check: list[str] = [
            parsed.role_title,
            *parsed.required_skills,
            *parsed.preferred_skills,
            *parsed.responsibilities,
            *parsed.evidence_quotes,
            *parsed.conflicting_signals,
        ]
        if parsed.experience_requirements.raw_text:
            texts_to_check.append(parsed.experience_requirements.raw_text)
        if parsed.domain_weights:
            texts_to_check.extend(parsed.domain_weights.keys())

        output_check = self._output_validator.validate(texts=tuple(texts_to_check))
        if not output_check.passed or output_check.action == SecurityAction.BLOCK:
            raise OutputSecurityError(
                "Job description analysis output failed security validation.",
                reason_code="jd_output_security_blocked",
            )

        normalized_jd = _normalize_for_match(validated_request.raw_jd_text)
        for quote in parsed.evidence_quotes:
            if _normalize_for_match(quote) not in normalized_jd:
                raise JobDescriptionExtractionError(
                    "Fabricated evidence quote is not present in the source job description."
                )

        grounded_required = [
            skill
            for skill in parsed.required_skills
            if _is_supported_in_jd(skill, normalized_jd)
        ]
        grounded_preferred = [
            skill
            for skill in parsed.preferred_skills
            if _is_supported_in_jd(skill, normalized_jd)
        ]

        conflicts = list(parsed.conflicting_signals)
        has_junior = any(sig in normalized_jd for sig in _JUNIOR_SIGNALS)
        has_senior = any(sig in normalized_jd for sig in _SENIOR_SIGNALS)
        if (
            has_junior
            and has_senior
            and "conflicting_seniority_signals" not in [c.lower() for c in conflicts]
        ):
            conflicts.append("conflicting_seniority_signals")

        return parsed.model_copy(
            update={
                "required_skills": grounded_required,
                "preferred_skills": grounded_preferred,
                "conflicting_signals": conflicts,
            }
        )

    def as_runnable(
        self,
    ) -> RunnableLambda[JobDescriptionAnalysisRequest, JobDescriptionAnalysisResult]:
        """Expose JobDescriptionAnalyzer.analyze as a langchain-core RunnableLambda."""
        return RunnableLambda(self.analyze, name="job_description_analyzer")
