"""Phase 6.5 Candidate Answer Analyzer using PromptRegistry, LLMService, and langchain-core."""

from __future__ import annotations

import logging
import re
import unicodedata

from langchain_core.runnables import RunnableLambda

from app.ai.core.langchain_adapter import create_structured_prompt_chain
from app.ai.prompts.registry import PromptRegistry
from app.ai.prompts.templates.core_ai import (
    ANSWER_ANALYSIS_PROMPT_ID,
    ANSWER_ANALYSIS_PROMPT_VERSION,
    register_core_ai_templates,
)
from app.ai.security.exceptions import OutputSecurityError, PromptInjectionBlockedError
from app.ai.security.input_validator import InputSecurityValidator
from app.ai.security.output_validator import OutputSecurityValidator
from app.schemas.core_ai import (
    AnswerAnalysisRequest,
    AnswerAnalysisResult,
    ConceptAssessment,
    ExpectedConceptSpec,
    LLMAnswerAnalysisOutput,
)
from app.schemas.llm_security import SecurityAction
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
    }
)


class AnswerAnalysisValidationError(ValueError):
    """Raised when structured answer analysis fails concept or evidence grounding."""


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).translate(_PUNCT_TRANSLATION)
    return _WHITESPACE_RE.sub(" ", normalized).strip().lower()


def derive_expected_concepts(request: AnswerAnalysisRequest) -> list[ExpectedConceptSpec]:
    """Derive deterministic expected concept specs from rubric or question metadata."""
    if request.rubric is not None:
        return [
            ExpectedConceptSpec(
                concept_id=f"c{idx}",
                concept_name=criterion.concept,
                required=True,
            )
            for idx, criterion in enumerate(request.rubric.criteria, start=1)
        ]
    if request.internal_question.expected_concepts:
        return [
            ExpectedConceptSpec(
                concept_id=f"c{idx}",
                concept_name=concept,
                required=True,
            )
            for idx, concept in enumerate(request.internal_question.expected_concepts, start=1)
        ]
    return [
        ExpectedConceptSpec(
            concept_id="c1",
            concept_name=request.internal_question.skill,
            required=True,
        )
    ]


def _format_reference_context(request: AnswerAnalysisRequest) -> str:
    lines: list[str] = []
    if request.internal_question.reference_answer:
        lines.append(f"Reference Answer: {request.internal_question.reference_answer}")
    if request.rubric is not None:
        lines.append(f"Rubric ID: {request.rubric.rubric_id}")
        for idx, crit in enumerate(request.rubric.criteria, start=1):
            lines.append(
                f"- c{idx} ({crit.concept}, max={crit.max_score}): {crit.scoring_guidance}"
            )
    return "\n".join(lines) if lines else "No separate reference answer provided."


def _format_expected_concepts(specs: list[ExpectedConceptSpec]) -> str:
    return "\n".join(f"- {spec.concept_id}: {spec.concept_name}" for spec in specs)


def _validate_single_assessment(
    item: ConceptAssessment,
    expected_name: str,
    normalized_answer: str,
) -> tuple[ConceptAssessment, bool, bool]:
    cid = item.concept_id.strip()
    is_non_missing = item.status != "missing"
    if item.status == "missing" and item.evidence_quote is not None:
        raise AnswerAnalysisValidationError(
            f"Missing concept '{cid}' must not include an evidence_quote."
        )
    if item.evidence_quote is not None:
        norm_quote = _normalize_text(item.evidence_quote)
        if not norm_quote or norm_quote not in normalized_answer:
            logger.warning(
                "Answer analysis ungrounded evidence downgraded | concept_id=%s quote_len=%d answer_len=%d",
                cid,
                len(norm_quote),
                len(normalized_answer),
            )
            downgraded = item.model_copy(
                update={"status": "missing", "evidence_quote": None, "concept_name": expected_name}
            )
            return downgraded, is_non_missing, False
        return item.model_copy(update={"concept_name": expected_name}), is_non_missing, True
    if item.status in ("correct", "partial"):
        raise AnswerAnalysisValidationError(
            f"Concept '{cid}' with status '{item.status}' requires a verbatim evidence_quote."
        )
    return item.model_copy(update={"concept_name": expected_name}), is_non_missing, False


def _validate_concept_assessments(
    assessments: list[ConceptAssessment],
    expected_specs: list[ExpectedConceptSpec],
    normalized_answer: str,
) -> list[ConceptAssessment]:
    expected_map = {spec.concept_id: spec for spec in expected_specs}
    seen_ids: set[str] = set()
    validated_by_id: dict[str, ConceptAssessment] = {}
    non_missing_claims = 0
    grounded_claims = 0
    first_ungrounded_cid: str | None = None

    for item in assessments:
        cid = item.concept_id.strip()
        if cid in seen_ids:
            raise AnswerAnalysisValidationError(f"Duplicate concept_id in analysis: {cid}")
        if cid not in expected_map:
            raise AnswerAnalysisValidationError(f"Unexpected concept_id in analysis: {cid}")
        seen_ids.add(cid)
        sanitized, is_non_missing, is_grounded = _validate_single_assessment(
            item, expected_map[cid].concept_name, normalized_answer
        )
        if is_non_missing:
            non_missing_claims += 1
        if is_grounded:
            grounded_claims += 1
        elif is_non_missing and first_ungrounded_cid is None:
            first_ungrounded_cid = cid
        validated_by_id[cid] = sanitized

    missing_required = [spec.concept_id for spec in expected_specs if spec.concept_id not in seen_ids]
    if missing_required:
        raise AnswerAnalysisValidationError(
            f"Missing required concept assessments: {', '.join(missing_required)}"
        )
    if non_missing_claims > 0 and grounded_claims == 0:
        raise AnswerAnalysisValidationError(
            f"Fabricated evidence_quote for concept '{first_ungrounded_cid or 'unknown'}' not found in answer."
        )
    return [validated_by_id[spec.concept_id] for spec in expected_specs]


class CandidateAnswerAnalyzer:
    """Semantically analyzes finalized candidate answers using LLMService and LangChain."""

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
            max_query_length=20000
        )
        self._output_validator = output_validator or OutputSecurityValidator()
        self._chain = create_structured_prompt_chain(
            self._registry,
            self._llm_service,
            prompt_id=ANSWER_ANALYSIS_PROMPT_ID,
            version=ANSWER_ANALYSIS_PROMPT_VERSION,
            response_model=LLMAnswerAnalysisOutput,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )

    @property
    def prompt_registry(self) -> PromptRegistry:
        return self._registry

    async def analyze(self, request: AnswerAnalysisRequest) -> AnswerAnalysisResult:
        """Validate, analyze, ground-check, and security-check a finalized answer."""
        req = (
            request
            if isinstance(request, AnswerAnalysisRequest)
            else AnswerAnalysisRequest.model_validate(request)
        )
        input_check = self._input_validator.validate(
            query=req.candidate_answer.final_transcript_text,
            skill_focus=req.selected_competency.skill,
            difficulty=req.internal_question.difficulty,
        )
        if input_check.action == SecurityAction.BLOCK:
            raise PromptInjectionBlockedError(
                "Candidate answer rejected by security policy.",
                reason_code="answer_prompt_injection_blocked",
                risk_score=input_check.scan_result.risk_score,
            )

        expected_specs = derive_expected_concepts(req)
        variables = {
            "skill": req.selected_competency.skill,
            "difficulty": req.internal_question.difficulty,
            "question_text": req.internal_question.question_text,
            "reference_context": _format_reference_context(req),
            "expected_concepts": _format_expected_concepts(expected_specs),
            "candidate_answer": input_check.sanitized_query,
        }
        llm_response = await self._chain.ainvoke(variables)
        parsed: LLMAnswerAnalysisOutput = llm_response.parsed

        normalized_answer = _normalize_text(input_check.sanitized_query)
        validated_concepts = _validate_concept_assessments(
            parsed.concept_assessments, expected_specs, normalized_answer
        )
        self._validate_output_security(parsed, validated_concepts)

        return AnswerAnalysisResult(
            question_id=req.internal_question.question_id,
            competency_id=req.selected_competency.competency_id,
            concept_assessments=validated_concepts,
            strengths=parsed.strengths,
            misconceptions=parsed.misconceptions,
            missing_concepts=parsed.missing_concepts,
            answer_relevance=parsed.answer_relevance,
            assessment_summary=parsed.assessment_summary,
            analysis_status="completed",
        )

    def _validate_output_security(
        self,
        parsed: LLMAnswerAnalysisOutput,
        concepts: list[ConceptAssessment],
    ) -> None:
        texts = (
            parsed.assessment_summary,
            *parsed.strengths,
            *parsed.misconceptions,
            *(c.explanation for c in concepts),
        )
        sec = self._output_validator.validate(texts=texts)
        if not sec.passed:
            raise OutputSecurityError(
                "Answer analysis output blocked by output security policy.",
                reason_code=sec.matched_rules[0] if sec.matched_rules else "output_blocked",
            )

    def as_runnable(self) -> RunnableLambda[AnswerAnalysisRequest, AnswerAnalysisResult]:
        """Expose CandidateAnswerAnalyzer as a langchain-core RunnableLambda."""
        return RunnableLambda(self.analyze, name="core_ai:candidate_answer_analyzer")
