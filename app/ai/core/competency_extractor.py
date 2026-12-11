"""Deterministic Phase 6.3 CompetencyExtractor with LangChain RunnableLambda support."""

from __future__ import annotations

from langchain_core.runnables import RunnableLambda

from app.schemas.core_ai import (
    CompetencyExtractionRequest,
    CompetencyItem,
    CompetencyPriority,
    CompetencyProfile,
    SeniorityOrUnknown,
)
from app.schemas.question import DifficultyLevel
from app.schemas.retrieval import CANONICAL_DOMAINS, normalize_domain_filter
from app.schemas.taxonomy import normalize_identifier, normalize_skill

_EXTRA_SKILL_ALIASES: dict[str, str] = {
    "llm": "generative_ai",
    "llms": "generative_ai",
    "genai": "generative_ai",
    "vector_database": "rag",
    "vector_databases": "rag",
    "vector_db": "rag",
    "pgvector": "rag",
    "retrieval_augmented_generation": "rag",
    "langchain_core": "langchain",
    "langgraph_mcp": "langgraph",
    "rest_api": "rest_apis",
    "restful_apis": "rest_apis",
    "postgres": "sql",
    "postgresql": "sql",
    "git": "docker",
}

_SKILL_TO_DOMAIN: dict[str, str] = {
    "python": "python",
    "generative_ai": "generative_ai",
    "prompt_engineering": "generative_ai",
    "rag": "rag_vector_db",
    "embeddings": "rag_vector_db",
    "langchain": "langchain_langgraph_mcp",
    "langgraph": "langchain_langgraph_mcp",
    "mcp": "langchain_langgraph_mcp",
    "java": "java_oop",
    "oop": "java_oop",
    "java_oop": "java_oop",
    "algorithms": "dsa",
    "data_structures": "dsa",
    "dsa": "dsa",
    "sql": "sql_postgresql",
    "fastapi": "rest_apis_fastapi",
    "rest_apis": "rest_apis_fastapi",
    "spring_boot": "spring_boot",
    "docker": "git_docker_deployment",
    "system_design": "system_design",
}


class CompetencyExtractionError(ValueError):
    """Raised when a validated JD yields zero assessable competencies."""


def _canonicalize_skill(raw_skill: str) -> str:
    slug = normalize_identifier(raw_skill)
    slug = _EXTRA_SKILL_ALIASES.get(slug, slug)
    return normalize_skill(slug)


def _resolve_domain(canonical_skill: str) -> str | None:
    if canonical_skill in _SKILL_TO_DOMAIN:
        return _SKILL_TO_DOMAIN[canonical_skill]
    normalized_domain = normalize_domain_filter(canonical_skill)
    if normalized_domain and normalized_domain in CANONICAL_DOMAINS:
        return normalized_domain
    return None


def _resolve_initial_difficulty(
    seniority: SeniorityOrUnknown,
    warnings: list[str],
) -> DifficultyLevel:
    if seniority in ("easy", "medium", "hard"):
        return seniority
    warnings.append(
        "Seniority was unknown; defaulted initial_difficulty to 'easy'."
    )
    return "easy"


class CompetencyExtractor:
    """Convert validated JobDescriptionAnalysisResult into a weighted CompetencyProfile."""

    def extract(self, request: CompetencyExtractionRequest) -> CompetencyProfile:
        """Deterministically extract, normalize, and weight competencies."""
        jd = request.jd_analysis
        effective_seniority: SeniorityOrUnknown = (
            request.target_seniority if request.target_seniority is not None else jd.seniority
        )
        warnings: list[str] = []
        initial_difficulty = _resolve_initial_difficulty(effective_seniority, warnings)

        candidates: list[tuple[str, str, CompetencyPriority, float]] = []
        seen_skills: set[str] = set()
        unsupported_skills: list[str] = []

        def _collect(skills: list[str], priority: CompetencyPriority, raw_weight: float) -> None:
            for raw_skill in skills:
                canonical = _canonicalize_skill(raw_skill)
                if not canonical or canonical in seen_skills:
                    continue
                seen_skills.add(canonical)
                domain = _resolve_domain(canonical)
                if domain is None:
                    unsupported_skills.append(raw_skill.strip() or canonical)
                    continue
                candidates.append((raw_skill.strip(), canonical, priority, raw_weight))

        _collect(jd.required_skills, "required", 2.0)
        _collect(jd.preferred_skills, "preferred", 1.0)

        if not candidates:
            raise CompetencyExtractionError(
                "No assessable knowledge-base-supported competencies found in job description."
            )

        if unsupported_skills:
            warnings.append(
                f"Excluded {len(unsupported_skills)} unsupported skill(s) from assessable weights: "
                f"{', '.join(unsupported_skills)}."
            )

        total_raw = sum(item[3] for item in candidates)
        raw_weights = [round(item[3] / total_raw, 6) for item in candidates]
        drift = round(1.0 - sum(raw_weights), 6)
        raw_weights[0] = round(raw_weights[0] + drift, 6)

        competencies: list[CompetencyItem] = []
        for idx, (display_raw, canonical, priority, _) in enumerate(candidates):
            domain = _resolve_domain(canonical)
            assert domain is not None
            evidence = [
                q
                for q in jd.evidence_quotes
                if display_raw.lower() in q.lower() or canonical.replace("_", " ") in q.lower()
            ]
            if not evidence:
                evidence = [
                    r
                    for r in jd.responsibilities
                    if display_raw.lower() in r.lower() or canonical.replace("_", " ") in r.lower()
                ]
            competencies.append(
                CompetencyItem(
                    competency_id=f"comp_{canonical}",
                    skill=canonical,
                    domain=domain,
                    priority=priority,
                    weight=raw_weights[idx],
                    evidence=evidence,
                    initial_difficulty=initial_difficulty,
                    knowledge_base_supported=True,
                )
            )

        if len(competencies) > request.planned_rounds:
            warnings.append(
                f"{len(competencies)} competencies exceed planned_rounds={request.planned_rounds}; "
                "some lower-priority competencies may not be covered."
            )
        elif len(competencies) < 3:
            warnings.append(
                f"Only {len(competencies)} assessable competencies extracted (recommended 3-6 for "
                f"{request.planned_rounds}-round coverage)."
            )

        return CompetencyProfile(
            job_title=jd.role_title,
            seniority=effective_seniority,
            competencies=competencies,
            total_weight=round(sum(c.weight for c in competencies), 6),
            unsupported_skills=unsupported_skills,
            coverage_warnings=warnings,
        )

    def as_runnable(self) -> RunnableLambda[CompetencyExtractionRequest, CompetencyProfile]:
        """Expose deterministic extraction as a langchain-core RunnableLambda."""
        return RunnableLambda(self.extract, name="competency_extractor")
