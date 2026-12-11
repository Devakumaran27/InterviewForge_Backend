"""MCP tool for candidate-safe learning resource recommendations (Phase 7.8)."""

from __future__ import annotations

from app.ai.security.exceptions import PromptInjectionBlockedError
from app.mcp.dependencies import ConnectionContextFn, MCPDependencies, default_db_connection
from app.schemas.llm_security import SecurityAction
from app.schemas.mcp_tools import (
    RecommendResourcesInput,
    RecommendResourcesOutput,
    ResourceRecommendationItem,
)
from app.schemas.retrieval import RetrievalFilters, RetrievalRequest
from app.schemas.taxonomy import normalize_skill


def _to_safe_item(
    row: dict,
    deps: MCPDependencies,
    reason: str,
) -> ResourceRecommendationItem | None:
    raw_url = str(row["url"]) if row.get("url") else None
    if raw_url is not None:
        ok, _ = deps.output_validator.validate_resource_url(raw_url)
        if not ok:
            return None
    return ResourceRecommendationItem(
        resource_id=str(row["resource_id"]),
        title=str(row["title"]),
        skill_or_domain=str(row.get("skill") or ""),
        resource_type=str(row.get("resource_type") or "article"),
        url=raw_url,
        recommendation_reason=reason,
    )


async def _recommend_via_rag(
    req: RecommendResourcesInput,
    normalized_skill: str,
    deps: MCPDependencies,
    conn_ctx: ConnectionContextFn,
) -> list[ResourceRecommendationItem]:
    query = " ".join([normalized_skill, *req.target_concepts]).strip()
    retrieval_req = RetrievalRequest(
        retrieval_purpose="candidate_resource",
        target_skill=normalized_skill,
        difficulty=req.difficulty,
        knowledge_gap=", ".join(req.target_concepts) if req.target_concepts else None,
        explicit_query=query,
        filters=RetrievalFilters(
            skill=normalized_skill,
            difficulty=req.difficulty,
            document_type="resource_document",
            top_k=req.limit,
        ),
    )
    async with conn_ctx() as conn:
        result = await deps.retrieval_service.retrieve(
            retrieval_req,
            conn=conn,
            provider=deps.embedding_provider,
            quota_manager=deps.embedding_quota_manager,
        )
    items: list[ResourceRecommendationItem] = []
    for res in result.resources:
        safe = _to_safe_item(
            {
                "resource_id": res.resource_id,
                "title": res.title,
                "skill": res.skill,
                "resource_type": res.resource_type,
                "url": res.url,
            },
            deps,
            f"Candidate-safe RAG match for {normalized_skill}.",
        )
        if safe is not None:
            items.append(safe)
        if len(items) >= req.limit:
            break
    return items


async def run_recommend_resources(
    request: RecommendResourcesInput,
    deps: MCPDependencies,
    *,
    conn_ctx: ConnectionContextFn = default_db_connection,
) -> RecommendResourcesOutput:
    """Recommend verified, candidate-safe learning resources for identified gaps."""
    req = (
        request
        if isinstance(request, RecommendResourcesInput)
        else RecommendResourcesInput.model_validate(request)
    )
    sec = deps.input_validator.validate(
        query=" ".join([req.competency_or_skill, *req.target_concepts]),
        skill_focus=req.competency_or_skill,
        difficulty=req.difficulty,
    )
    if sec.action == SecurityAction.BLOCK:
        raise PromptInjectionBlockedError(
            "recommend_resources input rejected by security policy.",
            reason_code="mcp_recommend_resources_blocked",
            risk_score=sec.scan_result.risk_score,
        )

    normalized_skill = normalize_skill(sec.sanitized_skill_focus or req.competency_or_skill)
    items: list[ResourceRecommendationItem] = []

    if deps.resource_lookup is not None:
        rows = await deps.resource_lookup(normalized_skill)
        if req.difficulty:
            filtered = [r for r in rows if str(r.get("difficulty", "")).lower() == req.difficulty]
            rows = filtered or rows
        for row in rows:
            safe = _to_safe_item(
                row,
                deps,
                f"Verified free {row.get('resource_type', 'resource')} for {normalized_skill}.",
            )
            if safe is not None:
                items.append(safe)
            if len(items) >= req.limit:
                break

    if not items and deps.embedding_provider is not None:
        items = await _recommend_via_rag(req, normalized_skill, deps, conn_ctx)

    return RecommendResourcesOutput(
        status="completed" if items else "empty",
        resources=items,
        returned_count=len(items),
    )
