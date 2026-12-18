"""Phase 13B.5.4 Batch B — Three essential regression tests for assessment report quality."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from app.ai.agents.nodes import generate_report_node
from app.schemas.core_ai import CompetencyItem, CompetencyProfile


def _profile() -> CompetencyProfile:
    return CompetencyProfile(
        job_title="Generative AI Developer",
        seniority="medium",
        total_weight=1.0,
        competencies=[
            CompetencyItem(competency_id="comp_python", skill="python", domain="python", weight=0.4, priority="required", initial_difficulty="medium"),
            CompetencyItem(competency_id="comp_fastapi", skill="fastapi", domain="backend", weight=0.3, priority="required", initial_difficulty="medium"),
            CompetencyItem(competency_id="comp_embeddings", skill="embeddings", domain="rag", weight=0.2, priority="preferred", initial_difficulty="medium"),
            CompetencyItem(competency_id="comp_rag", skill="rag", domain="rag", weight=0.1, priority="preferred", initial_difficulty="easy"),
        ],
    )


def _resource(rid: str, skill: str, url: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_dump=lambda: {
            "resource_id": rid,
            "title": f"{skill} guide {rid}",
            "url": url,
            "skill_or_domain": skill,
            "resource_type": "documentation",
            "recommendation_reason": f"Recommended for {skill}.",
        },
        resource_id=rid,
        url=url,
        title=f"{skill} guide {rid}",
    )


def test_high_scoring_assessed_competencies_generate_strengths() -> None:
    """Test 1: Assessed competencies >= 80.0 generate deterministic strengths with exact scores."""
    calls: list[str] = []

    async def _recommend(inp: Any) -> Any:
        calls.append(inp.competency_or_skill)
        return SimpleNamespace(resources=[_resource("r_py", "python", "https://docs.python.org/3/")])

    deps = SimpleNamespace(mcp_gateway=SimpleNamespace(recommend_resources=_recommend))
    state: dict[str, Any] = {
        "interview_id": "int_str_1",
        "competency_profile": _profile().model_dump(),
        "competency_scores": {"comp_fastapi": [100.0, 100.0], "comp_embeddings": [90.0], "comp_python": [80.0]},
        "all_knowledge_gaps": [],
        "current_round": 4,
        "total_rounds": 8,
        "is_completed": True,
    }
    res = asyncio.run(generate_report_node(state, deps))  # type: ignore[arg-type]
    strengths = res["final_report"]["strengths"]
    assert strengths == [
        "fastapi: 100.0/100 (2 rounds assessed)",
        "embeddings: 90.0/100 (1 round assessed)",
        "python: 80.0/100 (1 round assessed)",
    ]
    assert calls == ["python"]


def test_weak_and_unassessed_competencies_excluded_from_strengths() -> None:
    """Test 2: Competencies < 80.0 or unassessed (None) are excluded from strengths."""
    async def _recommend(_inp: Any) -> Any:
        return SimpleNamespace(resources=[])

    deps = SimpleNamespace(mcp_gateway=SimpleNamespace(recommend_resources=_recommend))
    state: dict[str, Any] = {
        "interview_id": "int_str_2",
        "competency_profile": _profile().model_dump(),
        "competency_scores": {"comp_python": [51.67, 51.67], "comp_fastapi": [79.9]},
        "all_knowledge_gaps": [],
        "current_round": 3,
        "total_rounds": 8,
        "is_completed": True,
    }
    res = asyncio.run(generate_report_node(state, deps))  # type: ignore[arg-type]
    assert res["final_report"]["strengths"] == []
    assert set(res["final_report"]["unassessed_competencies"]) == {"embeddings", "rag"}


def test_resource_recommendations_cover_distinct_gap_skills_and_handle_mcp_failure() -> None:
    """Test 3: Resources cover distinct gap skills prioritizing high severity, deduplicate, and tolerate MCP errors."""
    called_skills: list[str] = []

    async def _recommend(inp: Any) -> Any:
        called_skills.append(inp.competency_or_skill)
        if inp.competency_or_skill == "fastapi":
            raise RuntimeError("MCP timeout")
        if inp.competency_or_skill == "embeddings":
            return SimpleNamespace(resources=[
                _resource("r_emb_1", "embeddings", "https://example.com/emb"),
                _resource("r_dup", "shared", "https://example.com/shared"),
            ])
        return SimpleNamespace(resources=[
            _resource("r_dup", "shared", "https://example.com/shared"),
            _resource("r_py_1", "python", "https://docs.python.org/3/"),
        ])

    deps = SimpleNamespace(mcp_gateway=SimpleNamespace(recommend_resources=_recommend))
    state: dict[str, Any] = {
        "interview_id": "int_str_3",
        "competency_profile": _profile().model_dump(),
        "competency_scores": {"comp_python": [50.0], "comp_embeddings": [70.0], "comp_fastapi": [60.0]},
        "all_knowledge_gaps": [
            {"competency_id": "comp_python", "concept_name": "Asyncio", "severity": "low"},
            {"competency_id": "comp_embeddings", "concept_name": "Noise Injection", "severity": "high"},
            {"competency_id": "comp_fastapi", "concept_name": "Lifespan", "severity": "high"},
        ],
        "current_round": 3,
        "total_rounds": 8,
        "is_completed": True,
    }
    res = asyncio.run(generate_report_node(state, deps))  # type: ignore[arg-type]
    recs = res["final_report"]["recommended_resources"]
    assert called_skills[0] in {"embeddings", "fastapi"}
    assert "embeddings" in called_skills and "python" in called_skills
    assert [r["resource_id"] for r in recs] == ["r_emb_1", "r_dup", "r_py_1"]
