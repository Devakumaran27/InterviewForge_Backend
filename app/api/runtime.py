"""Phase 10 Runtime dependency wiring for FastAPI lifespan."""

from __future__ import annotations

from app.ai.agents.mcp_client import MCPClientGateway
from app.ai.agents.nodes import WorkflowDependencies
from app.ai.core.adaptive_difficulty import AdaptiveDifficultyEngine
from app.ai.core.answer_analyzer import CandidateAnswerAnalyzer
from app.ai.core.competency_extractor import CompetencyExtractor
from app.ai.core.decision_explanation import DecisionExplanationGenerator
from app.ai.core.jd_analyzer import JobDescriptionAnalyzer
from app.ai.core.off_topic_detector import OffTopicDetector
from app.ai.core.rubric_evaluator import RubricEvaluator
from app.config import Settings
from app.mcp.dependencies import create_mcp_dependencies
from app.mcp.server import create_mcp_server
from app.services.llm_service import LLMService


async def build_runtime_workflow_deps(settings: Settings) -> WorkflowDependencies:
    """Assemble shared WorkflowDependencies for FastAPI lifespan."""
    llm_service = LLMService(settings=settings)
    mcp_deps = await create_mcp_dependencies(initialize_db=False)
    mcp_gateway = MCPClientGateway(create_mcp_server(deps=mcp_deps))
    return WorkflowDependencies(
        jd_analyzer=JobDescriptionAnalyzer(llm_service=llm_service),
        competency_extractor=CompetencyExtractor(),
        answer_analyzer=CandidateAnswerAnalyzer(llm_service=llm_service),
        rubric_evaluator=RubricEvaluator(),
        difficulty_engine=AdaptiveDifficultyEngine(),
        off_topic_detector=OffTopicDetector(),
        explanation_generator=DecisionExplanationGenerator(),
        mcp_gateway=mcp_gateway,
    )
