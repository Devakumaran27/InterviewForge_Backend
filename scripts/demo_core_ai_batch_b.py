"""Offline Batch B demonstration (Phases 6.5-6.8) and report generator."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ["LANGCHAIN_TRACING_V2"] = "false"

from app.ai.core.answer_analyzer import CandidateAnswerAnalyzer  # noqa: E402
from app.ai.core.evaluation_pipeline import BatchBEvaluationPipeline  # noqa: E402
from app.ai.llm.base import BaseLLMProvider  # noqa: E402
from app.config import Settings  # noqa: E402
from app.schemas.core_ai import (  # noqa: E402
    AnswerAnalysisRequest,
    AnswerInputMode,
    CompetencyAssessmentRecord,
    CompetencyItem,
    CompetencyProfile,
    InternalGeneratedQuestion,
    UnifiedCandidateAnswer,
)
from app.schemas.llm import (  # noqa: E402
    LLMFinishReason,
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMUsage,
)
from app.schemas.rubric import RubricRecord  # noqa: E402
from app.services.llm_service import LLMService  # noqa: E402


class _DemoMockProvider(BaseLLMProvider):
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    @property
    def provider_name(self) -> LLMProviderName:
        return LLMProviderName.MOCK

    @property
    def model_name(self) -> str:
        return "mock-offline-v1"

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        raise NotImplementedError

    async def generate_structured(self, request: LLMStructuredRequest) -> LLMStructuredResponse[Any]:
        parsed = request.response_schema.model_validate(self._payload)
        return LLMStructuredResponse(
            provider=LLMProviderName.MOCK,
            model="mock-offline-v1",
            requested_model="mock-offline-v1",
            parsed=parsed,
            raw_text=json.dumps(self._payload),
            schema_name=request.response_schema.__name__,
            usage=LLMUsage(prompt_tokens=150, completion_tokens=80, total_tokens=230),
            finish_reason=LLMFinishReason.STOP,
            latency_ms=1.0,
        )

    def get_model_info(self, model: str | None = None) -> LLMModelInfo:
        return LLMModelInfo(
            provider=LLMProviderName.MOCK,
            model=model or "mock-offline-v1",
            supports_structured_output=True,
        )

    async def close(self) -> None:
        return None


def _load_rag_question_and_rubric() -> tuple[InternalGeneratedQuestion, RubricRecord]:
    questions = json.loads((BACKEND_ROOT / "data/processed/mvp_questions.json").read_text(encoding="utf-8"))
    rubrics = {r["question_id"]: r for r in json.loads((BACKEND_ROOT / "data/processed/mvp_rubrics.json").read_text(encoding="utf-8"))}
    raw_q = questions[0]
    raw_r = rubrics[raw_q["question_id"]]
    rubric = RubricRecord.model_validate(raw_r)
    iq = InternalGeneratedQuestion(
        question_id=raw_q["question_id"],
        source_question_id=raw_q["question_id"],
        competency_id="comp_pgvector",
        skill=raw_q["skill"],
        question_text=raw_q["question_text"],
        difficulty=raw_q["difficulty"],
        reference_answer=raw_q["reference_answer"],
        expected_concepts=raw_q["expected_concepts"],
        rubric_id=rubric.rubric_id,
        source_ids=[raw_q["question_id"]],
        generation_method="retrieval_selected",
    )
    return iq, rubric


def _build_demo_scenarios(rubric: RubricRecord) -> list[dict[str, Any]]:
    c_names = [c.concept for c in rubric.criteria]
    return [
        {
            "label": "strong_technical_answer",
            "answer": (
                "HNSW builds a multi-layer proximity graph for fast ANN search, "
                "IVFFlat partitions vectors into k-means inverted lists, "
                "HNSW requires no training step, and it delivers higher recall at faster query latency in production."
            ),
            "payload": {
                "concept_assessments": [
                    {"concept_id": "c1", "concept_name": c_names[0], "status": "correct", "evidence_quote": "HNSW builds a multi-layer proximity graph", "explanation": "Accurately explains HNSW structure."},
                    {"concept_id": "c2", "concept_name": c_names[1], "status": "correct", "evidence_quote": "IVFFlat partitions vectors into k-means inverted lists", "explanation": "Accurately explains IVFFlat clustering."},
                    {"concept_id": "c3", "concept_name": c_names[2], "status": "correct", "evidence_quote": "HNSW requires no training step", "explanation": "Correctly identifies training-free property."},
                    {"concept_id": "c4", "concept_name": c_names[3], "status": "correct", "evidence_quote": "higher recall at faster query latency in production", "explanation": "Clear engineering trade-off."},
                ],
                "strengths": ["Accurate HNSW vs IVFFlat architectural comparison"],
                "misconceptions": [],
                "missing_concepts": [],
                "answer_relevance": "relevant",
                "assessment_summary": "Comprehensive, accurate explanation across all rubric criteria.",
            },
        },
        {
            "label": "partially_correct_answer",
            "answer": (
                "HNSW builds a proximity graph for fast nearest-neighbor search, "
                "and IVFFlat uses some lists, though I am not sure about training requirements or recall trade-offs."
            ),
            "payload": {
                "concept_assessments": [
                    {"concept_id": "c1", "concept_name": c_names[0], "status": "correct", "evidence_quote": "HNSW builds a proximity graph", "explanation": "Correctly identifies HNSW graph."},
                    {"concept_id": "c2", "concept_name": c_names[1], "status": "partial", "evidence_quote": "IVFFlat uses some lists", "explanation": "Mentions lists without k-means clustering details."},
                    {"concept_id": "c3", "concept_name": c_names[2], "status": "missing", "evidence_quote": None, "explanation": "Did not explain training step differences."},
                    {"concept_id": "c4", "concept_name": c_names[3], "status": "missing", "evidence_quote": None, "explanation": "Did not explain recall vs build time trade-off."},
                ],
                "strengths": ["Core HNSW intuition"],
                "misconceptions": [],
                "missing_concepts": [c_names[2], c_names[3]],
                "answer_relevance": "partially_relevant",
                "assessment_summary": "Understands HNSW basics but lacks IVFFlat clustering and trade-off details.",
            },
        },
        {
            "label": "weak_technical_answer",
            "answer": (
                "HNSW and IVFFlat both sort SQL tables alphabetically to speed up cosine similarity."
            ),
            "payload": {
                "concept_assessments": [
                    {"concept_id": "c1", "concept_name": c_names[0], "status": "incorrect", "evidence_quote": "sort SQL tables alphabetically", "explanation": "HNSW is a proximity graph, not alphabetical sorting."},
                    {"concept_id": "c2", "concept_name": c_names[1], "status": "incorrect", "evidence_quote": "sort SQL tables alphabetically", "explanation": "IVFFlat uses k-means vector lists, not alphabetical sorting."},
                    {"concept_id": "c3", "concept_name": c_names[2], "status": "missing", "evidence_quote": None, "explanation": "Training step not addressed."},
                    {"concept_id": "c4", "concept_name": c_names[3], "status": "missing", "evidence_quote": None, "explanation": "Recall vs build time not addressed."},
                ],
                "strengths": [],
                "misconceptions": ["Confuses vector indexes with alphabetical SQL sorting"],
                "missing_concepts": [c_names[2], c_names[3]],
                "answer_relevance": "relevant",
                "assessment_summary": "Demonstrates fundamental misconceptions about vector indexing.",
            },
        },
    ]


async def run_offline_demo() -> dict[str, Any]:
    iq, rubric = _load_rag_question_and_rubric()
    comp = CompetencyItem(
        competency_id="comp_pgvector",
        skill=iq.skill,
        domain="rag_vector_db",
        priority="required",
        weight=0.6,
        initial_difficulty=iq.difficulty,
    )
    profile = CompetencyProfile(
        job_title="Generative AI Developer",
        seniority="medium",
        competencies=[
            comp,
            CompetencyItem(
                competency_id="comp_python",
                skill="Python",
                domain="backend",
                priority="required",
                weight=0.4,
                initial_difficulty="medium",
            ),
        ],
        total_weight=1.0,
    )
    settings = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="offline-test-key-not-real",
        llm_provider="mock",
        llm_model="mock-offline-v1",
        llm_live_enabled=False,
    )

    demos: list[dict[str, Any]] = []
    for item in _build_demo_scenarios(rubric):
        pipeline = BatchBEvaluationPipeline(
            answer_analyzer=CandidateAnswerAnalyzer(
                LLMService(settings, provider=_DemoMockProvider(item["payload"]))
            )
        )
        res = await pipeline.run(
            analysis_request=AnswerAnalysisRequest(
                interview_id="demo_batch_b",
                round_number=1,
                internal_question=iq,
                candidate_answer=UnifiedCandidateAnswer(
                    session_id="demo_sess",
                    question_id=iq.question_id,
                    input_mode=AnswerInputMode.TEXT,
                    final_transcript_text=item["answer"],
                    is_finalized=True,
                ),
                selected_competency=comp,
            ),
            rubric=rubric,
            competency_profile=profile,
            completed_scored_rounds_before=0,
            competency_history=[CompetencyAssessmentRecord(competency_id="comp_pgvector", rounds_assessed=1)],
        )
        demos.append({
            "scenario": item["label"],
            "execution_mode": "offline_mocked_demonstration",
            "question": iq.question_text,
            "candidate_answer": item["answer"],
            "normalized_score": res.evaluation.normalized_score,
            "performance_band": res.evaluation.performance_band,
            "identified_knowledge_gaps": [
                {"concept": g.concept_name, "type": g.gap_type, "severity": g.severity}
                for g in res.knowledge_gaps.knowledge_gaps
            ],
            "current_difficulty": res.difficulty_decision.previous_difficulty,
            "next_difficulty": res.difficulty_decision.next_difficulty,
            "next_action": res.difficulty_decision.next_action,
            "decision_explanation": res.difficulty_decision.decision_summary,
        })

    report = {
        "phase": "Phase 6 Batch B (Phases 6.5-6.8)",
        "execution_mode": "offline_mocked_demonstration",
        "note": "LLM structured analysis uses deterministic offline mocks; scoring, gap analysis, and adaptive routing are real deterministic executions.",
        "question_id": iq.question_id,
        "rubric_id": rubric.rubric_id,
        "external_gemini_requests": 0,
        "database_writes": 0,
        "demonstrations": demos,
    }
    out_path = BACKEND_ROOT / "data/reports/core_ai_batch_b_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_offline_demo()), indent=2))
