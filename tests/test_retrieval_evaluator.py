import asyncio
import json
from pathlib import Path

from app.ai.rag.evaluation.evaluator import RetrievalEvaluator
from app.schemas.retrieval import RetrievalFilters, normalize_domain_filter
from app.schemas.retrieval_evaluation import RetrievalBenchmarkDataset
from scripts.evaluate_retrieval import run_offline


def test_domain_alias_normalization_and_unknown_preservation() -> None:
    assert normalize_domain_filter("Generative AI") == "generative_ai"
    assert normalize_domain_filter("RAG & Vector DB") == "rag_vector_db"
    assert normalize_domain_filter("NonExistentDomainXYZ") == "NonExistentDomainXYZ"
    f = RetrievalFilters(domain="Generative AI")
    assert f.domain == "generative_ai"


def test_benchmark_validation_and_split_counts() -> None:
    dataset = RetrievalEvaluator.load_and_validate_benchmark()
    assert isinstance(dataset, RetrievalBenchmarkDataset)
    assert len(dataset.cases) == 30
    dev_cases = [c for c in dataset.cases if c.split == "dev"]
    held_cases = [c for c in dataset.cases if c.split == "held_out"]
    assert len(dev_cases) == 20
    assert len(held_cases) == 10
    assert dataset.review_status == "provisional_requires_human_review"


def test_offline_evaluator_determinism_and_zero_api_calls(tmp_path: Path) -> None:
    r1 = tmp_path / "eval_1.json"
    r2 = tmp_path / "eval_2.json"
    assert asyncio.run(run_offline("all", [1, 3, 5, 10], r1, seed=42)) == 0
    assert asyncio.run(run_offline("all", [1, 3, 5, 10], r2, seed=42)) == 0

    d1 = json.loads(r1.read_text(encoding="utf-8"))
    d2 = json.loads(r2.read_text(encoding="utf-8"))
    assert d1["external_api_requests"] == 0
    assert d1["split_counts"] == {"dev": 20, "held_out": 10, "total": 30}
    assert d1["top_k_comparison"] == d2["top_k_comparison"]
    assert d1["security_summary"]["filter_compliance_rate"] == 1.0
    assert d1["security_summary"]["restricted_data_leakage_rate"] == 0.0


def test_failed_retrieval_requests_are_not_silently_omitted(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock
    from app.schemas.retrieval import RetrievalConfiguration
    from app.schemas.retrieval_evaluation import RetrievalEvaluationConfiguration
    from app.services.retrieval_service import RetrievalService

    svc = RetrievalService(RetrievalConfiguration(execution_mode="offline_mocked", max_query_api_requests=0))
    evaluator = RetrievalEvaluator(svc, RetrievalEvaluationConfiguration(execution_mode="offline_mocked"))
    dataset = evaluator.load_and_validate_benchmark()
    # Evaluate 1 case without provider -> RetrievalService returns status="failed"
    single_ds = dataset.model_copy(update={"cases": [dataset.cases[0]]})
    report = asyncio.run(evaluator.evaluate(single_ds, conn=MagicMock(), provider=None))
    assert report.incomplete_evaluation is True
    assert len(report.per_query_results) == 1
    assert report.per_query_results[0].retrieval_failed is True
    assert report.top_k_comparison["5"].failed_query_count == 1
