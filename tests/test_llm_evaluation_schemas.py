"""Unit tests for Phase 5.9 LLM evaluation schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationMetricStatus,
    RelevanceEvaluation,
)


def test_evaluation_schemas_forbid_extra_fields_and_preserve_not_evaluated() -> None:
    rel = RelevanceEvaluation(status=EvaluationMetricStatus.NOT_EVALUATED)
    assert rel.concept_coverage is None

    with pytest.raises(ValidationError):
        EvaluationCase(
            case_id="c-01",
            category=EvaluationCaseType.ANSWERABLE_GROUNDED,
            benchmark_split=EvaluationDatasetSplit.DEV,
            query="Valid query",
            extra_field="nope",  # type: ignore[call-arg]
        )
