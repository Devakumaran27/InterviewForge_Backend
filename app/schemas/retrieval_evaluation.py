from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.retrieval import RetrievalExecutionMode, RetrievalFilters, RetrievalPurpose

QueryCategory = Literal[
    "genai_llm",
    "rag_vector_db",
    "python",
    "langchain_langgraph_mcp",
    "fastapi_rest_apis",
    "java_oop",
    "sql_databases",
    "learning_resources",
    "out_of_domain",
]
BenchmarkSplit = Literal["dev", "held_out"]
BenchmarkReviewStatus = Literal["provisional_requires_human_review", "human_reviewed"]


class RelevanceJudgment(BaseModel):
    """Single graded relevance judgment for a source record."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=3)
    relevance_score: int = Field(..., ge=0, le=2)
    justification: str = Field(..., min_length=5, max_length=500)


class RetrievalBenchmarkCase(BaseModel):
    """Single synthetic retrieval evaluation query with graded relevance labels."""

    model_config = ConfigDict(extra="forbid")

    evaluation_id: str = Field(..., min_length=4, max_length=64)
    query_text: str = Field(..., min_length=5, max_length=500)
    retrieval_purpose: RetrievalPurpose
    query_category: QueryCategory
    expected_relevant_ids: list[str] = Field(default_factory=list)
    graded_relevance: dict[str, int] = Field(default_factory=dict)
    metadata_filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    excluded_source_ids: list[str] = Field(default_factory=list)
    expected_empty_result: bool = False
    split: BenchmarkSplit
    review_status: BenchmarkReviewStatus = "provisional_requires_human_review"
    relevance_justification: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_relevance_consistency(self) -> "RetrievalBenchmarkCase":
        for sid, score in self.graded_relevance.items():
            if score not in (0, 1, 2):
                raise ValueError(f"Relevance score for {sid} must be 0, 1, or 2.")
            if score > 0 and sid not in self.relevance_justification:
                raise ValueError(f"Positive relevance judgment {sid} requires a justification.")
        positive_ids = {sid for sid, score in self.graded_relevance.items() if score > 0}
        if set(self.expected_relevant_ids) != positive_ids:
            raise ValueError("expected_relevant_ids must exactly match keys with graded_relevance > 0.")
        if self.expected_empty_result and positive_ids:
            raise ValueError("expected_empty_result=True cannot have positive relevant IDs.")
        if any(sid in positive_ids for sid in self.excluded_source_ids):
            raise ValueError("excluded_source_ids cannot overlap with expected_relevant_ids.")
        return self


class RetrievalBenchmarkDataset(BaseModel):
    """Validated collection of retrieval benchmark cases (separate from answer-scoring eval cases)."""

    model_config = ConfigDict(extra="forbid")

    benchmark_version: str = Field(..., min_length=1)
    review_status: BenchmarkReviewStatus = "provisional_requires_human_review"
    cases: list[RetrievalBenchmarkCase] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "RetrievalBenchmarkDataset":
        seen: set[str] = set()
        for c in self.cases:
            if c.evaluation_id in seen:
                raise ValueError(f"Duplicate evaluation_id: {c.evaluation_id}")
            seen.add(c.evaluation_id)
        return self

    def validate_against_catalog(self, valid_question_ids: set[str], valid_resource_ids: set[str]) -> None:
        """Ensure every labeled source ID exists in the curated catalog and matches retrieval_purpose."""
        for c in self.cases:
            all_ids = set(c.graded_relevance.keys()) | set(c.excluded_source_ids)
            for sid in all_ids:
                if c.retrieval_purpose == "candidate_resource":
                    if sid not in valid_resource_ids:
                        raise ValueError(f"{c.evaluation_id}: unknown resource_id '{sid}'.")
                else:
                    if sid not in valid_question_ids:
                        raise ValueError(f"{c.evaluation_id}: unknown question_id '{sid}'.")


class RetrievalEvaluationConfiguration(BaseModel):
    """Configuration for reproducible Top-K and threshold evaluation runs."""

    model_config = ConfigDict(extra="forbid")

    top_k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    max_k: int = Field(default=10, ge=1, le=20)
    thresholds: list[float | None] = Field(
        default_factory=lambda: [None, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    )
    execution_mode: RetrievalExecutionMode = "offline_mocked"
    max_external_api_requests: int | None = Field(default=None, ge=0)
    seed: int = 42


class RankedRetrievalItem(BaseModel):
    """Single ranked retrieval hit recorded during evaluation (no raw vectors or ref answers)."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(..., ge=1)
    source_id: str = Field(..., min_length=3)
    similarity: float = Field(..., ge=-1.0, le=1.0)
    skill: str
    domain: str
    difficulty: str
    role_tags: list[str] = Field(default_factory=list)
    relevance_grade: int = Field(default=0, ge=0, le=2)


class PerQueryEvaluationResult(BaseModel):
    """Per-query ranking, metric scores at K, latency, and security/filter compliance."""

    model_config = ConfigDict(extra="forbid")

    evaluation_id: str
    split: BenchmarkSplit
    query_category: QueryCategory
    retrieval_purpose: RetrievalPurpose
    expected_empty_result: bool
    returned_count: int = Field(..., ge=0)
    relevant_count: int = Field(..., ge=0)
    correct_abstention: bool | None = None
    incorrect_abstention: bool = False
    retrieval_failed: bool = False
    error_message: str | None = None
    filter_compliant: bool = True
    duplicate_count: int = Field(default=0, ge=0)
    leakage_detected: bool = False
    query_embedding_duration_ms: float = Field(default=0.0, ge=0.0)
    db_search_duration_ms: float = Field(default=0.0, ge=0.0)
    context_build_duration_ms: float = Field(default=0.0, ge=0.0)
    total_duration_ms: float = Field(default=0.0, ge=0.0)
    cache_hit: bool = False
    external_api_requests: int = Field(default=0, ge=0)
    ranked_items: list[RankedRetrievalItem] = Field(default_factory=list)
    metrics_by_k: dict[str, dict[str, float]] = Field(default_factory=dict)


class AggregateEvaluationMetrics(BaseModel):
    """Aggregate ranking, compliance, and abstention metrics at a specific K."""

    model_config = ConfigDict(extra="forbid")

    k: int = Field(..., ge=1)
    query_count: int = Field(..., ge=0)
    evaluable_query_count: int = Field(..., ge=0)
    failed_query_count: int = Field(default=0, ge=0)
    precision_at_k: float = Field(..., ge=0.0, le=1.0)
    precision_over_returned: float = Field(..., ge=0.0, le=1.0)
    recall_at_k: float = Field(..., ge=0.0, le=1.0)
    max_achievable_recall_at_k: float = Field(..., ge=0.0, le=1.0)
    f1_at_k: float = Field(..., ge=0.0, le=1.0)
    mrr: float = Field(..., ge=0.0, le=1.0)
    hit_rate_at_k: float = Field(..., ge=0.0, le=1.0)
    ndcg_at_k: float = Field(..., ge=0.0, le=1.0)
    empty_result_rate: float = Field(..., ge=0.0, le=1.0)
    correct_abstention_rate: float | None = None
    incorrect_abstention_rate: float = Field(..., ge=0.0, le=1.0)
    filter_compliance_rate: float = Field(..., ge=0.0, le=1.0)
    duplicate_result_rate: float = Field(..., ge=0.0, le=1.0)
    restricted_data_leakage_rate: float = Field(..., ge=0.0, le=1.0)


class ThresholdEvaluationResult(BaseModel):
    """Metrics summary for a single candidate minimum similarity threshold."""

    model_config = ConfigDict(extra="forbid")

    min_similarity: float | None = None
    k: int = Field(..., ge=1)
    split: BenchmarkSplit
    precision_at_k: float
    recall_at_k: float
    f1_at_k: float
    mrr: float
    ndcg_at_k: float
    hit_rate_at_k: float
    empty_result_rate: float
    correct_abstention_count: int = Field(default=0, ge=0)
    incorrect_abstention_count: int = Field(default=0, ge=0)


class ErrorAnalysisItem(BaseModel):
    """Diagnosed retrieval error or coverage gap for a benchmark query."""

    model_config = ConfigDict(extra="forbid")

    evaluation_id: str
    error_category: str
    root_cause_type: Literal[
        "dataset_coverage_problem",
        "embedding_relevance_problem",
        "metadata_normalization_problem",
        "retrieval_implementation_problem",
        "ground_truth_labeling_problem",
    ]
    details: str


class RetrievalEvaluationReport(BaseModel):
    """Complete reproducible Phase 4.9 retrieval evaluation report."""

    model_config = ConfigDict(extra="forbid")

    execution_mode: RetrievalExecutionMode
    note: str
    dataset_fingerprint: str
    benchmark_fingerprint: str = ""
    benchmark_version: str
    review_status: BenchmarkReviewStatus
    split_counts: dict[str, int]
    incomplete_evaluation: bool = False
    configuration: RetrievalEvaluationConfiguration
    top_k_comparison: dict[str, AggregateEvaluationMetrics]
    dev_metrics_at_5: AggregateEvaluationMetrics | None = None
    held_out_metrics_at_5: AggregateEvaluationMetrics | None = None
    category_metrics_at_5: dict[str, AggregateEvaluationMetrics] = Field(default_factory=dict)
    threshold_sweep_dev: list[ThresholdEvaluationResult] = Field(default_factory=list)
    selected_dev_threshold: float | None = None
    held_out_at_selected_threshold: ThresholdEvaluationResult | None = None
    latency_summary: dict[str, Any] = Field(default_factory=dict)
    security_summary: dict[str, Any] = Field(default_factory=dict)
    error_analysis: list[ErrorAnalysisItem] = Field(default_factory=list)
    per_query_results: list[PerQueryEvaluationResult] = Field(default_factory=list)
    external_api_requests: int = Field(default=0, ge=0)
    api_requests_avoided: int = Field(default=0, ge=0)
    quota_wait_duration_ms: float = Field(default=0.0, ge=0.0)
    total_benchmark_duration_ms: float = Field(default=0.0, ge=0.0)
    limitations: list[str] = Field(default_factory=list)


class FrozenCalibrationArtifact(BaseModel):
    """Frozen development threshold calibration artifact validated before held-out runs."""

    model_config = ConfigDict(extra="forbid")

    benchmark_version: str
    benchmark_fingerprint: str = Field(..., min_length=64, max_length=64)
    review_status: BenchmarkReviewStatus
    requires_human_review: bool = True
    selected_threshold: float | None = None
    selection_objective: str
    frozen_at_utc: str
    dev_query_count: int = Field(..., ge=1)
    dev_metrics_at_5: AggregateEvaluationMetrics
    threshold_sweep_dev: list[ThresholdEvaluationResult]
