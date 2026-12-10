# Phase 5.9 – LLM Evaluation Architecture

## Overview

The Phase 5.9 evaluation framework (`app/ai/evaluation/`, `app/schemas/llm_evaluation.py`, and `app/services/llm_evaluation_service.py`) measures grounded generation quality, citation correctness, unsupported/contradicted claims, answer relevance, abstention behavior, assessment consistency, security compliance, and token efficiency without modifying production generation outputs.

## Architecture Flow

```mermaid
flowchart TD
    A[EvaluationCase] --> B[EvaluationCaseValidator]
    B --> C{Execution Mode}
    C -->|offline_fixture| D[Synthetic Observation Fixture]
    C -->|offline_pipeline| E[Existing RAGGenerationService - Mocked]
    C -->|live - separately authorized| F[Existing RAGGenerationService - Live]
    D --> G[EvaluationObservation]
    E --> G
    F --> G
    G --> H[RelevanceEvaluator]
    G --> I[ClaimEvaluator & GroundingEvaluator]
    G --> J[CitationEvaluator]
    G --> K[HallucinationEvaluator]
    G --> L[AbstentionEvaluator]
    G --> M[AssessmentEvaluator]
    G --> N[StructuredOutputEvaluator]
    G --> O[SecurityEvaluator & EfficiencyEvaluator]
    H & I & J & K & L & M & N & O --> P[QualityReportAggregator]
    P --> Q[EvaluationReport]
```

## Execution Modes

1. **`offline_fixture`**: Evaluates predefined synthetic responses against annotated evidence to validate evaluator correctness.
2. **`offline_pipeline`**: Executes the existing `RAGGenerationService` using fake retrieval dependencies and deterministic mock LLM responses (`0` external requests).
3. **`live`**: Protected by `LiveExecutionGuard`, `PersistedLiveRunBudget`, and explicit user authorization; **disabled and not executed during Stage A**.

## Human Review & Governance

- Unavailable measurements are represented as `null` or `not_evaluated`, never as `0` or `100%`.
- Security failures remain independent blocking conditions and are never averaged into a composite quality score.
- Heuristic grounding proxies and synthetic fixtures require human review before production accuracy claims.
