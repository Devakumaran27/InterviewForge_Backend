# Phase 6 Core AI Architecture & LangChain Integration

## 1. Architectural Principles

- **Reuse Completed Infrastructure:** All Core AI modules invoke the existing `LLMService` (`generate_structured_from_rendered_prompt` / `generate_structured`), `RetrievalService`, `RAGGenerationService`, `PromptRegistry`, `read_only_transaction`, `InputValidator`, `ContextScanner`, `OutputValidator`, `TokenBudgetManager`, `GenerationQuotaManager`, and `PersistedCombinedRequestBudget`.
- **Single Gemini Provider:** Do not introduce `langchain-google-genai` or a second Gemini client. Wrap `LLMService` and deterministic steps inside `langchain-core` (`RunnableLambda`, `RunnableSequence`, `@tool`) so quota, retry, security, and execution guards remain enforced.
- **Deterministic vs. Semantic Separation:** LLM calls perform semantic analysis and text synthesis; score calculation, rubric weighting, duplicate checks, and difficulty routing remain deterministic Python functions.
- **Candidate-Safe Isolation:** Internal reference answers and scoring rubrics (`internal_assessment`) are never exposed to candidate-facing outputs (`candidate_question`, `candidate_resource`).
- **Multimodal Unified Input:** All evaluation, gap, follow-up, and off-topic modules accept a unified, finalized text answer regardless of whether it originated from typing (Text-to-Text) or speech recognition (Voice-to-Text / Voice-to-Voice in Phase 13A). Partial transcripts must not trigger repeated LLM calls, and evaluation must never score accent, voice characteristics, or inferred emotions.

## 2. Core AI Modules (Planned for Phase 6.2+)

| # | Module | Responsibility | Execution Type |
|---|---|---|---|
| 1 | Job Description Analyzer | Extract role, seniority, required/preferred skills, and domain weights | Implemented (Phase 6.2.1: `app/ai/core/jd_analyzer.py`) |
| 2 | Competency Extractor | Map parsed JD requirements to canonical domain/skill taxonomy & normalized weights | Implemented (Phase 6.3: `app/ai/core/competency_extractor.py`) |
| 3 | Interview Question Generator | Generate candidate-safe questions grounded via `RetrievalService` & `LLMService` | Implemented (Phase 6.4: `app/ai/core/question_generator.py`) |
| 4 | Candidate Answer Analyzer | Extract addressed concepts, claims, and technical evidence from finalized answer | `LLMService` (`internal_assessment`) |
| 5 | Rubric-Based Evaluator | Compute weighted criterion scores and structured feedback from rubric + analysis | Hybrid (`LLMService` criterion assessment + deterministic score math) |
| 6 | Knowledge-Gap Analyzer | Identify missing/weak competencies and map to `learning_resources` | Hybrid (deterministic gap diff + `RetrievalService`) |
| 7 | Adaptive Difficulty Engine | Select next difficulty (`easy`/`medium`/`hard`) from score history and streak | Deterministic state transition |
| 8 | Follow-Up Question Generator | Generate targeted probing follow-up when gaps or partial answers occur | `RAGGenerationService` / `LLMService` |
| 9 | Off-Topic Detector | Detect non-responsive, off-topic, or prompt-injection answers | `InputValidator` + `LLMService` classification |
| 10 | Decision Explanation Generator | Produce auditable, rubric-grounded hiring/readiness explanation | `LLMService` (`internal_assessment` / report) |

## 3. LangChain & Future MCP / LangGraph Integration

```mermaid
flowchart LR
    Input["Unified Finalized Answer (Text or Phase 13A Transcript)"] --> Sec["app/ai/security (InputValidator)"]
    Sec --> LC["langchain-core RunnableSequence (RunnableLambda)"]
    LC --> Core["Core AI Modules (1-10)"]
    Core --> Services["Existing Services (LLMService / RAGGenerationService / RetrievalService)"]
    Core -.-> MCP["Future 6 MCP Tools (Phase 7+)"]
    Core -.-> Graph["Future LangGraph Orchestrator (Phase 8+)"]
```

### Recommended LangChain Dependency

- **`langchain-core==1.9.4`** installed and pinned in `requirements.txt` (compatible with Python `3.13.13` and `pydantic==2.14.4`).
- `langchain`, `langchain-google-genai`, `langgraph`, and `fastmcp` are **not** installed in Phase 6.2.

### Future 6 MCP Tools (Interfaces Designed in Phase 6)

1. `search_questions` — Wraps `RetrievalService` (`candidate_question` / `internal_assessment`)
2. `get_rubric` — Read-only rubric lookup by `question_id` (`internal_assessment` only)
3. `calculate_score` — Deterministic weighted rubric score calculator
4. `check_duplicate_question` — Semantic/ID duplicate check against asked session questions
5. `analyze_skill_gap` — Deterministic competency gap aggregation
6. `recommend_resources` — Wraps `RetrievalService` (`candidate_resource`)

## 4. Unresolved Phase 5 Disclosures

- Phase 5.9 live RAG generation remains **deferred** (`docs/phase_5_deferred_live_verification.md`); `production_readiness = false`.
- Human review remains pending for datasets, rubrics, and retrieval/grounding benchmarks.
- Least-privilege `NOBYPASSRLS` database role and principal-bound auth remain required before production deployment.

## 5. Mandatory Function Length Standard

Every repository-owned Python function and method must contain no more than 100 physical source lines. Run scripts/check_function_length.py before completing every development phase.

## 6. Phase 6 Batch B – Evaluation & Adaptive Routing Pipeline

- **Pipeline Composition (`app/ai/core/evaluation_pipeline.py`):** Stateless `langchain-core` `RunnableLambda` pipeline (`CandidateAnswerAnalyzer` -> `RubricEvaluator` -> `KnowledgeGapAnalyzer` -> `AdaptiveDifficultyEngine`) producing LangGraph-ready state and `CandidateSafeEvaluationProjection`.
- **Multimodal Finalization:** Evaluates only finalized `UnifiedCandidateAnswer` transcripts (`is_finalized=True`), independent of input modality (`text_to_text`, `voice_to_text`, `voice_to_voice`) and without scoring voice/accent/emotion metadata.

## 7. Phase 6 Batch C – Turn Orchestration, Off-Topic Redirection & Explanations

- **Turn Flow (`BatchBEvaluationPipeline.process_turn`):** `CandidateAnswerAnalyzer` -> `OffTopicDetector` -> (Redirect without scoring OR `RubricEvaluator` -> `KnowledgeGapAnalyzer` -> `AdaptiveDifficultyEngine` -> `FollowUpQuestionGenerator` -> `DecisionExplanationGenerator`) -> `InterviewTurnResult` / `CandidateSafeTurnProjection`.
- **LangGraph & FastMCP Readiness:** All Phase 6 modules are stateless `RunnableLambda`-compatible units ready for Phase 7 FastMCP tool wrapping and Phase 8 LangGraph state orchestration.
