# InterviewForge AI — RAG-Grounded Generation Architecture

**Status:** Phase 5.7 Offline Implementation (`feature/llm-integration`)
**Service:** `app/services/rag_generation_service.py`
**Supporting Package:** `app/ai/rag/generation/`
**Schemas:** `app/schemas/rag_generation.py`

---

## 1. Architecture Overview

`RAGGenerationService` orchestrates semantic retrieval, strict purpose-based context isolation, deterministic source aliasing, versioned prompt rendering, combined token budgeting, provider-independent LLM execution, and structural grounding validation.

```mermaid
flowchart LR
    Req["RAGGenerationRequest"] --> Auth["ContextAccessPolicy (Trusted Purpose Gate)"]
    Auth -->|"Authorized RetrievalRequest"| Ret["RetrievalService (SemanticRetriever + QueryCache)"]
    Ret -->|"RetrievalResult"| Val["ContextProjector & Result Validator"]
    Val -->|"Projected Blocks + S1..Sk"| Reg["GroundingSourceRegistry"]
    Reg -->|"Context + Aliases"| Prompt["PromptRegistry & PromptRenderer"]
    Prompt -->|"RenderedPrompt"| Budget["TokenBudgetManager (Combined Request Budget)"]
    Budget -->|"Oversized -> Drop lowest-priority blocks & rebuild"| Reg
    Budget -->|"Fits Budget"| LLM["LLMService (LiveExecutionGuard + Quota + Retry + Gemini)"]
    LLM -->|"LLMStructuredResponse"| Ground["GroundingValidator"]
    Ground -->|"Safe Projection"| Out["InternalGroundedGenerationResult / CandidateSafeGenerationResult"]
```

---

## 2. Execution Sequence

```mermaid
sequenceDiagram
    participant Caller as Trusted Application Caller
    participant RGS as RAGGenerationService
    participant Policy as ContextAccessPolicy
    participant Ret as RetrievalService
    participant Prompt as PromptRegistry
    participant TBM as TokenBudgetManager
    participant LLM as LLMService
    participant GV as GroundingValidator

    Caller->>RGS: generate(request, purpose, authorization)
    RGS->>Policy: authorize_purpose(purpose, authorization)
    RGS->>Ret: retrieve(mapped RetrievalRequest)
    Ret-->>RGS: RetrievalResult
    RGS->>Policy: validate_and_project(result, purpose)
    Note over RGS,TBM: Loop: build S1..Sk registry -> render prompt -> check combined budget
    alt No authorized context remains
        RGS-->>Caller: status="insufficient_context" (0 LLM calls)
    else Context fits combined budget
        RGS->>LLM: generate_structured_from_rendered_prompt(...)
        LLM-->>RGS: LLMStructuredResponse
        RGS->>GV: validate(parsed, source_registry, purpose)
        GV-->>RGS: GroundingValidationResult
        RGS-->>Caller: InternalGroundedGenerationResult or CandidateSafeGenerationResult
    end
```

---

## 3. Component Reuse & Boundaries

- **Retrieval:** Reuses `RetrievalService`, `SemanticRetriever`, `RetrievalContextBuilder`, `RetrievalQueryBuilder`, `QueryEmbeddingCache`, and `VectorStore` without creating a second vector store or modifying corpus embeddings.
- **Prompts:** Reuses `PromptRegistry`, `PromptRenderer`, `PromptVariableValidator`, and `TokenCounter` via `app/ai/prompts/templates/grounded_generation.py`.
- **LLM Execution:** Reuses `LLMService`, `TokenBudgetManager`, `GenerationQuotaManager`, `RetryManager`, `LiveExecutionGuard`, `GeminiLLMProvider`, and `StructuredOutputParser`.
- **Future Phase 6 Integration:** Phase 6 interview question generation, answer evaluation, competency scoring, and adaptive routing will consume `RAGGenerationService` using trusted server-side callers.


## Phase 5.8 Hardening

- `GroundedContextProjector` pre-assigns immutable per-request `S1..Sn` aliases prior to `RetrievedContextSecurityScanner` filtering and budget reduction.
- `RAGGenerationService` defaults to hardened `1.1.0` grounded templates (`1.0.0` preserved) and validates outputs with `OutputSecurityValidator`.

## Phase 5.9 Evaluation & Preflight

- `LLMEvaluationService` evaluates `RAGGenerationService` outputs without modifying generation responses (`docs/llm_evaluation_architecture.md`).
- Stage B live RAG evaluation remains disabled until explicit authorization (`docs/rag_live_evaluation_plan.md`).
