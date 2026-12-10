# InterviewForge AI — Phase 5 LLM Provider Architecture

**Status:** Phase 5.1 Research & Architecture Design (`feature/llm-integration`)
**Verification Date:** `2026-12-08`
**Constraint:** Free-tier or zero-cost development resources only (no paid billing enabled).

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TD
    A["Phase 5+ Callers (Interview API / LangGraph / MCP)"] --> B["LLMService (app/services/llm_service.py)"]
    B --> C["RetrievalService (Phase 4.8 RAG)"]
    B --> D["PromptRegistry (app/ai/prompts/)"]
    B --> E["GenerationQuotaManager (RPM/TPM/RPD + Budget)"]
    B --> F["LLMProviderFactory"]
    F --> G["BaseLLMProvider Protocol"]
    G --> H["GeminiLLMProvider (Primary Dev: gemini-3.5-flash-lite)"]
    G --> I["GroqLLMProvider (Optional Manual Fallback)"]
    G --> J["OllamaLLMProvider (Optional Local Zero-Cost)"]
    G -.-> K["AnthropicClaudeProvider (Future Paid/CFRSI Target)"]
    H --> L["StructuredOutputParser (Pydantic v2 Validation)"]
    C -->|"internal_assessment / candidate_question / candidate_resource"| D
```

---

## 2. Official LLM Provider Research (`2026-12-08`)

| Dimension | Google Gemini API | Anthropic Claude API | Groq API | Ollama (Local) |
| :--- | :--- | :--- | :--- | :--- |
| **Official Docs** | `https://ai.google.dev/` | `https://docs.anthropic.com/` | `https://console.groq.com/docs` | `https://ollama.com/` |
| **Zero-Cost / Free Tier** | Yes (Google AI Studio, no card required; project-scoped RPM/TPM/RPD) | **No free API tier** (requires funded account; consumer app limits only) | Yes (no card required; org-level per-model RPM/RPD/TPM/TPD) | Yes (100% local execution; hardware-bound) |
| **Current Models Verified** | `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.8-flash` (`gemini-2.5-flash` deprecated) | `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5` | `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, Qwen/Llama (tier-dependent) | `llama3.1:8b`, `qwen2.5`, etc. (self-hosted) |
| **Structured JSON / Schema** | Yes (`response_schema` / JSON Schema state machine; `400` if overly complex) | Yes (`output_config.format` with `json_schema`) | Yes (`response_format` `json_schema` / `json_object`) | Yes (`format=Model.model_json_schema()`) |
| **Tool Calling** | Yes (function declarations) | Yes (native `tools`) | Yes (OpenAI-compatible `tools`) | Yes (`tools=[fn]`) |
| **Async Python SDK** | `google-genai==3.7.0` (`client.aio.models.*` already installed) | `anthropic` (`AsyncAnthropic`) | `groq` (`AsyncGroq`) or `httpx.AsyncClient` | `ollama` (`AsyncClient`) |
| **LangChain / LangGraph** | `langchain-google-genai` | `langchain-anthropic` | `langchain-groq` | `langchain-ollama` |
| **Data Privacy** | **Free tier prompts/outputs may be reviewed/used for training**; paid disables training | API inputs not used for training by default (commercial terms) | Check active Groq console terms per tier | **100% local; zero external data egress** |

*Note: Exact free-tier numeric quotas for Google Gemini and Groq vary dynamically by project/account and must be manually confirmed in `https://aistudio.google.com/rate-limit` and `https://console.groq.com/settings/limits`.*

---

## 3. Model Selection & CFRSI Compliance

### Recommendations (Clearly Separated from Verified Facts)
- **Primary Development Provider & Model (Recommended):** `gemini` / `gemini-3.5-flash-lite` (verified present in `client.models.list()` for the project with `generateContent` support). Reuses `google-genai==3.7.0`, `GEMINI_API_KEY` (`SecretStr`), `HttpRetryOptions(attempts=1)`, and existing quota patterns with **zero new dependencies**.
- **Optional Manual Fallback Providers:** `groq` (`openai/gpt-oss-20b` via `httpx.AsyncClient`) or local `ollama` (`llama3.1:8b`). **Automatic cross-provider fallback is disabled** so failures, quota limits, and privacy boundaries remain explicit.
- **CFRSI Requirement Compliance:** The original CFRSI Adaptive Interview Simulator specification lists Anthropic Claude API. Because Claude API requires paid billing (`$0.10–$20.00+/MTok`) and violates the zero-cost development constraint:
  1. Gemini satisfies equivalent structured output and tool-calling capabilities on the free tier.
  2. **Explicit trainer approval is required** before formally substituting Gemini for Claude in CFRSI deliverables.
  3. Implementing a provider-independent `BaseLLMProvider` abstraction guarantees `AnthropicClaudeProvider` can be plugged in later with zero business-logic changes.

---

## 4. Reusable Patterns from Existing Codebase & RouteWise Reference

- **From InterviewForge Phase 4:** `Settings` with `SecretStr` (`app/config.py`), `HttpRetryOptions(attempts=1)` (`embedding_service.py`), typed exception hierarchy (`models.py`), sliding-window RPM/TPM + persistent RPD `QuotaManager`, `RetrievalService` async execution before/outside DB transactions, `TokenCounter` heuristics, and `OfflineMock` unit test patterns.
- **From `Sholinganallur_RouteWise` (Read-Only Reference):** `BaseLLMProvider` abstract interface (`providers/base.py`), `sanitize_error_message` regex redaction for Gemini/Groq/Bearer keys (`providers/factory.py`), `httpx.AsyncClient` OpenAI-compatible invocation (`groq_provider.py`), and explicit tool-formatting helpers (`nvidia_provider.py`). Transit-specific logic and automatic multi-LLM fallback chains are **not** copied.

---

## 5. Provider Abstraction & Schemas

### Provider Interfaces
- **`BaseLLMProvider` (ABC / Protocol):**
  - `async def generate(self, request: LLMRequest) -> LLMResponse`
  - `async def generate_structured(self, request: LLMRequest, response_model: type[T]) -> tuple[T, LLMResponse]`
  - `def get_model_info(self) -> LLMModelInfo`
  - `async def close(self) -> None`
- **`ToolCallingProvider` (Optional Runtime-Checkable Protocol for Phase 7–8 MCP/LangGraph):**
  - `async def generate_with_tools(self, request: LLMRequest, tools: list[ToolDefinition]) -> LLMToolResponse`

### Common Schemas (`app/schemas/llm.py`)
- `LLMMessage`: `role: Literal["system", "user", "assistant", "tool"]`, `content: str`, `name: str | None`
- `LLMRequest`: `purpose: GenerationPurpose`, `messages: list[LLMMessage]`, `system_instruction: str | None`, `temperature: float = 0.2`, `max_output_tokens: int = 1024`, `response_schema: dict[str, Any] | None`, `request_id: str`
- `LLMUsage`: `input_tokens: int | None = None`, `output_tokens: int | None = None`, `total_tokens: int | None = None`, `is_provider_reported: bool = False` *(never fabricates missing provider counts)*
- `LLMResponse`: `provider`, `model`, `content: str`, `structured_output: dict[str, Any] | None`, `usage: LLMUsage`, `finish_reason: str | None`, `latency_ms: float`, `request_id: str`

---

## 6. Error Handling Architecture

| Exception Class | Retryable? | Action / Policy |
| :--- | :---: | :--- |
| `LLMConfigurationError` / `MissingConfigError` | No | Fail fast on missing/invalid API key or model config |
| `LLMAuthenticationError` / `LLMPermissionError` | No | Immediate fail; never retry `401`/`403` |
| `LLMInvalidRequestError` / `LLMModelUnavailableError` | No | Immediate fail; never retry `400`/`404` |
| `LLMDailyQuotaExhaustedError` | No | Abort safely; do not burn remaining budget |
| `LLMContentSafetyRefusalError` | No | Return sanitized refusal classification |
| `LLMStructuredOutputError` | Bounded (0–1 repair) | Parse/Pydantic validation failure; optional single bounded retry |
| `LLMRateLimitError` (`429`) | Yes (bounded) | Respect `Retry-After` + exponential backoff with jitter |
| `LLMTimeoutError` / `LLMNetworkError` / `LLMServerError` (`5xx`) | Yes (bounded) | Bounded retry within shared request budget |

---

## 7. Token, Quota, RAG Integration & Prompt Registry

- **Generation Quota Management:** Generation quotas (`RPM`, `TPM`, `RPD`, `TPD`) are **separate** from embedding quotas (`quota_{provider}_{model}_{mode}.json`). Estimates `input_tokens + max_output_tokens` via `TokenCounter` before reserving, reconciles actual `LLMUsage` tokens after completion, and enforces `max_generation_requests` per run with `offline_mocked` vs `live` isolation.
- **RAG Integration (`LLMService`):** Consumes `RetrievalService.retrieve(...)` with server-controlled `retrieval_purpose` (`internal_assessment`, `candidate_question`, `candidate_resource`). Reference answers and rubrics are passed **only** to internal assessment prompts (question evaluation/scoring), never to candidate-facing question generation. Retrieved chunks and candidate text are wrapped in untrusted-data XML/Markdown delimiters.
- **Centralized Prompt Registry (`app/ai/prompts/`):** Versioned `PromptTemplate` definitions (`prompt_id`, `version`, `required_variables`, `system_instruction`, `output_schema`, injection guardrails) for future categories: `jd_analysis`, `competency_extraction`, `question_generation`, `answer_evaluation`, `follow_up_generation`, `off_topic_redirection`, `skill_gap_analysis`, and `interview_report`.

---

## 8. Security & Privacy Architecture

- API keys stored as Pydantic `SecretStr` and redacted in all logs/errors (`AIza*`, `gsk_*`, `Bearer *`).
- Strict input/output character/token bounds, PII redaction before external calls on synthetic/dev tests, and Pydantic `extra="forbid"` validation on all structured LLM outputs.
- **Free-Tier Privacy Notice:** Never send real candidate PII, production credentials, or proprietary data to free-tier Gemini endpoints.
- **Database Gate:** Least-privilege `NOBYPASSRLS` PostgreSQL runtime role remains required prior to Phase 10 public APIs.

---

## 9. Proposed Phase 5 Folder Structure

```text
app/
├── ai/
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py                 # BaseLLMProvider & ToolCallingProvider protocols
│   │   ├── exceptions.py           # Typed LLM exception hierarchy
│   │   ├── factory.py              # Manual provider factory (no auto-fallback)
│   │   ├── gemini_provider.py      # Primary dev provider (google-genai async)
│   │   ├── groq_provider.py        # Optional manual OpenAI-compat provider (httpx)
│   │   ├── ollama_provider.py      # Optional local zero-cost provider
│   │   ├── output_parser.py        # Strict JSON + Pydantic v2 structured output parser
│   │   └── quota_manager.py        # Generation token/request quota wrapper
│   └── prompts/
│       ├── __init__.py
│       └── registry.py             # Versioned PromptRegistry + untrusted delimiters
├── schemas/
│   └── llm.py                      # LLMMessage, LLMRequest, LLMResponse, LLMUsage
└── services/
    └── llm_service.py              # Orchestrates PromptRegistry + Quota + RAG + Provider
scripts/
└── test_llm_service.py             # Offline mocked + bounded --live smoke CLI
tests/
├── test_llm_providers.py
├── test_llm_output_parser.py
└── test_llm_service.py
```

---

## 10. Phase 5.2–5.10 Implementation Roadmap & Open Decisions

- **5.2 (Completed):** Core LLM schemas (`app/schemas/llm.py`), 12 typed exceptions (`app/ai/llm/exceptions.py`), async `BaseLLMProvider` (`app/ai/llm/base.py`), lazy `LLMProviderFactory` + `OfflineMockLLMProvider` (`app/ai/llm/factory.py`), config extensions (`LLM_*` settings in `app/config.py` and `.env.example` with `LLM_LIVE_ENABLED=false` and `LLM_AUTO_FALLBACK_ENABLED=false`), and offline unit tests (`tests/test_llm_config.py`, `tests/test_llm_schemas.py`, `tests/test_llm_factory.py`).
- **5.3 (Completed):** `GeminiLLMProvider` (`app/ai/llm/providers/gemini.py`) using `google-genai` `client.aio.models.generate_content` with `HttpRetryOptions(attempts=1)`, lazy initialization, fail-closed live execution (`LLMLiveDisabledError` until `LLM_LIVE_ENABLED=true` and Phase 5.6 quota authorization), strict request/response mapping, typed error classification, deferred `generate_structured` (`LLMProviderNotImplementedError` until Phase 5.4), factory integration (`app/ai/llm/factory.py`), provider-independent `LLMService` (`app/services/llm_service.py`) as single concurrency/timeout owner with safe metadata logging, offline verification CLI (`scripts/test_llm_service.py`), verification report (`data/reports/llm_provider_report.json`), and mocked unit tests (`tests/test_llm_gemini_provider.py`, `tests/test_llm_service.py`).
- **5.4 (Completed):** `GeminiSchemaAdapter` (`app/ai/llm/schema_adapter.py`, targeting `response_json_schema` + `application/json` while omitting `response_schema`, rejecting recursive/remote `$ref` and missing `extra="forbid"`, stripping provider-unsupported string/numeric keywords while preserving application-side Pydantic validation), `StructuredOutputParser` (`app/ai/llm/structured_output.py`, strict JSON-object parsing with bounded size, no code fences/prose/duplicates/`NaN`/`Infinity`, and `model_validate_json(..., strict=True)`), Gemini & `LLMService` `generate_structured` integration (shared concurrency/timeout, `MAX_TOKENS` rejection via `LLMTruncatedResponseError`, sanitized Pydantic errors), hardened offline test-mock gate, offline CLI (`scripts/test_structured_output.py`), report (`data/reports/llm_structured_output_report.json`), and unit tests (`tests/test_structured_output.py`, `tests/test_llm_schema_adapter.py`, `tests/test_llm_gemini_structured.py`).
- **5.5 (Completed):** Centralized versioned prompt management under `app/ai/prompts/` (`app/schemas/prompt.py`, `PromptRegistry` with numeric SemVer ordering and SHA-256 `template_fingerprint`, `PromptVariableValidator`, single-pass `PromptRenderer` with XML-escaped untrusted delimiters, `TokenCounter` budget checks, RAG visibility boundary helper `extract_context_for_prompt`, `LLMService` rendered-prompt helpers, synthetic templates, offline CLI `scripts/test_prompt_management.py`, report `data/reports/prompt_management_report.json`, docs `docs/prompt_management.md`, and unit tests). See [docs/prompt_management.md](prompt_management.md).
- **5.6 (Completed):** Centralized `TokenBudgetManager`, `GenerationQuotaManager` (isolated from embedding quotas), atomic fail-closed `GenerationUsageLedger` (`data/llm/usage/`), `RequestBudgetController`, bounded `RetryManager` with `Retry-After` and overall deadlines, `LiveExecutionGuard` (fail-closed until live verification approval), request-scoped `GenerationExecutionMetrics`, offline CLI `scripts/test_llm_quota_retry.py`, report `data/reports/llm_quota_retry_report.json`, docs `docs/llm_quota_management.md`, and unit tests. See [docs/llm_quota_management.md](llm_quota_management.md).
- **5.6.1 (Completed):** Controlled Stage A offline preflight + Stage B live Gemini smoke verification (`3/3` requests passed on `gemini-3.5-flash-lite`, `140` input / `103` output / `243` total tokens, `0` retries, live execution disabled after run). See [docs/llm_live_verification.md](llm_live_verification.md).
- **5.7 (Completed Offline):** RAG-grounded generation layer (`app/services/rag_generation_service.py`, `app/ai/rag/generation/`, `app/schemas/rag_generation.py`, `app/ai/prompts/templates/grounded_generation.py`, offline CLI `scripts/test_rag_generation.py`, report `data/reports/rag_generation_offline_report.json`). See [docs/rag_generation_architecture.md](rag_generation_architecture.md) and [docs/rag_generation_security.md](rag_generation_security.md).
- **5.8:** Prompt injection defenses and adversarial evaluation.
- **5.5:** Controlled live Gemini smoke test (small bounded budget, synthetic prompts only).
- **5.6:** Optional `GroqLLMProvider` / `OllamaLLMProvider` offline implementations + factory tests.
- **5.7–5.10:** Phase 6+ readiness: business prompt templates, RAG-grounded evaluation/question generation, security/regression audit, and PR preparation.

**Governance & Open Decisions:**
1. User approved Google Gemini (`gemini-3.5-flash-lite`) as the primary free-tier development LLM for Phase 5.2+ while keeping `BaseLLMProvider` Claude-ready; formal trainer approval remains required by CFRSI for production/submission sign-off.
2. Confirmation of project-specific Gemini free-tier RPM/TPM/RPD limits in Google AI Studio before Phase 5.5 live smoke tests (no provider limits are hardcoded or invented in `app/config.py`).
3. Database deployment gate: least-privilege `NOBYPASSRLS` PostgreSQL runtime role remains required prior to Phase 10 public APIs.


## Phase 5.8 Security Integration

- Input sanitization, Unicode normalization, heuristic prompt-injection detection, retrieved-context scanning, stable `S1..Sn` source aliases, `1.1.0` hardened grounded prompts, and output/URL validation are documented in `docs/llm_security_architecture.md` and `docs/llm_security_limitations.md`.

## Phase 5.9 Evaluation Framework

- See `docs/llm_evaluation_architecture.md`, `docs/llm_evaluation_methodology.md`, `docs/llm_evaluation_results.md`, and `docs/rag_live_evaluation_plan.md`.
