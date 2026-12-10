# InterviewForge AI — Centralized Prompt Management Architecture

**Status:** Phase 5.5 Offline Implementation & Verification Complete (`feature/llm-integration`)
**Primary Package:** `app/ai/prompts/`
**Schemas:** `app/schemas/prompt.py`

---

## 1. Overview & Architecture

InterviewForge AI centralizes all prompt templates, semantic versions, variable validation, trust-boundary separation, and heuristic token estimation under `app/ai/prompts/` so future interview modules, LangGraph nodes, and MCP tools never hardcode raw prompt strings.

```mermaid
flowchart LR
    Caller["Application / Service Caller"] -->|"PromptRenderRequest (prompt_id, optional version, variables)"| Registry["PromptRegistry (app/ai/prompts/registry.py)"]
    Registry -->|"Lookup immutable PromptTemplate + numeric SemVer"| Validator["PromptVariableValidator (app/ai/prompts/validator.py)"]
    Validator -->|"Strict type, bounds, depth & finite-number checks"| Renderer["PromptRenderer (app/ai/prompts/renderer.py)"]
    Renderer -->|"Single-pass substitution + XML tag escaping"| Counter["TokenCounter (app/ai/rag/token_counter.py)"]
    Counter -->|"Heuristic token estimate + byte/token budget check"| Rendered["RenderedPrompt"]
    Rendered -->|"rendered_prompt_to_llm_request / structured"| Service["LLMService (app/services/llm_service.py)"]
```

---

## 2. Schemas, Versioning & Fingerprinting

- **Schemas (`app/schemas/prompt.py`):** `PromptIdentifier`, `PromptVersion`, `PromptPurpose` (reusing `LLMGenerationPurpose`), `PromptVariableType`, `PromptVariableTrustLevel`, `PromptVariableDefinition`, `PromptTemplate`, `PromptRenderRequest`, `RenderedPrompt`, `PromptMetadata`, and `PromptRenderMetrics`, all configured with `extra="forbid"`.
- **Semantic Versioning:** `PromptVersion` parses `MAJOR.MINOR.PATCH` numerically (`1.10.0 > 1.9.0`). `PromptRegistry` rejects duplicate `(prompt_id, version)` registrations (`DuplicatePromptVersionError`) and never overwrites existing versions. Future production workflows must pin explicit prompt versions.
- **Deterministic Fingerprinting:** `PromptTemplate` computes a SHA-256 `template_fingerprint` over template text, variable definitions, purpose, and schema metadata (never timestamps or candidate/user inputs).

---

## 3. Variable Validation & Safe Rendering

- **Strict Validation (`PromptVariableValidator`):** Supports `string`, `integer`, `float`, `boolean`, `list`, and `object` without silent coercion (`"3"` or `True` are rejected for `integer`). Rejects missing required variables, unexpected variables, empty required strings/collections, oversized strings/collections, excessive nesting depth, and `NaN`/`Infinity`.
- **Single-Pass Rendering (`PromptRenderer`):** Uses standard-library `string.Formatter().parse` at registration time to enforce simple `{identifier}` placeholders (no `eval()`, `exec()`, Jinja2, attribute traversal, format specs, or dynamic imports). Runtime substitution runs in a single pass so user-provided `{...}` syntax remains literal data.

---

## 4. Trust Separation & RAG Visibility Boundaries

- **Trusted vs. Untrusted Variables:** `system_instruction_template` only permits `PromptVariableTrustLevel.TRUSTED` placeholders; any `UNTRUSTED` variable in system instructions raises `PromptTrustViolationError` at registration.
- **Untrusted Delimiters:** Untrusted variables are serialized (via `json.dumps(..., allow_nan=False)` for containers) and HTML-escaped inside `<untrusted_*>` XML tags so embedded closing tags cannot break structure.
- **RAG Compatibility (`extract_context_for_prompt`):** Enforces Phase 4 `RetrievalPurpose` boundaries (`internal_assessment`, `candidate_question`, `candidate_resource`) so internal reference answers and evaluation rubrics never enter candidate-facing prompts.
- **Security Note:** Delimiters are a structural aid only; comprehensive prompt-injection defenses will be implemented in Phase 5.8.

---

## 5. Token Estimation & Safe Logging

- **Heuristic Token Estimation:** Reuses `TokenCounter` (`heuristic_subword_bpe_regex_v1`, `is_exact_api_token_count=False`). Oversized rendered prompts raise `PromptSizeExceededError` rather than silently truncating instructions. No provider `countTokens` API calls are made.
- **Safe Logging:** Logs only `prompt_id`, `version`, `template_fingerprint[:12]`, `purpose`, `duration_ms`, `variable_count`, `estimated_total_tokens`, and `error_category`. `RenderedPrompt.__repr__` and logs never emit rendered prompt bodies, candidate answers, rubrics, or secrets.

---

## 6. Offline Verification & Governance

```powershell
.\.venv\Scripts\python.exe scripts/test_prompt_management.py
.\.venv\Scripts\python.exe -m pytest -v
```

- **Live Execution Gate:** `--live` is rejected until Phase 5.6 centralized generation quota/retry management and explicit authorization are complete.
- **Governance:** CFRSI formal trainer approval for Gemini as primary development LLM and the least-privilege `NOBYPASSRLS` PostgreSQL runtime role gate prior to Phase 10 public APIs remain required.
