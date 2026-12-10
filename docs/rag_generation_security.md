# InterviewForge AI — RAG-Grounded Generation Security & Isolation

**Status:** Phase 5.7 Offline Verification Complete (`feature/llm-integration`)

---

## 1. Purpose-to-Data Access Matrix (`ContextAccessPolicy`)

| Purpose | Trusted Caller Auth Required | Question Text | Reference Answers / Concepts / Rubrics | Learning Resources |
| :--- | :---: | :---: | :---: | :---: |
| `internal_assessment` | Yes (`allow_internal_assessment=True`) | Permitted | Permitted | Prohibited |
| `candidate_question` | No | Permitted (`CandidateQuestionItem`) | **Prohibited** | Prohibited |
| `candidate_resource` | No | Prohibited | **Prohibited** | Permitted (`candidate_safe` only) |

- Evaluation, held-out, and unknown-purpose records are rejected fail-closed (`RAGAccessPolicyError`).
- Client request fields/metadata cannot grant `internal_assessment` access, override visibility, or supply trusted system prompts/schemas.

---

## 2. Multi-Layer Isolation Controls

1. **Retrieval Filter Construction:** `RAGGenerationService` maps requests to purpose-specific `document_type` and `top_k` bounds.
2. **Retrieval Result Validation:** `GroundedContextProjector` rejects stale embedding metadata, duplicate `source_record_id`s, benchmark/held-out IDs, and any internal `RetrievedQuestion` rows leaking into candidate paths.
3. **Context Projection & Fingerprinting:** Candidate-question blocks include only `title`, `question_text`, `domain`, `skill`, and `difficulty`.
4. **Prompt Rendering:** `rag.*@1.0.0` templates treat `query` and `context` as untrusted XML-delimited data.
5. **Structured Output Validation:** Strict Pydantic `extra="forbid"` schemas (`CandidateResourceLLMOutput` omits URL fields; URLs are resolved from `GroundingSourceRegistry`).
6. **Candidate Response Serialization:** Separate `CandidateSafeGenerationResult` model omits `resolved_sources`, internal IDs, reference answers, and rubrics.
7. **Logging & Telemetry:** Operational logs emit only IDs, counts, latencies, and status codes.

---

## 3. Known Limitations & Governance Gates

- **Structural vs. Semantic Grounding:** `GroundingValidator` verifies structural citation validity (`S1..Sk`), NOT semantic entailment or factual truth (planned for Phase 5.9).
- **Prompt Injection:** Delimiters and access policies are not complete prompt-injection defenses (planned for Phase 5.8).
- **Database Isolation Gate:** The PostgreSQL connection still uses a role with `BYPASSRLS`; RLS does not protect requests made with `BYPASSRLS`. A least-privilege `NOBYPASSRLS` runtime role is required before public deployment.
- **Human Review & CFRSI:** Question/rubric content, retrieval benchmark relevance labels, and CFRSI formal trainer approval for Gemini substitution remain pending.


## Phase 5.8 Threat Model & Controls

- See `docs/llm_security_threat_model.md`, `docs/llm_security_architecture.md`, and `docs/llm_security_limitations.md` for full Phase 5.8 defense-in-depth controls, resource URL allowlisting, and heuristic limitations.
