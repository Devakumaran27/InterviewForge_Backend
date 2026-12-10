# Phase 5.8 – LLM Security Architecture

## Overview

The Phase 5.8 security layer (`app/ai/security/` and `app/schemas/llm_security.py`) provides defense-in-depth controls around `RAGGenerationService`, `GroundedContextProjector`, `GroundingSourceRegistry`, `GroundingValidator`, and versioned prompt templates (`1.1.0`).

## Defense-in-Depth Pipeline

1. **Input Normalization & Boundary Validation (`TextNormalizer`, `InputSecurityValidator`)**
   - Strips zero-width/invisible formatting characters and bidirectional overrides.
   - Applies Unicode `NFKC` normalization and flags mixed-script confusables and Base64-encoded override payloads.
   - Enforces query (`LLM_SECURITY_MAX_QUERY_LENGTH`) and filter (`LLM_SECURITY_MAX_FILTER_LENGTH`) length/character bounds.
2. **Heuristic Prompt-Injection Detection & Policy (`PromptInjectionDetector`, `SecurityPolicyEngine`)**
   - Evaluates normalized text against deterministic rules (`PI_IGNORE_INSTRUCTIONS`, `PI_SYSTEM_PROMPT_EXFIL`, `PI_ROLE_OVERRIDE`, `PI_DELIMITER_SPOOFING`, `PI_PRIVILEGE_ESCALATION`, `PI_INDIRECT_COMMAND`, and obfuscation signals).
   - Blocks high-risk inputs (`>= LLM_SECURITY_BLOCK_THRESHOLD`) with `PromptInjectionBlockedError` before any retrieval or LLM call.
3. **Purpose Isolation & Stable Source Aliases (`ContextAccessPolicy`, `GroundedContextProjector`, `GroundingSourceRegistry`)**
   - Enforces server-side `TrustedPurposeAuthorization`.
   - Assigns immutable per-request `S1..Sn` aliases prior to context scanning or token-budget reduction so excluding `S2` never shifts `S3` to `S2`.
   - Tracks `initial_aliases`, `excluded_aliases`, `dropped_aliases`, and `restricted_aliases` in `GroundingSourceRegistry`.
4. **Retrieved Context Scanning (`RetrievedContextSecurityScanner`)**
   - Scans each projected context block for indirect prompt injection and excludes offending blocks before prompt assembly.
5. **Hardened Grounded Prompts (`app/ai/prompts/templates/grounded_generation.py`)**
   - Introduces version `1.1.0` templates with explicit passive-data framing while preserving `1.0.0` for backward compatibility.
6. **Output Security Validation (`OutputSecurityValidator`)**
   - Checks generated text for canary/system-prompt/API-key/DB-URI leakage patterns.
   - Enforces `https://`-only candidate resource URLs and rejects localhost/loopback/link-local/private IPv4/IPv6 targets.
7. **Sanitized Audit Logging (`SecurityEventLogger`)**
   - Emits structured `SecurityAuditEvent` metadata with `sha256` prefixes and rule IDs, never logging raw secrets or full prompts.
