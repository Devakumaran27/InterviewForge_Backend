# Phase 5.8 – LLM Security Limitations & Pending Gates

1. **Heuristic Detection Is Not Complete Protection**: `PromptInjectionDetector` and `RetrievedContextSecurityScanner` use deterministic regex/Unicode heuristics as defense-in-depth. Novel paraphrases, subtle semantic steering, or multi-turn obfuscated attacks can still bypass heuristic rules.
2. **Provisional Synthetic Benchmark**: `evaluation/llm_security_benchmark.json` contains 60 synthetic cases with provisional labels (`provisional_requires_human_review`) and does not represent independently audited production adversarial coverage.
3. **Pending Human Review**: Dataset records (`requires_human_review`) and benchmark relevance/security labels still require human review.
4. **CFRSI Provider Governance**: Gemini (`gemini-3.5-flash-lite`) is used for free-tier development; formal CFRSI trainer approval for provider substitution remains pending.
5. **Database Privilege Gate**: Least-privilege application database role enforcement (replacing `BYPASSRLS` before production) remains an open deployment gate.
