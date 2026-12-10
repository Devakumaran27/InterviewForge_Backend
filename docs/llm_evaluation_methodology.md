# Phase 5.9 – LLM Evaluation Methodology

## 1. Benchmark Design & Independence
- `evaluation/llm_grounding_benchmark.json` contains **60 synthetic cases** (`40` dev, `20` held_out) across 8 categories (`answerable_grounded`, `insufficient_evidence`, `unsupported_claims`, `contradictory_evidence`, `citation_correctness`, `assessment_consistency`, `candidate_resource`, `security_sensitive`).
- `evaluation/llm_evaluator_calibration.json` contains **14 calibration cases** validating the evaluation engine independently of model quality.
- All synthetic labels carry `provisional_requires_human_review`.

## 2. Deterministic & Heuristic Metrics
- **Concept Coverage:** `matched_concepts / applicable_expected_concepts` with acceptable alternatives and negation awareness (`not_evaluated` when no concepts apply).
- **Strict Grounded Claim Rate:** `supported_claims / total_evaluated_claims` (`not_evaluated` if no claims exist).
- **Citation Precision Proxy:** `supported_claim_source_pairs / total_evaluated_claim_source_pairs`.
- **Citation Completeness:** `factual_claims_with_sufficient_citations / factual_claims_requiring_citations`.
- **Abstention Recall / Precision:** Distinguishes `correct_abstention`, `incorrect_abstention`, `incorrect_answer`, `security_rejection`, and `infrastructure_failure`.
- **Assessment Consistency:** Normalized 0–100 score-range check and `5.0`-point paraphrase consistency tolerance.

## 3. Known Limitations
- Lexical/numeric/negation heuristics are proxies, **not** verified factual entailment.
- Human review remains mandatory for dataset records, benchmark labels, and semantic grounding judgments.
