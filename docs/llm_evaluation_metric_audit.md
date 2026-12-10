# Phase 5.9 Stage A.1 – Evaluation Metric Audit

## Denominator & Independence Audit
- `strict_grounded_claim_rate` = `43 / 57` (`0.7544`, micro-averaged across evaluated claims; `43 + 0 + 8 + 6 + 0 = 57` exact reconciliation).
- `citation_precision_proxy` = `43 / 57` (`0.7544`, micro-averaged across claim-source pairs).
- `citation_completeness` = `43 / 57` (`0.7544`, micro-averaged across claims requiring citations).
- `GroundingEvaluator` evaluates claims against full included context fixtures, while `CitationEvaluator` evaluates each specific cited alias; `tests/test_evaluation_metric_audit.py` verifies they diverge independently when citations are missing or wrong.
- Zero-denominator slices return `None` / `not_evaluated`.
