# Retrieval Benchmark Human Review Checklist

> [!IMPORTANT]
> All `30` queries and graded relevance labels in `evaluation/retrieval_benchmark.json` are **provisional** (`review_status: "provisional_requires_human_review"`) and have NOT yet been human-verified.

## Split & Category Summary
- **Development / Calibration Split (`dev`):** `20` queries (`rbench_01`–`rbench_04`, `rbench_06`–`rbench_08`, `rbench_11`–`rbench_13`, `rbench_15`–`rbench_17`, `rbench_19`–`rbench_20`, `rbench_22`, `rbench_24`, `rbench_26`–`rbench_27`, `rbench_29`).
- **Held-Out Test Split (`held_out`):** `10` queries (`rbench_05`, `rbench_09`–`rbench_10`, `rbench_14`, `rbench_18`, `rbench_21`, `rbench_23`, `rbench_25`, `rbench_28`, `rbench_30`).
- **Separation:** Held-out queries are frozen before live evaluation and never used for similarity threshold selection. The `5` Phase 4.8 smoke-test queries are kept separate from this benchmark.

## Human Reviewer Verification Checklist
For each `evaluation_id` in `evaluation/retrieval_benchmark.json`:
- [ ] Confirm `query_text` is a realistic paraphrase/intent and does not leak confidential data or copy corpus prompts verbatim.
- [ ] Inspect all `100` questions / `30` resources matching `metadata_filters` to verify no additional `grade=1` or `grade=2` relevant records were missed.
- [ ] Verify graded relevance scores (`0` = not relevant, `1` = partially relevant, `2` = highly relevant) and justifications.
- [ ] Confirm `dev` vs `held_out` split contains no near-duplicate paraphrases across splits.
- [ ] Confirm `out_of_domain` cases (`rbench_29`, `rbench_30`) have zero eligible records in the catalog (`expected_empty_result: true`).
- [ ] Update `review_status` to `"human_reviewed"` only after full manual sign-off.
