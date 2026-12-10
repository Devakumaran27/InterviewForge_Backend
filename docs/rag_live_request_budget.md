# Phase 5.9 Stage A.1 – Persistent Combined Request Budget (5 + 4 = 9)

- `PersistedCombinedRequestBudget` (`app/ai/llm/combined_budget.py`) enforces a strict `5` embedding + `4` generation = `9` combined ceiling (`Scenario-E` generation = `0`) with `0` retries and concurrency `1`.
- Uses Windows `msvcrt.locking` + atomic `os.replace` across `reserved -> dispatch_started -> succeeded | failed | uncertain`, failing closed on missing/corrupt ledgers, expired/unapproved plans, or fingerprint mismatches.
- `evaluation/live_rag_authorization_plan.template.json` is an **unapproved template** only; Stage B remains unauthorized.
