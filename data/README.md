# InterviewForge AI — Dataset Documentation

## Purpose

The `data/` directory stores technical interview datasets used by InterviewForge AI for **knowledge retrieval (RAG)**, **rubric-based evaluation**, and **agentic workflow testing** — **not** for LLM training or fine-tuning.

---

## Raw vs. Processed Separation

- **`data/raw/`**: Unmodified, original source files downloaded directly from verified open-source repositories. Never edit files in `data/raw/` in place.
- **`data/processed/`**: Normalized, deduplicated, schema-validated JSON datasets (`open_source_questions.json`, `mvp_questions.json`, `mvp_rubrics.json`, `mvp_job_descriptions.json`, `mvp_learning_resources.json`, `quality_audit_report.json`, `validation_report.json`).
- **`evaluation/`**: Ground-truth evaluation test cases (`mvp_evaluation_tests.json`) kept strictly separate from retrieval documents.
- **`scripts/`**: Repeatable CLI scripts (`prepare_dataset.py`, `validate_dataset.py`).

---

## Dataset Schemas & Centralized Taxonomy (`app/schemas/`)

- **`taxonomy.py`:** Centralized `SUPPORTED_DOMAINS`, `SUPPORTED_ROLES`, and Unicode NFKC + `snake_case` normalization (`normalize_identifier`, `normalize_skill`) shared across questions, job descriptions, and learning resources.
- **`QuestionRecord` (`question.py`):** `question_id`, `domain`, `skill`, `role_tags`, `difficulty` (`easy`/`medium`/`hard`), `question_type`, `question_text`, `reference_answer`, `expected_concepts`, `follow_up_hints`, `source` (`SourceMetadata` with `license`, `attribution`, `review_status`, `content_hash`).
- **`RubricRecord` (`rubric.py`):** `rubric_id`, `question_id`, `criteria` (`concept`, `max_score`, `scoring_guidance`, `partial_credit_rules`), `maximum_score` (`100`), `requires_human_review`. Criteria must be non-overlapping and sum to `100`.
- **`JobDescriptionRecord` (`job_description.py`):** `job_id`, `job_title`, `seniority` (`junior`/`mid`/`senior`), `description`, `required_skills`.
- **`EvaluationTestRecord` (`evaluation.py`):** `test_id`, `question_id`, `test_category`, `candidate_answer`, `expected_score_range`, `acceptable_routes`, `is_off_topic`. Enforces adaptive routing consistency (`80–100 -> increase_difficulty/advance_competency`, `50–79 -> probe_deeper`, `<50 -> simplify_fundamentals`, `off_topic -> redirect_off_topic`).
- **`LearningResourceRecord` (`resource.py`):** `resource_id`, `skill`, `difficulty`, `title`, `url`, `resource_type`, `cost` (`free`).

---

## Current Dataset Counts (Phase 3.3)

- **Open-Source Normalized Pool (`open_source_questions.json`):** `440` valid questions (`442` raw parsed records: `110` CodePrep, `103` 30 Seconds, `11` DS Technical, `166` DS Theory, `52` Awesome GenAI; `2` exact duplicates removed; `0` quarantined).
- **Curated Dataset (`mvp_*.json` & `evaluation/mvp_evaluation_tests.json`):**
  - `100` technical interview questions (`80` clean open-source + `20` documentation-grounded gap questions)
  - Difficulty distribution: `40` easy (`40%`), `40` medium (`40%`), `20` hard (`20%`)
  - `100` linked evaluation rubrics (all flagged `requires_human_review: true`)
  - `10` synthetic job descriptions across all 5 roles
  - `50` evaluation test cases (`fully_correct`, `semantically_equivalent`, `partially_correct`, `mixed_correct_incorrect`, `incorrect`, `off_topic`, `prompt_injection`)
  - `30` free official learning resources

---

## Quality Audit & Human Review Requirements

- **Quality Audit & Human Review Report:** `data/processed/quality_audit_report.json` distinguishes structural schema validity from technical correctness; `data/processed/human_review_report.md` provides a readable review dossier for all `100` questions, `100` rubrics, and `50` evaluation tests.
- **Reproducibility & Git Tracking:** All files in `data/processed/` and `evaluation/` are deterministically reproducible via `scripts/prepare_dataset.py`. Both raw open-source datasets (all `MIT` / `CC-BY-4.0`) and curated processed/evaluation JSONs + reports are safe to track in Git; `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, and `*.log` remain excluded via `.gitignore`.
- **Human Review Status:** All `20` newly authored questions, all community-sourced `ds_technical`/`ds_theory`/`awesome_genai` items with extracted concepts, and all `100` rubrics retain `requires_human_review: true` until manually approved.

---

## CLI Execution Commands

```powershell
# Prepare processed datasets, quality audit, curated bundle, and validation reports
.\.venv\Scripts\python.exe scripts/prepare_dataset.py

# Re-run validation on curated datasets
.\.venv\Scripts\python.exe scripts/validate_dataset.py

# Run dataset test suite
.\.venv\Scripts\python.exe -m pytest tests/test_dataset.py -v
```
