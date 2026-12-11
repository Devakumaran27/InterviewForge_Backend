# Phase 6 Core AI Module Contracts

All contracts below are typed Pydantic v2 models (`extra="forbid"`) designed for `langchain-core` `RunnableLambda` composition, future MCP tool wrapping, and future LangGraph state nodes. Candidate-facing models strictly exclude `reference_answer`, `evaluation_rubric`, and internal scoring weights.

## 1. Unified Multimodal Answer Input Contract

```python
class AnswerInputMode(str, Enum):
    TEXT = "text_to_text"
    VOICE_TO_TEXT = "voice_to_text"
    VOICE_TO_VOICE = "voice_to_voice"

class UnifiedCandidateAnswer(BaseModel):
    session_id: str
    question_id: str
    input_mode: AnswerInputMode
    final_transcript_text: str  # Finalized text from typing or Phase 13A ASR
    was_manual_completion: bool = False
    # Audio metadata, accent, pitch, and inferred emotion are explicitly excluded.
```

## 2. Module Input / Output Contracts

1. **Job Description Analyzer (`JobDescriptionAnalyzer`)**
   - Input: `JobDescriptionAnalysisRequest(raw_jd_text: str, target_role: str | None)`
   - Output: `JobDescriptionAnalysisResult(role_title: str, seniority: Literal["easy", "medium", "hard", "unknown"], required_skills: list[str], preferred_skills: list[str], responsibilities: list[str], experience_requirements: ExperienceRequirement, evidence_quotes: list[str], conflicting_signals: list[str], domain_weights: dict[str, float] | None = None)` *(Note: `domain_weights` is optional and deferred to Phase 6.3 `CompetencyExtractor` for final competency weighting.)*
2. **Competency Extractor (`app/ai/core/competency_extractor.py`)**
   - Input: `CompetencyExtractionRequest(jd_analysis: JobDescriptionAnalysisResult, target_seniority: SeniorityOrUnknown | None, planned_rounds: int = 8)`
   - Output: `CompetencyProfile(job_title: str, seniority: SeniorityOrUnknown, competencies: list[CompetencyItem], total_weight: float, unsupported_skills: list[str], coverage_warnings: list[str])`
3. **Interview Question Generator (`app/ai/core/question_generator.py`)**
   - Input: `QuestionGenerationRequest(interview_id: str, competency_id: str, skill: str, domain: str, seniority: SeniorityOrUnknown, difficulty: DifficultyLevel, round_number: int, asked_question_ids: list[str], previous_question_texts: list[str], knowledge_gap: str | None, use_llm_formulation: bool)`
   - Internal Output: `InternalGeneratedQuestion(..., reference_answer, expected_concepts, rubric_id, generation_method, fallback_reason)`
   - Candidate-Safe Output: `CandidateQuestion(question_id, competency_id, skill, question_text, difficulty, round_number)` via `to_candidate_question(round_number)`
4. **Candidate Answer Analyzer (`app/ai/core/answer_analyzer.py`)**
   - Input: `AnswerAnalysisRequest(interview_id, round_number, internal_question, candidate_answer: UnifiedCandidateAnswer, selected_competency, rubric)`
   - Output: `AnswerAnalysisResult(question_id, competency_id, concept_assessments, strengths, misconceptions, missing_concepts, answer_relevance, assessment_summary, analysis_status)` *(internal; verbatim quote & concept ID validated)*
5. **Rubric-Based Evaluator (`app/ai/core/rubric_evaluator.py`)**
   - Input: `internal_question`, `analysis: AnswerAnalysisResult`, `rubric: RubricRecord`
   - Output: `RubricEvaluationResult(question_id, rubric_id, competency_id, criterion_results, raw_score, maximum_score, normalized_score, performance_band, strengths, improvement_areas, evaluation_status)` *(deterministic; `calculate_score()` reusable by FastMCP)*
6. **Knowledge-Gap Analyzer (`app/ai/core/knowledge_gap_analyzer.py`)**
   - Input: `analysis: AnswerAnalysisResult`, `evaluation: RubricEvaluationResult`, `competency_priority`, `competency_history`
   - Output: `KnowledgeGapAnalysisResult(question_id, competency_id, demonstrated_concepts, knowledge_gaps, priority_gap, recommended_focus, observation_scope)` *(deterministic; reusable by FastMCP `analyze_skill_gap`)*
7. **Adaptive Difficulty Engine (`app/ai/core/adaptive_difficulty.py`)**
   - Input: `AdaptiveDifficultyRequest(current_competency_id, current_difficulty, evaluation_result, knowledge_gap_result, competency_profile, completed_scored_rounds, planned_scored_rounds=8, competency_history)`
   - Output: `AdaptiveDifficultyDecision(previous_difficulty, next_difficulty, next_action, target_competency_id, target_concept, reason_code, decision_summary, completed_scored_rounds, fallback_reason)` *(deterministic; minimum 8 scored rounds enforced)*
8. **Follow-Up Question Generator (`app/ai/core/follow_up_generator.py`)**
   - Input: `FollowUpGenerationRequest(interview_id, current_question, competency_profile, answer_analysis, evaluation_result, knowledge_gap_result, adaptive_decision, asked_question_ids, previous_question_texts, completed_scored_rounds, planned_scored_rounds=8, use_llm_formulation=False)`
   - Output: `FollowUpGenerationResult(next_action, next_question, candidate_next_question, target_competency_id, target_concept, next_difficulty, reason_code, generation_status, fallback_reason)`
9. **Off-Topic Detector (`app/ai/core/off_topic_detector.py`)**
   - Input: `analysis: AnswerAnalysisResult`, `question_text: str`
   - Output: `OffTopicDetectionResult(relevance, is_off_topic, should_redirect, consumes_scored_round, reason_code, redirect_message)` *(deterministic)*
10. **Decision Explanation Generator (`app/ai/core/decision_explanation.py`)**
    - Input: `off_topic_result`, `current_difficulty`, `current_competency_id`, `adaptive_decision`, `follow_up_result`
    - Output: `DecisionExplanationResult(decision_type, reason_code, explanation, previous_difficulty, next_difficulty, target_competency_id)` *(candidate-safe)*
11. **Complete Turn Pipeline (`BatchBEvaluationPipeline.process_turn`)**
    - Output: `InterviewTurnResult(..., candidate_projection: CandidateSafeTurnProjection, is_completed: bool)`
