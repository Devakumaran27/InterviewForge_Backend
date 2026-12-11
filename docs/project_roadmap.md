# InterviewForge AI — Project Roadmap

## Completed Phases (Backend: `InterviewForge_Backend`)

- **Phase 1:** FastAPI backend initialization, `/`, `/health`, `/health/db`, `/docs`, `/openapi.json`.
- **Phase 2:** Supabase PostgreSQL & `pgvector` (`0.8.2`) integration, migrations `001`–`003`.
- **Phase 3:** Curated & validated interview datasets (`10` JDs, `100` questions, `100` rubrics, `30` learning resources).
- **Phase 4:** RAG ingestion & semantic retrieval (`130` documents, `130` chunks, `130` `768`-dim `gemini-embedding-001` embeddings, `630` total records, benchmark evaluation).
- **Phase 5:** LLM provider abstraction, async `GeminiLLMProvider` (`gemini-3.5-flash-lite`), structured output, versioned prompts (`v1.1.0`), token/quota/ledger controls, RAG-grounded generation, prompt injection/output security, offline evaluation (`290/290` tests), pool stabilization, and `read_only_transaction`. *(Live RAG generation deferred with documented limitations; human review & `NOBYPASSRLS` role pending.)*

## Active & Planned Backend Phases

- **Phase 6 (6.1–6.12 Complete; 6.13 Git Closure Pending):** Core AI Modules & `langchain-core==1.9.4` Runnable Integration (Batch A: `JobDescriptionAnalyzer`, `CompetencyExtractor`, `InterviewQuestionGenerator`; Batch B: `CandidateAnswerAnalyzer`, `RubricEvaluator`, `KnowledgeGapAnalyzer`, `AdaptiveDifficultyEngine`; Batch C: `FollowUpQuestionGenerator`, `OffTopicDetector`, `DecisionExplanationGenerator`, `BatchBEvaluationPipeline.process_turn`).
- **Phase 7:** FastMCP Tool Server (`search_questions`, `get_rubric`, `calculate_score`, `check_duplicate_question`, `analyze_skill_gap`, `recommend_resources`).
- **Phase 8:** LangGraph Stateful Interview Orchestration & Adaptive Session Loop.
- **Phase 9:** Persistent Cloud Memory, Least-Privilege `NOBYPASSRLS` Role, Principal-Bound Auth & Session APIs.
- **Phase 10:** ReportLab PDF Assessment Reports & n8n Post-Interview Automation Hooks.
- **Phase 13A:** Multimodal Speech Processing (Voice-to-Text & Voice-to-Voice):
  - Real-time parallel microphone listening while the candidate answers.
  - Concurrent audio capture and incremental transcription.
  - Voice activity detection (VAD) and automatic end-of-speech detection with manual completion fallback.
  - Preliminary local concept tracking during speech, followed by a single final technical evaluation after transcript completion (zero repeated LLM calls on partial transcripts; zero scoring on accent, voice characteristics, or inferred emotions).

## Separate Frontend Repository (`InterviewForge_Frontend`)

- **Phase 14–19:** Separate Streamlit frontend repository integrating Text-to-Text, Voice-to-Text, and Voice-to-Voice interview modes after backend completion.
