# Phase 8 — LangGraph Adaptive Interview Workflow

## 1. Architecture & Dependency

- **LangGraph Version:** `langgraph==1.3.2` (pinned in `requirements.txt`, compatible with `Python 3.13.13`, `langchain-core==1.9.4`, `fastmcp==4.2.8`, `pydantic==2.14.4`).
- **Graph Module:** `app/ai/agents/graph.py` (`build_interview_graph`), `app/ai/agents/nodes.py`, `app/ai/agents/routing.py`, `app/ai/agents/state.py`, `app/ai/agents/mcp_client.py`, and `app/services/interview_workflow_service.py`.

## 2. Typed State (`InterviewState`)

JSON-serializable `TypedDict` tracking `interview_id`, `job_description`, `seniority`, `competencies`, `current_competency_id`, `current_skill`, `current_difficulty`, `current_question`, `candidate_question`, `current_rubric`, `candidate_answer`, `current_round`, `total_rounds`, `conversation_history`, `asked_question_ids`, `previous_question_texts`, `competency_scores`, `competency_history`, `answer_analysis`, `off_topic_result`, `rubric_evaluation`, `knowledge_gaps`, `all_knowledge_gaps`, `adaptive_decision`, `next_action`, `follow_up_reason`, `decision_explanation`, `redirect_message`, `is_completed`, `completion_status`, and `final_report`.

## 3. Nodes, Conditional Edges & Interrupt/Resume

- **Flow:** `START -> analyze_jd -> extract_competencies -> retrieve_question -> wait_for_answer -> evaluate_answer -> (redirect_candidate -> wait_for_answer | score_and_analyze_gaps -> adaptive_router -> (generate_follow_up -> wait_for_answer | generate_report -> END))`
- **Interrupt & Resume:** `wait_for_answer_node` pauses via `langgraph.types.interrupt(...)` with candidate-safe prompt data and resumes via `Command(resume=...)` keyed by `thread_id=interview_id`, validating `UnifiedCandidateAnswer` (`is_finalized=True`, `question_id` match).
- **MCP Integration:** `MCPClientGateway` invokes all 6 FastMCP tools (`search_questions`, `check_duplicate_question`, `get_rubric`, `calculate_score`, `analyze_skill_gap`, `recommend_resources`) over a shared in-process `fastmcp.Client` lifecycle.
- **Adaptive Routing & Completion:** Enforces `>= 8` valid scored rounds before `complete_interview`; off-topic turns redirect without consuming a round; explicit `"I don't know"` is scored fairly; question exhaustion produces a controlled `questions_exhausted` assessment without fabricating scores.

## 4. Phase 9 Persistence Requirements

- Phase 8 uses LangGraph's `InMemorySaver` checkpointer for offline/in-memory execution.
- Phase 9 will replace `InMemorySaver` with a PostgreSQL-backed persistent checkpointer in Supabase (`NOBYPASSRLS` role, session ownership enforcement) without changing node contracts.
