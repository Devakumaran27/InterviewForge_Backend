import type {
  CandidateQuestionPayload,
  InterviewReportResponse,
  InterviewStatusResponse,
  SubmitAnswerResponse,
} from "@/types/interview";

export const DEMO_INTERVIEW_ID = "int_demo_1234567890";
export const DEMO_ACCESS_TOKEN = "demo_token_interviewforge_2026";

export const MOCK_QUESTIONS: CandidateQuestionPayload[] = [
  {
    question_id: "q_demo_1",
    question_text: "Explain how cosine similarity works in pgvector for semantic retrieval.",
    difficulty: "easy",
    round_number: 1,
  },
  {
    question_id: "q_demo_2",
    question_text: "Compare HNSW and IVFFlat indexes in PostgreSQL pgvector.",
    difficulty: "medium",
    round_number: 2,
  },
  {
    question_id: "q_demo_3",
    question_text: "What distinguishes a @classmethod from a @staticmethod in Python?",
    difficulty: "medium",
    round_number: 3,
  },
  {
    question_id: "q_demo_4",
    question_text: "How does LangGraph checkpointing enable idempotent interview recovery?",
    difficulty: "hard",
    round_number: 4,
  },
  {
    question_id: "q_demo_5",
    question_text: "How do you prevent prompt injection in retrieved RAG context blocks?",
    difficulty: "hard",
    round_number: 5,
  },
  {
    question_id: "q_demo_6",
    question_text: "Explain backpressure handling in a bounded WebSocket audio queue.",
    difficulty: "hard",
    round_number: 6,
  },
  {
    question_id: "q_demo_7",
    question_text: "How does FastMCP enforce least-privilege tool boundaries?",
    difficulty: "hard",
    round_number: 7,
  },
  {
    question_id: "q_demo_8",
    question_text: "How would you design deterministic rubric evaluation without LLM score drift?",
    difficulty: "hard",
    round_number: 8,
  },
];

export const MOCK_STATUS_IN_PROGRESS: InterviewStatusResponse = {
  interview_id: DEMO_INTERVIEW_ID,
  target_role: "Generative AI Developer",
  interview_status: "in_progress",
  current_question: MOCK_QUESTIONS[2],
  current_difficulty: "medium",
  completed_scored_rounds: 2,
  planned_rounds: 8,
  conversation_history: [
    {
      question_id: "q_demo_1",
      round_number: 1,
      difficulty: "easy",
      consumed_scored_round: true,
      is_off_topic: false,
      candidate_safe_explanation: "Solid grasp of normalized vector angle similarity.",
    },
    {
      question_id: "q_demo_2",
      round_number: 2,
      difficulty: "medium",
      consumed_scored_round: true,
      is_off_topic: false,
      candidate_safe_explanation: "Clear trade-off comparison between recall and build time.",
    },
  ],
  is_completed: false,
  report_available: false,
};

export const MOCK_STATUS_NOT_STARTED: InterviewStatusResponse = {
  interview_id: DEMO_INTERVIEW_ID,
  target_role: "Generative AI Developer",
  interview_status: "created",
  current_question: null,
  current_difficulty: null,
  completed_scored_rounds: 0,
  planned_rounds: 8,
  conversation_history: [],
  is_completed: false,
  report_available: false,
};

export const MOCK_STATUS_COMPLETED: InterviewStatusResponse = {
  ...MOCK_STATUS_IN_PROGRESS,
  interview_status: "completed",
  current_question: null,
  current_difficulty: "hard",
  completed_scored_rounds: 8,
  conversation_history: [
    ...MOCK_STATUS_IN_PROGRESS.conversation_history,
    {
      question_id: "q_demo_3",
      round_number: 3,
      difficulty: "medium",
      consumed_scored_round: true,
      is_off_topic: false,
      candidate_safe_explanation: "Accurate cls vs staticmethod distinction.",
    },
    {
      question_id: "q_demo_4",
      round_number: 4,
      difficulty: "hard",
      consumed_scored_round: true,
      is_off_topic: false,
      candidate_safe_explanation: "Solid LangGraph checkpointing explanation.",
    },
    {
      question_id: "q_demo_5",
      round_number: 5,
      difficulty: "hard",
      consumed_scored_round: true,
      is_off_topic: false,
      candidate_safe_explanation: "Strong RAG context isolation strategy.",
    },
    {
      question_id: "q_demo_6",
      round_number: 6,
      difficulty: "hard",
      consumed_scored_round: true,
      is_off_topic: false,
      candidate_safe_explanation: "Clear bounded audio queue backpressure design.",
    },
    {
      question_id: "q_demo_7",
      round_number: 7,
      difficulty: "hard",
      consumed_scored_round: true,
      is_off_topic: false,
      candidate_safe_explanation: "Good FastMCP least-privilege boundary overview.",
    },
    {
      question_id: "q_demo_8",
      round_number: 8,
      difficulty: "hard",
      consumed_scored_round: true,
      is_off_topic: false,
      candidate_safe_explanation: "Deterministic rubric evaluation principles covered.",
    },
  ],
  is_completed: true,
  report_available: true,
};

export const MOCK_REPORT_COMPLETED: InterviewReportResponse = {
  interview_id: DEMO_INTERVIEW_ID,
  target_role: "Generative AI Developer",
  overall_score: 82.5,
  completed_scored_rounds: 8,
  completion_status: "completed",
  competency_breakdown: [
    { skill: "Python & Async FastAPI", rounds_assessed: 3, average_score: 88.0, assessed: true },
    { skill: "RAG & pgvector Retrieval", rounds_assessed: 3, average_score: 81.5, assessed: true },
    { skill: "LangGraph Orchestration", rounds_assessed: 2, average_score: 76.0, assessed: true },
    { skill: "Kubernetes Deployment", rounds_assessed: 0, average_score: null, assessed: false },
  ],
  strengths: [
    { title: "Async concurrency & Pydantic boundary validation" },
    { title: "pgvector HNSW recall vs memory trade-offs" },
  ],
  knowledge_gaps: [
    {
      concept_name: "LangGraph interrupt recovery",
      severity: "medium",
      improvement_focus: "Review deterministic thread_id checkpoint replay on transient failures.",
    },
  ],
  recommended_resources: [
    {
      title: "LangGraph Persistence & Checkpointing Guide",
      recommendation_reason: "Addresses checkpoint replay and idempotent turn recovery.",
      url: "https://langchain-ai.github.io/langgraph/concepts/persistence/",
      skill: "LangGraph Orchestration",
    },
    {
      title: "pgvector Indexing Performance Notes",
      recommendation_reason: "Deepen tuning of ef_search and m parameters for HNSW.",
      url: "https://github.com/pgvector/pgvector#hnsw",
      skill: "RAG & pgvector Retrieval",
    },
  ],
};

export const MOCK_ANSWER_NEXT: SubmitAnswerResponse = {
  interview_id: DEMO_INTERVIEW_ID,
  submission_id: "sub_demo_3",
  interview_status: "in_progress",
  consumed_scored_round: true,
  completed_scored_rounds: 3,
  planned_rounds: 8,
  candidate_safe_feedback: "Accurate distinction between cls binding and staticmethod behavior.",
  adaptive_decision_explanation: "Advancing difficulty to hard based on consistent accuracy.",
  next_question: MOCK_QUESTIONS[3],
  is_completed: false,
};
