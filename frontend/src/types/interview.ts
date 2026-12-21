export type InterviewStatus =
  "created" | "in_progress" | "completed" | "incomplete" | "failed" | "questions_exhausted";

export type SeniorityLevel = "junior" | "mid" | "senior";
export type AnswerInputMode = "text_to_text" | "voice_to_text" | "voice_to_voice";

export interface APIErrorResponse {
  error_code: string;
  message: string;
  request_id: string;
  retryable: boolean;
}

export interface CandidateQuestionPayload {
  question_id: string;
  question_text: string;
  difficulty: string;
  round_number: number;
}

export interface CandidateTurnProjection {
  question_id: string;
  round_number: number;
  difficulty: string;
  consumed_scored_round: boolean;
  is_off_topic: boolean;
  candidate_safe_explanation: string;
}

export interface InterviewStatusResponse {
  interview_id: string;
  target_role: string | null;
  interview_status: InterviewStatus;
  current_question: CandidateQuestionPayload | null;
  current_difficulty: string | null;
  completed_scored_rounds: number;
  planned_rounds: number;
  conversation_history: CandidateTurnProjection[];
  is_completed: boolean;
  report_available: boolean;
}

export interface StartInterviewResponse {
  interview_id: string;
  interview_status: InterviewStatus;
  current_question: CandidateQuestionPayload | null;
  current_round: number;
  planned_rounds: number;
  candidate_safe_explanation: string | null;
}

export interface SubmitAnswerRequest {
  question_id: string;
  submission_id: string;
  candidate_answer: string;
  input_mode: AnswerInputMode;
  is_finalized: true;
  was_manual_completion: boolean;
}

export interface SubmitAnswerResponse {
  interview_id: string;
  submission_id: string;
  interview_status: InterviewStatus;
  consumed_scored_round: boolean;
  completed_scored_rounds: number;
  planned_rounds: number;
  candidate_safe_feedback: string;
  adaptive_decision_explanation: string;
  next_question: CandidateQuestionPayload | null;
  is_completed: boolean;
}

export interface CompetencyBreakdownItem {
  skill?: string;
  competency_id?: string;
  rounds_assessed: number;
  average_score: number | null;
  assessed?: boolean;
}

export interface KnowledgeGapItem {
  concept_name?: string;
  severity?: string;
  improvement_focus?: string;
  summary?: string;
}

export interface RecommendedResourceItem {
  title?: string;
  recommendation_reason?: string;
  url?: string;
  skill?: string;
}

export interface InterviewReportResponse {
  interview_id: string;
  target_role: string | null;
  overall_score: number;
  competency_breakdown: CompetencyBreakdownItem[];
  strengths: Array<{ summary?: string; title?: string; concept_name?: string } | string>;
  knowledge_gaps: KnowledgeGapItem[];
  recommended_resources: RecommendedResourceItem[];
  completed_scored_rounds: number;
  completion_status: string;
}
