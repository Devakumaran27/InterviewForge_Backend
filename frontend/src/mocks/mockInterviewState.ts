import {
  MOCK_QUESTIONS,
  MOCK_STATUS_COMPLETED,
  MOCK_STATUS_IN_PROGRESS,
  MOCK_STATUS_NOT_STARTED,
} from "@/mocks/fixtures/interviewFixtures";
import type { MockScenario } from "@/stores/sessionStore";
import type {
  InterviewStatusResponse,
  StartInterviewResponse,
  SubmitAnswerRequest,
  SubmitAnswerResponse,
} from "@/types/interview";

interface MockSessionEntry {
  status: InterviewStatusResponse;
  submissions: Map<string, SubmitAnswerResponse>;
}

const sessions = new Map<string, MockSessionEntry>();

function cloneBaseStatus(id: string, scenario: MockScenario): InterviewStatusResponse {
  if (scenario === "not_started")
    return { ...MOCK_STATUS_NOT_STARTED, interview_id: id, conversation_history: [] };
  if (scenario === "completed")
    return {
      ...MOCK_STATUS_COMPLETED,
      interview_id: id,
      conversation_history: [...MOCK_STATUS_COMPLETED.conversation_history],
    };
  return {
    ...MOCK_STATUS_IN_PROGRESS,
    interview_id: id,
    conversation_history: [...MOCK_STATUS_IN_PROGRESS.conversation_history],
  };
}

export function resetMockInterviewState(): void {
  sessions.clear();
}

export function getOrCreateMockSession(id: string, scenario: MockScenario): MockSessionEntry {
  const existing = sessions.get(id);
  if (existing) {
    if (scenario === "not_started" || scenario === "completed") {
      return { status: cloneBaseStatus(id, scenario), submissions: existing.submissions };
    }
    return existing;
  }
  const entry: MockSessionEntry = {
    status: cloneBaseStatus(id, scenario),
    submissions: new Map(),
  };
  sessions.set(id, entry);
  return entry;
}

export function startMockSession(id: string, scenario: MockScenario): StartInterviewResponse {
  const entry = getOrCreateMockSession(id, scenario);
  if (entry.status.interview_status === "created") {
    entry.status.interview_status = "in_progress";
    entry.status.current_question = MOCK_QUESTIONS[0];
    entry.status.current_difficulty = MOCK_QUESTIONS[0].difficulty;
  }
  return {
    interview_id: id,
    interview_status: entry.status.interview_status,
    current_question: entry.status.current_question,
    current_round: entry.status.completed_scored_rounds,
    planned_rounds: entry.status.planned_rounds,
    candidate_safe_explanation: null,
  };
}

function applyOffTopicTurn(
  entry: MockSessionEntry,
  body: SubmitAnswerRequest
): SubmitAnswerResponse {
  const q = entry.status.current_question ?? MOCK_QUESTIONS[2];
  entry.status.conversation_history.push({
    question_id: q.question_id,
    round_number: q.round_number,
    difficulty: q.difficulty,
    consumed_scored_round: false,
    is_off_topic: true,
    candidate_safe_explanation: "Response was off-topic; round not consumed.",
  });
  const res: SubmitAnswerResponse = {
    interview_id: entry.status.interview_id,
    submission_id: body.submission_id,
    interview_status: entry.status.interview_status,
    consumed_scored_round: false,
    completed_scored_rounds: entry.status.completed_scored_rounds,
    planned_rounds: entry.status.planned_rounds,
    candidate_safe_feedback:
      "Your response appears off-topic. Please address the technical question.",
    adaptive_decision_explanation: "Round not consumed; repeating active question.",
    next_question: q,
    is_completed: false,
  };
  entry.submissions.set(body.submission_id, res);
  return res;
}

export function submitMockAnswer(
  id: string,
  body: SubmitAnswerRequest,
  scenario: MockScenario
): SubmitAnswerResponse | { conflict: string } {
  const entry = getOrCreateMockSession(id, scenario);
  const cached = entry.submissions.get(body.submission_id);
  if (cached) return cached;
  const active = entry.status.current_question;
  if (!active || active.question_id !== body.question_id || entry.status.is_completed) {
    return { conflict: "Stale question or completed interview." };
  }
  if (scenario === "off_topic") return applyOffTopicTurn(entry, body);

  const nextCompleted = entry.status.completed_scored_rounds + 1;
  const isDone = nextCompleted >= entry.status.planned_rounds;
  const nextQ = isDone
    ? null
    : (MOCK_QUESTIONS[nextCompleted] ?? MOCK_QUESTIONS[MOCK_QUESTIONS.length - 1]);
  const nextDiff = nextQ?.difficulty ?? active.difficulty;
  const expl = isDone
    ? "All planned rounds completed. Generating final assessment."
    : `Advancing to ${nextDiff} difficulty for Round ${nextCompleted + 1}.`;

  entry.status.completed_scored_rounds = nextCompleted;
  entry.status.current_difficulty = nextDiff;
  entry.status.current_question = nextQ;
  entry.status.is_completed = isDone;
  entry.status.report_available = isDone;
  entry.status.interview_status = isDone ? "completed" : "in_progress";
  entry.status.conversation_history.push({
    question_id: active.question_id,
    round_number: active.round_number,
    difficulty: active.difficulty,
    consumed_scored_round: true,
    is_off_topic: false,
    candidate_safe_explanation: expl,
  });

  const res: SubmitAnswerResponse = {
    interview_id: id,
    submission_id: body.submission_id,
    interview_status: entry.status.interview_status,
    consumed_scored_round: true,
    completed_scored_rounds: nextCompleted,
    planned_rounds: entry.status.planned_rounds,
    candidate_safe_feedback: "Clear, accurate technical explanation recorded.",
    adaptive_decision_explanation: expl,
    next_question: nextQ,
    is_completed: isDone,
  };
  entry.submissions.set(body.submission_id, res);
  return res;
}
