import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it } from "vitest";
import { AppProviders } from "@/app/providers/AppProviders";
import { AppRoutes } from "@/app/router/AppRouter";
import { server } from "@/mocks/server";
import { useSessionStore } from "@/stores/sessionStore";
import type { InterviewStatusResponse, SubmitAnswerResponse } from "@/types/interview";

const BASE = "http://127.0.0.1:8000";
const TEST_ID = "int_fb_ui_01";
const TEST_TOKEN = "cand_token_fb_ui_01";

function mockStatus(historyExplanation: string) {
  const payload: InterviewStatusResponse = {
    interview_id: TEST_ID,
    target_role: "Generative AI Developer",
    interview_status: "in_progress",
    current_question: {
      question_id: "q_2",
      question_text: "Explain Python generators.",
      difficulty: "medium",
      round_number: 2,
    },
    current_difficulty: "medium",
    completed_scored_rounds: 1,
    planned_rounds: 8,
    conversation_history: [
      {
        question_id: "q_1",
        round_number: 1,
        difficulty: "easy",
        candidate_safe_explanation: historyExplanation,
        consumed_scored_round: true,
        is_off_topic: false,
      },
    ],
    is_completed: false,
    report_available: false,
  };
  server.use(http.get(`${BASE}/interviews/${TEST_ID}`, () => HttpResponse.json(payload)));
}

function mockAnswerSequence() {
  let submitCount = 0;
  server.use(
    http.post(`${BASE}/interviews/${TEST_ID}/answer`, () => {
      submitCount += 1;
      const body: SubmitAnswerResponse =
        submitCount === 1
          ? {
              interview_id: TEST_ID,
              submission_id: "sub_1",
              interview_status: "in_progress",
              consumed_scored_round: true,
              completed_scored_rounds: 2,
              planned_rounds: 8,
              candidate_safe_feedback: "Strong answer demonstrating solid understanding.",
              adaptive_decision_explanation: "Advancing to hard difficulty in Python.",
              next_question: {
                question_id: "q_3",
                question_text: "Explain metaclasses.",
                difficulty: "hard",
                round_number: 3,
              },
              is_completed: false,
            }
          : {
              interview_id: TEST_ID,
              submission_id: "sub_2",
              interview_status: "in_progress",
              consumed_scored_round: false,
              completed_scored_rounds: 2,
              planned_rounds: 8,
              candidate_safe_feedback: "Please address the current technical question.",
              adaptive_decision_explanation: "Please address the current technical question.",
              next_question: null,
              is_completed: false,
            };
      return HttpResponse.json(body);
    })
  );
}

describe("Batch J — Candidate-safe feedback separation", () => {
  beforeEach(() => {
    useSessionStore.getState().clearSession();
    useSessionStore.getState().setSession(TEST_ID, TEST_TOKEN);
  });

  it("renders distinct Turn Feedback and Adaptive Explanation and suppresses duplicate messages", async () => {
    mockStatus("Moving to medium difficulty after Round 1.");
    mockAnswerSequence();

    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/interview"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>
    );

    await waitFor(() => expect(screen.getByText("Explain Python generators.")).toBeInTheDocument());
    expect(screen.getByText("Moving to medium difficulty after Round 1.")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "Generators yield values lazily." },
    });
    fireEvent.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() => expect(screen.getByText("Previous Round Feedback")).toBeInTheDocument());
    expect(
      screen.getByText("Strong answer demonstrating solid understanding.")
    ).toBeInTheDocument();
    expect(screen.getByText("Adaptive Explanation")).toBeInTheDocument();
    expect(screen.getByText("Advancing to hard difficulty in Python.")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "Off-topic reply" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() =>
      expect(screen.getByText("Please address the current technical question.")).toBeInTheDocument()
    );
    expect(screen.queryByText("Adaptive Explanation")).not.toBeInTheDocument();
  });
});
