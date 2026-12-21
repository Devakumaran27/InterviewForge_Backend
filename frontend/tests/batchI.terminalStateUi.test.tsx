import { render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it } from "vitest";
import { AppProviders } from "@/app/providers/AppProviders";
import { AppRoutes } from "@/app/router/AppRouter";
import { server } from "@/mocks/server";
import { useSessionStore } from "@/stores/sessionStore";
import type { InterviewStatusResponse } from "@/types/interview";

const BASE = "http://127.0.0.1:8000";
const TEST_ID = "int_term_ui_01";
const TEST_TOKEN = "cand_token_term_ui_01";

function mockStatus(overrides: Partial<InterviewStatusResponse>) {
  const payload: InterviewStatusResponse = {
    interview_id: TEST_ID,
    target_role: "Generative AI Developer",
    interview_status: "completed",
    current_question: null,
    current_difficulty: "medium",
    completed_scored_rounds: 8,
    planned_rounds: 8,
    conversation_history: [],
    is_completed: false,
    report_available: false,
    ...overrides,
  };
  server.use(http.get(`${BASE}/interviews/${TEST_ID}`, () => HttpResponse.json(payload)));
}

function renderRoute(route: string) {
  useSessionStore.getState().setSession(TEST_ID, TEST_TOKEN);
  return render(
    <AppProviders>
      <MemoryRouter initialEntries={[route]}>
        <AppRoutes />
      </MemoryRouter>
    </AppProviders>
  );
}

describe("Batch I — Terminal-state UI correction", () => {
  beforeEach(() => {
    useSessionStore.getState().clearSession();
  });

  it("hides Resume, disables mode selection, and shows View Assessment only when report_available on Command Center", async () => {
    mockStatus({
      interview_status: "completed",
      completed_scored_rounds: 8,
      is_completed: true,
      report_available: true,
    });
    const view1 = renderRoute("/dashboard");
    await waitFor(() => expect(screen.getByText("Interview completed")).toBeInTheDocument());
    expect(screen.queryByRole("button", { name: /Resume Interview/i })).not.toBeInTheDocument();
    expect(screen.queryByText("Ready for next turn")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /View Assessment/i })).toBeInTheDocument();
    screen.getAllByRole("button", { name: /Select/i }).forEach((btn) => expect(btn).toBeDisabled());
    view1.unmount();

    mockStatus({
      interview_status: "questions_exhausted",
      completed_scored_rounds: 3,
      report_available: false,
    });
    renderRoute("/dashboard");
    await waitFor(() =>
      expect(screen.getByText("Available questions exhausted")).toBeInTheDocument()
    );
    expect(screen.queryByRole("button", { name: /Resume Interview/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /View Assessment/i })).not.toBeInTheDocument();
    expect(screen.getByText(/Session Ended \(questions_exhausted\)/i)).toBeInTheDocument();
  });

  it("renders questions_exhausted cleanly on Lobby and blocks submission on Live Interview", async () => {
    mockStatus({
      interview_status: "questions_exhausted",
      completed_scored_rounds: 3,
      report_available: false,
    });
    const lobby = renderRoute("/lobby");
    await waitFor(() =>
      expect(screen.getByText("Available Questions Exhausted")).toBeInTheDocument()
    );
    expect(screen.getByText(/ended early after 3 of 8 planned rounds/i)).toBeInTheDocument();
    expect(screen.queryByText("Select Interview Mode")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Start Interview|Resume Interview/i })
    ).not.toBeInTheDocument();
    lobby.unmount();

    renderRoute("/interview");
    await waitFor(() =>
      expect(screen.getByText("Available Questions Exhausted")).toBeInTheDocument()
    );
    expect(screen.queryByPlaceholderText(/Write your technical answer/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Finish Answer/i })).not.toBeInTheDocument();
  });

  it("preserves created and in_progress controls and active question rendering", async () => {
    mockStatus({
      interview_status: "created",
      completed_scored_rounds: 0,
      report_available: false,
    });
    const createdDash = renderRoute("/dashboard");
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /Start Interview/i })).toBeInTheDocument()
    );
    screen.getAllByRole("button", { name: /Select/i }).forEach((btn) => expect(btn).toBeEnabled());
    createdDash.unmount();

    mockStatus({
      interview_status: "in_progress",
      completed_scored_rounds: 2,
      current_question: {
        question_id: "q_2",
        question_text: "Explain Python descriptors.",
        difficulty: "medium",
        round_number: 3,
      },
    });
    renderRoute("/lobby");
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /Resume Interview/i })).toBeEnabled()
    );
    expect(screen.getByText("Select Interview Mode")).toBeInTheDocument();
  });
});
