import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it } from "vitest";
import { AppProviders } from "@/app/providers/AppProviders";
import { AppRoutes } from "@/app/router/AppRouter";
import { server } from "@/mocks/server";
import { useSessionStore } from "@/stores/sessionStore";
import type { InterviewStatusResponse, SubmitAnswerRequest } from "@/types/interview";

const BASE = "http://127.0.0.1:8000";
const LIVE_ID = "int_live_rest_01";
const LIVE_TOKEN = "cand_token_live_secret_01";

function renderApp(initialEntries: string[]) {
  return render(
    <AppProviders>
      <MemoryRouter initialEntries={initialEntries}>
        <AppRoutes />
      </MemoryRouter>
    </AppProviders>
  );
}

function buildHappyStatus(started: boolean, answered: boolean): InterviewStatusResponse {
  const q = started
    ? {
        question_id: answered ? "q_live_2" : "q_live_1",
        question_text: answered ? "Explain async generators." : "Explain GIL impact.",
        difficulty: answered ? "hard" : "medium",
        round_number: answered ? 2 : 1,
      }
    : null;
  return {
    interview_id: LIVE_ID,
    target_role: "Senior Python Engineer",
    interview_status: started ? "in_progress" : "created",
    current_question: q,
    current_difficulty: answered ? "hard" : "medium",
    completed_scored_rounds: answered ? 1 : 0,
    planned_rounds: 8,
    conversation_history: [],
    is_completed: false,
    report_available: false,
  };
}

function registerHappyPathHandlers(state: {
  started: boolean;
  answered: boolean;
  sawAuth: boolean;
}) {
  server.use(
    http.get(`${BASE}/interviews/${LIVE_ID}`, ({ request }) => {
      state.sawAuth = request.headers.get("authorization") === `Bearer ${LIVE_TOKEN}`;
      if (!state.sawAuth)
        return HttpResponse.json(
          {
            error_code: "unauthorized",
            message: "Unauthorized",
            request_id: "r1",
            retryable: false,
          },
          { status: 401 }
        );
      return HttpResponse.json(buildHappyStatus(state.started, state.answered));
    }),
    http.post(`${BASE}/interviews/${LIVE_ID}/start`, () => {
      state.started = true;
      return HttpResponse.json({
        interview_id: LIVE_ID,
        interview_status: "in_progress",
        current_question: buildHappyStatus(true, false).current_question,
        current_round: 1,
        planned_rounds: 8,
        candidate_safe_explanation: "Started.",
      });
    }),
    http.post(`${BASE}/interviews/${LIVE_ID}/answer`, () => {
      state.answered = true;
      return HttpResponse.json({
        interview_id: LIVE_ID,
        submission_id: "s1",
        interview_status: "in_progress",
        consumed_scored_round: true,
        completed_scored_rounds: 1,
        planned_rounds: 8,
        candidate_safe_feedback: "Clear GIL explanation.",
        adaptive_decision_explanation: "Increasing difficulty.",
        next_question: buildHappyStatus(true, true).current_question,
        is_completed: false,
      });
    })
  );
}

async function submitAccessForm(user: ReturnType<typeof userEvent.setup>) {
  await user.type(screen.getByLabelText(/Interview ID/i), LIVE_ID);
  await user.type(screen.getByLabelText(/Candidate Bearer Token/i), LIVE_TOKEN);
  await user.click(screen.getByRole("button", { name: /Verify & Continue/i }));
}

function registerExhaustedHandlers(seenSubIds: string[]) {
  let exhausted = false;
  server.use(
    http.get(`${BASE}/interviews/${LIVE_ID}`, () =>
      HttpResponse.json({
        interview_id: LIVE_ID,
        target_role: "AI Engineer",
        interview_status: exhausted ? "questions_exhausted" : "in_progress",
        current_question: exhausted
          ? null
          : {
              question_id: "q_cp_3",
              question_text: "Explain @classmethod.",
              difficulty: "medium",
              round_number: 3,
            },
        current_difficulty: "medium",
        completed_scored_rounds: exhausted ? 3 : 2,
        planned_rounds: 8,
        conversation_history: [],
        is_completed: false,
        report_available: false,
      })
    ),
    http.post(`${BASE}/interviews/${LIVE_ID}/answer`, async ({ request }) => {
      const body = (await request.json()) as SubmitAnswerRequest;
      seenSubIds.push(body.submission_id);
      if (seenSubIds.length === 1)
        return HttpResponse.json(
          {
            error_code: "service_unavailable",
            message: "Temporary failure",
            request_id: "r4",
            retryable: true,
          },
          { status: 503 }
        );
      exhausted = true;
      return HttpResponse.json({
        interview_id: LIVE_ID,
        submission_id: body.submission_id,
        interview_status: "questions_exhausted",
        consumed_scored_round: true,
        completed_scored_rounds: 3,
        planned_rounds: 8,
        candidate_safe_feedback: "Moving to another skill.",
        adaptive_decision_explanation: "No more questions.",
        next_question: null,
        is_completed: false,
      });
    })
  );
}

describe("Batch H — Live REST integration, auth failures, and terminal handling", () => {
  beforeEach(() => {
    useSessionStore.getState().clearSession();
    localStorage.clear();
    sessionStorage.clear();
  });

  it("completes authenticated REST access, start, answer submission, and adaptive progression", async () => {
    const user = userEvent.setup({ delay: null });
    const state = { started: false, answered: false, sawAuth: false };
    registerHappyPathHandlers(state);
    renderApp(["/access"]);
    await submitAccessForm(user);
    await waitFor(() => expect(screen.getByText(/Senior Python Engineer/i)).toBeInTheDocument());
    expect(state.sawAuth).toBe(true);
    expect(localStorage.length).toBe(0);
    expect(sessionStorage.length).toBe(0);
    await user.click(screen.getByRole("link", { name: /Start Interview/i }));
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /Start Interview/i })).toBeInTheDocument()
    );
    await user.click(screen.getByRole("button", { name: /Start Interview/i }));
    await waitFor(() => expect(screen.getByText(/Explain GIL impact\./i)).toBeInTheDocument());
    await user.type(
      screen.getByPlaceholderText(/Write your technical answer/i),
      "GIL serializes bytecode execution."
    );
    await user.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() =>
      expect(screen.getByText(/Explain async generators\./i)).toBeInTheDocument()
    );
    expect(screen.getByText(/Clear GIL explanation\./i)).toBeInTheDocument();
  }, 15000);

  it("handles auth rejection, quota exhaustion, and preserves answer text on dependency failures", async () => {
    const user = userEvent.setup({ delay: null });
    server.use(
      http.get(`${BASE}/interviews/${LIVE_ID}`, () =>
        HttpResponse.json(
          {
            error_code: "unauthorized",
            message: "Token expired",
            request_id: "r2",
            retryable: false,
          },
          { status: 401 }
        )
      )
    );
    renderApp(["/access"]);
    await submitAccessForm(user);
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/Token expired/i), {
      timeout: 3000,
    });
    expect(useSessionStore.getState().accessToken).toBeNull();

    useSessionStore.getState().setSession(LIVE_ID, LIVE_TOKEN);
    server.use(
      http.get(`${BASE}/interviews/${LIVE_ID}`, () =>
        HttpResponse.json({
          interview_id: LIVE_ID,
          target_role: "ML Engineer",
          interview_status: "in_progress",
          current_question: {
            question_id: "q_live_1",
            question_text: "Explain backprop.",
            difficulty: "medium",
            round_number: 1,
          },
          current_difficulty: "medium",
          completed_scored_rounds: 0,
          planned_rounds: 8,
          conversation_history: [],
          is_completed: false,
          report_available: false,
        })
      ),
      http.post(`${BASE}/interviews/${LIVE_ID}/answer`, () =>
        HttpResponse.json(
          {
            error_code: "rate_limited",
            message: "Quota exhausted",
            request_id: "r3",
            retryable: true,
          },
          { status: 429 }
        )
      )
    );
    renderApp(["/interview"]);
    await waitFor(() => expect(screen.getByText(/Explain backprop\./i)).toBeInTheDocument());
    const box = screen.getByPlaceholderText(/Write your technical answer/i);
    await user.type(box, "Chain rule gradients.");
    await user.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() => expect(box).toHaveValue("Chain rule gradients."));
  });

  it("preserves stable submission_id across 503 retries and handles questions_exhausted at 3/8", async () => {
    const user = userEvent.setup();
    const seenSubIds: string[] = [];
    useSessionStore.getState().setSession(LIVE_ID, LIVE_TOKEN);
    registerExhaustedHandlers(seenSubIds);
    renderApp(["/interview"]);
    await waitFor(() => expect(screen.getByText(/Explain @classmethod\./i)).toBeInTheDocument());
    await user.type(screen.getByPlaceholderText(/Write your technical answer/i), "Receives cls.");
    await user.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() => expect(seenSubIds.length).toBe(1));
    await user.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() =>
      expect(screen.getByText(/Available Questions Exhausted/i)).toBeInTheDocument()
    );
    expect(seenSubIds[0]).toBe(seenSubIds[1]);
    expect(screen.getByText(/3\/8 Rounds/i)).toBeInTheDocument();
    expect(screen.queryByPlaceholderText(/Write your technical answer/i)).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /View Assessment Report/i })
    ).not.toBeInTheDocument();
  });
});
