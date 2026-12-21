import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AppProviders } from "@/app/providers/AppProviders";
import { AppRoutes } from "@/app/router/AppRouter";
import { submitAnswer } from "@/services/api/interviewApi";
import { useSessionStore } from "@/stores/sessionStore";

function renderInterview() {
  useSessionStore.getState().setSession("int_demo_1234567890", "demo_token_interviewforge_2026");
  return render(
    <AppProviders>
      <MemoryRouter initialEntries={["/interview"]}>
        <AppRoutes />
      </MemoryRouter>
    </AppProviders>
  );
}

describe("Batch E — Stateful mock interview progression", () => {
  it("advances round, timeline, difficulty, and question on scored answer", async () => {
    const user = userEvent.setup();
    renderInterview();
    await waitFor(() =>
      expect(screen.getByText(/What distinguishes a @classmethod/i)).toBeInTheDocument()
    );
    await user.type(
      screen.getByPlaceholderText(/Write your technical answer/i),
      "Classmethod receives cls."
    );
    await user.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() => {
      expect(screen.getByText(/Interview Timeline \(3\/8\)/i)).toBeInTheDocument();
      expect(screen.getByText(/LangGraph checkpointing/i)).toBeInTheDocument();
      expect(screen.getByText("hard")).toBeInTheDocument();
    });
    expect(screen.getByPlaceholderText(/Write your technical answer/i)).toHaveValue("");
  });

  it("does not advance scored progress on off-topic or failed submissions", async () => {
    const user = userEvent.setup();
    useSessionStore.getState().setMockScenario("off_topic");
    renderInterview();
    await waitFor(() =>
      expect(screen.getByText(/What distinguishes a @classmethod/i)).toBeInTheDocument()
    );
    await user.type(
      screen.getByPlaceholderText(/Write your technical answer/i),
      "Random off-topic text"
    );
    await user.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() => expect(screen.getByText(/appears off-topic/i)).toBeInTheDocument());
    expect(screen.getByText(/Interview Timeline \(2\/8\)/i)).toBeInTheDocument();
    expect(screen.getByText(/What distinguishes a @classmethod/i)).toBeInTheDocument();
  });

  it("prevents duplicate submission increment and completes on final round", async () => {
    useSessionStore.getState().setSession("int_demo_1234567890", "demo_token_interviewforge_2026");
    const first = await submitAnswer("int_demo_1234567890", {
      question_id: "q_demo_3",
      submission_id: "sub_dup_1",
      candidate_answer: "Answer 3",
      input_mode: "text_to_text",
      is_finalized: true,
      was_manual_completion: false,
    });
    const dup = await submitAnswer("int_demo_1234567890", {
      question_id: "q_demo_3",
      submission_id: "sub_dup_1",
      candidate_answer: "Answer 3",
      input_mode: "text_to_text",
      is_finalized: true,
      was_manual_completion: false,
    });
    expect(first.completed_scored_rounds).toBe(3);
    expect(dup.completed_scored_rounds).toBe(3);
    let last = first;
    for (let r = 4; r <= 8; r += 1) {
      last = await submitAnswer("int_demo_1234567890", {
        question_id: `q_demo_${r}`,
        submission_id: `sub_r_${r}`,
        candidate_answer: `Answer ${r}`,
        input_mode: "text_to_text",
        is_finalized: true,
        was_manual_completion: false,
      });
    }
    expect(last.completed_scored_rounds).toBe(8);
    expect(last.is_completed).toBe(true);
    expect(last.interview_status).toBe("completed");
  });
});
