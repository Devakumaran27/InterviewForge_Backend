import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AppProviders } from "@/app/providers/AppProviders";
import { AppRoutes } from "@/app/router/AppRouter";
import { submitAnswer } from "@/services/api/interviewApi";
import { useSessionStore } from "@/stores/sessionStore";

function renderAt(path: string) {
  useSessionStore.getState().setSession("int_demo_1234567890", "demo_token_interviewforge_2026");
  return render(
    <AppProviders>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </AppProviders>
  );
}

describe("Batch F — Report and AI Coaching consistency", () => {
  it("displays consistent report data across Assessment, Reports, and AI Coaching", async () => {
    const user = userEvent.setup();
    useSessionStore.getState().setMockScenario("completed");
    renderAt("/reports");
    await waitFor(() => expect(screen.getByText(/82\.5/)).toBeInTheDocument());
    await user.click(screen.getByRole("link", { name: "AI Coaching" }));
    await waitFor(() => {
      expect(screen.getByText(/LangGraph Persistence & Checkpointing Guide/i)).toBeInTheDocument();
    });
  });

  it("displays report-not-ready state on AI Coaching for incomplete interviews", async () => {
    renderAt("/recommendations");
    await waitFor(() => {
      expect(screen.getByText(/Assessment Report Not Ready/i)).toBeInTheDocument();
    });
  });

  it("keeps completed report and recommendations available across navigation after Round 8", async () => {
    const user = userEvent.setup();
    useSessionStore.getState().setSession("int_demo_1234567890", "demo_token_interviewforge_2026");
    for (let r = 3; r <= 8; r += 1) {
      await submitAnswer("int_demo_1234567890", {
        question_id: `q_demo_${r}`,
        submission_id: `sub_fin_${r}`,
        candidate_answer: `Answer ${r}`,
        input_mode: "text_to_text",
        is_finalized: true,
        was_manual_completion: false,
      });
    }
    renderAt("/assessment");
    await waitFor(() => expect(screen.getByText(/82\.5/)).toBeInTheDocument());
    await user.click(screen.getByRole("link", { name: "AI Coaching" }));
    await waitFor(() =>
      expect(screen.getByText(/pgvector Indexing Performance Notes/i)).toBeInTheDocument()
    );
  });
});
