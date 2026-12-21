import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AppProviders } from "@/app/providers/AppProviders";
import { AppRoutes } from "@/app/router/AppRouter";
import { useSessionStore } from "@/stores/sessionStore";

function renderWithSession(path: string) {
  useSessionStore.getState().setSession("int_demo_1234567890", "demo_token_interviewforge_2026");
  return render(
    <AppProviders>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </AppProviders>
  );
}

describe("Batch C — Interview and report UI", () => {
  it("renders mock interview question and adaptive feedback transition", async () => {
    const user = userEvent.setup();
    renderWithSession("/interview");
    await waitFor(() => {
      expect(screen.getByText(/What distinguishes a @classmethod/i)).toBeInTheDocument();
    });
    await user.type(
      screen.getByPlaceholderText(/Write your technical answer/i),
      "Classmethod binds cls."
    );
    await user.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() => {
      expect(screen.getAllByText(/Advancing to hard difficulty/i).length).toBeGreaterThanOrEqual(1);
    });
  });

  it("shows controlled recovery when AI quota is exhausted", async () => {
    useSessionStore.getState().setMockScenario("quota_exhausted");
    renderWithSession("/interview");
    await waitFor(() => {
      expect(screen.getByText(/AI Service Quota Reached/i)).toBeInTheDocument();
    });
  });

  it("distinguishes unassessed competencies from zero scores in assessment", async () => {
    useSessionStore.getState().setMockScenario("completed");
    renderWithSession("/assessment");
    await waitFor(() => {
      expect(screen.getByText(/82\.5/)).toBeInTheDocument();
    });
    expect(screen.getByText(/Kubernetes Deployment: Not assessed/i)).toBeInTheDocument();
  });
});
