import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AppProviders } from "@/app/providers/AppProviders";
import { AppRoutes } from "@/app/router/AppRouter";
import { useSessionStore } from "@/stores/sessionStore";

function renderAt(path: string) {
  return render(
    <AppProviders>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </AppProviders>
  );
}

describe("Batch B — Session access and navigation", () => {
  it("navigates to Command Center on valid synthetic session access", async () => {
    const user = userEvent.setup();
    renderAt("/access");
    await user.click(screen.getByRole("button", { name: /Use Demo Session/i }));
    await user.click(screen.getByRole("button", { name: /Verify & Continue/i }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Command Center" })).toBeInTheDocument();
      expect(screen.getByText(/Generative AI Developer/i)).toBeInTheDocument();
    });
  });

  it("handles mock authorization failure safely without storing session", async () => {
    const user = userEvent.setup();
    useSessionStore.getState().setMockScenario("expired_token");
    renderAt("/access");
    await user.click(screen.getByRole("button", { name: /Use Demo Session/i }));
    await user.click(screen.getByRole("button", { name: /Verify & Continue/i }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/expired/i);
    });
    expect(useSessionStore.getState().accessToken).toBeNull();
  });

  it("clears session and redirects from Settings", async () => {
    const user = userEvent.setup();
    useSessionStore.getState().setSession("int_demo_1234567890", "demo_token_interviewforge_2026");
    renderAt("/settings");
    await user.click(screen.getByRole("button", { name: /Clear Session/i }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Secure Interview Access" })).toBeInTheDocument();
    });
    expect(useSessionStore.getState().interviewId).toBeNull();
  });
});
