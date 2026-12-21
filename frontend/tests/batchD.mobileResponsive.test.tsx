import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AppProviders } from "@/app/providers/AppProviders";
import { AppRoutes } from "@/app/router/AppRouter";
import { useSessionStore } from "@/stores/sessionStore";

function renderAt(path: string, withSession = false) {
  if (withSession) {
    useSessionStore.getState().setSession("int_demo_1234567890", "demo_token_interviewforge_2026");
  }
  return render(
    <AppProviders>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </AppProviders>
  );
}

describe("Batch D — Mobile responsiveness", () => {
  it("renders mobile bottom navigation with Home, Interview, Reports, and Settings", () => {
    renderAt("/dashboard", true);
    const nav = screen.getByRole("navigation", { name: "Mobile bottom navigation" });
    expect(nav).toBeInTheDocument();
    expect(nav).toHaveTextContent("Home");
    expect(nav).toHaveTextContent("Interview");
    expect(nav).toHaveTextContent("Reports");
    expect(nav).toHaveTextContent("Settings");
  });

  it("toggles collapsible timeline on mobile live interview", async () => {
    const user = userEvent.setup();
    renderAt("/interview", true);
    const toggle = await screen.findByRole("button", { name: /Interview Timeline/i });
    await user.click(toggle);
    await waitFor(() => {
      expect(screen.getByText(/Round 1/i)).toBeInTheDocument();
    });
  });

  it("renders full-width accessible Finish Answer button on live interview", async () => {
    renderAt("/interview", true);
    const btn = await screen.findByRole("button", { name: /Finish Answer/i });
    expect(btn.className).toContain("min-h-[44px]");
    expect(btn.className).toContain("w-full");
  });
});
