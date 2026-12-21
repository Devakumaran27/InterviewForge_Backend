import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AppProviders } from "@/app/providers/AppProviders";
import { AppRoutes } from "@/app/router/AppRouter";
import { downloadReportPdf } from "@/services/api/interviewApi";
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

describe("Batch G — Reports page and offline PDF validation", () => {
  it("renders Reports page with 8 rounds and competencies without redirecting", async () => {
    useSessionStore.getState().setMockScenario("completed");
    renderAt("/reports");
    await waitFor(() => {
      expect(screen.getByRole("heading", { level: 1, name: "Reports" })).toBeInTheDocument();
      expect(screen.getByText(/82\.5 \/ 100/i)).toBeInTheDocument();
      expect(screen.getByText(/R8: hard/i)).toBeInTheDocument();
    });
  });

  it("displays report-not-ready state on /reports for incomplete sessions", async () => {
    renderAt("/reports");
    await waitFor(() => {
      expect(screen.getByText(/Assessment Report Not Ready/i)).toBeInTheDocument();
    });
  });

  it("downloads a valid, readable mock PDF document", async () => {
    const blob = await downloadReportPdf("int_demo_1234567890");
    expect(blob.type).toBe("application/pdf");
    const text = await new Promise<string>((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.readAsText(blob);
    });
    expect(text.length).toBeGreaterThan(500);
    expect(text.startsWith("%PDF-1.4\n")).toBe(true);
    expect(text.trimEnd().endsWith("%%EOF")).toBe(true);
    expect(text).toContain("OFFLINE DEMO DATA");
  });
});
