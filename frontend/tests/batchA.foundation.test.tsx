import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { AppProviders } from "@/app/providers/AppProviders";
import { AppRoutes } from "@/app/router/AppRouter";
import { useThemeStore } from "@/stores/themeStore";

describe("Batch A — Application foundation", () => {
  it("renders application providers and landing route", () => {
    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>
    );
    expect(screen.getByText(/InterviewForge AI/i)).toBeInTheDocument();
    expect(screen.getByText(/Get Started/i)).toBeInTheDocument();
  });

  it("persists and restores theme preference", () => {
    useThemeStore.getState().setPreference("dark");
    expect(window.localStorage.getItem("if_theme_preference")).toBe("dark");
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    useThemeStore.getState().setPreference("light");
    expect(window.localStorage.getItem("if_theme_preference")).toBe("light");
    expect(document.documentElement.classList.contains("dark")).toBe(false);
  });

  it("renders controlled fallback for unsupported routes", () => {
    render(
      <AppProviders>
        <MemoryRouter initialEntries={["/nonexistent-route"]}>
          <AppRoutes />
        </MemoryRouter>
      </AppProviders>
    );
    expect(screen.getByRole("heading", { level: 1, name: "Page Not Found" })).toBeInTheDocument();
  });
});
