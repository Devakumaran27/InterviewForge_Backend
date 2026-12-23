import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { server } from "@/mocks/server";
import { CommandCenterPage } from "@/pages/CommandCenterPage";
import { signOutOAuth, useAuthStore } from "@/stores/authStore";
import { useSessionStore } from "@/stores/sessionStore";

function renderCommandCenter() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={["/dashboard"]}>
        <Routes>
          <Route path="/dashboard" element={<CommandCenterPage />} />
          <Route path="/access" element={<div>Access</div>} />
          <Route path="/lobby" element={<div>Lobby</div>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>
  );
}

function setupOwnedInterviewFlowMocks() {
  const state = { exchangedAuth: "", accepted: false };
  server.use(
    http.get("*/me/interviews", () =>
      HttpResponse.json({
        interviews: state.accepted
          ? [
              {
                interview_id: "int_owned_1",
                target_role: "AI Engineer",
                seniority: "mid",
                interview_status: "created",
                planned_rounds: 8,
                completed_scored_rounds: 0,
                ownership_role: "candidate",
                created_at: "2026-12-23T00:00:00Z",
                updated_at: "2026-12-23T00:00:00Z",
              },
            ]
          : [],
      })
    ),
    http.post("*/invitations/accept", () => {
      state.accepted = true;
      return HttpResponse.json({
        interview_id: "int_owned_1",
        assigned_to_user_id: "22222222-2222-2222-2222-222222222222",
        assigned_at: "2026-12-23T00:00:00Z",
      });
    }),
    http.post("*/interviews/int_owned_1/session-token", ({ request }) => {
      state.exchangedAuth = request.headers.get("authorization") ?? "";
      return HttpResponse.json({
        interview_id: "int_owned_1",
        access_token: "hmac-exchanged-1",
        token_expires_in_seconds: 1800,
      });
    }),
    http.get("*/interviews/int_owned_1", () =>
      HttpResponse.json({
        interview_id: "int_owned_1",
        interview_status: "created",
        target_role: "AI Engineer",
        seniority: "mid",
        planned_rounds: 8,
        completed_scored_rounds: 0,
        report_available: false,
      })
    )
  );
  return state;
}

async function runWelcomeInviteAndExchangeFlow() {
  useAuthStore.getState().setVerifiedUser(
    {
      userId: "22222222-2222-2222-2222-222222222222",
      email: "cand@example.com",
      emailVerified: true,
      role: "authenticated",
      authProvider: "supabase_oauth",
    },
    "sb-oauth-tok-1"
  );
  const state = setupOwnedInterviewFlowMocks();
  renderCommandCenter();
  await waitFor(() =>
    expect(screen.getByText(/Welcome to InterviewForge AI/i)).toBeInTheDocument()
  );
  fireEvent.change(screen.getByLabelText("Invitation token"), {
    target: { value: "inv_raw_token_12345678" },
  });
  fireEvent.click(screen.getByRole("button", { name: /Accept Invitation/i }));
  await waitFor(() => expect(screen.getByText("AI Engineer")).toBeInTheDocument());
  fireEvent.click(screen.getByRole("button", { name: /Open Interview/i }));
  await waitFor(() => expect(useSessionStore.getState().accessToken).toBe("hmac-exchanged-1"));
  expect(state.exchangedAuth).toBe("Bearer sb-oauth-tok-1");
}

async function runAuthorizationFailureAndEmptyStateChecks() {
  const first = renderCommandCenter();
  expect(screen.getByText(/Invalid Interview Session/i)).toBeInTheDocument();
  first.unmount();

  useAuthStore.getState().setVerifiedUser(
    {
      userId: "22222222-2222-2222-2222-222222222222",
      email: "cand@example.com",
      emailVerified: true,
      role: "authenticated",
      authProvider: "supabase_oauth",
    },
    "sb-oauth-tok-2"
  );
  server.use(
    http.get("*/me/interviews", () => HttpResponse.json({ interviews: [] })),
    http.post("*/invitations/accept", () =>
      HttpResponse.json(
        { error_code: "forbidden", message: "Invitation is not intended for this account." },
        { status: 403 }
      )
    )
  );
  renderCommandCenter();
  await waitFor(() => expect(screen.getByText(/No interviews assigned yet/i)).toBeInTheDocument());
  fireEvent.change(screen.getByLabelText("Invitation token"), {
    target: { value: "inv_wrong_user_123456" },
  });
  fireEvent.click(screen.getByRole("button", { name: /Accept Invitation/i }));
  await waitFor(() => expect(useSessionStore.getState().accessToken).toBeNull());
}

async function runLogoutCleanupAndLegacyCompatibility() {
  useAuthStore.getState().setVerifiedUser(
    {
      userId: "22222222-2222-2222-2222-222222222222",
      email: "cand@example.com",
      emailVerified: true,
      role: "authenticated",
      authProvider: "supabase_oauth",
    },
    "sb-oauth-tok-3"
  );
  useSessionStore.getState().setSession("int_owned_1", "hmac-exchanged-3");
  await signOutOAuth();
  expect(useAuthStore.getState().accessToken).toBeNull();
  expect(useSessionStore.getState().interviewId).toBeNull();
  expect(useSessionStore.getState().accessToken).toBeNull();

  useSessionStore.getState().setSession("int_legacy_1", "hmac-legacy-1");
  server.use(
    http.get("*/interviews/int_legacy_1", () =>
      HttpResponse.json({
        interview_id: "int_legacy_1",
        interview_status: "in_progress",
        target_role: "ML Engineer",
        seniority: "junior",
        planned_rounds: 8,
        completed_scored_rounds: 2,
        report_available: false,
      })
    )
  );
  renderCommandCenter();
  await waitFor(() => expect(screen.getByText("ML Engineer")).toBeInTheDocument());
}

describe("Batch W — Ownership, Invitation Acceptance, and Token Exchange", () => {
  beforeEach(() => {
    useAuthStore.getState().clearAuth("unauthenticated");
    useSessionStore.getState().clearSession();
  });
  afterEach(() => vi.restoreAllMocks());

  it(
    "displays welcome state, accepts invitation, lists owned interview, and exchanges HMAC token",
    runWelcomeInviteAndExchangeFlow
  );
  it(
    "preserves invalid_session when unauthenticated and blocks unauthorized invitation acceptance",
    runAuthorizationFailureAndEmptyStateChecks
  );
  it(
    "clears OAuth and interview credentials on logout while preserving legacy HMAC access",
    runLogoutCleanupAndLegacyCompatibility
  );
});
