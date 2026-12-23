import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { Session, SupabaseClient } from "@supabase/supabase-js";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { StrictMode } from "react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { UserProfileControl } from "@/components/auth/UserProfileControl";
import { parseEnv, type AppEnv } from "@/config/env";
import { server } from "@/mocks/server";
import { AuthCallbackPage } from "@/pages/AuthCallbackPage";
import { LoginPage } from "@/pages/LoginPage";
import { getApprovedCallbackUrl } from "@/services/auth/oauthFlow";
import { apiClient } from "@/services/api/client";
import {
  cleanupAuthListener,
  restoreAuthSession,
  signOutOAuth,
  useAuthStore,
  verifyAndSyncSession,
} from "@/stores/authStore";
import { useSessionStore } from "@/stores/sessionStore";

const enabledEnv: AppEnv = parseEnv({
  VITE_ENABLE_MOCKS: "false",
  VITE_ENABLE_OAUTH: "true",
  VITE_SUPABASE_URL: "https://projref.supabase.co",
  VITE_SUPABASE_ANON_KEY: "sb_publishable_test_key_123",
});
const disabledEnv: AppEnv = parseEnv({ VITE_ENABLE_MOCKS: "false", VITE_ENABLE_OAUTH: "false" });

function makeMockClient(session: Partial<Session> | null, signOutError: Error | null = null) {
  const unsubscribe = vi.fn();
  const signInWithOAuth = vi
    .fn()
    .mockResolvedValue({ data: { url: "https://accounts.google.com" }, error: null });
  const getSession = vi.fn().mockResolvedValue({ data: { session }, error: null });
  const signOut = vi.fn().mockResolvedValue({ error: signOutError });
  const onAuthStateChange = vi.fn().mockReturnValue({ data: { subscription: { unsubscribe } } });
  const client = {
    auth: { signInWithOAuth, getSession, signOut, onAuthStateChange },
  } as unknown as SupabaseClient;
  return { client, signInWithOAuth, getSession, signOut, unsubscribe };
}

function renderWithRouter(ui: React.ReactNode, initialPath = "/login") {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={[initialPath]}>
        <Routes>
          <Route path="/" element={<div>Home</div>} />
          <Route path="/login" element={ui} />
          <Route path="/auth/callback" element={ui} />
          <Route
            path="/dashboard"
            element={
              <div>
                Dashboard <UserProfileControl />
              </div>
            }
          />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>
  );
}

async function runSuccessfulAuthFlow() {
  const { client, signInWithOAuth, getSession } = makeMockClient({
    access_token: "sb-access-tok-1",
  });
  const order: string[] = [];
  getSession.mockImplementation(async () => {
    order.push("getSession");
    return { data: { session: { access_token: "sb-access-tok-1" } as Session }, error: null };
  });
  vi.spyOn(window.history, "replaceState").mockImplementation(() => {
    order.push("replaceState");
  });
  let seenAuth = "";
  server.use(
    http.get("*/auth/me", ({ request }) => {
      seenAuth = request.headers.get("authorization") ?? "";
      return HttpResponse.json({
        user_id: "usr_1",
        email: "candidate@example.com",
        email_verified: true,
        role: "authenticated",
        auth_provider: "supabase_oauth",
      });
    })
  );
  expect(getApprovedCallbackUrl("http://localhost:5173")).toBe(
    "http://localhost:5173/auth/callback"
  );
  const { unmount } = renderWithRouter(
    <LoginPage envOverride={enabledEnv} clientOverride={client} />
  );
  fireEvent.click(screen.getByRole("button", { name: /continue with google/i }));
  await waitFor(() => expect(signInWithOAuth).toHaveBeenCalledTimes(1));
  expect(signInWithOAuth).toHaveBeenCalledWith({
    provider: "google",
    options: { redirectTo: "http://localhost:5173/auth/callback" },
  });
  unmount();

  renderWithRouter(
    <StrictMode>
      <AuthCallbackPage envOverride={enabledEnv} clientOverride={client} />
    </StrictMode>,
    "/auth/callback?code=pkce-strict-1"
  );
  await waitFor(() => expect(screen.getByText("candidate@example.com")).toBeInTheDocument());
  expect(getSession).toHaveBeenCalledTimes(1);
  expect(order.indexOf("getSession")).toBeLessThan(order.indexOf("replaceState"));
  expect(seenAuth).toBe("Bearer sb-access-tok-1");
  expect(screen.getByText("Verified")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: /sign out/i })).toBeInTheDocument();
}

async function runFailureAndSecurityChecks() {
  expect(() => getApprovedCallbackUrl("http://evil.example.com")).toThrow();
  const { client: disabledClient, signInWithOAuth } = makeMockClient(null);
  const first = renderWithRouter(
    <LoginPage envOverride={disabledEnv} clientOverride={disabledClient} />
  );
  const btn = screen.getByRole("button", { name: /continue with google/i });
  expect(btn).toBeDisabled();
  fireEvent.click(btn);
  expect(signInWithOAuth).not.toHaveBeenCalled();
  first.unmount();

  const cancelMock = makeMockClient(null);
  const cancelled = renderWithRouter(
    <AuthCallbackPage envOverride={enabledEnv} clientOverride={cancelMock.client} />,
    "/auth/callback?error=access_denied"
  );
  await waitFor(() => expect(screen.getByText(/cancelled/i)).toBeInTheDocument());
  expect(cancelMock.getSession).not.toHaveBeenCalled();
  cancelled.unmount();

  const missingMock = makeMockClient(null);
  const missing = renderWithRouter(
    <AuthCallbackPage envOverride={enabledEnv} clientOverride={missingMock.client} />,
    "/auth/callback"
  );
  await waitFor(() => expect(screen.getByText(/expired or missing/i)).toBeInTheDocument());
  missing.unmount();

  for (const handler of [
    http.get("*/auth/me", () => HttpResponse.json({ error_code: "unauthorized" }, { status: 401 })),
    http.get("*/auth/me", () =>
      HttpResponse.json({ error_code: "service_unavailable" }, { status: 503 })
    ),
    http.get("*/auth/me", () =>
      HttpResponse.json({ user_id: "u", email: "a@b.com", email_verified: false })
    ),
  ]) {
    server.use(handler);
    expect(await verifyAndSyncSession({ access_token: "sb-tok" } as Session)).toBe(false);
    expect(useAuthStore.getState().status).toBe("error");
    expect(useAuthStore.getState().user).toBeNull();
  }
}

async function runLifecycleAndIsolationChecks() {
  const { client, getSession, unsubscribe } = makeMockClient({ access_token: "sb-life-tok" });
  server.use(
    http.get("*/auth/me", () =>
      HttpResponse.json({
        user_id: "usr_life",
        email: "life@example.com",
        email_verified: true,
        role: "authenticated",
        auth_provider: "supabase_oauth",
      })
    )
  );
  expect(await restoreAuthSession(enabledEnv, client)).toBe(true);
  expect(useAuthStore.getState().listenerActive).toBe(true);
  cleanupAuthListener();
  expect(unsubscribe).toHaveBeenCalledTimes(1);
  expect(useAuthStore.getState().listenerActive).toBe(false);

  const cb = renderWithRouter(
    <AuthCallbackPage envOverride={enabledEnv} clientOverride={client} />,
    "/auth/callback?code=c1"
  );
  await waitFor(() => expect(getSession).toHaveBeenCalledTimes(2));
  cb.unmount();

  let resolveSlow!: () => void;
  server.use(
    http.get("*/auth/me", async () => {
      await new Promise<void>((r) => {
        resolveSlow = r;
      });
      return HttpResponse.json({
        user_id: "usr_slow",
        email: "slow@example.com",
        email_verified: true,
        role: "authenticated",
        auth_provider: "supabase_oauth",
      });
    })
  );
  const pending = verifyAndSyncSession({ access_token: "sb-slow-tok" } as Session);
  await waitFor(() => expect(typeof resolveSlow).toBe("function"));
  await signOutOAuth(undefined, client);
  resolveSlow();
  expect(await pending).toBe(false);
  expect(useAuthStore.getState().user).toBeNull();

  let interviewAuthHeader = "";
  server.use(
    http.get("*/interviews/int_1", ({ request }) => {
      interviewAuthHeader = request.headers.get("authorization") ?? "";
      return HttpResponse.json({ ok: true });
    })
  );
  useSessionStore.getState().setSession("int_1", "hmac-interview-tok");
  await apiClient.get("/interviews/int_1");
  expect(interviewAuthHeader).toBe("Bearer hmac-interview-tok");
}

describe("Batch V — React Google OAuth Login, Callback and Logout", () => {
  beforeEach(() => {
    vi.stubGlobal("location", { ...window.location, origin: "http://localhost:5173" });
    cleanupAuthListener();
    useAuthStore.getState().clearAuth("unauthenticated");
    useSessionStore.getState().clearSession();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    cleanupAuthListener();
    vi.restoreAllMocks();
  });

  it(
    "initiates Google OAuth, restores callback session, verifies /auth/me, and renders profile",
    runSuccessfulAuthFlow
  );
  it(
    "fails closed for disabled OAuth, cancellation, missing session, 401/503/invalid /auth/me, and unsafe redirects",
    runFailureAndSecurityChecks
  );
  it(
    "manages session lifecycle, deduplicates callbacks, blocks stale responses on logout, and isolates interview HMAC tokens",
    runLifecycleAndIsolationChecks
  );
});
