import type { QueryClient } from "@tanstack/react-query";
import type { Session, Subscription, SupabaseClient } from "@supabase/supabase-js";
import { create } from "zustand";
import { appEnv, type AppEnv } from "@/config/env";
import { AuthApiError, fetchVerifiedAuthUser } from "@/services/auth/authApi";
import { getSupabaseClient } from "@/services/auth/supabaseClient";
import { useSessionStore } from "@/stores/sessionStore";
import type { OAuthIdentity, OAuthStatus, VerifiedAuthUser } from "@/types/auth";

interface AuthState {
  status: OAuthStatus;
  user: VerifiedAuthUser | null;
  identity: OAuthIdentity | null;
  accessToken: string | null;
  errorMessage: string | null;
  listenerActive: boolean;
  setAuthenticating: () => void;
  setError: (message: string) => void;
  setVerifiedUser: (user: VerifiedAuthUser, accessToken?: string | null) => void;
  setFromSession: (session: Session | null) => void;
  clearAuth: (statusOverride?: OAuthStatus) => void;
}

let activeSubscription: Subscription | null = null;
let authEpoch = 0;
let inFlightToken: string | null = null;
let inFlightPromise: Promise<boolean> | null = null;

function toIdentity(user: VerifiedAuthUser | null): OAuthIdentity | null {
  if (!user) return null;
  return { userId: user.userId, email: user.email, emailVerified: user.emailVerified };
}

export const useAuthStore = create<AuthState>((set) => ({
  status: appEnv.VITE_ENABLE_OAUTH ? "unauthenticated" : "disabled",
  user: null,
  identity: null,
  accessToken: null,
  errorMessage: null,
  listenerActive: false,
  setAuthenticating: () => set({ status: "authenticating", errorMessage: null }),
  setError: (message) =>
    set({ status: "error", user: null, identity: null, accessToken: null, errorMessage: message }),
  setVerifiedUser: (user, accessToken = null) =>
    set({
      status: "authenticated",
      user,
      identity: toIdentity(user),
      accessToken,
      errorMessage: null,
    }),
  setFromSession: (session) => {
    if (!session?.access_token) {
      set({
        status: appEnv.VITE_ENABLE_OAUTH ? "unauthenticated" : "disabled",
        user: null,
        identity: null,
        accessToken: null,
        errorMessage: null,
      });
    }
  },
  clearAuth: (statusOverride) => {
    authEpoch += 1;
    inFlightToken = null;
    inFlightPromise = null;
    const fallbackStatus: OAuthStatus = appEnv.VITE_ENABLE_OAUTH ? "unauthenticated" : "disabled";
    set({
      status: statusOverride ?? fallbackStatus,
      user: null,
      identity: null,
      accessToken: null,
      errorMessage: null,
    });
  },
}));

export async function verifyAndSyncSession(session: Session | null): Promise<boolean> {
  if (!session?.access_token) {
    useAuthStore.getState().clearAuth();
    return false;
  }
  const token = session.access_token;
  if (inFlightToken === token && inFlightPromise) {
    return inFlightPromise;
  }
  const currentEpoch = ++authEpoch;
  useAuthStore.setState({ status: "verifying_identity", errorMessage: null });
  const run = (async () => {
    try {
      const verified = await fetchVerifiedAuthUser(token);
      if (currentEpoch !== authEpoch) return false;
      useAuthStore.getState().setVerifiedUser(verified, token);
      return true;
    } catch (err) {
      if (currentEpoch !== authEpoch) return false;
      const msg = err instanceof AuthApiError ? err.message : "Identity verification failed.";
      useAuthStore.getState().setError(msg);
      return false;
    } finally {
      if (inFlightToken === token) {
        inFlightToken = null;
        inFlightPromise = null;
      }
    }
  })();
  inFlightToken = token;
  inFlightPromise = run;
  return run;
}

export async function restoreAuthSession(
  env: AppEnv = appEnv,
  clientOverride?: SupabaseClient | null
): Promise<boolean> {
  if (!env.VITE_ENABLE_OAUTH) {
    useAuthStore.getState().clearAuth("disabled");
    return false;
  }
  const client = clientOverride !== undefined ? clientOverride : getSupabaseClient(env);
  if (!client) {
    useAuthStore.getState().setError("Google OAuth client is not configured.");
    return false;
  }
  useAuthStore.setState({ status: "initializing", errorMessage: null });
  initAuthListener(client);
  const { data, error } = await client.auth.getSession();
  if (error || !data.session) {
    useAuthStore.getState().clearAuth("unauthenticated");
    return false;
  }
  return verifyAndSyncSession(data.session);
}

export async function signOutOAuth(
  queryClient?: QueryClient,
  clientOverride?: SupabaseClient | null
): Promise<{ ok: boolean; error: string | null }> {
  authEpoch += 1;
  const client = clientOverride !== undefined ? clientOverride : getSupabaseClient();
  if (client) {
    const { error } = await client.auth.signOut();
    if (error) {
      const msg = "Sign out failed. Please try again.";
      useAuthStore.setState({ errorMessage: msg });
      return { ok: false, error: msg };
    }
  }
  useAuthStore.getState().clearAuth();
  useSessionStore.getState().clearSession();
  queryClient?.removeQueries({ queryKey: ["auth"] });
  queryClient?.removeQueries({ queryKey: ["my-interviews"] });
  queryClient?.removeQueries({ queryKey: ["interview-status"] });
  return { ok: true, error: null };
}

export function initAuthListener(clientOverride?: SupabaseClient | null): () => void {
  const client = clientOverride !== undefined ? clientOverride : getSupabaseClient();
  if (!client) return () => {};
  if (activeSubscription) return () => cleanupAuthListener();
  const { data } = client.auth.onAuthStateChange((event, session) => {
    if (event === "SIGNED_OUT" || !session?.access_token) {
      useAuthStore.getState().clearAuth();
      return;
    }
    if (event === "TOKEN_REFRESHED" || event === "SIGNED_IN") {
      setTimeout(() => {
        void verifyAndSyncSession(session);
      }, 0);
    }
  });
  activeSubscription = data.subscription;
  useAuthStore.setState({ listenerActive: true });
  return () => cleanupAuthListener();
}

export function cleanupAuthListener(): void {
  if (activeSubscription) {
    activeSubscription.unsubscribe();
    activeSubscription = null;
  }
  useAuthStore.setState({ listenerActive: false });
}
