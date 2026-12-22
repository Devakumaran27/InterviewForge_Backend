import type { Session, Subscription } from "@supabase/supabase-js";
import { create } from "zustand";
import { appEnv } from "@/config/env";
import { getSupabaseClient } from "@/services/auth/supabaseClient";
import type { OAuthIdentity, OAuthStatus } from "@/types/auth";

interface AuthState {
  status: OAuthStatus;
  identity: OAuthIdentity | null;
  listenerActive: boolean;
  setFromSession: (session: Session | null) => void;
  clearAuth: () => void;
}

let activeSubscription: Subscription | null = null;

function toIdentity(session: Session | null): OAuthIdentity | null {
  if (!session?.user?.id) return null;
  const meta = session.user.user_metadata as Record<string, unknown> | undefined;
  return {
    userId: session.user.id,
    email: session.user.email ?? null,
    emailVerified: Boolean(session.user.email_confirmed_at || meta?.email_verified),
  };
}

export const useAuthStore = create<AuthState>((set) => ({
  status: appEnv.VITE_ENABLE_OAUTH ? "unauthenticated" : "disabled",
  identity: null,
  listenerActive: false,
  setFromSession: (session) => {
    const identity = toIdentity(session);
    set({ status: identity ? "authenticated" : "unauthenticated", identity });
  },
  clearAuth: () =>
    set({
      status: appEnv.VITE_ENABLE_OAUTH ? "unauthenticated" : "disabled",
      identity: null,
    }),
}));

export function initAuthListener(): () => void {
  const client = getSupabaseClient();
  if (!client) return () => {};
  if (activeSubscription) return () => cleanupAuthListener();
  const { data } = client.auth.onAuthStateChange((_event, session) => {
    useAuthStore.getState().setFromSession(session);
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
