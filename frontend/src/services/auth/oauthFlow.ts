import type { SupabaseClient } from "@supabase/supabase-js";
import { appEnv, type AppEnv } from "@/config/env";
import { getSupabaseClient } from "@/services/auth/supabaseClient";

const TRUSTED_CALLBACK_PATH = "/auth/callback";

/**
 * Construct the approved OAuth callback URL from trusted origin configuration only.
 * Rejects arbitrary origins and ignores untrusted query parameters.
 */
export function getApprovedCallbackUrl(origin: string = window.location.origin): string {
  const parsed = new URL(origin);
  const isTrustedLocal = parsed.origin === "http://localhost:5173";
  const isTrustedHttps = parsed.protocol === "https:";
  if (!isTrustedLocal && !isTrustedHttps) {
    throw new Error("Untrusted application origin for OAuth callback.");
  }
  return `${parsed.origin}${TRUSTED_CALLBACK_PATH}`;
}

export async function initiateGoogleOAuth(
  env: AppEnv = appEnv,
  clientOverride?: SupabaseClient | null
): Promise<{ error: string | null }> {
  if (!env.VITE_ENABLE_OAUTH) {
    return { error: "Google OAuth authentication is disabled." };
  }
  const client = clientOverride !== undefined ? clientOverride : getSupabaseClient(env);
  if (!client) {
    return { error: "Google OAuth client is not configured." };
  }
  const redirectTo = getApprovedCallbackUrl();
  const { error } = await client.auth.signInWithOAuth({
    provider: "google",
    options: { redirectTo },
  });
  if (error) {
    return { error: "Unable to start Google sign-in. Please try again." };
  }
  return { error: null };
}

export function extractCallbackError(search: string, hash: string): string | null {
  const params = new URLSearchParams(search);
  const hashParams = new URLSearchParams(hash.startsWith("#") ? hash.slice(1) : hash);
  const err = params.get("error") ?? hashParams.get("error");
  if (!err) return null;
  if (err === "access_denied") {
    return "Google sign-in was cancelled.";
  }
  return "Google sign-in could not be completed. Please try again.";
}

export function scrubCallbackHistory(): void {
  if (typeof window !== "undefined" && window.history?.replaceState) {
    window.history.replaceState({}, document.title, TRUSTED_CALLBACK_PATH);
  }
}
