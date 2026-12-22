import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { appEnv, type AppEnv } from "@/config/env";

let cachedClient: SupabaseClient | null = null;

/**
 * Return the isolated PKCE Supabase client when OAuth is explicitly enabled,
 * or null when disabled. Never initializes without public URL + anon key.
 */
export function getSupabaseClient(env: AppEnv = appEnv): SupabaseClient | null {
  if (!env.VITE_ENABLE_OAUTH) return null;
  if (!env.VITE_SUPABASE_URL || !env.VITE_SUPABASE_ANON_KEY) return null;
  if (!env.VITE_SUPABASE_URL.startsWith("https://")) return null;
  if (cachedClient) return cachedClient;

  cachedClient = createClient(env.VITE_SUPABASE_URL, env.VITE_SUPABASE_ANON_KEY, {
    auth: {
      flowType: "pkce",
      detectSessionInUrl: true,
      persistSession: true,
      autoRefreshToken: true,
    },
  });
  return cachedClient;
}

export function resetSupabaseClientForTests(): void {
  cachedClient = null;
}
