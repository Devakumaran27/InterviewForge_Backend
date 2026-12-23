import type { SupabaseClient } from "@supabase/supabase-js";
import { AlertCircle, Loader2, RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { appEnv, type AppEnv } from "@/config/env";
import { extractCallbackError, scrubCallbackHistory } from "@/services/auth/oauthFlow";
import { getSupabaseClient } from "@/services/auth/supabaseClient";
import { useAuthStore, verifyAndSyncSession } from "@/stores/authStore";

interface AuthCallbackPageProps {
  envOverride?: AppEnv;
  clientOverride?: SupabaseClient | null;
}

type CallbackResult = { ok: boolean; error: string | null };

let inFlightKey: string | null = null;
let inFlightPromise: Promise<CallbackResult> | null = null;

async function executeCallbackFlow(
  search: string,
  hash: string,
  env: AppEnv,
  clientOverride?: SupabaseClient | null
): Promise<CallbackResult> {
  if (!env.VITE_ENABLE_OAUTH) {
    scrubCallbackHistory();
    return { ok: false, error: "Google OAuth authentication is disabled." };
  }
  const providerErr = extractCallbackError(search, hash);
  if (providerErr) {
    scrubCallbackHistory();
    useAuthStore.getState().setError(providerErr);
    return { ok: false, error: providerErr };
  }
  const client = clientOverride !== undefined ? clientOverride : getSupabaseClient(env);
  if (!client) {
    scrubCallbackHistory();
    const msg = "Google OAuth client is not configured.";
    useAuthStore.getState().setError(msg);
    return { ok: false, error: msg };
  }
  const { data, error } = await client.auth.getSession().finally(() => scrubCallbackHistory());
  if (error || !data.session?.access_token) {
    const msg = "Authentication session expired or missing. Please sign in again.";
    useAuthStore.getState().setError(msg);
    return { ok: false, error: msg };
  }
  const ok = await verifyAndSyncSession(data.session);
  if (ok) return { ok: true, error: null };
  return {
    ok: false,
    error: useAuthStore.getState().errorMessage ?? "Identity verification failed.",
  };
}

function runDeduplicatedCallbackFlow(
  search: string,
  hash: string,
  env: AppEnv,
  clientOverride?: SupabaseClient | null
): Promise<CallbackResult> {
  const key = `${search}|${hash}`;
  if (inFlightPromise && inFlightKey === key) {
    return inFlightPromise;
  }
  inFlightKey = key;
  const promise = executeCallbackFlow(search, hash, env, clientOverride).finally(() => {
    if (inFlightPromise === promise) {
      inFlightKey = null;
      inFlightPromise = null;
    }
  });
  inFlightPromise = promise;
  return promise;
}

function CallbackStatusCard({ loading, errorMsg }: { loading: boolean; errorMsg: string | null }) {
  if (loading) {
    return (
      <div className="space-y-3" role="status" aria-live="polite">
        <Loader2 className="mx-auto h-8 w-8 animate-spin text-indigo-500" />
        <h1 className="text-lg font-semibold text-[var(--text-primary)]">
          Verifying your Google sign-in...
        </h1>
        <p className="text-xs text-[var(--text-muted)]">
          Confirming your identity with InterviewForge AI.
        </p>
      </div>
    );
  }
  return (
    <div className="space-y-4" role="alert">
      <AlertCircle className="mx-auto h-8 w-8 text-rose-500" />
      <h1 className="text-lg font-semibold text-[var(--text-primary)]">
        Authentication could not be completed
      </h1>
      <p className="text-sm text-[var(--text-muted)]">{errorMsg}</p>
      <div className="flex flex-col gap-2 sm:flex-row sm:justify-center">
        <Link to="/login">
          <Button type="button" className="min-h-[44px] w-full sm:w-auto">
            <RefreshCw className="h-4 w-4" />
            Retry Sign-In
          </Button>
        </Link>
        <Link to="/">
          <Button type="button" variant="secondary" className="min-h-[44px] w-full sm:w-auto">
            Back to Home
          </Button>
        </Link>
      </div>
    </div>
  );
}

export function AuthCallbackPage({ envOverride, clientOverride }: AuthCallbackPageProps) {
  const effectiveEnv = envOverride ?? appEnv;
  const location = useLocation();
  const navigate = useNavigate();
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    void runDeduplicatedCallbackFlow(
      location.search,
      location.hash,
      effectiveEnv,
      clientOverride
    ).then((res) => {
      if (!active) return;
      if (res.ok) {
        navigate("/dashboard", { replace: true });
        return;
      }
      setErrorMsg(res.error);
      setLoading(false);
    });
    return () => {
      active = false;
    };
  }, [clientOverride, effectiveEnv, location.hash, location.search, navigate]);

  return (
    <main className="flex min-h-screen items-center justify-center bg-[var(--bg)] px-4 py-10">
      <Card className="w-full max-w-md space-y-5 p-6 text-center sm:p-8">
        <CallbackStatusCard loading={loading} errorMsg={errorMsg} />
      </Card>
    </main>
  );
}
