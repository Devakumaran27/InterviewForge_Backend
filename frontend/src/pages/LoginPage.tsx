import type { SupabaseClient } from "@supabase/supabase-js";
import { AlertCircle, ArrowLeft, Loader2, ShieldCheck, Sparkles } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import { appEnv, type AppEnv } from "@/config/env";
import { initiateGoogleOAuth } from "@/services/auth/oauthFlow";
import { useAuthStore } from "@/stores/authStore";

interface LoginPageProps {
  envOverride?: AppEnv;
  clientOverride?: SupabaseClient | null;
}

function LoginNotices({
  oauthEnabled,
  storeError,
  onRetry,
}: {
  oauthEnabled: boolean;
  storeError: string | null;
  onRetry: () => void;
}) {
  return (
    <>
      {!oauthEnabled && (
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-[var(--text-primary)]"
        >
          <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
          <span>Google OAuth sign-in is currently disabled in this environment.</span>
        </div>
      )}
      {storeError && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-[var(--text-primary)]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-500" />
          <div className="space-y-1">
            <p>{storeError}</p>
            {oauthEnabled && (
              <button
                type="button"
                onClick={onRetry}
                className="font-semibold text-indigo-500 underline hover:opacity-80"
              >
                Try again
              </button>
            )}
          </div>
        </div>
      )}
    </>
  );
}

function LoginHeader() {
  return (
    <>
      <div className="flex items-center gap-3">
        <span className="flex h-11 w-11 items-center justify-center rounded-2xl bg-indigo-500/15 text-indigo-500">
          <Sparkles className="h-6 w-6" />
        </span>
        <div>
          <h1 className="text-xl font-bold text-[var(--text-primary)]">InterviewForge AI</h1>
          <p className="text-xs text-[var(--text-muted)]">Identity Verification</p>
        </div>
      </div>
      <div className="space-y-2">
        <h2 className="text-lg font-semibold text-[var(--text-primary)]">
          Sign in with your Google account
        </h2>
        <p className="text-sm text-[var(--text-muted)]">
          Sign-in verifies your identity through Supabase Auth. Interview sessions still require an
          authorized interview ID and access token.
        </p>
      </div>
    </>
  );
}

export function LoginPage({ envOverride, clientOverride }: LoginPageProps) {
  const effectiveEnv = envOverride ?? appEnv;
  const authStatus = useAuthStore((s) => s.status);
  const storeError = useAuthStore((s) => s.errorMessage);
  const setAuthenticating = useAuthStore((s) => s.setAuthenticating);
  const setError = useAuthStore((s) => s.setError);
  const [submitting, setSubmitting] = useState(false);

  const oauthEnabled = effectiveEnv.VITE_ENABLE_OAUTH;
  const busy = submitting || authStatus === "authenticating" || authStatus === "verifying_identity";

  const handleGoogleSignIn = async () => {
    if (!oauthEnabled || busy) return;
    setSubmitting(true);
    setAuthenticating();
    const { error } = await initiateGoogleOAuth(effectiveEnv, clientOverride);
    if (error) {
      setError(error);
      setSubmitting(false);
    }
  };

  return (
    <main className="flex min-h-screen items-center justify-center bg-[var(--bg)] px-4 py-10">
      <Card className="w-full max-w-md space-y-6 p-6 sm:p-8">
        <LoginHeader />
        <LoginNotices
          oauthEnabled={oauthEnabled}
          storeError={storeError}
          onRetry={handleGoogleSignIn}
        />
        <Button
          type="button"
          className="min-h-[44px] w-full justify-center"
          disabled={!oauthEnabled || busy}
          onClick={handleGoogleSignIn}
        >
          {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
          <span>{busy ? "Redirecting to Google..." : "Continue with Google"}</span>
        </Button>
        <div className="flex items-center justify-between border-t border-[var(--border)] pt-4 text-xs">
          <Link
            to="/access"
            className="inline-flex items-center gap-1.5 font-medium text-indigo-500 hover:underline"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Use Interview Access Token
          </Link>
          <Link to="/" className="text-[var(--text-muted)] hover:underline">
            Home
          </Link>
        </div>
      </Card>
    </main>
  );
}
