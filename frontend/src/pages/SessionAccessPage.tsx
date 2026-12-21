import { zodResolver } from "@hookform/resolvers/zod";
import { useQueryClient } from "@tanstack/react-query";
import { Eye, EyeOff, KeyRound, ShieldAlert, Trash2 } from "lucide-react";
import { useState } from "react";
import { useForm, type FieldErrors, type UseFormRegister } from "react-hook-form";
import { useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { AppShell } from "@/components/layout/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { appEnv } from "@/config/env";
import { DEMO_ACCESS_TOKEN, DEMO_INTERVIEW_ID } from "@/mocks/fixtures/interviewFixtures";
import { sessionAccessSchema, type SessionAccessFormValues } from "@/schemas/interview";
import { getInterviewStatus } from "@/services/api/interviewApi";
import { useSessionStore } from "@/stores/sessionStore";

interface FieldsProps {
  register: UseFormRegister<SessionAccessFormValues>;
  errors: FieldErrors<SessionAccessFormValues>;
  showToken: boolean;
  onToggleToken: () => void;
}

function AccessFormFields({ register, errors, showToken, onToggleToken }: FieldsProps) {
  return (
    <>
      <div className="space-y-1.5">
        <label htmlFor="interviewId" className="text-sm font-medium text-[var(--text-primary)]">
          Interview ID
        </label>
        <input
          id="interviewId"
          type="text"
          placeholder="int_1234567890abcdef"
          className="min-h-[44px] w-full rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3.5 py-2.5 text-sm text-[var(--text-primary)]"
          {...register("interviewId")}
        />
        {errors.interviewId && (
          <p className="text-xs text-[var(--error)]">{errors.interviewId.message}</p>
        )}
      </div>
      <div className="space-y-1.5">
        <label htmlFor="accessToken" className="text-sm font-medium text-[var(--text-primary)]">
          Candidate Bearer Token
        </label>
        <div className="relative">
          <input
            id="accessToken"
            type={showToken ? "text" : "password"}
            placeholder="Paste your interview-bound bearer token"
            className="min-h-[44px] w-full rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3.5 py-2.5 pr-11 text-sm text-[var(--text-primary)]"
            {...register("accessToken")}
          />
          <button
            type="button"
            onClick={onToggleToken}
            aria-label={showToken ? "Hide token" : "Show token"}
            className="absolute right-2 top-1/2 -translate-y-1/2 p-2 text-[var(--text-secondary)]"
          >
            {showToken ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
          </button>
        </div>
        {errors.accessToken && (
          <p className="text-xs text-[var(--error)]">{errors.accessToken.message}</p>
        )}
      </div>
    </>
  );
}

function AccessCardHeader() {
  return (
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div>
        <CardTitle className="flex items-center gap-2">
          <KeyRound className="h-5 w-5 text-[var(--primary)]" /> Candidate Session Access
        </CardTitle>
        <CardDescription>
          Enter your Interview ID and candidate bearer token. Tokens stay in memory only.
        </CardDescription>
      </div>
      {appEnv.VITE_ENABLE_MOCKS && <Badge tone="warning">Mock Validation</Badge>}
    </div>
  );
}

function AccessActionButtons({
  isSubmitting,
  onDemo,
  onClear,
}: {
  isSubmitting: boolean;
  onDemo: () => void;
  onClear: () => void;
}) {
  return (
    <div className="flex flex-col gap-2 pt-2 sm:flex-row sm:flex-wrap">
      <Button type="submit" disabled={isSubmitting} className="w-full sm:w-auto">
        {isSubmitting ? "Verifying..." : "Verify & Continue"}
      </Button>
      {appEnv.VITE_ENABLE_MOCKS && (
        <Button type="button" variant="secondary" onClick={onDemo} className="w-full sm:w-auto">
          Use Demo Session
        </Button>
      )}
      <Button type="button" variant="ghost" onClick={onClear} className="w-full sm:w-auto">
        <Trash2 className="h-4 w-4" /> Clear Session
      </Button>
    </div>
  );
}

function useSessionAccessController() {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const [showToken, setShowToken] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const { interviewId, setSession, clearSession } = useSessionStore();
  const form = useForm<SessionAccessFormValues>({
    resolver: zodResolver(sessionAccessSchema),
    defaultValues: { interviewId: interviewId ?? "", accessToken: "" },
  });
  const onSubmit = async (values: SessionAccessFormValues) => {
    setAuthError(null);
    qc.clear();
    setSession(values.interviewId, values.accessToken);
    try {
      await getInterviewStatus(values.interviewId);
      toast.success("Interview session verified.");
      navigate("/dashboard");
    } catch (err) {
      clearSession();
      qc.clear();
      const msg = err instanceof Error ? err.message : "Failed to verify interview session.";
      setAuthError(msg);
      toast.error(msg);
    }
  };
  const fillDemo = () => {
    form.setValue("interviewId", DEMO_INTERVIEW_ID, { shouldValidate: true });
    form.setValue("accessToken", DEMO_ACCESS_TOKEN, { shouldValidate: true });
  };
  const handleClear = () => {
    clearSession();
    qc.clear();
    form.reset({ interviewId: "", accessToken: "" });
    setAuthError(null);
  };
  return {
    showToken,
    toggleToken: () => setShowToken((v) => !v),
    authError,
    form,
    onSubmit,
    fillDemo,
    handleClear,
  };
}

export function SessionAccessPage() {
  const ctrl = useSessionAccessController();
  return (
    <AppShell title="Secure Interview Access">
      <Card className="mx-auto max-w-xl space-y-5">
        <AccessCardHeader />
        <form onSubmit={ctrl.form.handleSubmit(ctrl.onSubmit)} className="space-y-4">
          <AccessFormFields
            register={ctrl.form.register}
            errors={ctrl.form.formState.errors}
            showToken={ctrl.showToken}
            onToggleToken={ctrl.toggleToken}
          />
          {ctrl.authError && (
            <div
              role="alert"
              className="flex items-center gap-2 rounded-xl bg-red-500/10 p-3 text-xs text-[var(--error)]"
            >
              <ShieldAlert className="h-4 w-4 shrink-0" /> {ctrl.authError}
            </div>
          )}
          <AccessActionButtons
            isSubmitting={ctrl.form.formState.isSubmitting}
            onDemo={ctrl.fillDemo}
            onClear={ctrl.handleClear}
          />
        </form>
      </Card>
    </AppShell>
  );
}
