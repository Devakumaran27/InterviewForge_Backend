import { AlertTriangle, RefreshCw } from "lucide-react";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";

export type ErrorKind =
  | "invalid_session"
  | "session_expired"
  | "interview_unavailable"
  | "network_failure"
  | "backend_unavailable"
  | "quota_exhausted"
  | "report_not_ready"
  | "unsupported_audio"
  | "not_found";

const ERROR_COPY: Record<ErrorKind, { title: string; detail: string; action: string }> = {
  invalid_session: {
    title: "Invalid Interview Session",
    detail: "The interview ID or candidate token could not be verified.",
    action: "Re-enter your interview ID and token on the Interview Access page.",
  },
  session_expired: {
    title: "Session Token Expired",
    detail: "Your short-lived interview bearer token has expired.",
    action: "Request a fresh candidate token from your hiring coordinator.",
  },
  interview_unavailable: {
    title: "Interview Unavailable",
    detail: "This interview session is not currently accepting responses.",
    action: "Check the session status on the Command Center or contact support.",
  },
  network_failure: {
    title: "Network Connection Lost",
    detail: "Unable to reach the InterviewForge API.",
    action: "Verify your connection and retry safely (submissions are idempotent).",
  },
  backend_unavailable: {
    title: "Backend Temporarily Unavailable",
    detail: "The FastAPI backend or PostgreSQL checkpoint store is unreachable.",
    action: "Retry shortly or verify backend /health/db status.",
  },
  quota_exhausted: {
    title: "AI Service Quota Reached",
    detail: "Free-tier AI generation or speech rate limits are temporarily exhausted.",
    action: "Wait for the quota window to reset before retrying.",
  },
  report_not_ready: {
    title: "Assessment Report Not Ready",
    detail: "Complete all required scored rounds before viewing the final assessment.",
    action: "Resume the current interview to finish remaining rounds.",
  },
  unsupported_audio: {
    title: "Browser Audio Unsupported",
    detail: "Microphone capture or AudioWorklet is unavailable in this browser.",
    action: "Switch to Text-to-Text mode to continue your interview without interruption.",
  },
  not_found: {
    title: "Page Not Found",
    detail: "The requested InterviewForge route does not exist.",
    action: "Return to Command Center or Landing page.",
  },
};

interface ErrorStateCardProps {
  kind: ErrorKind;
  onRetry?: () => void;
}

export function ErrorStateCard({ kind, onRetry }: ErrorStateCardProps) {
  const info = ERROR_COPY[kind];
  return (
    <Card className="mx-auto max-w-lg space-y-4 border-[var(--error)]/30">
      <div className="flex items-center gap-3">
        <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-red-500/10 text-[var(--error)]">
          <AlertTriangle className="h-5 w-5" />
        </span>
        <div>
          <CardTitle>{info.title}</CardTitle>
          <CardDescription>{info.detail}</CardDescription>
        </div>
      </div>
      <p className="rounded-xl bg-[var(--surface-muted)] p-3 text-xs text-[var(--text-secondary)]">
        Recovery: {info.action}
      </p>
      <div className="flex flex-wrap gap-2">
        {onRetry && (
          <Button variant="primary" size="sm" onClick={onRetry}>
            <RefreshCw className="h-4 w-4" /> Retry
          </Button>
        )}
        <Link to="/access">
          <Button variant="secondary" size="sm">
            Interview Access
          </Button>
        </Link>
        <Link to="/dashboard">
          <Button variant="ghost" size="sm">
            Command Center
          </Button>
        </Link>
      </div>
    </Card>
  );
}
