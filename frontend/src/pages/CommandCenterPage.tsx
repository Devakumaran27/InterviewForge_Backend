import { useQuery } from "@tanstack/react-query";
import { ArrowRight, BarChart3, BookOpen, Layers, Mic, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";
import { AssignedInterviewsPanel } from "@/components/auth/AssignedInterviewsPanel";
import { AiAvatar } from "@/components/common/AiAvatar";
import { ErrorStateCard } from "@/components/feedback/ErrorStateCard";
import { AppShell } from "@/components/layout/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { appEnv } from "@/config/env";
import { mapApiErrorToKind } from "@/services/api/errorMapping";
import { getInterviewStatus } from "@/services/api/interviewApi";
import { useAuthStore } from "@/stores/authStore";
import { useSessionStore } from "@/stores/sessionStore";
import type { InterviewStatus, InterviewStatusResponse } from "@/types/interview";

const TERMINAL_STATUSES: ReadonlySet<InterviewStatus> = new Set([
  "completed",
  "questions_exhausted",
  "incomplete",
  "failed",
]);

function getStatusSubtitle(data?: InterviewStatusResponse): string | undefined {
  if (!data) return undefined;
  if (data.interview_status === "questions_exhausted") return "Available questions exhausted";
  if (data.interview_status === "completed") return "Interview completed";
  if (TERMINAL_STATUSES.has(data.interview_status)) return `Session ${data.interview_status}`;
  return undefined;
}

const MODE_CARDS = [
  { mode: "text_to_text", label: "Text-to-Text", desc: "Written technical Q&A", icon: Layers },
  { mode: "voice_to_text", label: "Voice-to-Text", desc: "Live mic + transcript", icon: Mic },
  { mode: "voice_to_voice", label: "Voice-to-Voice", desc: "Spoken Q&A loop", icon: Sparkles },
] as const;

function WelcomeBanner({
  interviewId,
  data,
}: {
  interviewId: string;
  data?: InterviewStatusResponse;
}) {
  const isTerminal = Boolean(data && TERMINAL_STATUSES.has(data.interview_status));
  return (
    <Card className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
      <div className="space-y-2">
        <div className="flex items-center gap-2">
          <AiAvatar
            active={data?.interview_status === "in_progress"}
            statusText={getStatusSubtitle(data)}
          />
          {appEnv.VITE_ENABLE_MOCKS && <Badge tone="warning">Demo Data</Badge>}
        </div>
        <CardTitle className="text-xl">
          {data?.target_role ?? "Adaptive Technical Interview"}
        </CardTitle>
        <CardDescription>
          Session <code className="font-mono">{interviewId}</code> • Status:{" "}
          <strong>{data?.interview_status ?? "loading"}</strong> • Progress:{" "}
          <strong>
            {data?.completed_scored_rounds ?? 0} / {data?.planned_rounds ?? 8}
          </strong>{" "}
          rounds
        </CardDescription>
      </div>
      {isTerminal ? (
        data?.report_available ? (
          <Link to="/assessment">
            <Button>
              View Assessment <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
        ) : (
          <Badge tone="warning">Session Ended ({data?.interview_status})</Badge>
        )
      ) : (
        <Link to="/lobby">
          <Button>
            {data?.interview_status === "created" ? "Start Interview" : "Resume Interview"}
            <ArrowRight className="h-4 w-4" />
          </Button>
        </Link>
      )}
    </Card>
  );
}

function ReportShortcutCards() {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <Card className="flex items-center justify-between">
        <div>
          <CardTitle className="flex items-center gap-2 text-sm">
            <BarChart3 className="h-4 w-4 text-[var(--accent)]" /> Assessment Ready
          </CardTitle>
          <CardDescription className="text-xs">
            View competency scores and PDF report.
          </CardDescription>
        </div>
        <Link to="/assessment">
          <Button size="sm">Open</Button>
        </Link>
      </Card>
      <Card className="flex items-center justify-between">
        <div>
          <CardTitle className="flex items-center gap-2 text-sm">
            <BookOpen className="h-4 w-4 text-[var(--success)]" /> Learning Recommendations
          </CardTitle>
          <CardDescription className="text-xs">
            Curated resources for identified gaps.
          </CardDescription>
        </div>
        <Link to="/recommendations">
          <Button size="sm" variant="secondary">
            Explore
          </Button>
        </Link>
      </Card>
    </div>
  );
}

function ModeCardsGrid({
  isTerminal,
  onSelect,
}: {
  isTerminal: boolean;
  onSelect: (mode: (typeof MODE_CARDS)[number]["mode"]) => void;
}) {
  return (
    <div className="grid gap-4 md:grid-cols-3">
      {MODE_CARDS.map(({ mode, label, desc, icon: Icon }) => (
        <Card key={mode} className="flex items-center justify-between gap-3">
          <div className="space-y-1">
            <CardTitle className="flex items-center gap-2 text-sm">
              <Icon className="h-4 w-4 text-[var(--primary)]" /> {label}
            </CardTitle>
            <CardDescription className="text-xs">{desc}</CardDescription>
          </div>
          {isTerminal ? (
            <Button size="sm" variant="secondary" disabled>
              Select
            </Button>
          ) : (
            <Link to="/lobby" onClick={() => onSelect(mode)}>
              <Button size="sm" variant="secondary">
                Select
              </Button>
            </Link>
          )}
        </Card>
      ))}
    </div>
  );
}

export function CommandCenterPage() {
  const interviewId = useSessionStore((s) => s.interviewId);
  const setInputMode = useSessionStore((s) => s.setInputMode);
  const authStatus = useAuthStore((s) => s.status);
  const statusQuery = useQuery({
    queryKey: ["interview-status", interviewId],
    queryFn: () => getInterviewStatus(interviewId!),
    enabled: Boolean(interviewId),
    retry: false,
  });

  if (!interviewId)
    return (
      <AppShell title="Command Center">
        {authStatus === "authenticated" ? (
          <AssignedInterviewsPanel />
        ) : (
          <ErrorStateCard kind="invalid_session" />
        )}
      </AppShell>
    );
  if (statusQuery.isError)
    return (
      <AppShell title="Command Center">
        <ErrorStateCard
          kind={mapApiErrorToKind(statusQuery.error)}
          onRetry={() => void statusQuery.refetch()}
        />
      </AppShell>
    );

  const isTerminal = Boolean(
    statusQuery.data && TERMINAL_STATUSES.has(statusQuery.data.interview_status)
  );
  return (
    <AppShell title="Command Center">
      <div className="space-y-6">
        <WelcomeBanner interviewId={interviewId} data={statusQuery.data} />
        <ModeCardsGrid isTerminal={isTerminal} onSelect={setInputMode} />
        {statusQuery.data?.report_available && <ReportShortcutCards />}
      </div>
    </AppShell>
  );
}
