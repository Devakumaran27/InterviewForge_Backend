import { useQuery } from "@tanstack/react-query";
import { ArrowRight, BarChart3, BookOpen, Layers, Mic, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";
import { AiAvatar } from "@/components/common/AiAvatar";
import { ErrorStateCard } from "@/components/feedback/ErrorStateCard";
import { AppShell } from "@/components/layout/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { appEnv } from "@/config/env";
import { mapApiErrorToKind } from "@/services/api/errorMapping";
import { getInterviewStatus } from "@/services/api/interviewApi";
import { useSessionStore } from "@/stores/sessionStore";
import type { InterviewStatusResponse } from "@/types/interview";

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
  return (
    <Card className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
      <div className="space-y-2">
        <div className="flex items-center gap-2">
          <AiAvatar active={data?.interview_status === "in_progress"} />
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
      <Link to={data?.is_completed ? "/assessment" : "/lobby"}>
        <Button>
          {data?.is_completed ? "View Assessment" : "Resume Interview"}
          <ArrowRight className="h-4 w-4" />
        </Button>
      </Link>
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

export function CommandCenterPage() {
  const interviewId = useSessionStore((s) => s.interviewId);
  const setInputMode = useSessionStore((s) => s.setInputMode);
  const statusQuery = useQuery({
    queryKey: ["interview-status", interviewId],
    queryFn: () => getInterviewStatus(interviewId!),
    enabled: Boolean(interviewId),
    retry: false,
  });

  if (!interviewId)
    return (
      <AppShell title="Command Center">
        <ErrorStateCard kind="invalid_session" />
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

  return (
    <AppShell title="Command Center">
      <div className="space-y-6">
        <WelcomeBanner interviewId={interviewId} data={statusQuery.data} />
        <div className="grid gap-4 md:grid-cols-3">
          {MODE_CARDS.map(({ mode, label, desc, icon: Icon }) => (
            <Card key={mode} className="flex items-center justify-between gap-3">
              <div className="space-y-1">
                <CardTitle className="flex items-center gap-2 text-sm">
                  <Icon className="h-4 w-4 text-[var(--primary)]" /> {label}
                </CardTitle>
                <CardDescription className="text-xs">{desc}</CardDescription>
              </div>
              <Link to="/lobby" onClick={() => setInputMode(mode)}>
                <Button size="sm" variant="secondary">
                  Select
                </Button>
              </Link>
            </Card>
          ))}
        </div>
        {statusQuery.data?.report_available && <ReportShortcutCards />}
      </div>
    </AppShell>
  );
}
