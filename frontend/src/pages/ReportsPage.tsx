import { useQuery } from "@tanstack/react-query";
import { Download, FileText } from "lucide-react";
import { toast } from "sonner";
import { DifficultyProgressionCard } from "@/components/charts/AssessmentCharts";
import { ErrorStateCard } from "@/components/feedback/ErrorStateCard";
import { AppShell } from "@/components/layout/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { appEnv } from "@/config/env";
import { mapReportErrorKind, useInterviewReportQuery } from "@/hooks/useInterviewReportQuery";
import { downloadReportPdf, getInterviewStatus } from "@/services/api/interviewApi";
import { useSessionStore } from "@/stores/sessionStore";
import type { CompetencyBreakdownItem, InterviewReportResponse } from "@/types/interview";

async function downloadPdf(interviewId: string): Promise<void> {
  try {
    const blob = await downloadReportPdf(interviewId);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `InterviewForge_Assessment_${interviewId}.pdf`;
    a.click();
    URL.revokeObjectURL(url);
  } catch {
    toast.error("Failed to download PDF report.");
  }
}

function CompetencySummaryTable({ items }: { items: CompetencyBreakdownItem[] }) {
  return (
    <Card className="space-y-3">
      <CardTitle>Competency Summary</CardTitle>
      <div className="space-y-2">
        {items.map((item, idx) => {
          const scoreLabel =
            item.assessed === false || item.average_score === null
              ? "Not assessed"
              : `${item.average_score.toFixed(1)} / 100`;
          return (
            <div
              key={idx}
              className="flex items-center justify-between rounded-xl bg-[var(--surface-muted)] px-3.5 py-2.5 text-sm"
            >
              <span className="font-medium text-[var(--text-primary)]">
                {item.skill || item.competency_id || "Skill"}
              </span>
              <Badge tone={scoreLabel === "Not assessed" ? "neutral" : "primary"}>
                {scoreLabel}
              </Badge>
            </div>
          );
        })}
      </div>
    </Card>
  );
}

function ReportsHeaderCard({
  report,
  interviewId,
}: {
  report?: InterviewReportResponse;
  interviewId: string;
}) {
  return (
    <Card className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
      <div className="space-y-1">
        <div className="flex items-center gap-2">
          <CardTitle className="flex items-center gap-2">
            <FileText className="h-5 w-5 text-[var(--primary)]" /> Assessment Report
          </CardTitle>
          {appEnv.VITE_ENABLE_MOCKS && <Badge tone="warning">Offline Demo Data</Badge>}
        </div>
        <CardDescription>
          {report?.target_role ?? "Technical Interview"} • Overall Score:{" "}
          <strong>{report?.overall_score.toFixed(1)} / 100</strong> • Rounds:{" "}
          <strong>{report?.completed_scored_rounds ?? 0}</strong>
        </CardDescription>
      </div>
      <Button size="sm" onClick={() => void downloadPdf(interviewId)} className="w-full sm:w-auto">
        <Download className="h-4 w-4" /> Download PDF
      </Button>
    </Card>
  );
}

export function ReportsPage() {
  const interviewId = useSessionStore((s) => s.interviewId);
  const reportQuery = useInterviewReportQuery(interviewId);
  const statusQuery = useQuery({
    queryKey: ["interview-status", interviewId],
    queryFn: () => getInterviewStatus(interviewId!),
    enabled: Boolean(interviewId),
    retry: false,
  });

  if (!interviewId)
    return (
      <AppShell title="Reports">
        <ErrorStateCard kind="invalid_session" />
      </AppShell>
    );
  if (reportQuery.isPending || (reportQuery.isFetching && reportQuery.isError)) {
    return (
      <AppShell title="Reports">
        <Card>
          <CardDescription>Loading assessment report...</CardDescription>
        </Card>
      </AppShell>
    );
  }
  if (reportQuery.isError) {
    return (
      <AppShell title="Reports">
        <ErrorStateCard
          kind={mapReportErrorKind(reportQuery.error)}
          onRetry={() => void reportQuery.refetch()}
        />
      </AppShell>
    );
  }

  return (
    <AppShell title="Reports">
      <div className="space-y-6">
        <ReportsHeaderCard report={reportQuery.data} interviewId={interviewId} />
        <CompetencySummaryTable items={reportQuery.data?.competency_breakdown ?? []} />
        <DifficultyProgressionCard turns={statusQuery.data?.conversation_history ?? []} />
      </div>
    </AppShell>
  );
}
