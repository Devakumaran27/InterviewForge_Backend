import { useQuery } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { toast } from "sonner";
import {
  CompetencyBarChart,
  DifficultyProgressionCard,
  ScoreDonutChart,
} from "@/components/charts/AssessmentCharts";
import { ErrorStateCard } from "@/components/feedback/ErrorStateCard";
import { AppShell } from "@/components/layout/AppShell";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { mapReportErrorKind, useInterviewReportQuery } from "@/hooks/useInterviewReportQuery";
import { downloadReportPdf, getInterviewStatus } from "@/services/api/interviewApi";
import { useSessionStore } from "@/stores/sessionStore";
import type { InterviewReportResponse } from "@/types/interview";

async function triggerPdfDownload(interviewId: string): Promise<void> {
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

function StrengthsAndGaps({ report }: { report?: InterviewReportResponse }) {
  return (
    <div className="grid gap-5 md:grid-cols-2">
      <Card className="space-y-2">
        <CardTitle>Key Strengths</CardTitle>
        <ul className="list-disc space-y-1 pl-5 text-sm text-[var(--text-secondary)]">
          {(report?.strengths ?? []).map((s, idx) => (
            <li key={idx}>{typeof s === "string" ? s : s.title || s.summary || s.concept_name}</li>
          ))}
        </ul>
      </Card>
      <Card className="space-y-2">
        <CardTitle>Identified Knowledge Gaps</CardTitle>
        <ul className="list-disc space-y-1 pl-5 text-sm text-[var(--text-secondary)]">
          {(report?.knowledge_gaps ?? []).map((g, idx) => (
            <li key={idx}>
              <strong>{g.concept_name || "Gap"}</strong>: {g.improvement_focus || g.summary}
            </li>
          ))}
        </ul>
      </Card>
    </div>
  );
}

function ReportHeaderBar({
  report,
  interviewId,
}: {
  report?: InterviewReportResponse;
  interviewId: string;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <p className="text-sm text-[var(--text-secondary)]">
        {report?.target_role ?? "Technical Assessment"} • Completed Rounds:{" "}
        <strong>{report?.completed_scored_rounds ?? 0}</strong>
      </p>
      <Button
        size="sm"
        onClick={() => void triggerPdfDownload(interviewId)}
        className="w-full sm:w-auto"
      >
        <Download className="h-4 w-4" /> Download PDF
      </Button>
    </div>
  );
}

export function AssessmentDashboardPage() {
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
      <AppShell title="Assessment Dashboard">
        <ErrorStateCard kind="invalid_session" />
      </AppShell>
    );
  if (reportQuery.isPending || (reportQuery.isFetching && reportQuery.isError)) {
    return (
      <AppShell title="Assessment Dashboard">
        <Card>
          <CardDescription>Loading assessment report...</CardDescription>
        </Card>
      </AppShell>
    );
  }
  if (reportQuery.isError) {
    return (
      <AppShell title="Assessment Dashboard">
        <ErrorStateCard
          kind={mapReportErrorKind(reportQuery.error)}
          onRetry={() => void reportQuery.refetch()}
        />
      </AppShell>
    );
  }
  return (
    <AppShell title="Assessment Dashboard">
      <div className="space-y-6">
        <ReportHeaderBar report={reportQuery.data} interviewId={interviewId} />
        <div className="grid gap-5 lg:grid-cols-3">
          <ScoreDonutChart overallScore={reportQuery.data?.overall_score ?? 0} />
          <div className="lg:col-span-2">
            <CompetencyBarChart items={reportQuery.data?.competency_breakdown ?? []} />
          </div>
        </div>
        <DifficultyProgressionCard turns={statusQuery.data?.conversation_history ?? []} />
        <StrengthsAndGaps report={reportQuery.data} />
      </div>
    </AppShell>
  );
}
