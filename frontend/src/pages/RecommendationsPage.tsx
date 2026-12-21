import { BookOpen, ExternalLink } from "lucide-react";
import { ErrorStateCard } from "@/components/feedback/ErrorStateCard";
import { AppShell } from "@/components/layout/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { mapReportErrorKind, useInterviewReportQuery } from "@/hooks/useInterviewReportQuery";
import { useSessionStore } from "@/stores/sessionStore";
import type { RecommendedResourceItem } from "@/types/interview";

function ResourceCard({ res }: { res: RecommendedResourceItem }) {
  return (
    <Card className="space-y-3">
      <div className="flex items-start justify-between gap-2">
        <CardTitle className="text-base">{res.title || "Recommended Resource"}</CardTitle>
        {res.skill && <Badge tone="primary">{res.skill}</Badge>}
      </div>
      <CardDescription>{res.recommendation_reason || "Curated from session gaps."}</CardDescription>
      {res.url && (
        <a
          href={res.url}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1.5 text-sm font-medium text-[var(--primary)] hover:underline"
        >
          Open Resource <ExternalLink className="h-3.5 w-3.5" />
        </a>
      )}
    </Card>
  );
}

export function RecommendationsPage() {
  const interviewId = useSessionStore((s) => s.interviewId);
  const reportQuery = useInterviewReportQuery(interviewId);

  if (!interviewId) {
    return (
      <AppShell title="Learning Recommendations">
        <ErrorStateCard kind="invalid_session" />
      </AppShell>
    );
  }
  if (reportQuery.isPending || (reportQuery.isFetching && reportQuery.isError)) {
    return (
      <AppShell title="Learning Recommendations">
        <Card>
          <CardDescription>Loading learning recommendations...</CardDescription>
        </Card>
      </AppShell>
    );
  }
  if (reportQuery.isError) {
    return (
      <AppShell title="Learning Recommendations">
        <ErrorStateCard
          kind={mapReportErrorKind(reportQuery.error)}
          onRetry={() => void reportQuery.refetch()}
        />
      </AppShell>
    );
  }

  const resources = reportQuery.data?.recommended_resources ?? [];
  if (resources.length === 0) {
    return (
      <AppShell title="Learning Recommendations">
        <Card className="mx-auto max-w-lg space-y-2 text-center">
          <BookOpen className="mx-auto h-8 w-8 text-[var(--text-secondary)]" />
          <CardTitle>No Recommendations Needed</CardTitle>
          <CardDescription>
            No additional learning resources were recommended for this completed session.
          </CardDescription>
        </Card>
      </AppShell>
    );
  }

  return (
    <AppShell title="Learning Recommendations">
      <div className="grid gap-4 md:grid-cols-2">
        {resources.map((res, idx) => (
          <ResourceCard key={`${res.title ?? "res"}-${idx}`} res={res} />
        ))}
      </div>
    </AppShell>
  );
}
