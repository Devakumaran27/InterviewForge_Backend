import { useQuery } from "@tanstack/react-query";
import type { ErrorKind } from "@/components/feedback/ErrorStateCard";
import { ApiClientError } from "@/services/api/client";
import { getInterviewReport } from "@/services/api/interviewApi";

export function mapReportErrorKind(error: unknown): ErrorKind {
  if (error instanceof ApiClientError) {
    if (error.status === 409) return "report_not_ready";
    if (error.status === 401) return "session_expired";
    if (error.status === 429) return "quota_exhausted";
  }
  return "backend_unavailable";
}

export function useInterviewReportQuery(interviewId: string | null) {
  return useQuery({
    queryKey: ["interview-report", interviewId],
    queryFn: () => getInterviewReport(interviewId!),
    enabled: Boolean(interviewId),
    retry: false,
  });
}
