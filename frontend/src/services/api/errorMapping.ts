import type { ErrorKind } from "@/components/feedback/ErrorStateCard";
import { ApiClientError } from "@/services/api/client";

export function mapApiErrorToKind(error: unknown): ErrorKind {
  if (!(error instanceof ApiClientError)) return "backend_unavailable";
  if (error.status === 0) return "network_failure";
  if (error.status === 401) return "session_expired";
  if (error.status === 403) return "invalid_session";
  if (error.status === 404) return "not_found";
  if (error.status === 429) return "quota_exhausted";
  if (error.status === 400 || error.status === 409 || error.status === 422) {
    return "interview_unavailable";
  }
  return "backend_unavailable";
}

export function isUnknownSubmissionOutcome(error: unknown): boolean {
  if (!(error instanceof ApiClientError)) return false;
  return error.status === 0 || error.status === 409 || error.status === 503 || error.status === 504;
}
