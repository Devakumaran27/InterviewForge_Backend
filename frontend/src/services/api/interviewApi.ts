import { apiClient } from "@/services/api/client";
import type {
  InterviewReportResponse,
  InterviewStatusResponse,
  StartInterviewResponse,
  SubmitAnswerRequest,
  SubmitAnswerResponse,
} from "@/types/interview";

export const LLM_REQUEST_TIMEOUT_MS = 65000;

export interface HealthResponse {
  status: string;
  service: string;
}

export interface DbHealthResponse {
  status: string;
  database: string;
  pgvector: string;
  pgvector_version?: string;
  interview_runtime_ready?: boolean;
}

export async function getRootInfo(): Promise<Record<string, string>> {
  const { data } = await apiClient.get<Record<string, string>>("/");
  return data;
}

export async function getHealth(): Promise<HealthResponse> {
  const { data } = await apiClient.get<HealthResponse>("/health");
  return data;
}

export async function getDbHealth(): Promise<DbHealthResponse> {
  const { data } = await apiClient.get<DbHealthResponse>("/health/db");
  return data;
}

export async function getInterviewStatus(interviewId: string): Promise<InterviewStatusResponse> {
  const { data } = await apiClient.get<InterviewStatusResponse>(`/interviews/${interviewId}`);
  return data;
}

export async function startInterview(interviewId: string): Promise<StartInterviewResponse> {
  const { data } = await apiClient.post<StartInterviewResponse>(
    `/interviews/${interviewId}/start`,
    undefined,
    { timeout: LLM_REQUEST_TIMEOUT_MS }
  );
  return data;
}

export async function submitAnswer(
  interviewId: string,
  payload: SubmitAnswerRequest
): Promise<SubmitAnswerResponse> {
  const { data } = await apiClient.post<SubmitAnswerResponse>(
    `/interviews/${interviewId}/answer`,
    payload,
    { timeout: LLM_REQUEST_TIMEOUT_MS }
  );
  return data;
}

export async function getInterviewReport(interviewId: string): Promise<InterviewReportResponse> {
  const { data } = await apiClient.get<InterviewReportResponse>(
    `/interviews/${interviewId}/report`
  );
  return data;
}

export async function downloadReportPdf(interviewId: string): Promise<Blob> {
  const { data } = await apiClient.get<Blob>(`/interviews/${interviewId}/report/pdf`, {
    responseType: "blob",
  });
  return data;
}
