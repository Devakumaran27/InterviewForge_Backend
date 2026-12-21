import axios, { AxiosError } from "axios";
import { appEnv } from "@/config/env";
import { useSessionStore } from "@/stores/sessionStore";
import type { APIErrorResponse } from "@/types/interview";

export class ApiClientError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly requestId: string;
  readonly retryable: boolean;

  constructor(status: number, payload: Partial<APIErrorResponse>, fallbackMsg: string) {
    super(payload.message || fallbackMsg);
    this.name = "ApiClientError";
    this.status = status;
    this.errorCode = payload.error_code || "unknown_error";
    this.requestId = payload.request_id || "req_local";
    this.retryable = Boolean(payload.retryable);
  }
}

export const apiClient = axios.create({
  baseURL: appEnv.VITE_API_BASE_URL,
  timeout: 15000,
  headers: { "Content-Type": "application/json" },
});

apiClient.interceptors.request.use((config) => {
  const token = useSessionStore.getState().accessToken;
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

apiClient.interceptors.response.use(
  (response) => response,
  (error: AxiosError<Partial<APIErrorResponse>>) => {
    const status = error.response?.status ?? 0;
    const data = error.response?.data ?? {};
    const msg = status === 0 ? "Backend service is unreachable." : "Request failed.";
    return Promise.reject(new ApiClientError(status, data, msg));
  }
);
