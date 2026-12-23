import axios, { AxiosError } from "axios";
import { z } from "zod";
import { appEnv } from "@/config/env";
import type { APIErrorResponse } from "@/types/interview";
import type { VerifiedAuthUser } from "@/types/auth";

const authMeResponseSchema = z.object({
  user_id: z.string().min(1),
  email: z.string().email(),
  email_verified: z.literal(true),
  role: z.string().min(1),
  auth_provider: z.literal("supabase_oauth"),
});

export class AuthApiError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly retryable: boolean;

  constructor(status: number, errorCode: string, message: string, retryable = false) {
    super(message);
    this.name = "AuthApiError";
    this.status = status;
    this.errorCode = errorCode;
    this.retryable = retryable;
  }
}

const authHttpClient = axios.create({
  baseURL: appEnv.VITE_API_BASE_URL,
  timeout: 10000,
  headers: { "Content-Type": "application/json" },
});

function mapAuthError(err: unknown): AuthApiError {
  if (err instanceof AuthApiError) return err;
  const ax = err as AxiosError<Partial<APIErrorResponse>>;
  const status = ax.response?.status ?? 0;
  const data = ax.response?.data;
  const code = data?.error_code ?? (status === 0 ? "network_error" : "auth_error");
  if (ax.code === "ECONNABORTED") {
    return new AuthApiError(0, "timeout", "Identity verification timed out. Please retry.", true);
  }
  if (status === 401) {
    return new AuthApiError(401, code, "Authentication session is invalid or unverified.", false);
  }
  if (status === 503) {
    const msg =
      code === "oauth_disabled"
        ? "Google OAuth authentication is currently disabled."
        : "Authentication service is temporarily unavailable.";
    return new AuthApiError(503, code, msg, code === "service_unavailable");
  }
  return new AuthApiError(
    status,
    code,
    status === 0 ? "Unable to reach authentication service." : "Identity verification failed.",
    status === 0
  );
}

/**
 * Verify a Supabase access token against GET /auth/me using an isolated HTTP client.
 * Never attaches interview HMAC tokens or sends Supabase tokens to interview APIs.
 */
export async function fetchVerifiedAuthUser(accessToken: string): Promise<VerifiedAuthUser> {
  const token = accessToken.trim();
  if (!token) {
    throw new AuthApiError(401, "unauthorized", "Missing authentication session.", false);
  }
  try {
    const response = await authHttpClient.get("/auth/me", {
      headers: { Authorization: `Bearer ${token}` },
    });
    const parsed = authMeResponseSchema.safeParse(response.data);
    if (!parsed.success) {
      throw new AuthApiError(500, "invalid_response", "Invalid identity response.", false);
    }
    return {
      userId: parsed.data.user_id,
      email: parsed.data.email,
      emailVerified: parsed.data.email_verified,
      role: parsed.data.role,
      authProvider: parsed.data.auth_provider,
    };
  } catch (err) {
    throw mapAuthError(err);
  }
}
