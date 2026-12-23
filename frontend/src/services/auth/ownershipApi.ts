import axios, { AxiosError } from "axios";
import { z } from "zod";
import { appEnv } from "@/config/env";
import { AuthApiError } from "@/services/auth/authApi";
import type { APIErrorResponse } from "@/types/interview";

const ownedInterviewSchema = z.object({
  interview_id: z.string().min(1),
  target_role: z.string().nullable().optional(),
  seniority: z.string().min(1),
  interview_status: z.string().min(1),
  planned_rounds: z.number().int(),
  completed_scored_rounds: z.number().int(),
  ownership_role: z.enum(["candidate", "hiring_manager"]),
  created_at: z.string(),
  updated_at: z.string(),
});

const myInterviewsResponseSchema = z.object({
  interviews: z.array(ownedInterviewSchema),
});

const acceptInvitationSchema = z.object({
  interview_id: z.string().min(1),
  assigned_to_user_id: z.string().min(1),
  assigned_at: z.string(),
});

const sessionTokenExchangeSchema = z.object({
  interview_id: z.string().min(1),
  access_token: z.string().min(1),
  token_expires_in_seconds: z.number().int().positive(),
});

export type OwnedInterviewItem = z.infer<typeof ownedInterviewSchema>;
export type SessionTokenExchangeResult = z.infer<typeof sessionTokenExchangeSchema>;

const ownershipHttp = axios.create({
  baseURL: appEnv.VITE_API_BASE_URL,
  timeout: 10000,
  headers: { "Content-Type": "application/json" },
});

function toOwnershipError(err: unknown, fallback: string): AuthApiError {
  if (err instanceof AuthApiError) return err;
  const ax = err as AxiosError<Partial<APIErrorResponse>>;
  const status = ax.response?.status ?? 0;
  const data = ax.response?.data;
  const msg = data?.message || (status === 0 ? "Service unavailable." : fallback);
  return new AuthApiError(status, data?.error_code ?? "ownership_error", msg, status >= 500);
}

export async function fetchMyInterviews(oauthToken: string): Promise<OwnedInterviewItem[]> {
  try {
    const res = await ownershipHttp.get("/me/interviews", {
      headers: { Authorization: `Bearer ${oauthToken}` },
    });
    const parsed = myInterviewsResponseSchema.safeParse(res.data);
    if (!parsed.success)
      throw new AuthApiError(500, "invalid_response", "Invalid interviews response.");
    return parsed.data.interviews;
  } catch (err) {
    throw toOwnershipError(err, "Unable to load assigned interviews.");
  }
}

export async function acceptInterviewInvitation(
  oauthToken: string,
  invitationToken: string
): Promise<{ interview_id: string }> {
  try {
    const res = await ownershipHttp.post(
      "/invitations/accept",
      { invitation_token: invitationToken.trim() },
      { headers: { Authorization: `Bearer ${oauthToken}` } }
    );
    const parsed = acceptInvitationSchema.safeParse(res.data);
    if (!parsed.success)
      throw new AuthApiError(500, "invalid_response", "Invalid acceptance response.");
    return { interview_id: parsed.data.interview_id };
  } catch (err) {
    throw toOwnershipError(err, "Unable to accept invitation.");
  }
}

export async function exchangeInterviewSessionToken(
  oauthToken: string,
  interviewId: string
): Promise<SessionTokenExchangeResult> {
  try {
    const res = await ownershipHttp.post(
      `/interviews/${encodeURIComponent(interviewId)}/session-token`,
      {},
      { headers: { Authorization: `Bearer ${oauthToken}` } }
    );
    const parsed = sessionTokenExchangeSchema.safeParse(res.data);
    if (!parsed.success)
      throw new AuthApiError(500, "invalid_response", "Invalid token exchange response.");
    return parsed.data;
  } catch (err) {
    throw toOwnershipError(err, "Unable to open interview session.");
  }
}
