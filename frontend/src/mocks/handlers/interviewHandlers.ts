import { http, HttpResponse } from "msw";
import { appEnv } from "@/config/env";
import { MOCK_REPORT_COMPLETED } from "@/mocks/fixtures/interviewFixtures";
import {
  getOrCreateMockSession,
  startMockSession,
  submitMockAnswer,
} from "@/mocks/mockInterviewState";
import { buildMockAssessmentPdfBytes } from "@/mocks/mockPdfGenerator";
import { useSessionStore } from "@/stores/sessionStore";
import type { SubmitAnswerRequest } from "@/types/interview";

const BASE = appEnv.VITE_API_BASE_URL;

function scenarioError(): HttpResponse<Record<string, unknown>> | null {
  const scenario = useSessionStore.getState().mockScenario;
  if (scenario === "expired_token") {
    return HttpResponse.json(
      {
        error_code: "unauthorized",
        message: "Session access token has expired.",
        request_id: "req_mock_401",
        retryable: false,
      },
      { status: 401 }
    );
  }
  if (scenario === "quota_exhausted") {
    return HttpResponse.json(
      {
        error_code: "rate_limited",
        message: "AI service quota or rate limit reached.",
        request_id: "req_mock_429",
        retryable: true,
      },
      { status: 429 }
    );
  }
  if (scenario === "backend_unavailable") {
    return HttpResponse.json(
      {
        error_code: "service_unavailable",
        message: "Temporary backend dependency failure.",
        request_id: "req_mock_503",
        retryable: true,
      },
      { status: 503 }
    );
  }
  return null;
}

export const interviewHandlers = [
  http.get(`${BASE}/`, () =>
    HttpResponse.json({ project: "InterviewForge AI", version: "1.0.0", status: "running" })
  ),
  http.get(`${BASE}/health`, () =>
    HttpResponse.json({ status: "healthy", service: "InterviewForge Backend (Mock)" })
  ),
  http.get(`${BASE}/health/db`, () =>
    HttpResponse.json({
      status: "healthy",
      database: "connected",
      pgvector: "available",
      interview_runtime_ready: true,
    })
  ),
  http.get(`${BASE}/interviews/:id`, ({ params }) => {
    const err = scenarioError();
    if (err) return err;
    const scenario = useSessionStore.getState().mockScenario;
    const entry = getOrCreateMockSession(String(params.id), scenario);
    return HttpResponse.json(entry.status);
  }),
  http.post(`${BASE}/interviews/:id/start`, ({ params }) => {
    const err = scenarioError();
    if (err) return err;
    const scenario = useSessionStore.getState().mockScenario;
    return HttpResponse.json(startMockSession(String(params.id), scenario));
  }),
  http.post(`${BASE}/interviews/:id/answer`, async ({ params, request }) => {
    const err = scenarioError();
    if (err) return err;
    const scenario = useSessionStore.getState().mockScenario;
    if (scenario === "stale_question" || scenario === "duplicate_submission") {
      return HttpResponse.json(
        {
          error_code: "conflict",
          message: `Mock ${scenario} conflict.`,
          request_id: "req_mock_409",
          retryable: false,
        },
        { status: 409 }
      );
    }
    const body = (await request.json()) as SubmitAnswerRequest;
    const result = submitMockAnswer(String(params.id), body, scenario);
    if ("conflict" in result) {
      return HttpResponse.json(
        {
          error_code: "conflict",
          message: result.conflict,
          request_id: "req_mock_409",
          retryable: false,
        },
        { status: 409 }
      );
    }
    return HttpResponse.json(result);
  }),
  http.get(`${BASE}/interviews/:id/report`, ({ params }) => {
    const err = scenarioError();
    if (err) return err;
    const scenario = useSessionStore.getState().mockScenario;
    const entry = getOrCreateMockSession(String(params.id), scenario);
    if (
      scenario === "report_not_ready" ||
      (!entry.status.report_available && scenario !== "completed")
    ) {
      return HttpResponse.json(
        {
          error_code: "conflict",
          message: "Final assessment report is not ready until the interview is completed.",
          request_id: "req_mock_409",
          retryable: false,
        },
        { status: 409 }
      );
    }
    return HttpResponse.json({ ...MOCK_REPORT_COMPLETED, interview_id: String(params.id) });
  }),
  http.get(`${BASE}/interviews/:id/report/pdf`, ({ params }) => {
    const id = String(params.id);
    const bytes = buildMockAssessmentPdfBytes(id);
    return new HttpResponse(bytes.buffer as ArrayBuffer, {
      status: 200,
      headers: {
        "Content-Type": "application/pdf",
        "Content-Disposition": `attachment; filename="InterviewForge_Assessment_${id}.pdf"`,
      },
    });
  }),
];
