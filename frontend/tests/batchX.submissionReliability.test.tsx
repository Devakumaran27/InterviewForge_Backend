import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { AxiosError } from "axios";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { LiveInterviewPage } from "@/pages/LiveInterviewPage";
import { ApiClientError, apiClient } from "@/services/api/client";
import * as interviewApi from "@/services/api/interviewApi";
import { useSessionStore } from "@/stores/sessionStore";

describe("batchX: frontend submission timeout, duplicate guard, and explicit retry", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useSessionStore.setState({
      interviewId: "int_test_x",
      accessToken: "tok_test_x",
      inputMode: "text_to_text",
    });
  });

  it("applies 65s timeout only to LLM-backed start and submit requests", async () => {
    const postSpy = vi.spyOn(apiClient, "post").mockResolvedValue({ data: {} } as never);
    const getSpy = vi.spyOn(apiClient, "get").mockResolvedValue({ data: {} } as never);

    await interviewApi.startInterview("int_test_x");
    await interviewApi.submitAnswer("int_test_x", {
      question_id: "q1",
      submission_id: "sub_1",
      candidate_answer: "Answer",
      input_mode: "text_to_text",
      is_finalized: true,
      was_manual_completion: false,
    });
    await interviewApi.getInterviewStatus("int_test_x");

    expect(postSpy).toHaveBeenNthCalledWith(1, "/interviews/int_test_x/start", undefined, {
      timeout: 65000,
    });
    expect(postSpy).toHaveBeenNthCalledWith(
      2,
      "/interviews/int_test_x/answer",
      expect.objectContaining({ submission_id: "sub_1" }),
      { timeout: 65000 }
    );
    expect(getSpy).toHaveBeenCalledWith("/interviews/int_test_x");
  });

  it("maps Axios timeout errors to a timeout-specific ApiClientError instead of unreachable", async () => {
    const handlers = (
      apiClient.interceptors.response as unknown as {
        handlers: Array<{ rejected: (err: AxiosError) => Promise<never> }>;
      }
    ).handlers;
    const rejected = handlers[0].rejected;
    const timeoutErr = {
      code: "ECONNABORTED",
      message: "timeout of 65000ms exceeded",
    } as AxiosError;

    await expect(rejected(timeoutErr)).rejects.toMatchObject({
      name: "ApiClientError",
      status: 504,
      errorCode: "request_timeout",
      retryable: true,
    });
    try {
      await rejected(timeoutErr);
    } catch (err) {
      expect((err as ApiClientError).message).toContain("timed out");
      expect((err as ApiClientError).message).not.toContain("Backend service is unreachable");
    }
  });

  it("blocks duplicate concurrent clicks and provides explicit retry with same submission_id", async () => {
    vi.spyOn(interviewApi, "getInterviewStatus").mockResolvedValue({
      interview_id: "int_test_x",
      target_role: "Python Engineer",
      interview_status: "in_progress",
      completed_scored_rounds: 2,
      planned_rounds: 8,
      current_difficulty: "medium",
      conversation_history: [],
      is_completed: false,
      current_question: {
        question_id: "q_round_3",
        round_number: 3,
        difficulty: "medium",
        question_text: "Explain Python async event loop.",
      },
      report_available: false,
    });

    let rejectFirst!: (err: unknown) => void;
    const submitSpy = vi
      .spyOn(interviewApi, "submitAnswer")
      .mockImplementationOnce(
        () =>
          new Promise((_, rej) => {
            rejectFirst = rej;
          })
      )
      .mockResolvedValueOnce({
        interview_id: "int_test_x",
        submission_id: "sub_same",
        interview_status: "in_progress",
        consumed_scored_round: true,
        completed_scored_rounds: 3,
        planned_rounds: 8,
        candidate_safe_feedback: "Strong explanation.",
        adaptive_decision_explanation: "Advance.",
        next_question: null,
        is_completed: false,
      });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter>
          <LiveInterviewPage />
        </MemoryRouter>
      </QueryClientProvider>
    );

    await screen.findByText("Explain Python async event loop.");
    const textarea = await screen.findByPlaceholderText("Write your technical answer here...");
    fireEvent.change(textarea, { target: { value: "Event loop schedules coroutines." } });
    const submitBtn = screen.getByRole("button", { name: /Finish Answer/i });

    fireEvent.click(submitBtn);
    fireEvent.click(submitBtn);
    await waitFor(() => expect(submitSpy).toHaveBeenCalledTimes(1));

    rejectFirst(
      new ApiClientError(503, { error_code: "service_unavailable", retryable: true }, "Temporary 503")
    );

    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Retrying a failed answer evaluation may consume another generation request/i
    );
    expect(submitSpy).toHaveBeenCalledTimes(1);

    const retryBtn = screen.getByRole("button", { name: /Retry Evaluation/i });
    fireEvent.click(retryBtn);

    await waitFor(() => expect(submitSpy).toHaveBeenCalledTimes(2));
    expect(submitSpy.mock.calls[0][1].submission_id).toBe(submitSpy.mock.calls[1][1].submission_id);
  });
});
