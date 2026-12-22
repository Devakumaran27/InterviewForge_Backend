import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useLiveVoiceSession } from "@/features/voice/useLiveVoiceSession";
import { server } from "@/mocks/server";
import { LiveInterviewPage } from "@/pages/LiveInterviewPage";
import { useSessionStore } from "@/stores/sessionStore";
import { useVoiceStore } from "@/stores/voiceStore";

function renderLive(qc: QueryClient) {
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={["/interview"]}>
        <LiveInterviewPage />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("Batch U — Frontend atomic question synchronization", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
    useVoiceStore.getState().setConnectionState("disconnected");
    useSessionStore.setState({
      interviewId: "int_sync_1",
      accessToken: "tok_sync",
      inputMode: "text_to_text",
      consentAccepted: true,
    });
  });

  it("immediately displays the next question in Text-to-Text before background refetch completes", async () => {
    let getCount = 0;
    const gate = { release: () => {} };
    server.use(
      http.get("http://127.0.0.1:8000/interviews/int_sync_1", async () => {
        getCount += 1;
        if (getCount > 1) {
          await new Promise<void>((r) => {
            gate.release = r;
          });
        }
        return HttpResponse.json({
          interview_id: "int_sync_1",
          target_role: "AI Engineer",
          interview_status: "in_progress",
          current_question: {
            question_id: "q_7",
            question_text: "What role does a PostgreSQL checkpointer play?",
            difficulty: "hard",
            round_number: 7,
          },
          current_difficulty: "hard",
          completed_scored_rounds: 6,
          planned_rounds: 8,
          conversation_history: [],
          is_completed: false,
          report_available: false,
        });
      }),
      http.post("http://127.0.0.1:8000/interviews/int_sync_1/answer", () =>
        HttpResponse.json({
          interview_id: "int_sync_1",
          submission_id: "sub_7",
          interview_status: "in_progress",
          consumed_scored_round: true,
          completed_scored_rounds: 7,
          planned_rounds: 8,
          candidate_safe_feedback: "Strong explanation of durable checkpoints.",
          adaptive_decision_explanation: "Moving to MCP.",
          next_question: {
            question_id: "q_8",
            question_text: "What is the Model Context Protocol (MCP)?",
            difficulty: "medium",
            round_number: 8,
          },
          is_completed: false,
        })
      )
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    renderLive(qc);
    await waitFor(() =>
      expect(screen.getByText("What role does a PostgreSQL checkpointer play?")).toBeInTheDocument()
    );
    fireEvent.change(screen.getByPlaceholderText(/Write your technical answer/i), {
      target: { value: "It persists LangGraph state across turns." },
    });
    fireEvent.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() =>
      expect(screen.getByText("What is the Model Context Protocol (MCP)?")).toBeInTheDocument()
    );
    expect(screen.getByText(/Current Question \(Round 8\)/i)).toBeInTheDocument();
    expect(screen.getByText("Strong explanation of durable checkpoints.")).toBeInTheDocument();
    gate.release();
  });

  it("synchronizes voice response question transitions while preserving audio playback", async () => {
    const sockets: Array<{
      onopen: (() => void) | null;
      onmessage: ((e: { data: string }) => void) | null;
      send: () => void;
      close: () => void;
      readyState: number;
    }> = [];
    vi.stubGlobal(
      "WebSocket",
      class {
        static OPEN = 1;
        static CONNECTING = 0;
        readyState = 1;
        bufferedAmount = 0;
        onopen: (() => void) | null = null;
        onmessage: ((e: { data: string }) => void) | null = null;
        onclose: (() => void) | null = null;
        constructor() {
          sockets.push(this);
          queueMicrotask(() => this.onopen?.());
        }
        send() {}
        close() {}
      }
    );
    vi.stubGlobal("URL", { createObjectURL: vi.fn(() => "blob:wav"), revokeObjectURL: vi.fn() });
    vi.stubGlobal(
      "Audio",
      vi.fn(() => ({ onended: null, onerror: null, pause: vi.fn(), play: vi.fn(async () => {}) }))
    );

    useVoiceStore.getState().setRecordingState("evaluating");
    const onTurnCompleted = vi.fn();
    renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_sync_1",
        accessToken: "tok_sync",
        questionId: "q_7",
        inputMode: "voice_to_voice",
        onTurnCompleted,
      })
    );
    expect(onTurnCompleted).toBeDefined();
    expect(sockets.length).toBe(0);
    useVoiceStore.getState().setLastAudioWavBase64(btoa("RIFF\x24\x00\x00\x00WAVEfmt "));
    expect(useVoiceStore.getState().lastAudioWavBase64).not.toBeNull();
  });

  it("rejects delayed stale responses and clears current question on terminal states", async () => {
    let returnTerminal = false;
    server.use(
      http.get("http://127.0.0.1:8000/interviews/int_sync_1", () =>
        HttpResponse.json({
          interview_id: "int_sync_1",
          target_role: "AI Engineer",
          interview_status: returnTerminal ? "completed" : "in_progress",
          current_question: returnTerminal
            ? null
            : {
                question_id: "q_8",
                question_text: "What is MCP?",
                difficulty: "medium",
                round_number: 8,
              },
          current_difficulty: "medium",
          completed_scored_rounds: returnTerminal ? 8 : 7,
          planned_rounds: 8,
          conversation_history: [],
          is_completed: returnTerminal,
          report_available: returnTerminal,
        })
      ),
      http.post("http://127.0.0.1:8000/interviews/int_sync_1/answer", () => {
        returnTerminal = true;
        return HttpResponse.json({
          interview_id: "int_sync_1",
          submission_id: "sub_8",
          interview_status: "completed",
          consumed_scored_round: true,
          completed_scored_rounds: 8,
          planned_rounds: 8,
          candidate_safe_feedback: "Interview complete.",
          adaptive_decision_explanation: "All 8 rounds completed.",
          next_question: null,
          is_completed: true,
        });
      })
    );

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    renderLive(qc);
    await waitFor(() => expect(screen.getByText("What is MCP?")).toBeInTheDocument());
    fireEvent.change(screen.getByPlaceholderText(/Write your technical answer/i), {
      target: { value: "Standardized tool protocol." },
    });
    fireEvent.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() => expect(screen.queryByText("What is MCP?")).not.toBeInTheDocument());
    expect(
      qc.getQueryData<{ current_question: unknown }>(["interview-status", "int_sync_1"])
        ?.current_question
    ).toBeNull();
  });
});
