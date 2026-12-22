import { fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { VoiceControlsPanel } from "@/features/voice/VoiceControlsPanel";
import { useLiveVoiceSession } from "@/features/voice/useLiveVoiceSession";
import { useVoiceStore } from "@/stores/voiceStore";

interface MockWs {
  sent: Array<string | ArrayBuffer>;
  readyState: number;
  bufferedAmount: number;
  onopen: (() => void) | null;
  onmessage: ((ev: { data: string }) => void) | null;
  onclose: ((ev: { code: number; reason: string }) => void) | null;
  send: (d: string | ArrayBuffer) => void;
  close: () => void;
}

function installRetryMocks() {
  const sockets: MockWs[] = [];
  let micStarts = 0;
  vi.stubGlobal(
    "WebSocket",
    class {
      static OPEN = 1;
      static CONNECTING = 0;
      sent: Array<string | ArrayBuffer> = [];
      readyState = 1;
      bufferedAmount = 0;
      onopen: (() => void) | null = null;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onclose: ((ev: { code: number; reason: string }) => void) | null = null;
      constructor() {
        sockets.push(this);
        queueMicrotask(() => this.onopen?.());
      }
      send(d: string | ArrayBuffer) {
        this.sent.push(d);
      }
      close() {
        this.readyState = 3;
        this.onclose?.({ code: 1000, reason: "closed" });
      }
    }
  );
  vi.stubGlobal("navigator", {
    mediaDevices: {
      getUserMedia: vi.fn(async () => {
        micStarts += 1;
        return { getTracks: () => [{ stop: vi.fn() }] };
      }),
    },
  });
  vi.stubGlobal(
    "AudioContext",
    vi.fn(() => ({
      sampleRate: 16000,
      audioWorklet: { addModule: vi.fn(async () => {}) },
      createMediaStreamSource: () => ({ connect: vi.fn(), disconnect: vi.fn() }),
      close: vi.fn(async () => {}),
    }))
  );
  vi.stubGlobal(
    "AudioWorkletNode",
    vi.fn(() => ({
      port: { onmessage: null, postMessage: vi.fn() },
      connect: vi.fn(),
      disconnect: vi.fn(),
    }))
  );
  return { sockets, getMicStarts: () => micStarts };
}

function sendJson(ws: MockWs, payload: Record<string, unknown>) {
  ws.onmessage?.({ data: JSON.stringify(payload) });
}

describe("Batch T — Idempotent evaluation retry on transient failure", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
    useVoiceStore.getState().setConnectionState("disconnected");
  });

  it("preserves confirmed transcript and submission ID on transient failure and retries idempotently", async () => {
    const { sockets, getMicStarts } = installRetryMocks();
    const onTurnCompleted = vi.fn();
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_retry_1",
        accessToken: "tok_r",
        questionId: "q_6",
        inputMode: "voice_to_text",
        onTurnCompleted,
      })
    );
    const startP = result.current.startRecording(true);
    await waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    sendJson(sockets[0], {
      type: "session_ready",
      interview_id: "int_retry_1",
      max_audio_seconds: 180,
      sample_rate: 16000,
      channels: 1,
      live_voice_enabled: true,
      cloud_processing_disclosure: "cloud",
    });
    await waitFor(() => expect(sockets[0].sent.length).toBe(2));
    sendJson(sockets[0], {
      type: "recording_ready",
      interview_id: "int_retry_1",
      recording_id: "rec_retry_1",
      question_id: "q_6",
      sample_rate: 16000,
      channels: 1,
    });
    await startP;
    expect(getMicStarts()).toBe(1);

    sendJson(sockets[0], {
      type: "transcript_confirmation_required",
      interview_id: "int_retry_1",
      recording_id: "rec_retry_1",
      transcript: "Conditional edges route state.",
      revision: 2,
    });
    render(
      <VoiceControlsPanel
        consentAccepted
        onStartRecording={vi.fn()}
        onFinishAnswer={vi.fn()}
        onCancelRecording={vi.fn()}
        onConfirmTranscript={(txt) => result.current.confirmTranscript(txt)}
        onRetryEvaluation={() => result.current.retryEvaluation()}
        onReplayAudio={vi.fn()}
      />
    );
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /Confirm & Submit/i })).toBeEnabled()
    );
    fireEvent.click(screen.getByRole("button", { name: /Confirm & Submit/i }));

    sendJson(sockets[0], {
      type: "error",
      error_code: "submission_failed",
      message:
        "The AI evaluation service is temporarily unavailable. Your answer has been preserved. Please retry evaluation.",
      recoverable: true,
      retryable_evaluation: true,
      submission_id: "vsub_retry_1",
      question_id: "q_6",
      recording_id: "rec_retry_1",
    });

    await waitFor(() =>
      expect(screen.getByRole("button", { name: /Retry Evaluation/i })).toBeEnabled()
    );
    fireEvent.click(screen.getByRole("button", { name: /Retry Evaluation/i }));
    result.current.retryEvaluation();

    const retries = sockets[0].sent.filter(
      (m) => typeof m === "string" && m.includes("retry_evaluation")
    );
    expect(retries.length).toBe(1);
    expect(JSON.parse(retries[0] as string)).toMatchObject({
      type: "retry_evaluation",
      submission_id: "vsub_retry_1",
      question_id: "q_6",
      recording_id: "rec_retry_1",
    });
    expect(getMicStarts()).toBe(1);

    sendJson(sockets[0], {
      type: "interview_response",
      interview_id: "int_retry_1",
      question_id: "q_7",
      submission_id: "vsub_retry_1",
      interview_status: "in_progress",
      candidate_safe_feedback: "Strong answer.",
      adaptive_decision_explanation: "Advancing.",
      next_question_text: "Next?",
      difficulty: "medium",
      round_number: 7,
      completed_scored_rounds: 6,
      planned_rounds: 8,
      is_completed: false,
    });
    expect(onTurnCompleted).toHaveBeenCalledTimes(1);
    expect(useVoiceStore.getState().pendingRetry).toBeNull();
  });
});
