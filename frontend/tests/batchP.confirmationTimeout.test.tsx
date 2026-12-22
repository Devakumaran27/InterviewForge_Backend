import { act, fireEvent, render, renderHook, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { VoiceControlsPanel } from "@/features/voice/VoiceControlsPanel";
import { VOICE_PHASE_TIMEOUTS_MS, useLiveVoiceSession } from "@/features/voice/useLiveVoiceSession";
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

function installConfirmMocks() {
  const sockets: MockWs[] = [];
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
      getUserMedia: vi.fn(async () => ({ getTracks: () => [{ stop: vi.fn() }] })),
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
  return { sockets };
}

function sendJson(ws: MockWs, payload: Record<string, unknown>) {
  ws.onmessage?.({ data: JSON.stringify(payload) });
}

async function enterAwaitingConfirmation(
  sockets: MockWs[],
  session: ReturnType<typeof useLiveVoiceSession>
) {
  const startP = session.startRecording(true);
  await act(async () => {
    await vi.advanceTimersByTimeAsync(10);
  });
  sendJson(sockets[0], {
    type: "session_ready",
    interview_id: "int_conf_01",
    max_audio_seconds: 180,
    sample_rate: 16000,
    channels: 1,
    live_voice_enabled: true,
    cloud_processing_disclosure: "cloud",
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(10);
  });
  sendJson(sockets[0], {
    type: "recording_ready",
    interview_id: "int_conf_01",
    recording_id: "rec_conf_1",
    question_id: "q_1",
    sample_rate: 16000,
    channels: 1,
  });
  await startP;
  sendJson(sockets[0], {
    type: "transcript_confirmation_required",
    interview_id: "int_conf_01",
    recording_id: "rec_conf_1",
    transcript: "Initial transcript",
    revision: 3,
  });
}

describe("Batch P — Transcript confirmation 300s timeout and expiration safety", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
    useVoiceStore.getState().setConnectionState("disconnected");
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("allows confirmation within the extended 300-second window and displays live countdown", async () => {
    expect(VOICE_PHASE_TIMEOUTS_MS.humanConfirmation).toBe(300_000);
    const { sockets } = installConfirmMocks();
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_conf_01",
        accessToken: "tok_c",
        questionId: "q_1",
        inputMode: "voice_to_text",
      })
    );
    await enterAwaitingConfirmation(sockets, result.current);
    render(
      <VoiceControlsPanel
        consentAccepted
        onStartRecording={vi.fn()}
        onFinishAnswer={vi.fn()}
        onCancelRecording={vi.fn()}
        onConfirmTranscript={(txt) => result.current.confirmTranscript(txt)}
        onReplayAudio={vi.fn()}
      />
    );
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200_000);
    });
    expect(useVoiceStore.getState().recordingState).toBe("awaiting_confirmation");
    expect(screen.getByText("1:40 remaining")).toBeInTheDocument();
    const confirmBtn = screen.getByRole("button", { name: /Confirm & Submit/i });
    expect(confirmBtn).toBeEnabled();
    fireEvent.change(screen.getByDisplayValue("Initial transcript"), {
      target: { value: "Edited after 200s" },
    });
    fireEvent.click(confirmBtn);
    const confirms = sockets[0].sent.filter(
      (m) => typeof m === "string" && m.includes("confirm_transcript")
    );
    expect(confirms.length).toBe(1);
    expect(JSON.parse(confirms[0] as string)).toMatchObject({
      recording_id: "rec_conf_1",
      revision: 3,
      transcript: "Edited after 200s",
    });
  });

  it("disables Confirm & Submit after 300s expiration and blocks late evaluation", async () => {
    const { sockets } = installConfirmMocks();
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_conf_01",
        accessToken: "tok_c",
        questionId: "q_1",
        inputMode: "voice_to_text",
      })
    );
    await enterAwaitingConfirmation(sockets, result.current);
    render(
      <VoiceControlsPanel
        consentAccepted
        onStartRecording={vi.fn()}
        onFinishAnswer={vi.fn()}
        onCancelRecording={vi.fn()}
        onConfirmTranscript={(txt) => result.current.confirmTranscript(txt)}
        onReplayAudio={vi.fn()}
      />
    );
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300_000);
    });
    expect(useVoiceStore.getState().recordingState).toBe("failed");
    expect(useVoiceStore.getState().errorMessage).toBe("Transcript confirmation timed out.");
    expect(screen.getByRole("button", { name: /Confirm & Submit/i })).toBeDisabled();
    result.current.confirmTranscript("Late attempt");
    const confirms = sockets[0].sent.filter(
      (m) => typeof m === "string" && m.includes("confirm_transcript")
    );
    expect(confirms.length).toBe(0);
  });

  it("prevents duplicate or stale confirmations without duplicate submissions", async () => {
    const { sockets } = installConfirmMocks();
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_conf_01",
        accessToken: "tok_c",
        questionId: "q_1",
        inputMode: "voice_to_text",
      })
    );
    await enterAwaitingConfirmation(sockets, result.current);
    result.current.confirmTranscript("Confirmed once");
    result.current.confirmTranscript("Confirmed twice");
    const confirms = sockets[0].sent.filter(
      (m) => typeof m === "string" && m.includes("confirm_transcript")
    );
    expect(confirms.length).toBe(1);
    expect(useVoiceStore.getState().recordingState).toBe("evaluating");
  });
});
