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

function installDedupMocks() {
  const sockets: MockWs[] = [];
  const stopTrack = vi.fn();
  const closeCtx = vi.fn(async () => {});
  let onWorkletMsg: ((ev: MessageEvent) => void) | null = null;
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
      getUserMedia: vi.fn(async () => ({ getTracks: () => [{ stop: stopTrack }] })),
    },
  });
  vi.stubGlobal(
    "AudioContext",
    vi.fn(() => ({
      sampleRate: 16000,
      audioWorklet: { addModule: vi.fn(async () => {}) },
      createMediaStreamSource: () => ({ connect: vi.fn(), disconnect: vi.fn() }),
      close: closeCtx,
    }))
  );
  vi.stubGlobal(
    "AudioWorkletNode",
    vi.fn(() => ({
      port: {
        set onmessage(fn: ((ev: MessageEvent) => void) | null) {
          onWorkletMsg = fn;
        },
        postMessage: vi.fn((msg: { type?: string }) => {
          if (msg.type === "stop") {
            queueMicrotask(() => onWorkletMsg?.({ data: { type: "flushed" } } as MessageEvent));
          }
        }),
      },
      connect: vi.fn(),
      disconnect: vi.fn(),
    }))
  );
  return { sockets, stopTrack, closeCtx };
}

function sendJson(ws: MockWs, payload: Record<string, unknown>) {
  ws.onmessage?.({ data: JSON.stringify(payload) });
}

describe("Batch S — Transcript revision monotonicity and bounded UI container", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
    useVoiceStore.getState().setConnectionState("disconnected");
  });

  it("ignores stale revisions, renders bounded scrollable transcript, and evaluates once", async () => {
    const { sockets, stopTrack, closeCtx } = installDedupMocks();
    const onTurnCompleted = vi.fn();
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_dedup_1",
        accessToken: "tok_d",
        questionId: "q_6",
        inputMode: "voice_to_text",
        onTurnCompleted,
      })
    );
    const startP = result.current.startRecording(true);
    await waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    sendJson(sockets[0], {
      type: "session_ready",
      interview_id: "int_dedup_1",
      max_audio_seconds: 180,
      sample_rate: 16000,
      channels: 1,
      live_voice_enabled: true,
      cloud_processing_disclosure: "cloud",
    });
    await waitFor(() => expect(sockets[0].sent.length).toBe(2));
    sendJson(sockets[0], {
      type: "recording_ready",
      interview_id: "int_dedup_1",
      recording_id: "rec_d_1",
      question_id: "q_6",
      sample_rate: 16000,
      channels: 1,
    });
    await startP;

    render(
      <VoiceControlsPanel
        consentAccepted
        onStartRecording={vi.fn()}
        onFinishAnswer={() => void result.current.manualComplete()}
        onCancelRecording={vi.fn()}
        onConfirmTranscript={(txt) => result.current.confirmTranscript(txt)}
        onReplayAudio={vi.fn()}
      />
    );
    sendJson(sockets[0], {
      type: "partial_transcript",
      transcript: "Conditional edges route state",
      revision: 3,
      is_final: false,
    });
    sendJson(sockets[0], {
      type: "partial_transcript",
      transcript: "Stale older snapshot",
      revision: 2,
      is_final: false,
    });
    await waitFor(() =>
      expect(screen.getByText("Conditional edges route state")).toBeInTheDocument()
    );
    expect(screen.queryByText("Stale older snapshot")).not.toBeInTheDocument();
    expect(screen.getByText("Conditional edges route state").parentElement?.className).toContain(
      "overflow-y-auto"
    );

    await result.current.manualComplete();
    expect(stopTrack).toHaveBeenCalled();
    expect(closeCtx).toHaveBeenCalled();
    sendJson(sockets[0], {
      type: "transcript_confirmation_required",
      interview_id: "int_dedup_1",
      recording_id: "rec_d_1",
      transcript: "Conditional edges route state",
      revision: 3,
    });
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /Confirm & Submit/i })).toBeEnabled()
    );
    fireEvent.click(screen.getByRole("button", { name: /Confirm & Submit/i }));
    fireEvent.click(screen.getByRole("button", { name: /Confirm & Submit/i }));
    const confirms = sockets[0].sent.filter(
      (m) => typeof m === "string" && m.includes("confirm_transcript")
    );
    expect(confirms.length).toBe(1);
  });
});
