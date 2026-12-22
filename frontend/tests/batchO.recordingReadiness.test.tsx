import { renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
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

function installReadinessMocks() {
  const sockets: MockWs[] = [];
  let audioStarted = 0;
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
      getUserMedia: vi.fn(async () => {
        audioStarted += 1;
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
      port: {
        set onmessage(fn: ((ev: MessageEvent) => void) | null) {
          onWorkletMsg = fn;
        },
        postMessage: vi.fn(),
      },
      connect: vi.fn(),
      disconnect: vi.fn(),
    }))
  );
  const emitFrame = () =>
    onWorkletMsg?.({
      data: { type: "pcm16", buffer: new Int16Array(1600).buffer, rms: 0.4 },
    } as MessageEvent);
  return { sockets, getAudioStarted: () => audioStarted, emitFrame };
}

function sendJson(ws: MockWs, payload: Record<string, unknown>) {
  ws.onmessage?.({ data: JSON.stringify(payload) });
}

describe("Batch O — Recording readiness and provider init recovery", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
    useVoiceStore.getState().setConnectionState("disconnected");
  });

  it("holds mic capture until recording_ready arrives after session_ready, then streams PCM16", async () => {
    const { sockets, getAudioStarted, emitFrame } = installReadinessMocks();
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_ready_01",
        accessToken: "tok_r",
        questionId: "q_1",
        inputMode: "voice_to_text",
      })
    );
    const startP = result.current.startRecording(true);
    await waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    sendJson(sockets[0], {
      type: "session_ready",
      interview_id: "int_ready_01",
      max_audio_seconds: 180,
      sample_rate: 16000,
      channels: 1,
      live_voice_enabled: true,
      cloud_processing_disclosure: "cloud",
    });
    await waitFor(() => expect(sockets[0].sent.length).toBe(2));
    await new Promise((r) => setTimeout(r, 180));
    expect(getAudioStarted()).toBe(0);
    expect(sockets[0].sent.some((m) => m instanceof ArrayBuffer)).toBe(false);

    sendJson(sockets[0], {
      type: "recording_ready",
      interview_id: "int_ready_01",
      recording_id: "rec_1",
      question_id: "q_1",
      sample_rate: 16000,
      channels: 1,
    });
    await startP;
    expect(getAudioStarted()).toBe(1);
    emitFrame();
    expect(sockets[0].sent.filter((m) => m instanceof ArrayBuffer).length).toBe(1);
  });

  it("cleans up transport with zero audio streamed when provider init fails", async () => {
    const { sockets, getAudioStarted } = installReadinessMocks();
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_fail_01",
        accessToken: "tok_f",
        questionId: "q_1",
        inputMode: "voice_to_text",
      })
    );
    const startP = result.current.startRecording(true);
    await waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    sendJson(sockets[0], {
      type: "session_ready",
      interview_id: "int_fail_01",
      max_audio_seconds: 180,
      sample_rate: 16000,
      channels: 1,
      live_voice_enabled: true,
      cloud_processing_disclosure: "cloud",
    });
    await waitFor(() => expect(sockets[0].sent.length).toBe(2));
    sendJson(sockets[0], {
      type: "error",
      message: "Speech provider failed to initialize.",
      error_code: "provider_init_failed",
      recoverable: true,
    });
    await startP;
    expect(useVoiceStore.getState().recordingState).toBe("failed");
    expect(useVoiceStore.getState().errorMessage).toContain("Speech provider failed");
    expect(getAudioStarted()).toBe(0);
    expect(sockets[0].readyState).toBe(3);
  });

  it("recovers from failed recording and stale closed transport on retry without duplicate submissions", async () => {
    const { sockets, emitFrame } = installReadinessMocks();
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_rec_01",
        accessToken: "tok_rec",
        questionId: "q_1",
        inputMode: "voice_to_text",
      })
    );
    const firstP = result.current.startRecording(true);
    await waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    sockets[0].close();
    await firstP;
    expect(useVoiceStore.getState().recordingState).toBe("failed");

    const retryP = result.current.startRecording(true);
    await waitFor(() => expect(sockets[1]?.sent.length).toBe(1));
    sendJson(sockets[1], {
      type: "session_ready",
      interview_id: "int_rec_01",
      max_audio_seconds: 180,
      sample_rate: 16000,
      channels: 1,
      live_voice_enabled: true,
      cloud_processing_disclosure: "cloud",
    });
    await waitFor(() => expect(sockets[1].sent.length).toBe(2));
    sendJson(sockets[1], {
      type: "recording_ready",
      interview_id: "int_rec_01",
      recording_id: "rec_2",
      question_id: "q_1",
      sample_rate: 16000,
      channels: 1,
    });
    await retryP;
    emitFrame();
    expect(useVoiceStore.getState().recordingState).toBe("recording");
    expect(useVoiceStore.getState().errorMessage).toBeNull();
    expect(sockets[1].sent.filter((m) => m instanceof ArrayBuffer).length).toBe(1);
    expect(sockets[0].sent.length).toBe(1);
  });
});
