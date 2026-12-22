import { renderHook } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useLiveVoiceSession } from "@/features/voice/useLiveVoiceSession";
import { server } from "@/mocks/server";
import { StreamingPcm16Resampler } from "@/services/audio/pcmResampler";
import { LiveVoiceTransport, parseServerVoiceEvent } from "@/services/websocket/liveVoiceTransport";
import { useVoiceStore } from "@/stores/voiceStore";

interface MockWsInstance {
  url: string;
  readyState: number;
  bufferedAmount: number;
  sent: Array<string | ArrayBuffer>;
  onopen: (() => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  onerror: (() => void) | null;
  onclose: ((ev: { code: number; reason: string }) => void) | null;
  close: (code?: number, reason?: string) => void;
}

function installMockWebSocketAndAudio() {
  const sockets: MockWsInstance[] = [];
  const stopTrack = vi.fn();
  const closeCtx = vi.fn().mockResolvedValue(undefined);
  let onWorkletMsg: ((ev: MessageEvent) => void) | null = null;

  class MockWebSocket {
    static OPEN = 1;
    static CONNECTING = 0;
    url: string;
    readyState = 1;
    bufferedAmount = 0;
    binaryType = "blob";
    sent: Array<string | ArrayBuffer> = [];
    onopen: (() => void) | null = null;
    onmessage: ((ev: { data: unknown }) => void) | null = null;
    onerror: (() => void) | null = null;
    onclose: ((ev: { code: number; reason: string }) => void) | null = null;
    constructor(url: string) {
      this.url = url;
      sockets.push(this);
      queueMicrotask(() => this.onopen?.());
    }
    send(data: string | ArrayBuffer) {
      this.sent.push(data);
    }
    close(code = 1000, reason = "") {
      this.readyState = 3;
      this.onclose?.({ code, reason });
    }
  }
  Object.defineProperty(globalThis.navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop: stopTrack }] }) },
  });
  vi.stubGlobal("WebSocket", MockWebSocket);
  vi.stubGlobal(
    "AudioContext",
    class {
      sampleRate = 44100;
      audioWorklet = { addModule: vi.fn().mockResolvedValue(undefined) };
      createMediaStreamSource = () => ({ connect: vi.fn(), disconnect: vi.fn() });
      close = closeCtx;
    }
  );
  vi.stubGlobal(
    "AudioWorkletNode",
    class {
      port = {
        postMessage: vi.fn(),
        set onmessage(fn: ((ev: MessageEvent) => void) | null) {
          onWorkletMsg = fn;
        },
        get onmessage() {
          return onWorkletMsg;
        },
      };
      disconnect = vi.fn();
    }
  );
  return {
    sockets,
    stopTrack,
    closeCtx,
    emitAudio: (pcm: Int16Array) =>
      onWorkletMsg?.({ data: { type: "pcm16", buffer: pcm.buffer, rms: 0.3 } } as MessageEvent),
  };
}

describe("Batch L — Live WebSocket transport & voice session integration", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
    useVoiceStore.getState().setConnectionState("disconnected");
  });

  it("authenticates WebSocket via first-frame auth, streams ordered PCM16, and receives partial transcripts", async () => {
    const { sockets, emitAudio } = installMockWebSocketAndAudio();
    const resampler44k = new StreamingPcm16Resampler(44100, 16000);
    expect(resampler44k.process(new Float32Array(441)).length).toBe(160);

    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_ws_01",
        accessToken: "secret-token-value",
        questionId: "q_1",
        inputMode: "voice_to_text",
      })
    );
    const startPromise = result.current.startRecording(true);
    await vi.waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    expect(sockets[0].url).toBe("ws://127.0.0.1:8000/interviews/int_ws_01/voice");
    expect(sockets[0].url).not.toContain("secret-token-value");
    expect(JSON.parse(sockets[0].sent[0] as string)).toEqual({
      type: "auth",
      token: "secret-token-value",
    });

    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "session_ready",
        interview_id: "int_ws_01",
        max_audio_seconds: 180,
        sample_rate: 16000,
        channels: 1,
        live_voice_enabled: true,
        cloud_processing_disclosure: "cloud",
      }),
    });
    await vi.waitFor(() => expect(sockets[0].sent.length).toBe(2));
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "recording_ready",
        interview_id: "int_ws_01",
        recording_id: "rec_1",
        question_id: "q_1",
        sample_rate: 16000,
        channels: 1,
      }),
    });
    await startPromise;
    expect(JSON.parse(sockets[0].sent[1] as string)).toMatchObject({
      type: "start_recording",
      question_id: "q_1",
      consent_accepted: true,
    });

    emitAudio(new Int16Array(160).fill(500));
    expect(sockets[0].sent[2]).toBeInstanceOf(ArrayBuffer);
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "partial_transcript",
        transcript: "Python dicts",
        revision: 1,
        is_final: false,
      }),
    });
    expect(useVoiceStore.getState().partialTranscript).toBe("Python dicts");
  });

  it("handles auth failure, malformed server events, and backpressure safely with full cleanup", async () => {
    const { sockets, stopTrack, closeCtx, emitAudio } = installMockWebSocketAndAudio();
    const transport = new LiveVoiceTransport();
    const authPromise = transport.connectAndAuthenticate("int_ws_02", "bad-tok", vi.fn());
    await vi.waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    sockets[0].close(4401, "unauthorized");
    await expect(authPromise).rejects.toMatchObject({ code: "auth_failed" });
    expect(parseServerVoiceEvent("{bad-json")).toBeNull();

    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_ws_02",
        accessToken: "tok",
        questionId: "q_1",
        inputMode: "voice_to_text",
      })
    );
    const startP = result.current.startRecording(true);
    await vi.waitFor(() => expect(sockets[1]?.sent.length).toBe(1));
    sockets[1].onmessage?.({
      data: JSON.stringify({
        type: "session_ready",
        interview_id: "int_ws_02",
        max_audio_seconds: 180,
        sample_rate: 16000,
        channels: 1,
        live_voice_enabled: true,
        cloud_processing_disclosure: "cloud",
      }),
    });
    await vi.waitFor(() => expect(sockets[1].sent.length).toBe(2));
    sockets[1].onmessage?.({
      data: JSON.stringify({
        type: "recording_ready",
        interview_id: "int_ws_02",
        recording_id: "rec_2",
        question_id: "q_1",
        sample_rate: 16000,
        channels: 1,
      }),
    });
    await startP;
    sockets[1].bufferedAmount = 300_000;
    for (let i = 0; i < 33; i += 1) {
      emitAudio(new Int16Array(160));
    }
    expect(useVoiceStore.getState().recordingState).toBe("failed");
    expect(stopTrack).toHaveBeenCalled();
    expect(closeCtx).toHaveBeenCalled();
  });

  it("drains on manual_complete, binds confirm_transcript revision, prevents duplicates, and reconciles uncertain disconnect", async () => {
    const { sockets } = installMockWebSocketAndAudio();
    const onReconciled = vi.fn();
    let statusCalled = false;
    server.use(
      http.get("http://127.0.0.1:8000/interviews/int_ws_03", () => {
        statusCalled = true;
        return HttpResponse.json({
          interview_id: "int_ws_03",
          target_role: "Python Engineer",
          interview_status: "in_progress",
          current_question: null,
          current_difficulty: "easy",
          completed_scored_rounds: 1,
          planned_rounds: 8,
          conversation_history: [],
          is_completed: false,
          report_available: false,
        });
      })
    );

    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_ws_03",
        accessToken: "tok",
        questionId: "q_1",
        inputMode: "voice_to_text",
        onReconciled,
      })
    );
    const startP = result.current.startRecording(true);
    await vi.waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "session_ready",
        interview_id: "int_ws_03",
        max_audio_seconds: 180,
        sample_rate: 16000,
        channels: 1,
        live_voice_enabled: true,
        cloud_processing_disclosure: "cloud",
      }),
    });
    await vi.waitFor(() => expect(sockets[0].sent.length).toBe(2));
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "recording_ready",
        interview_id: "int_ws_03",
        recording_id: "rec_1",
        question_id: "q_1",
        sample_rate: 16000,
        channels: 1,
      }),
    });
    await startP;
    await result.current.manualComplete();
    await result.current.manualComplete();
    expect(
      sockets[0].sent.filter((m) => typeof m === "string" && m.includes("manual_complete")).length
    ).toBe(1);

    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "transcript_confirmation_required",
        interview_id: "int_ws_03",
        recording_id: "rec_1",
        transcript: "Draft text",
        revision: 4,
      }),
    });
    result.current.confirmTranscript("Edited text");
    result.current.confirmTranscript("Duplicate");
    const confirms = sockets[0].sent.filter(
      (m) => typeof m === "string" && m.includes("confirm_transcript")
    );
    expect(confirms.length).toBe(1);
    expect(JSON.parse(confirms[0] as string)).toMatchObject({
      recording_id: "rec_1",
      revision: 4,
      transcript: "Edited text",
    });

    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "submission_started",
        recording_id: "rec_1",
        question_id: "q_1",
        submission_id: "sub_1",
      }),
    });
    sockets[0].close(1006, "network_drop");
    await vi.waitFor(() => expect(statusCalled).toBe(true));
    expect(onReconciled).toHaveBeenCalledTimes(1);
  });
});
