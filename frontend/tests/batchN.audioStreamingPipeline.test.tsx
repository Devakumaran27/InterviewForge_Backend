import { renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useLiveVoiceSession } from "@/features/voice/useLiveVoiceSession";
import { BrowserAudioCapture } from "@/services/audio/browserAudioCapture";
import { useVoiceStore } from "@/stores/voiceStore";

function installPipelineMocks(opts?: { autoFlushAck?: boolean }) {
  const sockets: Array<{
    bufferedAmount: number;
    sent: Array<string | ArrayBuffer>;
    onmessage: ((ev: { data: string }) => void) | null;
    close: (c?: number, r?: string) => void;
  }> = [];
  const stopTrack = vi.fn();
  const closeCtx = vi.fn().mockResolvedValue(undefined);
  let onWorkletMsg: ((ev: MessageEvent) => void) | null = null;
  const postMessage = vi.fn((msg: { type?: string }) => {
    if (msg.type === "stop" && opts?.autoFlushAck !== false) {
      queueMicrotask(() => {
        onWorkletMsg?.({
          data: { type: "pcm16", buffer: new Int16Array(400).buffer, rms: 0.2 },
        } as MessageEvent);
        onWorkletMsg?.({ data: { type: "flushed" } } as MessageEvent);
      });
    }
  });

  vi.stubGlobal(
    "WebSocket",
    class {
      static OPEN = 1;
      static CONNECTING = 0;
      readyState = 1;
      bufferedAmount = 0;
      binaryType = "blob";
      sent: Array<string | ArrayBuffer> = [];
      onopen: (() => void) | null = null;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: ((ev: { code: number; reason: string }) => void) | null = null;
      constructor() {
        sockets.push(this);
        queueMicrotask(() => this.onopen?.());
      }
      send(d: string | ArrayBuffer) {
        this.sent.push(d);
      }
      close(code = 1000, reason = "") {
        this.readyState = 3;
        this.onclose?.({ code, reason });
      }
    }
  );
  Object.defineProperty(globalThis.navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop: stopTrack }] }) },
  });
  vi.stubGlobal(
    "AudioContext",
    class {
      sampleRate = 48000;
      audioWorklet = { addModule: vi.fn().mockResolvedValue(undefined) };
      createMediaStreamSource = () => ({ connect: vi.fn(), disconnect: vi.fn() });
      close = closeCtx;
    }
  );
  vi.stubGlobal(
    "AudioWorkletNode",
    class {
      port = {
        postMessage,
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
  const emitFrame = (samples = 1600) =>
    onWorkletMsg?.({
      data: { type: "pcm16", buffer: new Int16Array(samples).buffer, rms: 0.35 },
    } as MessageEvent);
  return { sockets, stopTrack, closeCtx, postMessage, emitFrame };
}

describe("Batch N — Bounded producer-consumer audio streaming pipeline", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
    useVoiceStore.getState().setConnectionState("disconnected");
  });

  it("streams 60+ seconds of continuous PCM16 frames with zero queue accumulation under normal consumption", async () => {
    const { emitFrame } = installPipelineMocks();
    const receivedSeqs: number[] = [];
    const onOverflow = vi.fn();
    const capture = new BrowserAudioCapture({
      consentAccepted: true,
      canSend: () => true,
      onOverflow,
    });
    await capture.startCapture((_pcm, seq) => receivedSeqs.push(seq));

    for (let i = 0; i < 600; i += 1) {
      emitFrame(1600); // 600 * 100ms = 60 seconds
    }
    expect(receivedSeqs.length).toBe(600);
    expect(receivedSeqs[0]).toBe(0);
    expect(receivedSeqs[599]).toBe(599);
    expect(capture.getQueuedCount()).toBe(0);
    expect(onOverflow).not.toHaveBeenCalled();
    await capture.stopCapture();
  });

  it("buffers frames during WebSocket congestion, fails safely on overflow, and releases all resources", async () => {
    const { stopTrack, closeCtx, emitFrame } = installPipelineMocks();
    let congested = true;
    const onOverflow = vi.fn();
    const handedOff: number[] = [];
    const capture = new BrowserAudioCapture({
      consentAccepted: true,
      maxQueueItems: 32,
      canSend: () => !congested,
      onOverflow,
    });
    await capture.startCapture((_pcm, seq) => handedOff.push(seq));

    for (let i = 0; i < 32; i += 1) emitFrame(1600);
    expect(capture.getQueuedCount()).toBe(32);
    expect(handedOff.length).toBe(0);

    emitFrame(1600); // 33rd frame overflows bounded queue
    expect(onOverflow).toHaveBeenCalledTimes(1);
    expect(onOverflow.mock.calls[0][0].code).toBe("buffer_overflow");
    expect(stopTrack).toHaveBeenCalled();
    expect(closeCtx).toHaveBeenCalled();
    congested = false;
  });

  it("flushes final worklet frame with explicit ack, drains in order, and sends manual_complete once", async () => {
    const { sockets, emitFrame } = installPipelineMocks({ autoFlushAck: true });
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_pipe_01",
        accessToken: "tok_p",
        questionId: "q_1",
        inputMode: "voice_to_text",
      })
    );
    const startP = result.current.startRecording(true);
    await waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "session_ready",
        interview_id: "int_pipe_01",
        max_audio_seconds: 180,
        sample_rate: 16000,
        channels: 1,
        live_voice_enabled: true,
        cloud_processing_disclosure: "cloud",
      }),
    });
    await waitFor(() => expect(sockets[0].sent.length).toBe(2));
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "recording_ready",
        interview_id: "int_pipe_01",
        recording_id: "rec_1",
        question_id: "q_1",
        sample_rate: 16000,
        channels: 1,
      }),
    });
    await startP;
    emitFrame(1600);
    await result.current.manualComplete();
    await result.current.manualComplete();

    const binaries = sockets[0].sent.filter((m) => m instanceof ArrayBuffer);
    const manuals = sockets[0].sent.filter(
      (m) => typeof m === "string" && m.includes("manual_complete")
    );
    expect(binaries.length).toBe(2); // 1 normal frame + 1 final flushed frame
    expect(manuals.length).toBe(1);
  });
});
