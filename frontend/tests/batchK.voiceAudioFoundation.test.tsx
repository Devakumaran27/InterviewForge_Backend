import { beforeEach, describe, expect, it, vi } from "vitest";
import { AUDIO_CONTRACT } from "@/services/audio/audioContracts";
import { AudioCaptureError, BrowserAudioCapture } from "@/services/audio/browserAudioCapture";
import {
  AudioBufferOverflowError,
  BoundedAudioFrameQueue,
  StreamingPcm16Resampler,
  encodePcm16LittleEndian,
} from "@/services/audio/pcmResampler";
import { canTransitionVoiceState, useVoiceStore } from "@/stores/voiceStore";

function installMockAudioGlobals(opts?: { getUserMediaError?: Error }) {
  const stopTrack = vi.fn();
  const closeCtx = vi.fn().mockResolvedValue(undefined);
  const postMessage = vi.fn();
  const disconnect = vi.fn();
  const connect = vi.fn();
  const addModule = vi.fn().mockResolvedValue(undefined);
  let onMessageHandler: ((ev: MessageEvent) => void) | null = null;

  const mockStream = { getTracks: () => [{ stop: stopTrack }] };
  const getUserMedia = opts?.getUserMediaError
    ? vi.fn().mockRejectedValue(opts.getUserMediaError)
    : vi.fn().mockResolvedValue(mockStream);

  Object.defineProperty(globalThis.navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia },
  });

  class MockAudioContext {
    sampleRate = 48000;
    audioWorklet = { addModule };
    createMediaStreamSource = () => ({ connect, disconnect });
    close = closeCtx;
  }
  class MockAudioWorkletNode {
    port = {
      postMessage,
      set onmessage(fn: ((ev: MessageEvent) => void) | null) {
        onMessageHandler = fn;
      },
      get onmessage() {
        return onMessageHandler;
      },
    };
    disconnect = disconnect;
  }
  vi.stubGlobal("AudioContext", MockAudioContext);
  vi.stubGlobal("AudioWorkletNode", MockAudioWorkletNode);
  return {
    stopTrack,
    closeCtx,
    postMessage,
    addModule,
    getUserMedia,
    emit: (d: unknown) => onMessageHandler?.({ data: d } as MessageEvent),
  };
}

describe("Batch K — Browser audio foundation & voice lifecycle", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
  });

  it("initializes microphone with consent and converts 48kHz Float32 frames to 16kHz little-endian PCM16", async () => {
    const mocks = installMockAudioGlobals();
    const resampler = new StreamingPcm16Resampler(48000, AUDIO_CONTRACT.sampleRateHz);
    const frameA = new Float32Array(480).fill(0.5);
    const frameB = new Float32Array(480).fill(-0.5);
    const pcmA = resampler.process(frameA);
    const pcmB = resampler.process(frameB);
    expect(pcmA.length).toBe(160);
    expect(pcmB.length).toBe(160);
    const leBytes = encodePcm16LittleEndian(pcmA);
    expect(new DataView(leBytes).getInt16(0, true)).toBe(pcmA[0]);

    const captured: Array<{ len: number; seq: number }> = [];
    const capture = new BrowserAudioCapture({ consentAccepted: true });
    await capture.startCapture((pcm, seq) => captured.push({ len: pcm.length, seq }));
    expect(mocks.addModule).toHaveBeenCalledWith("/audio-worklets/pcm16-capture-processor.js");
    mocks.emit({ type: "pcm16", buffer: pcmA.buffer, rms: 0.4 });
    mocks.emit({ type: "pcm16", buffer: pcmB.buffer, rms: 0.4 });
    expect(captured).toEqual([
      { len: 160, seq: 0 },
      { len: 160, seq: 1 },
    ]);
    await capture.stopCapture();
  });

  it("fails safely on missing consent, permission denial, unavailable device, or buffer overflow", async () => {
    const noConsent = new BrowserAudioCapture({ consentAccepted: false });
    await expect(noConsent.startCapture(vi.fn())).rejects.toMatchObject({
      code: "consent_required",
    });

    installMockAudioGlobals({
      getUserMediaError: Object.assign(new Error("denied"), { name: "NotAllowedError" }),
    });
    const denied = new BrowserAudioCapture({ consentAccepted: true });
    await expect(denied.startCapture(vi.fn())).rejects.toBeInstanceOf(AudioCaptureError);

    installMockAudioGlobals({
      getUserMediaError: Object.assign(new Error("missing"), { name: "NotFoundError" }),
    });
    const missing = new BrowserAudioCapture({ consentAccepted: true });
    await expect(missing.startCapture(vi.fn())).rejects.toMatchObject({
      code: "device_unavailable",
    });

    const queue = new BoundedAudioFrameQueue(2, 65536);
    queue.enqueue(new Int16Array(16));
    queue.enqueue(new Int16Array(16));
    expect(() => queue.enqueue(new Int16Array(16))).toThrow(AudioBufferOverflowError);
  });

  it("releases microphone tracks, AudioContext, and buffers on cancellation and guards voice transitions", async () => {
    const mocks = installMockAudioGlobals();
    const capture = new BrowserAudioCapture({ consentAccepted: true });
    await capture.startCapture(vi.fn());
    await capture.stopCapture();
    expect(mocks.stopTrack).toHaveBeenCalledTimes(1);
    expect(mocks.closeCtx).toHaveBeenCalledTimes(1);
    expect(mocks.postMessage).toHaveBeenCalledWith({ type: "stop" });
    expect(capture.getInputLevel()).toBe(0);

    const store = useVoiceStore.getState();
    expect(store.setRecordingState("requesting_permission")).toBe(true);
    expect(store.setRecordingState("recording")).toBe(true);
    expect(store.setRecordingState("draining")).toBe(true);
    expect(store.setRecordingState("finalizing")).toBe(true);
    expect(store.setRecordingState("awaiting_confirmation")).toBe(true);
    expect(store.setRecordingState("evaluating")).toBe(true);
    expect(store.setRecordingState("playing_audio")).toBe(true);
    expect(store.setRecordingState("completed")).toBe(true);
    expect(canTransitionVoiceState("completed", "completed")).toBe(false);
    expect(store.setRecordingState("evaluating")).toBe(false);
  });
});
