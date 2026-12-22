import { AUDIO_CONTRACT, type AudioCaptureController } from "@/services/audio/audioContracts";
import { AudioBufferOverflowError, BoundedAudioFrameQueue } from "@/services/audio/pcmResampler";

export type AudioCaptureErrorCode =
  | "consent_required"
  | "permission_denied"
  | "device_unavailable"
  | "worklet_unavailable"
  | "buffer_overflow"
  | "transport_error";

export class AudioCaptureError extends Error {
  readonly code: AudioCaptureErrorCode;

  constructor(code: AudioCaptureErrorCode, message: string) {
    super(message);
    this.name = "AudioCaptureError";
    this.code = code;
  }
}

export interface BrowserAudioCaptureOptions {
  consentAccepted: boolean;
  workletUrl?: string;
  canSend?: () => boolean;
  onOverflow?: (err: AudioCaptureError) => void;
  onTransportError?: (err: AudioCaptureError) => void;
  maxQueueItems?: number;
}

export class BrowserAudioCapture implements AudioCaptureController {
  private readonly options: BrowserAudioCaptureOptions;
  private readonly queue: BoundedAudioFrameQueue;
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private onPcmFrameCb: ((pcm16: Int16Array, sequence: number) => void) | null = null;
  private flushResolve: (() => void) | null = null;
  private drainTimer: ReturnType<typeof setInterval> | null = null;
  private sequence = 0;
  private inputLevel = 0;
  private active = false;
  private cancelled = false;

  constructor(options: BrowserAudioCaptureOptions) {
    this.options = options;
    this.queue = new BoundedAudioFrameQueue(
      options.maxQueueItems ?? AUDIO_CONTRACT.maxQueueItems,
      AUDIO_CONTRACT.maxFrameBytes
    );
  }

  async startCapture(onPcmFrame: (pcm16: Int16Array, sequence: number) => void): Promise<void> {
    if (!this.options.consentAccepted) {
      throw new AudioCaptureError("consent_required", "Explicit microphone consent is required.");
    }
    const media = typeof navigator !== "undefined" ? navigator.mediaDevices : undefined;
    if (!media || typeof media.getUserMedia !== "function") {
      throw new AudioCaptureError("device_unavailable", "Browser microphone API is unavailable.");
    }
    this.cancelled = false;
    this.onPcmFrameCb = onPcmFrame;
    try {
      this.stream = await media.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
    } catch (err) {
      throw _mapMediaError(err);
    }
    if (this.cancelled) {
      await this.stopCapture();
      throw new AudioCaptureError("device_unavailable", "Microphone initialization was cancelled.");
    }
    await this._initWorkletGraph();
  }

  private async _initWorkletGraph(): Promise<void> {
    const Ctx = typeof AudioContext !== "undefined" ? AudioContext : undefined;
    if (!Ctx || !this.stream) {
      await this.stopCapture();
      throw new AudioCaptureError("worklet_unavailable", "AudioContext is unavailable.");
    }
    const ctx = new Ctx();
    this.audioCtx = ctx;
    if (!ctx.audioWorklet || typeof ctx.audioWorklet.addModule !== "function") {
      await this.stopCapture();
      throw new AudioCaptureError("worklet_unavailable", "AudioWorklet is unavailable.");
    }
    await ctx.audioWorklet.addModule(
      this.options.workletUrl ?? "/audio-worklets/pcm16-capture-processor.js"
    );
    const source = ctx.createMediaStreamSource(this.stream);
    const node = new AudioWorkletNode(ctx, "pcm16-capture-processor");
    this.sourceNode = source;
    this.workletNode = node;
    this.active = true;
    node.port.onmessage = (
      event: MessageEvent<{ type?: string; buffer?: ArrayBuffer; rms?: number }>
    ) => {
      if (event.data?.type === "flushed") {
        this.flushResolve?.();
        this.flushResolve = null;
        return;
      }
      if (!this.active || event.data?.type !== "pcm16" || !event.data.buffer) return;
      this._enqueueWorkletFrame(new Int16Array(event.data.buffer), event.data.rms ?? 0);
    };
    source.connect(node);
    this.drainTimer = setInterval(() => this.drainQueue(), 25);
  }

  private _enqueueWorkletFrame(pcm16: Int16Array, rms: number): void {
    this.inputLevel = Math.min(1, Math.max(0, rms));
    try {
      this.queue.enqueue(pcm16);
    } catch (err) {
      if (err instanceof AudioBufferOverflowError) {
        const overflowErr = new AudioCaptureError(
          "buffer_overflow",
          "Audio capture buffer overflowed; recording stopped safely."
        );
        void this.stopCapture();
        this.options.onOverflow?.(overflowErr);
      }
      return;
    }
    this.drainQueue();
  }

  drainQueue(): void {
    if (!this.active || !this.onPcmFrameCb) return;
    while (this.queue.size > 0) {
      if (this.options.canSend && !this.options.canSend()) return;
      const next = this.queue.peek();
      if (!next) return;
      try {
        this.onPcmFrameCb(next, this.sequence);
        this.queue.dequeue();
        this.sequence += 1;
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Audio transport handoff failed.";
        const transportErr = new AudioCaptureError("transport_error", msg);
        void this.stopCapture();
        this.options.onTransportError?.(transportErr);
        return;
      }
    }
  }

  async flushAndStop(timeoutMs: number = 500): Promise<void> {
    if (this.workletNode && this.active) {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          this.flushResolve = null;
          resolve();
        }, timeoutMs);
        this.flushResolve = () => {
          clearTimeout(timer);
          resolve();
        };
        this.workletNode?.port.postMessage({ type: "stop" });
      });
      this.drainQueue();
      if (this.queue.size > 0) {
        await this.stopCapture();
        throw new AudioCaptureError(
          "buffer_overflow",
          "Pending audio could not be drained; answer was not submitted."
        );
      }
    }
    await this.stopCapture();
  }

  async stopCapture(): Promise<void> {
    this.cancelled = true;
    this.active = false;
    this.inputLevel = 0;
    this.flushResolve = null;
    if (this.drainTimer) {
      clearInterval(this.drainTimer);
      this.drainTimer = null;
    }
    this.queue.clear();
    if (this.workletNode) {
      this.workletNode.port.postMessage({ type: "stop" });
      this.workletNode.disconnect();
      this.workletNode = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }
    if (this.audioCtx) {
      await this.audioCtx.close().catch(() => undefined);
      this.audioCtx = null;
    }
  }

  getInputLevel(): number {
    return this.inputLevel;
  }

  getQueuedCount(): number {
    return this.queue.size;
  }
}

function _mapMediaError(err: unknown): AudioCaptureError {
  const name = err instanceof Error ? err.name : "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
    return new AudioCaptureError("permission_denied", "Microphone permission was denied.");
  }
  return new AudioCaptureError("device_unavailable", "No accessible microphone device found.");
}
