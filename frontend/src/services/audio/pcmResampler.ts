import { AUDIO_CONTRACT } from "@/services/audio/audioContracts";

export class AudioBufferOverflowError extends Error {
  readonly code = "buffer_overflow";

  constructor(maxItems: number) {
    super(`Audio capture buffer exceeded maximum capacity (${maxItems} frames).`);
    this.name = "AudioBufferOverflowError";
  }
}

export class StreamingPcm16Resampler {
  private readonly sourceSampleRate: number;
  private readonly targetSampleRate: number;
  private phase = 0;
  private prevSample = 0;
  private hasPrev = false;

  constructor(sourceSampleRate: number, targetSampleRate: number = AUDIO_CONTRACT.sampleRateHz) {
    if (!Number.isFinite(sourceSampleRate) || sourceSampleRate <= 0) {
      throw new Error("Invalid source sample rate.");
    }
    this.sourceSampleRate = sourceSampleRate;
    this.targetSampleRate = targetSampleRate;
  }

  process(input: Float32Array): Int16Array {
    if (input.length === 0) return new Int16Array(0);
    const step = this.sourceSampleRate / this.targetSampleRate;
    const samples: number[] = [];
    let pos = this.phase;
    while (pos < input.length) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = idx < 0 && this.hasPrev ? this.prevSample : input[Math.max(0, idx)];
      const s1 = idx + 1 < input.length ? input[idx + 1] : s0;
      const clamped = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
      samples.push(clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff));
      pos += step;
    }
    this.phase = pos - input.length;
    this.prevSample = input[input.length - 1];
    this.hasPrev = true;
    return Int16Array.from(samples);
  }

  reset(): void {
    this.phase = 0;
    this.prevSample = 0;
    this.hasPrev = false;
  }
}

export function encodePcm16LittleEndian(samples: Int16Array): ArrayBuffer {
  const buf = new ArrayBuffer(samples.length * 2);
  const view = new DataView(buf);
  for (let i = 0; i < samples.length; i += 1) {
    view.setInt16(i * 2, samples[i], true);
  }
  return buf;
}

export class BoundedAudioFrameQueue {
  private readonly maxItems: number;
  private readonly maxFrameBytes: number;
  private readonly queue: Int16Array[] = [];

  constructor(
    maxItems: number = AUDIO_CONTRACT.maxQueueItems,
    maxFrameBytes: number = AUDIO_CONTRACT.maxFrameBytes
  ) {
    this.maxItems = maxItems;
    this.maxFrameBytes = maxFrameBytes;
  }

  enqueue(frame: Int16Array): void {
    if (frame.byteLength > this.maxFrameBytes) {
      throw new Error(
        `PCM16 frame exceeds max bytes (${frame.byteLength} > ${this.maxFrameBytes}).`
      );
    }
    if (this.queue.length >= this.maxItems) {
      throw new AudioBufferOverflowError(this.maxItems);
    }
    this.queue.push(frame);
  }

  peek(): Int16Array | undefined {
    return this.queue[0];
  }

  dequeue(): Int16Array | undefined {
    return this.queue.shift();
  }

  clear(): void {
    this.queue.length = 0;
  }

  get size(): number {
    return this.queue.length;
  }
}
