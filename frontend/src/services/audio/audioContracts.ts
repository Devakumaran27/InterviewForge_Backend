export const AUDIO_CONTRACT = {
  sampleRateHz: 16000,
  channels: 1,
  bitDepth: 16,
  endianness: "little",
  maxFrameBytes: 65536,
  maxQueueItems: 32,
  maxAudioSeconds: 180,
} as const;

export interface AudioCaptureController {
  startCapture: (onPcmFrame: (pcm16: Int16Array, sequence: number) => void) => Promise<void>;
  stopCapture: () => Promise<void>;
  getInputLevel: () => number;
}

export interface AudioPlaybackController {
  playWavBase64: (base64Wav: string) => Promise<void>;
  stopPlayback: () => void;
}
