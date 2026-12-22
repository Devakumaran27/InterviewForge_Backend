import type { AudioPlaybackController } from "@/services/audio/audioContracts";

const MAX_WAV_BYTES = 2_500_000;

export type AudioPlaybackErrorCode =
  | "invalid_audio"
  | "audio_too_large"
  | "autoplay_blocked"
  | "playback_failed"
  | "playback_cancelled";

export class AudioPlaybackError extends Error {
  readonly code: AudioPlaybackErrorCode;

  constructor(code: AudioPlaybackErrorCode, message: string) {
    super(message);
    this.name = "AudioPlaybackError";
    this.code = code;
  }
}

export function decodeAndValidateWavBase64(
  base64Wav: string,
  mimeType: string = "audio/wav"
): Uint8Array {
  if (mimeType !== "audio/wav") {
    throw new AudioPlaybackError("invalid_audio", "Unsupported audio MIME type.");
  }
  const cleaned = base64Wav.trim();
  if (!cleaned) {
    throw new AudioPlaybackError("invalid_audio", "Empty audio payload.");
  }
  let binary: string;
  try {
    binary = atob(cleaned);
  } catch {
    throw new AudioPlaybackError("invalid_audio", "Invalid base64 audio payload.");
  }
  if (binary.length > MAX_WAV_BYTES) {
    throw new AudioPlaybackError("audio_too_large", "Audio payload exceeds maximum allowed size.");
  }
  if (binary.length < 12 || binary.slice(0, 4) !== "RIFF" || binary.slice(8, 12) !== "WAVE") {
    throw new AudioPlaybackError("invalid_audio", "Audio payload is not a valid WAV container.");
  }
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

export class BrowserAudioPlaybackController implements AudioPlaybackController {
  private audioEl: HTMLAudioElement | null = null;
  private objectUrl: string | null = null;
  private activeReject: ((reason?: unknown) => void) | null = null;

  async playWavBase64(base64Wav: string): Promise<void> {
    this.stopPlayback();
    const bytes = decodeAndValidateWavBase64(base64Wav, "audio/wav");
    const buffer = bytes.buffer.slice(
      bytes.byteOffset,
      bytes.byteOffset + bytes.byteLength
    ) as ArrayBuffer;
    const blob = new Blob([buffer], { type: "audio/wav" });
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    this.objectUrl = url;
    this.audioEl = audio;

    return new Promise<void>((resolve, reject) => {
      this.activeReject = reject;
      const cleanup = () => {
        audio.onended = null;
        audio.onerror = null;
        this.activeReject = null;
        this._revokeCurrent();
      };
      audio.onended = () => {
        cleanup();
        resolve();
      };
      audio.onerror = () => {
        cleanup();
        reject(new AudioPlaybackError("playback_failed", "Browser audio playback failed."));
      };
      void audio.play().catch((err: unknown) => {
        cleanup();
        const name = err instanceof Error ? err.name : "";
        if (name === "NotAllowedError") {
          reject(
            new AudioPlaybackError(
              "autoplay_blocked",
              "Browser blocked autoplay; click Play Audio."
            )
          );
          return;
        }
        reject(new AudioPlaybackError("playback_failed", "Unable to play audio response."));
      });
    });
  }

  stopPlayback(): void {
    if (this.audioEl) {
      this.audioEl.onended = null;
      this.audioEl.onerror = null;
      this.audioEl.pause();
      this.audioEl = null;
    }
    this._revokeCurrent();
    if (this.activeReject) {
      const rej = this.activeReject;
      this.activeReject = null;
      rej(new AudioPlaybackError("playback_cancelled", "Audio playback cancelled."));
    }
  }

  private _revokeCurrent(): void {
    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl);
      this.objectUrl = null;
    }
  }
}
