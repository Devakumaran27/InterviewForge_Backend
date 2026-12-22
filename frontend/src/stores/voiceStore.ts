import { create } from "zustand";

export type VoiceConnectionState = "disconnected" | "connecting" | "ready" | "error";

export type VoiceRecordingState =
  | "idle"
  | "requesting_permission"
  | "connecting"
  | "recording"
  | "draining"
  | "finalizing"
  | "awaiting_confirmation"
  | "evaluating"
  | "playing_audio"
  | "completed"
  | "cancelled"
  | "failed";

const ALLOWED_TRANSITIONS: Record<VoiceRecordingState, readonly VoiceRecordingState[]> = {
  idle: [
    "requesting_permission",
    "connecting",
    "recording",
    "playing_audio",
    "cancelled",
    "failed",
  ],
  requesting_permission: ["connecting", "recording", "cancelled", "failed", "idle"],
  connecting: ["recording", "playing_audio", "cancelled", "failed", "idle"],
  recording: [
    "draining",
    "finalizing",
    "awaiting_confirmation",
    "evaluating",
    "cancelled",
    "failed",
  ],
  draining: ["finalizing", "awaiting_confirmation", "evaluating", "cancelled", "failed"],
  finalizing: ["awaiting_confirmation", "evaluating", "completed", "cancelled", "failed"],
  awaiting_confirmation: ["evaluating", "cancelled", "failed"],
  evaluating: ["playing_audio", "completed", "failed", "idle"],
  playing_audio: ["completed", "idle", "recording", "cancelled", "failed"],
  completed: ["idle", "requesting_permission", "connecting", "recording"],
  cancelled: ["idle", "requesting_permission", "connecting", "recording"],
  failed: ["idle", "requesting_permission", "connecting", "recording", "evaluating"],
};

export function canTransitionVoiceState(
  from: VoiceRecordingState,
  to: VoiceRecordingState
): boolean {
  if (from === to) return from !== "completed";
  return ALLOWED_TRANSITIONS[from].includes(to);
}

export interface PendingConfirmation {
  interviewId: string;
  recordingId: string;
  questionId: string;
  revision: number;
  transcript: string;
  expiresAtMs?: number;
}

export interface PendingRetry {
  interviewId: string;
  submissionId: string;
  questionId: string;
  recordingId: string;
  transcript: string;
}

interface VoiceState {
  connectionState: VoiceConnectionState;
  recordingState: VoiceRecordingState;
  partialTranscript: string;
  finalTranscript: string;
  pendingConfirmation: PendingConfirmation | null;
  pendingRetry: PendingRetry | null;
  lastAudioWavBase64: string | null;
  fallbackMessage: string | null;
  errorMessage: string | null;
  simulatedLevel: number;
  setConnectionState: (state: VoiceConnectionState) => void;
  setRecordingState: (state: VoiceRecordingState) => boolean;
  setPartialTranscript: (text: string) => void;
  setFinalTranscript: (text: string) => void;
  setPendingConfirmation: (pending: PendingConfirmation | null) => void;
  setPendingRetry: (retry: PendingRetry | null) => void;
  setLastAudioWavBase64: (wav: string | null) => void;
  setFallbackMessage: (msg: string | null) => void;
  setErrorMessage: (msg: string | null) => void;
  setSimulatedLevel: (level: number) => void;
  resetVoiceTurn: () => void;
}

export const useVoiceStore = create<VoiceState>((set, get) => ({
  connectionState: "disconnected",
  recordingState: "idle",
  partialTranscript: "",
  finalTranscript: "",
  pendingConfirmation: null,
  pendingRetry: null,
  lastAudioWavBase64: null,
  fallbackMessage: null,
  errorMessage: null,
  simulatedLevel: 0,
  setConnectionState: (connectionState) => set({ connectionState }),
  setRecordingState: (next) => {
    const current = get().recordingState;
    if (!canTransitionVoiceState(current, next)) return false;
    set({ recordingState: next });
    return true;
  },
  setPartialTranscript: (partialTranscript) => set({ partialTranscript }),
  setFinalTranscript: (finalTranscript) => set({ finalTranscript }),
  setPendingConfirmation: (pendingConfirmation) => set({ pendingConfirmation }),
  setPendingRetry: (pendingRetry) => set({ pendingRetry }),
  setLastAudioWavBase64: (lastAudioWavBase64) => set({ lastAudioWavBase64 }),
  setFallbackMessage: (fallbackMessage) => set({ fallbackMessage }),
  setErrorMessage: (errorMessage) => set({ errorMessage }),
  setSimulatedLevel: (simulatedLevel) => set({ simulatedLevel }),
  resetVoiceTurn: () =>
    set({
      recordingState: "idle",
      partialTranscript: "",
      finalTranscript: "",
      pendingConfirmation: null,
      pendingRetry: null,
      errorMessage: null,
      simulatedLevel: 0,
    }),
}));
