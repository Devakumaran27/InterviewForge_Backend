import { create } from "zustand";

export type VoiceConnectionState = "disconnected" | "connecting" | "ready" | "error";
export type VoiceRecordingState = "idle" | "recording" | "finalizing" | "awaiting_confirmation";

export interface PendingConfirmation {
  interviewId: string;
  recordingId: string;
  questionId: string;
  revision: number;
  transcript: string;
}

interface VoiceState {
  connectionState: VoiceConnectionState;
  recordingState: VoiceRecordingState;
  partialTranscript: string;
  finalTranscript: string;
  pendingConfirmation: PendingConfirmation | null;
  lastAudioWavBase64: string | null;
  fallbackMessage: string | null;
  simulatedLevel: number;
  setConnectionState: (state: VoiceConnectionState) => void;
  setRecordingState: (state: VoiceRecordingState) => void;
  setPartialTranscript: (text: string) => void;
  setFinalTranscript: (text: string) => void;
  setPendingConfirmation: (pending: PendingConfirmation | null) => void;
  setLastAudioWavBase64: (wav: string | null) => void;
  setFallbackMessage: (msg: string | null) => void;
  setSimulatedLevel: (level: number) => void;
  resetVoiceTurn: () => void;
}

export const useVoiceStore = create<VoiceState>((set) => ({
  connectionState: "disconnected",
  recordingState: "idle",
  partialTranscript: "",
  finalTranscript: "",
  pendingConfirmation: null,
  lastAudioWavBase64: null,
  fallbackMessage: null,
  simulatedLevel: 0,
  setConnectionState: (connectionState) => set({ connectionState }),
  setRecordingState: (recordingState) => set({ recordingState }),
  setPartialTranscript: (partialTranscript) => set({ partialTranscript }),
  setFinalTranscript: (finalTranscript) => set({ finalTranscript }),
  setPendingConfirmation: (pendingConfirmation) => set({ pendingConfirmation }),
  setLastAudioWavBase64: (lastAudioWavBase64) => set({ lastAudioWavBase64 }),
  setFallbackMessage: (fallbackMessage) => set({ fallbackMessage }),
  setSimulatedLevel: (simulatedLevel) => set({ simulatedLevel }),
  resetVoiceTurn: () =>
    set({
      recordingState: "idle",
      partialTranscript: "",
      finalTranscript: "",
      pendingConfirmation: null,
      simulatedLevel: 0,
    }),
}));
