import { create } from "zustand";
import type { AnswerInputMode } from "@/types/interview";

export type MockScenario =
  | "in_progress"
  | "not_started"
  | "completed"
  | "off_topic"
  | "stale_question"
  | "duplicate_submission"
  | "expired_token"
  | "quota_exhausted"
  | "backend_unavailable"
  | "report_not_ready";

interface AudioPreferences {
  autoPlayQuestions: boolean;
  preferredSampleRate: 16000;
}

interface SessionState {
  interviewId: string | null;
  accessToken: string | null;
  inputMode: AnswerInputMode;
  consentAccepted: boolean;
  micPermission: "unknown" | "granted" | "denied";
  speakerTested: boolean;
  sidebarCollapsed: boolean;
  mockScenario: MockScenario;
  audioPrefs: AudioPreferences;
  setSession: (interviewId: string, accessToken: string) => void;
  clearSession: () => void;
  setInputMode: (mode: AnswerInputMode) => void;
  setConsentAccepted: (accepted: boolean) => void;
  setMicPermission: (status: "unknown" | "granted" | "denied") => void;
  setSpeakerTested: (tested: boolean) => void;
  toggleSidebar: () => void;
  setMockScenario: (scenario: MockScenario) => void;
  setAutoPlayQuestions: (enabled: boolean) => void;
}

export const useSessionStore = create<SessionState>((set) => ({
  interviewId: null,
  accessToken: null,
  inputMode: "text_to_text",
  consentAccepted: false,
  micPermission: "unknown",
  speakerTested: false,
  sidebarCollapsed: false,
  mockScenario: "in_progress",
  audioPrefs: { autoPlayQuestions: true, preferredSampleRate: 16000 },
  setSession: (interviewId, accessToken) => set({ interviewId, accessToken }),
  clearSession: () =>
    set({
      interviewId: null,
      accessToken: null,
      consentAccepted: false,
      inputMode: "text_to_text",
    }),
  setInputMode: (inputMode) => set({ inputMode }),
  setConsentAccepted: (consentAccepted) => set({ consentAccepted }),
  setMicPermission: (micPermission) => set({ micPermission }),
  setSpeakerTested: (speakerTested) => set({ speakerTested }),
  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setMockScenario: (mockScenario) => set({ mockScenario }),
  setAutoPlayQuestions: (autoPlayQuestions) =>
    set((s) => ({ audioPrefs: { ...s.audioPrefs, autoPlayQuestions } })),
}));
