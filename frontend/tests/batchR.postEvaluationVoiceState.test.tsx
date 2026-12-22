import { fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { VoiceControlsPanel } from "@/features/voice/VoiceControlsPanel";
import { useLiveVoiceSession } from "@/features/voice/useLiveVoiceSession";
import { useVoiceStore } from "@/stores/voiceStore";

const VALID_WAV_B64 = btoa("RIFF\x24\x00\x00\x00WAVEfmt ");

interface MockWs {
  sent: Array<string | ArrayBuffer>;
  readyState: number;
  bufferedAmount: number;
  onopen: (() => void) | null;
  onmessage: ((ev: { data: string }) => void) | null;
  onclose: ((ev: { code: number; reason: string }) => void) | null;
  send: (d: string | ArrayBuffer) => void;
  close: () => void;
}

function installPostEvalMocks(opts?: { rejectPlay?: Error }) {
  const sockets: MockWs[] = [];
  const audioInstances: Array<{ onended: (() => void) | null; pause: () => void }> = [];
  vi.stubGlobal(
    "WebSocket",
    class {
      static OPEN = 1;
      static CONNECTING = 0;
      sent: Array<string | ArrayBuffer> = [];
      readyState = 1;
      bufferedAmount = 0;
      onopen: (() => void) | null = null;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onclose: ((ev: { code: number; reason: string }) => void) | null = null;
      constructor() {
        sockets.push(this);
        queueMicrotask(() => this.onopen?.());
      }
      send(d: string | ArrayBuffer) {
        this.sent.push(d);
      }
      close() {
        this.readyState = 3;
        this.onclose?.({ code: 1000, reason: "closed" });
      }
    }
  );
  vi.stubGlobal("URL", { createObjectURL: vi.fn(() => "blob:wav"), revokeObjectURL: vi.fn() });
  vi.stubGlobal(
    "Audio",
    vi.fn(() => {
      const a = {
        onended: null as (() => void) | null,
        onerror: null as (() => void) | null,
        pause: vi.fn(),
        play: vi.fn(async () => {
          if (opts?.rejectPlay) throw opts.rejectPlay;
        }),
      };
      audioInstances.push(a);
      return a;
    })
  );
  vi.stubGlobal("navigator", {
    mediaDevices: {
      getUserMedia: vi.fn(async () => ({ getTracks: () => [{ stop: vi.fn() }] })),
    },
  });
  vi.stubGlobal(
    "AudioContext",
    vi.fn(() => ({
      sampleRate: 16000,
      audioWorklet: { addModule: vi.fn(async () => {}) },
      createMediaStreamSource: () => ({ connect: vi.fn(), disconnect: vi.fn() }),
      close: vi.fn(async () => {}),
    }))
  );
  vi.stubGlobal(
    "AudioWorkletNode",
    vi.fn(() => ({
      port: { onmessage: null, postMessage: vi.fn() },
      connect: vi.fn(),
      disconnect: vi.fn(),
    }))
  );
  return { sockets, audioInstances };
}

function sendJson(ws: MockWs, payload: Record<string, unknown>) {
  ws.onmessage?.({ data: JSON.stringify(payload) });
}

async function setupVoiceTurn(sockets: MockWs[], session: ReturnType<typeof useLiveVoiceSession>) {
  const startP = session.startRecording(true);
  await waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
  sendJson(sockets[0], {
    type: "session_ready",
    interview_id: "int_post_1",
    max_audio_seconds: 180,
    sample_rate: 16000,
    channels: 1,
    live_voice_enabled: true,
    cloud_processing_disclosure: "cloud",
  });
  await waitFor(() => expect(sockets[0].sent.length).toBe(2));
  sendJson(sockets[0], { type: "voice_fallback", degraded_to: "voice_to_text", message: "ok" });
  sendJson(sockets[0], {
    type: "recording_ready",
    interview_id: "int_post_1",
    recording_id: "rec_post_1",
    question_id: "q_4",
    sample_rate: 16000,
    channels: 1,
  });
  await startP;
  sendJson(sockets[0], {
    type: "partial_transcript",
    transcript: "Old round transcript",
    revision: 2,
    is_final: false,
  });
  sendJson(sockets[0], {
    type: "transcript_confirmation_required",
    interview_id: "int_post_1",
    recording_id: "rec_post_1",
    transcript: "Old round transcript",
    revision: 2,
  });
}

describe("Batch R — Post-evaluation voice state cleanup and playback recovery", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
    useVoiceStore.getState().setConnectionState("disconnected");
  });

  it("clears stale confirmation and transcript while disabling Start Recording during playback", async () => {
    const { sockets, audioInstances } = installPostEvalMocks();
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_post_1",
        accessToken: "tok_post",
        questionId: "q_4",
        inputMode: "voice_to_voice",
      })
    );
    await setupVoiceTurn(sockets, result.current);
    render(
      <VoiceControlsPanel
        consentAccepted
        onStartRecording={vi.fn()}
        onFinishAnswer={vi.fn()}
        onCancelRecording={vi.fn()}
        onConfirmTranscript={(txt) => result.current.confirmTranscript(txt)}
        onReplayAudio={vi.fn()}
      />
    );
    expect(screen.getByText(/Confirm Final Transcript/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Confirm & Submit/i }));
    sendJson(sockets[0], {
      type: "interview_response",
      interview_id: "int_post_1",
      question_id: "q_5",
      submission_id: "vsub_4",
      interview_status: "in_progress",
      candidate_safe_feedback: "Strong answer.",
      adaptive_decision_explanation: "Advancing.",
      next_question_text: "Next question?",
      difficulty: "easy",
      round_number: 5,
      completed_scored_rounds: 4,
      planned_rounds: 8,
      is_completed: false,
    });
    expect(useVoiceStore.getState().pendingConfirmation).toBeNull();
    expect(useVoiceStore.getState().partialTranscript).toBe("");
    await waitFor(() => {
      expect(screen.queryByText(/Confirm Final Transcript/i)).not.toBeInTheDocument();
      expect(screen.queryByText("Old round transcript")).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /Start Recording/i })).not.toBeInTheDocument();
    });

    sendJson(sockets[0], {
      type: "audio_response",
      response_id: "resp_5",
      audio_content: VALID_WAV_B64,
      mime_type: "audio/wav",
      duration_ms: 900,
    });
    await waitFor(() => expect(audioInstances.length).toBe(1));
    audioInstances[0].onended?.();
    await waitFor(() => expect(useVoiceStore.getState().recordingState).toBe("completed"));
    expect(screen.getByRole("button", { name: /Start Recording/i })).toBeEnabled();
  });

  it("recovers safely on playback failure without duplicate evaluation or recording overlap", async () => {
    const err = new Error("Blocked");
    err.name = "NotAllowedError";
    const { sockets } = installPostEvalMocks({ rejectPlay: err });
    const onTurnCompleted = vi.fn();
    const { result } = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_post_1",
        accessToken: "tok_post",
        questionId: "q_4",
        inputMode: "voice_to_voice",
        onTurnCompleted,
      })
    );
    await setupVoiceTurn(sockets, result.current);
    result.current.confirmTranscript("Confirmed");
    sendJson(sockets[0], {
      type: "interview_response",
      interview_id: "int_post_1",
      question_id: "q_5",
      submission_id: "vsub_4",
      interview_status: "in_progress",
      candidate_safe_feedback: "Strong answer.",
      adaptive_decision_explanation: "Advancing.",
      next_question_text: "Next question?",
      difficulty: "easy",
      round_number: 5,
      completed_scored_rounds: 4,
      planned_rounds: 8,
      is_completed: false,
    });
    sendJson(sockets[0], {
      type: "audio_response",
      response_id: "resp_5",
      audio_content: VALID_WAV_B64,
      mime_type: "audio/wav",
      duration_ms: 900,
    });
    await waitFor(() => expect(useVoiceStore.getState().recordingState).toBe("completed"));
    expect(useVoiceStore.getState().fallbackMessage).toContain("autoplay");
    expect(useVoiceStore.getState().lastAudioWavBase64).toBe(VALID_WAV_B64);
    expect(onTurnCompleted).toHaveBeenCalledTimes(1);
  });
});
