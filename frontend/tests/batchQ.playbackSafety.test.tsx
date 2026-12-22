import { renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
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

function installPlaybackMocks(opts?: { autoEnd?: boolean; rejectPlay?: Error }) {
  const sockets: MockWs[] = [];
  let micStarts = 0;
  const audioInstances: Array<{
    onended: (() => void) | null;
    onerror: (() => void) | null;
    pause: () => void;
  }> = [];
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
          if (opts?.autoEnd !== false) queueMicrotask(() => a.onended?.());
        }),
      };
      audioInstances.push(a);
      return a;
    })
  );
  vi.stubGlobal("navigator", {
    mediaDevices: {
      getUserMedia: vi.fn(async () => {
        micStarts += 1;
        return { getTracks: () => [{ stop: vi.fn() }] };
      }),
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
  return { sockets, audioInstances, getMicStarts: () => micStarts };
}

function sendJson(ws: MockWs, payload: Record<string, unknown>) {
  ws.onmessage?.({ data: JSON.stringify(payload) });
}

describe("Batch Q — Voice-to-Voice playback safety hardening", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
    useVoiceStore.getState().setConnectionState("disconnected");
  });

  it("completes initial playback before mic capture in both event arrival orders", async () => {
    for (const order of ["audio_first", "ready_first"] as const) {
      useVoiceStore.getState().resetVoiceTurn();
      const { sockets, audioInstances, getMicStarts } = installPlaybackMocks({ autoEnd: false });
      const { result } = renderHook(() =>
        useLiveVoiceSession({
          interviewId: "int_pb_1",
          accessToken: "tok_pb",
          questionId: "q_1",
          inputMode: "voice_to_voice",
        })
      );
      const startP = result.current.startRecording(true);
      await waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
      sendJson(sockets[0], {
        type: "session_ready",
        interview_id: "int_pb_1",
        max_audio_seconds: 180,
        sample_rate: 16000,
        channels: 1,
        live_voice_enabled: true,
        cloud_processing_disclosure: "cloud",
      });
      await waitFor(() => expect(sockets[0].sent.length).toBe(2));

      if (order === "audio_first") {
        sendJson(sockets[0], {
          type: "audio_response",
          response_id: "r1",
          audio_content: VALID_WAV_B64,
          mime_type: "audio/wav",
          duration_ms: 500,
        });
        sendJson(sockets[0], {
          type: "recording_ready",
          interview_id: "int_pb_1",
          recording_id: "rec_1",
          question_id: "q_1",
          sample_rate: 16000,
          channels: 1,
        });
      } else {
        sendJson(sockets[0], {
          type: "recording_ready",
          interview_id: "int_pb_1",
          recording_id: "rec_1",
          question_id: "q_1",
          sample_rate: 16000,
          channels: 1,
        });
        sendJson(sockets[0], {
          type: "audio_response",
          response_id: "r1",
          audio_content: VALID_WAV_B64,
          mime_type: "audio/wav",
          duration_ms: 500,
        });
      }
      await waitFor(() => expect(audioInstances.length).toBe(1));
      expect(getMicStarts()).toBe(0);
      audioInstances[0].onended?.();
      await startP;
      expect(getMicStarts()).toBe(1);
    }
  });

  it("handles autoplay rejection and cancellation safely without starting mic capture", async () => {
    const blocked = new Error("Not allowed");
    blocked.name = "NotAllowedError";
    const m1 = installPlaybackMocks({ rejectPlay: blocked });
    const h1 = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_pb_2",
        accessToken: "tok_2",
        questionId: "q_1",
        inputMode: "voice_to_voice",
      })
    );
    const p1 = h1.result.current.startRecording(true);
    await waitFor(() => expect(m1.sockets[0]?.sent.length).toBe(1));
    sendJson(m1.sockets[0], {
      type: "session_ready",
      interview_id: "int_pb_2",
      max_audio_seconds: 180,
      sample_rate: 16000,
      channels: 1,
      live_voice_enabled: true,
      cloud_processing_disclosure: "cloud",
    });
    await waitFor(() => expect(m1.sockets[0].sent.length).toBe(2));
    sendJson(m1.sockets[0], {
      type: "audio_response",
      response_id: "r2",
      audio_content: VALID_WAV_B64,
      mime_type: "audio/wav",
      duration_ms: 400,
    });
    sendJson(m1.sockets[0], {
      type: "recording_ready",
      interview_id: "int_pb_2",
      recording_id: "rec_2",
      question_id: "q_1",
      sample_rate: 16000,
      channels: 1,
    });
    await p1;
    expect(useVoiceStore.getState().fallbackMessage).toContain("autoplay");
    expect(useVoiceStore.getState().lastAudioWavBase64).toBe(VALID_WAV_B64);

    useVoiceStore.getState().resetVoiceTurn();
    const m2 = installPlaybackMocks({ autoEnd: false });
    const h2 = renderHook(() =>
      useLiveVoiceSession({
        interviewId: "int_pb_3",
        accessToken: "tok_3",
        questionId: "q_1",
        inputMode: "voice_to_voice",
      })
    );
    const p2 = h2.result.current.startRecording(true);
    await waitFor(() => expect(m2.sockets[0]?.sent.length).toBe(1));
    sendJson(m2.sockets[0], {
      type: "session_ready",
      interview_id: "int_pb_3",
      max_audio_seconds: 180,
      sample_rate: 16000,
      channels: 1,
      live_voice_enabled: true,
      cloud_processing_disclosure: "cloud",
    });
    await waitFor(() => expect(m2.sockets[0].sent.length).toBe(2));
    sendJson(m2.sockets[0], {
      type: "audio_response",
      response_id: "r3",
      audio_content: VALID_WAV_B64,
      mime_type: "audio/wav",
      duration_ms: 400,
    });
    await waitFor(() => expect(m2.audioInstances.length).toBe(1));
    await h2.result.current.cancelRecording();
    await p2;
    expect(m2.getMicStarts()).toBe(0);
    expect(useVoiceStore.getState().recordingState).toBe("cancelled");
  });

  it("preserves post-evaluation audio across question transitions without duplicate evaluation", async () => {
    const { sockets, audioInstances } = installPlaybackMocks({ autoEnd: false });
    const onTurnCompleted = vi.fn();
    const { result, rerender } = renderHook(
      ({ qid }) =>
        useLiveVoiceSession({
          interviewId: "int_pb_4",
          accessToken: "tok_4",
          questionId: qid,
          inputMode: "voice_to_voice",
          onTurnCompleted,
        }),
      { initialProps: { qid: "q_4" } }
    );
    const startP = result.current.startRecording(true);
    await waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    sendJson(sockets[0], {
      type: "session_ready",
      interview_id: "int_pb_4",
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
      interview_id: "int_pb_4",
      recording_id: "rec_4",
      question_id: "q_4",
      sample_rate: 16000,
      channels: 1,
    });
    await startP;
    sendJson(sockets[0], {
      type: "submission_started",
      recording_id: "rec_4",
      question_id: "q_4",
      submission_id: "vsub_4",
    });
    sendJson(sockets[0], {
      type: "interview_response",
      interview_id: "int_pb_4",
      question_id: "q_5",
      submission_id: "vsub_4",
      interview_status: "in_progress",
      candidate_safe_feedback: "Good answer.",
      adaptive_decision_explanation: "Advancing.",
      next_question_text: "Round 5?",
      difficulty: "hard",
      round_number: 5,
      completed_scored_rounds: 4,
      planned_rounds: 8,
      is_completed: false,
    });
    rerender({ qid: "q_5" });
    sendJson(sockets[0], {
      type: "audio_response",
      response_id: "resp_post",
      audio_content: VALID_WAV_B64,
      mime_type: "audio/wav",
      duration_ms: 800,
    });
    await waitFor(() => expect(audioInstances.length).toBe(1));
    expect(useVoiceStore.getState().lastAudioWavBase64).toBe(VALID_WAV_B64);
    expect(useVoiceStore.getState().recordingState).toBe("playing_audio");
    expect(onTurnCompleted).toHaveBeenCalledTimes(1);
    expect(audioInstances[0].pause).not.toHaveBeenCalled();
  });
});
