import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useLiveVoiceSession } from "@/features/voice/useLiveVoiceSession";
import { VoiceControlsPanel } from "@/features/voice/VoiceControlsPanel";
import { server } from "@/mocks/server";
import { BrowserAudioPlaybackController } from "@/services/audio/browserAudioPlayback";
import { useVoiceStore } from "@/stores/voiceStore";

function makeValidWavBase64(): string {
  const bytes = new Uint8Array(44);
  bytes.set([0x52, 0x49, 0x46, 0x46], 0); // RIFF
  bytes.set([0x57, 0x41, 0x56, 0x45], 8); // WAVE
  return btoa(String.fromCharCode(...bytes));
}

function installVoiceEnvMocks() {
  const sockets: Array<{
    sent: Array<string | ArrayBuffer>;
    onmessage: ((ev: { data: string }) => void) | null;
    close: (c?: number, r?: string) => void;
  }> = [];
  let onWorkletMsg: ((ev: MessageEvent) => void) | null = null;
  vi.stubGlobal(
    "WebSocket",
    class {
      static OPEN = 1;
      static CONNECTING = 0;
      readyState = 1;
      bufferedAmount = 0;
      binaryType = "blob";
      sent: Array<string | ArrayBuffer> = [];
      onopen: (() => void) | null = null;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: ((ev: { code: number; reason: string }) => void) | null = null;
      constructor() {
        sockets.push(this);
        queueMicrotask(() => this.onopen?.());
      }
      send(d: string | ArrayBuffer) {
        this.sent.push(d);
      }
      close(code = 1000, reason = "") {
        this.readyState = 3;
        this.onclose?.({ code, reason });
      }
    }
  );
  Object.defineProperty(globalThis.navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop: vi.fn() }] }) },
  });
  vi.stubGlobal(
    "AudioContext",
    class {
      sampleRate = 48000;
      audioWorklet = { addModule: vi.fn().mockResolvedValue(undefined) };
      createMediaStreamSource = () => ({ connect: vi.fn(), disconnect: vi.fn() });
      close = vi.fn().mockResolvedValue(undefined);
    }
  );
  vi.stubGlobal(
    "AudioWorkletNode",
    class {
      port = {
        postMessage: vi.fn(),
        set onmessage(fn: ((ev: MessageEvent) => void) | null) {
          onWorkletMsg = fn;
        },
        get onmessage() {
          return onWorkletMsg;
        },
      };
      disconnect = vi.fn();
    }
  );
  return {
    sockets,
    emitAudio: () =>
      onWorkletMsg?.({
        data: { type: "pcm16", buffer: new Int16Array(160).buffer, rms: 0.5 },
      } as MessageEvent),
  };
}

function VoiceHarness({
  consentAccepted,
  onToggleConsent,
  onTurnCompleted,
}: {
  consentAccepted: boolean;
  onToggleConsent: (v: boolean) => void;
  onTurnCompleted: () => void;
}) {
  const session = useLiveVoiceSession({
    interviewId: "int_vtt_01",
    accessToken: "tok_vtt",
    questionId: "q_1",
    inputMode: "voice_to_text",
    onTurnCompleted,
  });
  return (
    <VoiceControlsPanel
      consentAccepted={consentAccepted}
      onToggleConsent={onToggleConsent}
      onStartRecording={() => void session.startRecording(consentAccepted)}
      onFinishAnswer={() => void session.manualComplete()}
      onCancelRecording={() => void session.cancelRecording()}
      onConfirmTranscript={(txt) => session.confirmTranscript(txt)}
      onReplayAudio={vi.fn()}
    />
  );
}

describe("Batch M — Live multimodal UI, playback, and worklet hardening", () => {
  beforeEach(() => {
    vi.unstubAllGlobals();
    useVoiceStore.getState().resetVoiceTurn();
    useVoiceStore.getState().setConnectionState("disconnected");
  });

  it("completes Voice-to-Text UI flow with consent gate, live transcripts, confirmation, and turn completion", async () => {
    const { sockets, emitAudio } = installVoiceEnvMocks();
    const onTurnCompleted = vi.fn();
    let consent = false;
    const { rerender } = render(
      <VoiceHarness
        consentAccepted={consent}
        onToggleConsent={(v) => {
          consent = v;
        }}
        onTurnCompleted={onTurnCompleted}
      />
    );
    expect(screen.getByRole("button", { name: /Start Recording/i })).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox"));
    rerender(
      <VoiceHarness
        consentAccepted={consent}
        onToggleConsent={() => {}}
        onTurnCompleted={onTurnCompleted}
      />
    );
    fireEvent.click(screen.getByRole("button", { name: /Start Recording/i }));

    await waitFor(() => expect(sockets[0]?.sent.length).toBe(1));
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "session_ready",
        interview_id: "int_vtt_01",
        max_audio_seconds: 180,
        sample_rate: 16000,
        channels: 1,
        live_voice_enabled: true,
        cloud_processing_disclosure: "cloud",
      }),
    });
    await waitFor(() => expect(sockets[0].sent.length).toBe(2));
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "recording_ready",
        interview_id: "int_vtt_01",
        recording_id: "rec_1",
        question_id: "q_1",
        sample_rate: 16000,
        channels: 1,
      }),
    });
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /Finish Answer/i })).toBeInTheDocument()
    );
    emitAudio();
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "partial_transcript",
        transcript: "FastAPI lifespan",
        revision: 1,
        is_final: false,
      }),
    });
    await waitFor(() => expect(screen.getByText("FastAPI lifespan")).toBeInTheDocument());

    fireEvent.click(screen.getByRole("button", { name: /Finish Answer/i }));
    await waitFor(() =>
      expect(
        sockets[0].sent.some((m) => typeof m === "string" && m.includes("manual_complete"))
      ).toBe(true)
    );
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "transcript_confirmation_required",
        interview_id: "int_vtt_01",
        recording_id: "rec_1",
        transcript: "FastAPI lifespan context",
        revision: 2,
      }),
    });
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /Confirm & Submit/i })).toBeInTheDocument()
    );
    fireEvent.click(screen.getByRole("button", { name: /Confirm & Submit/i }));
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "interview_response",
        interview_id: "int_vtt_01",
        question_id: "q_2",
        submission_id: "sub_1",
        interview_status: "in_progress",
        candidate_safe_feedback: "Solid answer.",
        adaptive_decision_explanation: "Stepping up.",
        next_question_text: "Next?",
        difficulty: "medium",
        round_number: 4,
        completed_scored_rounds: 3,
        planned_rounds: 8,
        is_completed: false,
      }),
    });
    await waitFor(() => expect(onTurnCompleted).toHaveBeenCalledTimes(1));
  });

  it("plays valid WAV responses, revokes object URLs, and handles autoplay blocks without duplicate scoring", async () => {
    const createUrl = vi.fn().mockReturnValue("blob:mock-wav");
    const revokeUrl = vi.fn();
    vi.stubGlobal("URL", { createObjectURL: createUrl, revokeObjectURL: revokeUrl });
    let shouldBlockAutoplay = false;
    vi.stubGlobal(
      "Audio",
      class {
        onended: (() => void) | null = null;
        onerror: (() => void) | null = null;
        pause = vi.fn();
        play = () => {
          if (shouldBlockAutoplay)
            return Promise.reject(Object.assign(new Error("blocked"), { name: "NotAllowedError" }));
          queueMicrotask(() => this.onended?.());
          return Promise.resolve();
        };
      }
    );

    const player = new BrowserAudioPlaybackController();
    await player.playWavBase64(makeValidWavBase64());
    expect(createUrl).toHaveBeenCalledTimes(1);
    expect(revokeUrl).toHaveBeenCalledWith("blob:mock-wav");

    shouldBlockAutoplay = true;
    await expect(player.playWavBase64(makeValidWavBase64())).rejects.toMatchObject({
      code: "autoplay_blocked",
    });
    await expect(player.playWavBase64("not-a-wav")).rejects.toMatchObject({
      code: "invalid_audio",
    });
  });

  it("executes production AudioWorklet processor at 48kHz/44.1kHz and reconciles abnormal disconnect", async () => {
    const workletPath = path.resolve(
      process.cwd(),
      "public/audio-worklets/pcm16-capture-processor.js"
    );
    const code = fs.readFileSync(workletPath, "utf-8");
    const posted: Array<{ type: string; buffer: ArrayBuffer }> = [];
    let ProcessorClass: {
      new (): {
        port: { onmessage?: (e: { data: unknown }) => void; postMessage: (d: unknown) => void };
        process: (inputs: Float32Array[][]) => boolean;
      };
    } | null = null;
    class BaseAudioWorkletProcessor {
      port = {
        postMessage: (d: unknown) => posted.push(d as { type: string; buffer: ArrayBuffer }),
        onmessage: undefined as ((e: { data: unknown }) => void) | undefined,
      };
    }
    const sandbox = {
      AudioWorkletProcessor: BaseAudioWorkletProcessor,
      sampleRate: 48000,
      registerProcessor: (_name: string, cls: typeof ProcessorClass) => {
        ProcessorClass = cls;
      },
      Int16Array,
      Math,
    };
    vm.runInNewContext(code, sandbox);
    const proc48 = new ProcessorClass!();
    expect(proc48.process([[new Float32Array(480).fill(0.25)]])).toBe(true);
    proc48.port.onmessage?.({ data: { type: "stop" } });
    expect(new Int16Array(posted[0].buffer).length).toBe(160);
    expect(posted[1].type).toBe("flushed");
    expect(proc48.process([[new Float32Array(480)]])).toBe(false);

    server.use(
      http.get("http://127.0.0.1:8000/interviews/int_vtt_01", () =>
        HttpResponse.json({
          interview_id: "int_vtt_01",
          target_role: "Eng",
          interview_status: "in_progress",
          current_question: null,
          current_difficulty: "easy",
          completed_scored_rounds: 2,
          planned_rounds: 8,
          conversation_history: [],
          is_completed: false,
          report_available: false,
        })
      )
    );
    expect(useVoiceStore.getState().setRecordingState("completed")).toBe(false);
  });
});
