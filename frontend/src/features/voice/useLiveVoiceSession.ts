import { useCallback, useEffect, useRef } from "react";
import { getInterviewStatus } from "@/services/api/interviewApi";
import { BrowserAudioCapture } from "@/services/audio/browserAudioCapture";
import {
  AudioPlaybackError,
  BrowserAudioPlaybackController,
} from "@/services/audio/browserAudioPlayback";
import { encodePcm16LittleEndian } from "@/services/audio/pcmResampler";
import { LiveVoiceTransport } from "@/services/websocket/liveVoiceTransport";
import type { ServerVoiceEvent } from "@/services/websocket/voiceContracts";
import { useVoiceStore } from "@/stores/voiceStore";
import type { AnswerInputMode } from "@/types/interview";

export const VOICE_PHASE_TIMEOUTS_MS = {
  auth: 10_000,
  recordingInit: 8_000,
  initialPlayback: 30_000,
  drain: 5_000,
  finalization: 45_000,
  humanConfirmation: 300_000,
  evaluation: 60_000,
} as const;

const MAX_WS_BUFFERED_BYTES = 262_144;

export interface LiveVoiceSessionOptions {
  interviewId: string | null;
  accessToken: string | null;
  questionId: string | null;
  inputMode: AnswerInputMode;
  onTurnCompleted?: (ev: Extract<ServerVoiceEvent, { type: "interview_response" }>) => void;
  onReconciled?: () => void;
}

interface EventCtx {
  questionId: string | null;
  inputMode: AnswerInputMode;
  submissionInFlightRef: { current: boolean };
  clearTimer: () => void;
  scheduleTimeout: (ms: number, msg: string) => void;
  stopCapture: () => Promise<void> | undefined;
  playAudio: (b64: string) => Promise<void>;
  markRecordingReady: () => void;
  failRecordingReady: (msg: string) => void;
  markInitialAudioDone: () => void;
  failInitialAudio: (msg: string) => void;
  setPendingNextQuestionId: (qid: string | null) => void;
  markDeliveredNextQuestion: () => void;
  acceptPartialRevision: (revision: number) => boolean;
  resetTranscriptRevision: () => void;
  getLastConfirmedTranscript: () => string;
  resetRetryInFlight: () => void;
  reconcile: () => Promise<void>;
  onTurnCompleted?: (ev: Extract<ServerVoiceEvent, { type: "interview_response" }>) => void;
}

function applyVoiceServerEvent(ev: ServerVoiceEvent, ctx: EventCtx): void {
  const store = useVoiceStore.getState();
  if (ev.type === "session_ready") {
    store.setConnectionState("ready");
  } else if (ev.type === "recording_ready") {
    ctx.markRecordingReady();
  } else if (ev.type === "partial_transcript") {
    if (ctx.acceptPartialRevision(ev.revision)) {
      store.setPartialTranscript(ev.transcript);
    }
  } else if (ev.type === "final_transcript") {
    ctx.clearTimer();
    store.setFinalTranscript(ev.transcript);
    store.setRecordingState("evaluating");
    ctx.scheduleTimeout(VOICE_PHASE_TIMEOUTS_MS.evaluation, "Answer evaluation timed out.");
  } else if (ev.type === "transcript_confirmation_required") {
    ctx.clearTimer();
    store.setPendingConfirmation({
      interviewId: ev.interview_id,
      recordingId: ev.recording_id,
      questionId: ctx.questionId ?? "",
      revision: ev.revision,
      transcript: ev.transcript,
      expiresAtMs: Date.now() + VOICE_PHASE_TIMEOUTS_MS.humanConfirmation,
    });
    store.setRecordingState("awaiting_confirmation");
    ctx.scheduleTimeout(
      VOICE_PHASE_TIMEOUTS_MS.humanConfirmation,
      "Transcript confirmation timed out."
    );
  } else if (ev.type === "submission_started") {
    ctx.submissionInFlightRef.current = true;
    store.setRecordingState("evaluating");
  } else if (ev.type === "interview_response") {
    ctx.clearTimer();
    ctx.submissionInFlightRef.current = false;
    ctx.resetRetryInFlight();
    ctx.resetTranscriptRevision();
    store.setPendingConfirmation(null);
    store.setPendingRetry(null);
    store.setPartialTranscript("");
    store.setFinalTranscript("");
    ctx.setPendingNextQuestionId(ev.question_id);
    const nextState =
      ctx.inputMode === "voice_to_text" || ev.is_completed ? "completed" : "playing_audio";
    store.setRecordingState(nextState);
    ctx.onTurnCompleted?.(ev);
  } else if (ev.type === "audio_response") {
    store.setLastAudioWavBase64(ev.audio_content);
    ctx.markDeliveredNextQuestion();
    void ctx.playAudio(ev.audio_content).then(
      () => {
        ctx.markInitialAudioDone();
        if (useVoiceStore.getState().recordingState === "playing_audio") {
          store.setRecordingState("completed");
        }
      },
      (err: unknown) => {
        ctx.failInitialAudio(err instanceof Error ? err.message : "Audio playback cancelled.");
        if (useVoiceStore.getState().recordingState === "playing_audio") {
          store.setRecordingState("completed");
        }
      }
    );
  } else if (ev.type === "voice_fallback") {
    store.setFallbackMessage(ev.message);
    ctx.markInitialAudioDone();
    if (useVoiceStore.getState().recordingState === "playing_audio") {
      store.setRecordingState("completed");
    }
  } else if (ev.type === "error") {
    ctx.clearTimer();
    ctx.resetRetryInFlight();
    ctx.failRecordingReady(ev.message);
    ctx.failInitialAudio(ev.message);
    if (ev.retryable_evaluation && ev.submission_id && ev.question_id && ev.recording_id) {
      store.setPendingConfirmation(null);
      store.setPendingRetry({
        interviewId: store.pendingConfirmation?.interviewId ?? "",
        submissionId: ev.submission_id,
        questionId: ev.question_id,
        recordingId: ev.recording_id,
        transcript: ctx.getLastConfirmedTranscript(),
      });
    }
    store.setErrorMessage(ev.message);
    store.setRecordingState("failed");
    void ctx.stopCapture();
  } else if (ev.type === "session_closed") {
    ctx.clearTimer();
    ctx.failRecordingReady("Voice connection closed before recording started.");
    ctx.failInitialAudio("Voice connection closed before audio completed.");
    if (ctx.submissionInFlightRef.current) void ctx.reconcile();
  }
}

async function beginCaptureStream(
  transport: LiveVoiceTransport,
  questionId: string,
  inputMode: Exclude<AnswerInputMode, "text_to_text">,
  consentAccepted: boolean,
  captureRef: { current: BrowserAudioCapture | null },
  waitForReady: () => Promise<void>,
  waitForInitialAudio: () => Promise<void>
): Promise<void> {
  const store = useVoiceStore.getState();
  const stopWithError = (msg: string) => {
    store.setErrorMessage(msg);
    store.setRecordingState("failed");
    transport.send({ type: "stop_recording", question_id: questionId });
  };
  const capture = new BrowserAudioCapture({
    consentAccepted,
    canSend: () =>
      transport.isAuthenticated() && transport.getBufferedAmount() <= MAX_WS_BUFFERED_BYTES,
    onOverflow: (err) => stopWithError(err.message),
    onTransportError: (err) => stopWithError(err.message),
  });
  captureRef.current = capture;
  transport.send({
    type: "start_recording",
    question_id: questionId,
    input_mode: inputMode,
    consent_accepted: consentAccepted,
    sample_rate: 16000,
    channels: 1,
    require_recording_ready: true,
  });
  await Promise.all([waitForReady(), waitForInitialAudio()]);
  if (useVoiceStore.getState().recordingState === "failed") return;
  if (useVoiceStore.getState().recordingState === "cancelled") return;
  store.setRecordingState("recording");
  await capture.startCapture((pcm16) => {
    store.setSimulatedLevel(capture.getInputLevel());
    transport.sendBinary(encodePcm16LittleEndian(pcm16));
  });
}

export function useLiveVoiceSession(options: LiveVoiceSessionOptions) {
  const { interviewId, accessToken, questionId, inputMode, onTurnCompleted, onReconciled } =
    options;
  const transportRef = useRef<LiveVoiceTransport | null>(null);
  const captureRef = useRef<BrowserAudioCapture | null>(null);
  const playbackRef = useRef<BrowserAudioPlaybackController | null>(null);
  const phaseTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const flagsRef = useRef({
    manualSent: false,
    confirmSent: false,
    inFlight: false,
    retryInFlight: false,
  });
  const inFlightProxy = useRef(false);
  const lastConfirmedTranscriptRef = useRef<string>("");
  const readyWaiterRef = useRef<{ resolve: () => void; reject: (err: Error) => void } | null>(null);
  const initialAudioWaiterRef = useRef<{
    resolve: () => void;
    reject: (err: Error) => void;
  } | null>(null);
  const deliveredAudioQuestionsRef = useRef<Set<string>>(new Set());
  const pendingNextQuestionIdRef = useRef<string | null>(null);
  const lastTranscriptRevisionRef = useRef<number>(0);

  const playAudio = useCallback(async (b64: string): Promise<void> => {
    const player = playbackRef.current ?? new BrowserAudioPlaybackController();
    playbackRef.current = player;
    try {
      await player.playWavBase64(b64);
    } catch (err: unknown) {
      if (err instanceof AudioPlaybackError && err.code === "playback_cancelled") {
        throw err;
      }
      const msg = err instanceof Error ? err.message : "Audio playback failed; click Play Audio.";
      useVoiceStore.getState().setFallbackMessage(msg);
    }
  }, []);

  const clearTimer = useCallback(() => {
    if (phaseTimerRef.current) {
      clearTimeout(phaseTimerRef.current);
      phaseTimerRef.current = null;
    }
  }, []);

  const scheduleTimeout = useCallback(
    (ms: number, message: string) => {
      clearTimer();
      phaseTimerRef.current = setTimeout(() => {
        const store = useVoiceStore.getState();
        store.setErrorMessage(message);
        store.setRecordingState("failed");
        void captureRef.current?.stopCapture();
      }, ms);
    },
    [clearTimer]
  );

  const reconcileUnknownOutcome = useCallback(async () => {
    if (!interviewId) return;
    await getInterviewStatus(interviewId).catch(() => undefined);
    inFlightProxy.current = false;
    onReconciled?.();
  }, [interviewId, onReconciled]);

  const startRecording = useCallback(
    async (consentAccepted: boolean) => {
      if (!interviewId || !accessToken || !questionId || inputMode === "text_to_text") return;
      const store = useVoiceStore.getState();
      flagsRef.current = {
        manualSent: false,
        confirmSent: false,
        inFlight: false,
        retryInFlight: false,
      };
      inFlightProxy.current = false;
      store.setErrorMessage(null);
      store.setFallbackMessage(null);
      store.setPartialTranscript("");
      store.setFinalTranscript("");
      lastTranscriptRevisionRef.current = 0;
      store.setPendingConfirmation(null);
      store.setPendingRetry(null);
      store.setRecordingState("requesting_permission");
      const transport =
        transportRef.current ?? new LiveVoiceTransport(VOICE_PHASE_TIMEOUTS_MS.auth);
      transportRef.current = transport;
      const waitForReady = () =>
        new Promise<void>((resolve, reject) => {
          const timer = setTimeout(() => {
            readyWaiterRef.current = null;
            reject(new Error("Speech provider initialization timed out."));
          }, VOICE_PHASE_TIMEOUTS_MS.recordingInit);
          readyWaiterRef.current = {
            resolve: () => {
              clearTimeout(timer);
              resolve();
            },
            reject: (err: Error) => {
              clearTimeout(timer);
              reject(err);
            },
          };
        });
      const waitForInitialAudio = () => {
        if (inputMode !== "voice_to_voice") return Promise.resolve();
        if (questionId && deliveredAudioQuestionsRef.current.has(questionId)) {
          return Promise.resolve();
        }
        return new Promise<void>((resolve, reject) => {
          const timer = setTimeout(() => {
            initialAudioWaiterRef.current = null;
            resolve();
          }, VOICE_PHASE_TIMEOUTS_MS.initialPlayback);
          initialAudioWaiterRef.current = {
            resolve: () => {
              clearTimeout(timer);
              resolve();
            },
            reject: (err: Error) => {
              clearTimeout(timer);
              reject(err);
            },
          };
        });
      };
      try {
        if (!transport.isAuthenticated()) {
          store.setConnectionState("connecting");
          await transport.connectAndAuthenticate(interviewId, accessToken, (ev) =>
            applyVoiceServerEvent(ev, {
              questionId,
              inputMode,
              submissionInFlightRef: inFlightProxy,
              clearTimer,
              scheduleTimeout,
              stopCapture: () => captureRef.current?.stopCapture(),
              playAudio,
              markRecordingReady: () => {
                readyWaiterRef.current?.resolve();
                readyWaiterRef.current = null;
              },
              failRecordingReady: (msg: string) => {
                readyWaiterRef.current?.reject(new Error(msg));
                readyWaiterRef.current = null;
              },
              markInitialAudioDone: () => {
                initialAudioWaiterRef.current?.resolve();
                initialAudioWaiterRef.current = null;
              },
              failInitialAudio: (msg: string) => {
                initialAudioWaiterRef.current?.reject(new Error(msg));
                initialAudioWaiterRef.current = null;
              },
              setPendingNextQuestionId: (qid: string | null) => {
                pendingNextQuestionIdRef.current = qid;
              },
              markDeliveredNextQuestion: () => {
                if (pendingNextQuestionIdRef.current) {
                  deliveredAudioQuestionsRef.current.add(pendingNextQuestionIdRef.current);
                  pendingNextQuestionIdRef.current = null;
                }
              },
              acceptPartialRevision: (rev: number) => {
                if (rev < lastTranscriptRevisionRef.current) return false;
                lastTranscriptRevisionRef.current = rev;
                return true;
              },
              resetTranscriptRevision: () => {
                lastTranscriptRevisionRef.current = 0;
              },
              getLastConfirmedTranscript: () => lastConfirmedTranscriptRef.current,
              resetRetryInFlight: () => {
                flagsRef.current.retryInFlight = false;
              },
              reconcile: reconcileUnknownOutcome,
              onTurnCompleted,
            })
          );
        }
        playbackRef.current?.stopPlayback();
        await beginCaptureStream(
          transport,
          questionId,
          inputMode,
          consentAccepted,
          captureRef,
          waitForReady,
          waitForInitialAudio
        );
      } catch (err) {
        if (useVoiceStore.getState().recordingState === "cancelled") return;
        const msg = err instanceof Error ? err.message : "Failed to initialize recording.";
        store.setErrorMessage(msg);
        store.setRecordingState("failed");
        await captureRef.current?.stopCapture();
        transportRef.current?.disconnect();
        transportRef.current = null;
      }
    },
    [
      accessToken,
      clearTimer,
      inputMode,
      interviewId,
      onTurnCompleted,
      playAudio,
      questionId,
      reconcileUnknownOutcome,
      scheduleTimeout,
    ]
  );

  const manualComplete = useCallback(async () => {
    if (!questionId || flagsRef.current.manualSent) return;
    flagsRef.current.manualSent = true;
    const store = useVoiceStore.getState();
    store.setRecordingState("draining");
    try {
      await captureRef.current?.flushAndStop();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to drain pending audio.";
      store.setErrorMessage(msg);
      store.setRecordingState("failed");
      transportRef.current?.send({ type: "stop_recording", question_id: questionId });
      return;
    }
    store.setRecordingState("finalizing");
    transportRef.current?.send({ type: "manual_complete", question_id: questionId });
    scheduleTimeout(VOICE_PHASE_TIMEOUTS_MS.finalization, "Transcript finalization timed out.");
  }, [questionId, scheduleTimeout]);

  const confirmTranscript = useCallback(
    (editedText?: string) => {
      const store = useVoiceStore.getState();
      const pending = store.pendingConfirmation;
      if (
        !pending ||
        flagsRef.current.confirmSent ||
        store.recordingState !== "awaiting_confirmation"
      ) {
        return;
      }
      if (pending.expiresAtMs !== undefined && Date.now() >= pending.expiresAtMs) {
        clearTimer();
        store.setErrorMessage("Transcript confirmation timed out.");
        store.setRecordingState("failed");
        return;
      }
      clearTimer();
      flagsRef.current.confirmSent = true;
      const finalTxt = editedText?.trim() || pending.transcript;
      lastConfirmedTranscriptRef.current = finalTxt;
      store.setRecordingState("evaluating");
      transportRef.current?.send({
        type: "confirm_transcript",
        interview_id: pending.interviewId,
        recording_id: pending.recordingId,
        question_id: pending.questionId,
        revision: pending.revision,
        transcript: finalTxt,
      });
      scheduleTimeout(VOICE_PHASE_TIMEOUTS_MS.evaluation, "Answer evaluation timed out.");
    },
    [clearTimer, scheduleTimeout]
  );

  const retryEvaluation = useCallback(() => {
    const store = useVoiceStore.getState();
    const retry = store.pendingRetry;
    if (
      !retry ||
      !interviewId ||
      flagsRef.current.retryInFlight ||
      store.recordingState === "evaluating"
    ) {
      return;
    }
    clearTimer();
    flagsRef.current.retryInFlight = true;
    store.setErrorMessage(null);
    store.setRecordingState("evaluating");
    transportRef.current?.send({
      type: "retry_evaluation",
      interview_id: retry.interviewId || interviewId,
      submission_id: retry.submissionId,
      question_id: retry.questionId,
      recording_id: retry.recordingId,
    });
    scheduleTimeout(VOICE_PHASE_TIMEOUTS_MS.evaluation, "Answer evaluation timed out.");
  }, [clearTimer, interviewId, scheduleTimeout]);

  const cancelRecording = useCallback(async () => {
    clearTimer();
    useVoiceStore.getState().setRecordingState("cancelled");
    playbackRef.current?.stopPlayback();
    readyWaiterRef.current?.reject(new Error("Recording cancelled."));
    readyWaiterRef.current = null;
    initialAudioWaiterRef.current?.reject(new Error("Recording cancelled."));
    initialAudioWaiterRef.current = null;
    await captureRef.current?.stopCapture();
    if (questionId) transportRef.current?.send({ type: "stop_recording", question_id: questionId });
  }, [clearTimer, questionId]);

  const cleanupAll = useCallback(() => {
    clearTimer();
    playbackRef.current?.stopPlayback();
    void captureRef.current?.stopCapture();
    transportRef.current?.disconnect();
  }, [clearTimer]);

  useEffect(() => () => cleanupAll(), [cleanupAll]);

  return {
    startRecording,
    manualComplete,
    confirmTranscript,
    retryEvaluation,
    cancelRecording,
    playAudio,
    stopPlayback: () => playbackRef.current?.stopPlayback(),
    reconcileUnknownOutcome,
  };
}
