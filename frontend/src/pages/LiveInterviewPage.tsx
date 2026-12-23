import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronDown, Clock, LogOut, Send } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { AiAvatar } from "@/components/common/AiAvatar";
import { ErrorStateCard } from "@/components/feedback/ErrorStateCard";
import { AppShell } from "@/components/layout/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { appEnv } from "@/config/env";
import { useLiveVoiceSession } from "@/features/voice/useLiveVoiceSession";
import { VoiceControlsPanel } from "@/features/voice/VoiceControlsPanel";
import { ApiClientError } from "@/services/api/client";
import { isUnknownSubmissionOutcome, mapApiErrorToKind } from "@/services/api/errorMapping";
import { getInterviewStatus, submitAnswer } from "@/services/api/interviewApi";
import { MockVoiceTransport } from "@/services/websocket/mockVoiceTransport";
import { useSessionStore } from "@/stores/sessionStore";
import { useVoiceStore } from "@/stores/voiceStore";
import type {
  AnswerInputMode,
  CandidateQuestionPayload,
  InterviewStatus,
  InterviewStatusResponse,
  SubmitAnswerResponse,
} from "@/types/interview";

const TERMINAL_STATUSES: ReadonlySet<InterviewStatus> = new Set([
  "completed",
  "questions_exhausted",
  "incomplete",
  "failed",
]);

function makeStableSubmissionId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `sub_${crypto.randomUUID().replace(/-/g, "")}`;
  }
  return `sub_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function formatElapsed(sec: number): string {
  return `${Math.floor(sec / 60)
    .toString()
    .padStart(2, "0")}:${(sec % 60).toString().padStart(2, "0")}`;
}

function TimelineSidebar({ data }: { data?: InterviewStatusResponse }) {
  const [open, setOpen] = useState(false);
  return (
    <Card className="space-y-3 lg:col-span-3">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between text-left lg:pointer-events-none"
      >
        <CardTitle className="text-sm">
          Interview Timeline ({data?.completed_scored_rounds ?? 0}/{data?.planned_rounds ?? 8})
        </CardTitle>
        <ChevronDown
          className={`h-4 w-4 transition-transform lg:hidden ${open ? "rotate-180" : ""}`}
        />
      </button>
      <div className={`space-y-2 ${open ? "block" : "hidden lg:block"}`}>
        {(data?.conversation_history ?? []).map((t, idx) => (
          <div
            key={`${t.question_id}-${t.round_number}-${idx}`}
            className="rounded-xl bg-[var(--surface-muted)] p-2.5 text-xs"
          >
            <div className="flex justify-between font-medium">
              <span>Round {t.round_number}</span>
              <span>{t.difficulty}</span>
            </div>
            <p className="mt-1 text-[var(--text-secondary)]">{t.candidate_safe_explanation}</p>
          </div>
        ))}
      </div>
    </Card>
  );
}

function FeedbackSidebar({
  feedback,
  explanation,
  onExit,
}: {
  feedback: string | null;
  explanation: string | null;
  onExit: () => void;
}) {
  const inputMode = useSessionStore((s) => s.inputMode);
  const [open, setOpen] = useState(true);
  return (
    <Card className="space-y-4 lg:col-span-3">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between text-left lg:pointer-events-none"
      >
        <CardTitle className="text-sm">Session & Feedback</CardTitle>
        <ChevronDown
          className={`h-4 w-4 transition-transform lg:hidden ${open ? "rotate-180" : ""}`}
        />
      </button>
      <div className={`space-y-3 ${open ? "block" : "hidden lg:block"}`}>
        <CardDescription className="text-xs">Mode: {inputMode}</CardDescription>
        {feedback && (
          <div className="space-y-1 rounded-xl bg-[var(--surface-muted)] p-3 text-xs">
            <p className="font-semibold text-[var(--text-primary)]">Previous Round Feedback</p>
            <p className="text-[var(--text-secondary)]">{feedback}</p>
          </div>
        )}
        {explanation && explanation.trim() !== (feedback ?? "").trim() && (
          <div className="space-y-1 rounded-xl bg-[var(--primary)]/10 p-3 text-xs">
            <p className="font-semibold text-[var(--primary)]">Adaptive Explanation</p>
            <p className="text-[var(--text-secondary)]">{explanation}</p>
          </div>
        )}
        <Button variant="secondary" size="sm" onClick={onExit} className="w-full sm:w-auto">
          <LogOut className="h-4 w-4" /> Pause & Exit
        </Button>
      </div>
    </Card>
  );
}

function useMockVoiceSession(
  interviewId: string | null,
  accessToken: string | null,
  questionId: string | null
) {
  const inputMode = useSessionStore((s) => s.inputMode);
  const voice = useVoiceStore();
  const transportRef = useRef<MockVoiceTransport | null>(null);
  useEffect(() => {
    if (!appEnv.VITE_ENABLE_MOCKS) return;
    if (!interviewId || !accessToken || !questionId || inputMode === "text_to_text") return;
    const transport = new MockVoiceTransport();
    transportRef.current = transport;
    voice.setConnectionState("connecting");
    transport.connect(interviewId, accessToken, (ev) => {
      if (ev.type === "session_ready") voice.setConnectionState("ready");
      if (ev.type === "partial_transcript") {
        voice.setPartialTranscript(ev.transcript);
        voice.setSimulatedLevel(78);
      }
      if (ev.type === "transcript_confirmation_required") {
        voice.setRecordingState("awaiting_confirmation");
        voice.setPendingConfirmation({
          interviewId: ev.interview_id,
          recordingId: ev.recording_id,
          questionId,
          revision: ev.revision,
          transcript: ev.transcript,
        });
      }
    });
    return () => {
      transport.disconnect();
      voice.resetVoiceTurn();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [interviewId, accessToken, inputMode, questionId]);
  return transportRef;
}

function QuestionHeader({
  q,
  elapsed,
  completedRounds,
}: {
  q?: CandidateQuestionPayload | null;
  elapsed: number;
  completedRounds: number;
}) {
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <AiAvatar active />
        <div className="flex items-center gap-2">
          <Badge tone="primary">{q?.difficulty ?? "medium"}</Badge>
          <Badge tone="neutral">
            <Clock className="h-3 w-3" /> {formatElapsed(elapsed)}
          </Badge>
        </div>
      </div>
      <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface-muted)] p-4 sm:p-5">
        <p className="text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
          Current Question (Round {q?.round_number ?? completedRounds + 1})
        </p>
        <p className="mt-2 text-base font-semibold text-[var(--text-primary)]">
          {q?.question_text ?? "Loading active question..."}
        </p>
      </div>
    </>
  );
}

function TextAnswerBox({
  text,
  onChange,
  isPending,
  submissionError,
  onSubmit,
}: {
  text: string;
  onChange: (v: string) => void;
  isPending: boolean;
  submissionError?: string | null;
  onSubmit: (text: string) => void;
}) {
  return (
    <div className="space-y-3">
      <textarea
        rows={5}
        value={text}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Write your technical answer here..."
        className="w-full rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3 text-sm text-[var(--text-primary)]"
      />
      {submissionError ? (
        <div
          role="alert"
          className="space-y-2 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-[var(--text-primary)]"
        >
          <p className="font-medium">{submissionError}</p>
          <p className="text-[var(--text-secondary)]">
            Retrying a failed answer evaluation may consume another generation request.
          </p>
          <Button
            type="button"
            variant="secondary"
            disabled={!text.trim() || isPending}
            onClick={() => onSubmit(text.trim())}
          >
            Retry Evaluation
          </Button>
        </div>
      ) : null}
      <Button
        disabled={!text.trim() || isPending}
        onClick={() => onSubmit(text.trim())}
        className="w-full sm:w-auto"
      >
        <Send className="h-4 w-4" /> {isPending ? "Evaluating..." : "Finish Answer"}
      </Button>
    </div>
  );
}

function VoicePanelAdapter({
  qid,
  mode,
  transportRef,
  onConfirm,
}: {
  qid: string;
  mode: Exclude<AnswerInputMode, "text_to_text">;
  transportRef: React.RefObject<MockVoiceTransport | null>;
  onConfirm: (text: string) => void;
}) {
  const voice = useVoiceStore();
  return (
    <VoiceControlsPanel
      onStartRecording={() => {
        voice.setRecordingState("recording");
        voice.setSimulatedLevel(65);
        transportRef.current?.send({
          type: "start_recording",
          question_id: qid,
          input_mode: mode,
          consent_accepted: true,
          sample_rate: 16000,
          channels: 1,
        });
      }}
      onFinishAnswer={() => {
        voice.setRecordingState("finalizing");
        transportRef.current?.send({ type: "manual_complete", question_id: qid });
      }}
      onCancelRecording={() => {
        transportRef.current?.send({ type: "stop_recording", question_id: qid });
        voice.resetVoiceTurn();
      }}
      onConfirmTranscript={onConfirm}
      onReplayAudio={() => toast.info("Audio replay is available when WAV response is received.")}
    />
  );
}

function useElapsedSeconds(): number {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => setElapsed((e) => e + 1), 1000);
    return () => window.clearInterval(id);
  }, []);
  return elapsed;
}

function TerminalInterviewCard({ data }: { data: InterviewStatusResponse }) {
  const isExhausted = data.interview_status === "questions_exhausted";
  const isCompleted = data.interview_status === "completed";
  const title = isExhausted
    ? "Available Questions Exhausted"
    : isCompleted
      ? "Interview Completed"
      : `Interview ${data.interview_status}`;
  const detail = isExhausted
    ? `This interview ended early after ${data.completed_scored_rounds} of ${data.planned_rounds} planned rounds because no further questions are available.`
    : `Completed ${data.completed_scored_rounds} of ${data.planned_rounds} planned rounds.`;
  return (
    <div className="space-y-4 rounded-2xl border border-[var(--border)] bg-[var(--surface-muted)] p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <CardTitle className="text-base">{title}</CardTitle>
        <Badge tone={isCompleted ? "success" : "warning"}>
          {data.completed_scored_rounds}/{data.planned_rounds} Rounds
        </Badge>
      </div>
      <CardDescription>{detail}</CardDescription>
      <div className="flex flex-wrap gap-2">
        {data.report_available ? (
          <Link to="/assessment">
            <Button size="sm">View Assessment Report</Button>
          </Link>
        ) : (
          <Badge tone="neutral">Assessment report not available</Badge>
        )}
        <Link to="/dashboard">
          <Button size="sm" variant="secondary">
            Command Center
          </Button>
        </Link>
      </div>
    </div>
  );
}

function useStableSubmissionId(interviewId: string | null) {
  const submissionRef = useRef<{ key: string; id: string } | null>(null);
  const getId = (activeQid: string) => {
    const key = `${interviewId ?? ""}:${activeQid}`;
    if (!submissionRef.current || submissionRef.current.key !== key) {
      submissionRef.current = { key, id: makeStableSubmissionId() };
    }
    return submissionRef.current.id;
  };
  const reset = () => {
    submissionRef.current = null;
  };
  return { getId, reset };
}

interface TurnSyncPayload {
  interview_status: string;
  completed_scored_rounds: number;
  planned_rounds: number;
  candidate_safe_feedback: string;
  adaptive_decision_explanation: string;
  is_completed: boolean;
  next_question?: CandidateQuestionPayload | null;
  question_id?: string | null;
  next_question_text?: string | null;
  difficulty?: string | null;
  round_number?: number | null;
}

function resolveNextQuestion(
  p: TurnSyncPayload,
  fallbackDiff: string | null
): CandidateQuestionPayload | null {
  if (p.is_completed || p.interview_status === "questions_exhausted") return null;
  if (p.next_question !== undefined) return p.next_question;
  if (p.question_id && p.next_question_text && p.round_number) {
    return {
      question_id: p.question_id,
      question_text: p.next_question_text,
      difficulty: p.difficulty ?? fallbackDiff ?? "medium",
      round_number: p.round_number,
    };
  }
  return null;
}

function applyTurnSyncToCache(
  qc: ReturnType<typeof useQueryClient>,
  interviewId: string | null,
  p: TurnSyncPayload
): void {
  if (!interviewId) return;
  void qc.cancelQueries({ queryKey: ["interview-status", interviewId] });
  qc.setQueryData<InterviewStatusResponse>(["interview-status", interviewId], (prev) => {
    if (!prev) return prev;
    if (prev.is_completed || TERMINAL_STATUSES.has(prev.interview_status)) return prev;
    if (p.completed_scored_rounds < prev.completed_scored_rounds) return prev;
    const nextQ = resolveNextQuestion(p, prev.current_difficulty);
    return {
      ...prev,
      interview_status: p.interview_status as InterviewStatus,
      completed_scored_rounds: p.completed_scored_rounds,
      planned_rounds: p.planned_rounds,
      is_completed: p.is_completed,
      report_available: prev.report_available || p.is_completed,
      current_question: nextQ,
      current_difficulty: nextQ?.difficulty ?? prev.current_difficulty,
    };
  });
}

function useAnswerMutation(
  interviewId: string | null,
  qid: string | null,
  inputMode: AnswerInputMode,
  onConfirmed: (res: SubmitAnswerResponse) => void
) {
  const qc = useQueryClient();
  const sub = useStableSubmissionId(interviewId);
  const inFlightRef = useRef(false);
  const mutation = useMutation({
    retry: false,
    mutationFn: (p: { text: string; manualVoice: boolean }) => {
      if (!interviewId || !qid) throw new Error("No active question available.");
      return submitAnswer(interviewId, {
        question_id: qid,
        submission_id: sub.getId(qid),
        candidate_answer: p.text,
        input_mode: inputMode,
        is_finalized: true,
        was_manual_completion: p.manualVoice,
      });
    },
    onSuccess: (res) => {
      sub.reset();
      applyTurnSyncToCache(qc, interviewId, res);
      onConfirmed(res);
      void qc.invalidateQueries({ queryKey: ["interview-status", interviewId] });
      if (res.is_completed)
        void qc.invalidateQueries({ queryKey: ["interview-report", interviewId] });
    },
    onError: (err) => {
      toast.error(err instanceof ApiClientError ? err.message : "Submission failed.");
      if (isUnknownSubmissionOutcome(err) && interviewId) {
        void qc.invalidateQueries({ queryKey: ["interview-status", interviewId] });
      }
    },
    onSettled: () => {
      inFlightRef.current = false;
    },
  });
  const submitSafely = (p: { text: string; manualVoice: boolean }) => {
    if (inFlightRef.current || mutation.isPending) return;
    inFlightRef.current = true;
    mutation.mutate(p);
  };
  return { ...mutation, submitSafely };
}

function LiveVoicePanelAdapter({
  qid,
  mode,
  interviewId,
  accessToken,
  onTurnCompleted,
  onReconciled,
}: {
  qid: string;
  mode: Exclude<AnswerInputMode, "text_to_text">;
  interviewId: string | null;
  accessToken: string | null;
  onTurnCompleted: (ev: TurnSyncPayload) => void;
  onReconciled: () => void;
}) {
  const { consentAccepted, setConsentAccepted, setInputMode } = useSessionStore();
  const voice = useVoiceStore();
  const session = useLiveVoiceSession({
    interviewId,
    accessToken,
    questionId: qid,
    inputMode: mode,
    onTurnCompleted,
    onReconciled,
  });
  return (
    <VoiceControlsPanel
      consentAccepted={consentAccepted}
      onToggleConsent={setConsentAccepted}
      onStartRecording={() => void session.startRecording(consentAccepted)}
      onFinishAnswer={() => void session.manualComplete()}
      onCancelRecording={() => void session.cancelRecording()}
      onConfirmTranscript={(text) => session.confirmTranscript(text)}
      onRetryEvaluation={() => session.retryEvaluation()}
      onReplayAudio={() => {
        if (voice.lastAudioWavBase64) session.playAudio(voice.lastAudioWavBase64);
      }}
      onSwitchToText={() => setInputMode("text_to_text")}
    />
  );
}

function useLiveInterviewController() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { interviewId, accessToken, inputMode } = useSessionStore();
  const voice = useVoiceStore();
  const elapsed = useElapsedSeconds();
  const [answerText, setAnswerText] = useState("");
  const [feedback, setFeedback] = useState<string | null>(null);
  const [explanation, setExplanation] = useState<string | null>(null);
  const statusQuery = useQuery({
    queryKey: ["interview-status", interviewId],
    queryFn: () => getInterviewStatus(interviewId!),
    enabled: Boolean(interviewId),
    retry: false,
  });
  const q = statusQuery.data?.current_question ?? null;
  const qid = q?.question_id ?? null;
  const transportRef = useMockVoiceSession(interviewId, accessToken, qid);
  const onTurnDone = useCallback(
    (res: TurnSyncPayload) => {
      setAnswerText("");
      if (inputMode === "text_to_text") voice.resetVoiceTurn();
      applyTurnSyncToCache(queryClient, interviewId, res);
      setFeedback(res.candidate_safe_feedback);
      setExplanation(res.adaptive_decision_explanation);
      void queryClient.invalidateQueries({ queryKey: ["interview-status", interviewId] });
      if (res.is_completed) navigate("/assessment");
    },
    [inputMode, interviewId, navigate, queryClient, voice]
  );
  const submitMutation = useAnswerMutation(interviewId, qid, inputMode, onTurnDone);
  return {
    interviewId,
    accessToken,
    inputMode,
    statusQuery,
    q,
    qid,
    elapsed,
    answerText,
    setAnswerText,
    feedback,
    explanation,
    transportRef,
    submitMutation,
    onTurnDone,
    navigate,
  };
}

function InterviewMainCard({
  ctrl,
  statusData,
}: {
  ctrl: ReturnType<typeof useLiveInterviewController>;
  statusData?: InterviewStatusResponse;
}) {
  const isTerminal = Boolean(
    statusData && (TERMINAL_STATUSES.has(statusData.interview_status) || !ctrl.q)
  );
  return (
    <Card className="space-y-5 lg:col-span-6">
      {isTerminal && statusData ? (
        <TerminalInterviewCard data={statusData} />
      ) : (
        <>
          <QuestionHeader
            q={ctrl.q}
            elapsed={ctrl.elapsed}
            completedRounds={statusData?.completed_scored_rounds ?? 0}
          />
          {ctrl.inputMode !== "text_to_text" && ctrl.qid ? (
            appEnv.VITE_ENABLE_MOCKS ? (
              <VoicePanelAdapter
                qid={ctrl.qid}
                mode={ctrl.inputMode}
                transportRef={ctrl.transportRef}
                onConfirm={(text) => ctrl.submitMutation.submitSafely({ text, manualVoice: true })}
              />
            ) : (
              <LiveVoicePanelAdapter
                qid={ctrl.qid}
                mode={ctrl.inputMode}
                interviewId={ctrl.interviewId}
                accessToken={ctrl.accessToken}
                onTurnCompleted={ctrl.onTurnDone}
                onReconciled={() => void ctrl.statusQuery.refetch()}
              />
            )
          ) : (
            <TextAnswerBox
              text={ctrl.answerText}
              onChange={ctrl.setAnswerText}
              isPending={ctrl.submitMutation.isPending || !ctrl.qid}
              submissionError={
                ctrl.submitMutation.isError
                  ? ctrl.submitMutation.error instanceof ApiClientError
                    ? ctrl.submitMutation.error.message
                    : "Submission failed."
                  : null
              }
              onSubmit={(text) => ctrl.submitMutation.submitSafely({ text, manualVoice: false })}
            />
          )}
        </>
      )}
    </Card>
  );
}

export function LiveInterviewPage() {
  const ctrl = useLiveInterviewController();
  if (!ctrl.interviewId)
    return (
      <AppShell title="Live Interview">
        <ErrorStateCard kind="invalid_session" />
      </AppShell>
    );
  if (ctrl.statusQuery.isError)
    return (
      <AppShell title="Live Interview">
        <ErrorStateCard
          kind={mapApiErrorToKind(ctrl.statusQuery.error)}
          onRetry={() => void ctrl.statusQuery.refetch()}
        />
      </AppShell>
    );
  return (
    <AppShell title="Live Multimodal Interview">
      <div className="grid gap-5 lg:grid-cols-12">
        <TimelineSidebar data={ctrl.statusQuery.data} />
        <InterviewMainCard ctrl={ctrl} statusData={ctrl.statusQuery.data} />
        <FeedbackSidebar
          feedback={ctrl.feedback}
          explanation={ctrl.explanation}
          onExit={() => ctrl.navigate("/dashboard")}
        />
      </div>
    </AppShell>
  );
}
