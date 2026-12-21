import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronDown, Clock, LogOut, Send } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { AiAvatar } from "@/components/common/AiAvatar";
import { ErrorStateCard } from "@/components/feedback/ErrorStateCard";
import { AppShell } from "@/components/layout/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { VoiceControlsPanel } from "@/features/voice/VoiceControlsPanel";
import { ApiClientError } from "@/services/api/client";
import { getInterviewStatus, submitAnswer } from "@/services/api/interviewApi";
import { MockVoiceTransport } from "@/services/websocket/mockVoiceTransport";
import { useSessionStore } from "@/stores/sessionStore";
import { useVoiceStore } from "@/stores/voiceStore";
import type {
  AnswerInputMode,
  CandidateQuestionPayload,
  InterviewStatusResponse,
} from "@/types/interview";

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
            <p className="font-semibold text-[var(--text-primary)]">Turn Feedback</p>
            <p className="text-[var(--text-secondary)]">{feedback}</p>
          </div>
        )}
        {explanation && (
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
  questionId: string
) {
  const inputMode = useSessionStore((s) => s.inputMode);
  const voice = useVoiceStore();
  const transportRef = useRef<MockVoiceTransport | null>(null);
  useEffect(() => {
    if (!interviewId || !accessToken || inputMode === "text_to_text") return;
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
  onSubmit,
}: {
  text: string;
  onChange: (v: string) => void;
  isPending: boolean;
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

function useLiveInterviewController() {
  const navigate = useNavigate();
  const qc = useQueryClient();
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
  const q = statusQuery.data?.current_question;
  const qid = q?.question_id ?? "q_demo_3";
  const transportRef = useMockVoiceSession(interviewId, accessToken, qid);
  const submitMutation = useMutation({
    mutationFn: (p: { text: string; manualVoice: boolean }) =>
      submitAnswer(interviewId!, {
        question_id: qid,
        submission_id: `sub_${Date.now()}`,
        candidate_answer: p.text,
        input_mode: inputMode,
        is_finalized: true,
        was_manual_completion: p.manualVoice,
      }),
    onSuccess: (res) => {
      setAnswerText("");
      voice.resetVoiceTurn();
      setFeedback(res.candidate_safe_feedback);
      setExplanation(res.adaptive_decision_explanation);
      void qc.invalidateQueries({ queryKey: ["interview-status", interviewId] });
      if (res.is_completed) {
        void qc.invalidateQueries({ queryKey: ["interview-report", interviewId] });
        navigate("/assessment");
      }
    },
    onError: (err) =>
      toast.error(err instanceof ApiClientError ? err.message : "Submission failed."),
  });
  return {
    interviewId,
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
    navigate,
  };
}

export function LiveInterviewPage() {
  const ctrl = useLiveInterviewController();
  if (!ctrl.interviewId)
    return (
      <AppShell title="Live Interview">
        <ErrorStateCard kind="invalid_session" />
      </AppShell>
    );
  if (ctrl.statusQuery.isError) {
    const err = ctrl.statusQuery.error as ApiClientError;
    return (
      <AppShell title="Live Interview">
        <ErrorStateCard
          kind={
            err.status === 429
              ? "quota_exhausted"
              : err.status === 401
                ? "session_expired"
                : "backend_unavailable"
          }
          onRetry={() => void ctrl.statusQuery.refetch()}
        />
      </AppShell>
    );
  }
  return (
    <AppShell title="Live Multimodal Interview">
      <div className="grid gap-5 lg:grid-cols-12">
        <TimelineSidebar data={ctrl.statusQuery.data} />
        <Card className="space-y-5 lg:col-span-6">
          <QuestionHeader
            q={ctrl.q}
            elapsed={ctrl.elapsed}
            completedRounds={ctrl.statusQuery.data?.completed_scored_rounds ?? 0}
          />
          {ctrl.inputMode !== "text_to_text" ? (
            <VoicePanelAdapter
              qid={ctrl.qid}
              mode={ctrl.inputMode}
              transportRef={ctrl.transportRef}
              onConfirm={(text) => ctrl.submitMutation.mutate({ text, manualVoice: true })}
            />
          ) : (
            <TextAnswerBox
              text={ctrl.answerText}
              onChange={ctrl.setAnswerText}
              isPending={ctrl.submitMutation.isPending}
              onSubmit={(text) => ctrl.submitMutation.mutate({ text, manualVoice: false })}
            />
          )}
        </Card>
        <FeedbackSidebar
          feedback={ctrl.feedback}
          explanation={ctrl.explanation}
          onExit={() => ctrl.navigate("/dashboard")}
        />
      </div>
    </AppShell>
  );
}
