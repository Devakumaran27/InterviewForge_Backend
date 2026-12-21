import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Mic, Play, Volume2 } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { ErrorStateCard } from "@/components/feedback/ErrorStateCard";
import { AppShell } from "@/components/layout/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { appEnv } from "@/config/env";
import { mapApiErrorToKind } from "@/services/api/errorMapping";
import { getInterviewStatus, startInterview } from "@/services/api/interviewApi";
import { useSessionStore } from "@/stores/sessionStore";
import type { AnswerInputMode, InterviewStatus, InterviewStatusResponse } from "@/types/interview";

const MODE_OPTIONS: Array<{ value: AnswerInputMode; label: string }> = [
  { value: "text_to_text", label: "Text-to-Text" },
  { value: "voice_to_text", label: "Voice-to-Text" },
  { value: "voice_to_voice", label: "Voice-to-Voice" },
];

const TERMINAL_STATUSES: ReadonlySet<InterviewStatus> = new Set([
  "completed",
  "questions_exhausted",
  "incomplete",
  "failed",
]);

function VoiceReadinessBox() {
  const {
    micPermission,
    speakerTested,
    consentAccepted,
    setMicPermission,
    setSpeakerTested,
    setConsentAccepted,
  } = useSessionStore();
  const checkMic = async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setMicPermission("denied");
      toast.error("Browser MediaDevices API unavailable.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      stream.getTracks().forEach((t) => t.stop());
      setMicPermission("granted");
      toast.success("Microphone permission confirmed.");
    } catch {
      setMicPermission("denied");
      toast.error("Microphone permission denied.");
    }
  };
  return (
    <div className="space-y-3 rounded-xl bg-[var(--surface-muted)] p-4">
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="secondary" onClick={() => void checkMic()}>
          <Mic className="h-4 w-4" /> Mic: {micPermission}
        </Button>
        <Button size="sm" variant="secondary" onClick={() => setSpeakerTested(true)}>
          <Volume2 className="h-4 w-4" /> Speaker: {speakerTested ? "tested" : "untested"}
        </Button>
      </div>
      <label className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
        <input
          type="checkbox"
          checked={consentAccepted}
          onChange={(e) => setConsentAccepted(e.target.checked)}
          className="mt-0.5"
        />
        <span>
          I consent to streaming audio to external speech services for real-time transcription and
          synthesis.
        </span>
      </label>
    </div>
  );
}

function ModeSelector({
  inputMode,
  onSelect,
}: {
  inputMode: AnswerInputMode;
  onSelect: (m: AnswerInputMode) => void;
}) {
  return (
    <div className="grid gap-3 sm:grid-cols-3">
      {MODE_OPTIONS.map((opt) => {
        const voiceDisabled = !appEnv.VITE_ENABLE_MOCKS && opt.value !== "text_to_text";
        return (
          <button
            key={opt.value}
            type="button"
            disabled={voiceDisabled}
            onClick={() => onSelect(opt.value)}
            className={`rounded-xl border p-3 text-left text-sm font-medium transition-all ${voiceDisabled ? "cursor-not-allowed opacity-50" : "cursor-pointer"} ${inputMode === opt.value ? "border-[var(--primary)] bg-[var(--primary)]/10 text-[var(--primary)]" : "border-[var(--border)] bg-[var(--surface)] text-[var(--text-primary)]"}`}
          >
            <span>{opt.label}</span>
            {voiceDisabled && (
              <span className="mt-1 block text-xs text-[var(--text-secondary)]">
                Available in Phase 16
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}

function LobbyStatusCard({ info }: { info?: InterviewStatusResponse }) {
  return (
    <Card className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <CardTitle>{info?.target_role ?? "Technical Interview"}</CardTitle>
        <Badge tone="primary">{info?.planned_rounds ?? 8} Planned Rounds</Badge>
      </div>
      <CardDescription>
        Status: <strong>{info?.interview_status ?? "loading"}</strong> • Completed:{" "}
        {info?.completed_scored_rounds ?? 0} / {info?.planned_rounds ?? 8}
        {info?.current_difficulty ? ` • Difficulty: ${info.current_difficulty}` : ""}
      </CardDescription>
    </Card>
  );
}

function useLobbyController() {
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { interviewId, inputMode, consentAccepted, setInputMode } = useSessionStore();
  const statusQuery = useQuery({
    queryKey: ["interview-status", interviewId],
    queryFn: () => getInterviewStatus(interviewId!),
    enabled: Boolean(interviewId),
    retry: false,
  });
  const startMutation = useMutation({
    mutationFn: () => startInterview(interviewId!),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["interview-status", interviewId] });
      navigate("/interview");
    },
    onError: (err) =>
      toast.error(err instanceof Error ? err.message : "Could not start interview."),
  });
  const info = statusQuery.data;
  const isTerminal = Boolean(info && TERMINAL_STATUSES.has(info.interview_status));
  const proceed = () => {
    if (!info || isTerminal) return;
    if (info.interview_status === "in_progress") {
      navigate("/interview");
      return;
    }
    if (!startMutation.isPending) startMutation.mutate();
  };
  return {
    interviewId,
    inputMode,
    consentAccepted,
    setInputMode,
    statusQuery,
    startMutation,
    info,
    isTerminal,
    proceed,
  };
}

function TerminalLobbyCard({ info }: { info: InterviewStatusResponse }) {
  const isExhausted = info.interview_status === "questions_exhausted";
  const title = isExhausted
    ? "Available Questions Exhausted"
    : info.interview_status === "completed"
      ? "Interview Completed"
      : `Interview ${info.interview_status}`;
  const detail = isExhausted
    ? `This interview ended early after ${info.completed_scored_rounds} of ${info.planned_rounds} planned rounds because no further questions are available.`
    : `Completed ${info.completed_scored_rounds} of ${info.planned_rounds} planned rounds.`;
  return (
    <Card className="space-y-4">
      <CardTitle className="text-base">{title}</CardTitle>
      <CardDescription>{detail}</CardDescription>
      <div className="flex flex-wrap items-center gap-3">
        {info.report_available && (
          <Link to="/assessment">
            <Button>View Assessment</Button>
          </Link>
        )}
        <Link to="/dashboard">
          <Button variant="secondary">Command Center</Button>
        </Link>
      </div>
    </Card>
  );
}

export function InterviewLobbyPage() {
  const c = useLobbyController();
  if (!c.interviewId)
    return (
      <AppShell title="Interview Lobby">
        <ErrorStateCard kind="invalid_session" />
      </AppShell>
    );
  if (c.statusQuery.isError)
    return (
      <AppShell title="Interview Lobby">
        <ErrorStateCard
          kind={mapApiErrorToKind(c.statusQuery.error)}
          onRetry={() => void c.statusQuery.refetch()}
        />
      </AppShell>
    );
  return (
    <AppShell title="Interview Lobby">
      <div className="mx-auto max-w-3xl space-y-5">
        <LobbyStatusCard info={c.info} />
        {c.isTerminal && c.info ? (
          <TerminalLobbyCard info={c.info} />
        ) : (
          <Card className="space-y-4">
            <CardTitle>Select Interview Mode</CardTitle>
            <ModeSelector inputMode={c.inputMode} onSelect={c.setInputMode} />
            {c.inputMode !== "text_to_text" && <VoiceReadinessBox />}
            <Button
              disabled={
                !c.info ||
                (c.inputMode !== "text_to_text" && !c.consentAccepted) ||
                c.startMutation.isPending
              }
              onClick={c.proceed}
            >
              <Play className="h-4 w-4" />
              {c.info?.interview_status === "in_progress" ? "Resume Interview" : "Start Interview"}
            </Button>
          </Card>
        )}
      </div>
    </AppShell>
  );
}
