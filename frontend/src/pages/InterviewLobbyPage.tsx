import { useMutation, useQuery } from "@tanstack/react-query";
import { Mic, Play, Volume2 } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { ErrorStateCard } from "@/components/feedback/ErrorStateCard";
import { AppShell } from "@/components/layout/AppShell";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { getInterviewStatus, startInterview } from "@/services/api/interviewApi";
import { useSessionStore } from "@/stores/sessionStore";
import type { AnswerInputMode } from "@/types/interview";

const MODE_OPTIONS: Array<{ value: AnswerInputMode; label: string }> = [
  { value: "text_to_text", label: "Text-to-Text" },
  { value: "voice_to_text", label: "Voice-to-Text" },
  { value: "voice_to_voice", label: "Voice-to-Voice" },
];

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
      {MODE_OPTIONS.map((opt) => (
        <button
          key={opt.value}
          type="button"
          onClick={() => onSelect(opt.value)}
          className={`cursor-pointer rounded-xl border p-3 text-left text-sm font-medium transition-all ${inputMode === opt.value ? "border-[var(--primary)] bg-[var(--primary)]/10 text-[var(--primary)]" : "border-[var(--border)] bg-[var(--surface)] text-[var(--text-primary)]"}`}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}

export function InterviewLobbyPage() {
  const navigate = useNavigate();
  const { interviewId, inputMode, consentAccepted, setInputMode } = useSessionStore();
  const statusQuery = useQuery({
    queryKey: ["interview-status", interviewId],
    queryFn: () => getInterviewStatus(interviewId!),
    enabled: Boolean(interviewId),
    retry: false,
  });
  const startMutation = useMutation({
    mutationFn: () => startInterview(interviewId!),
    onSuccess: () => navigate("/interview"),
    onError: (err) =>
      toast.error(err instanceof Error ? err.message : "Could not start interview."),
  });
  if (!interviewId)
    return (
      <AppShell title="Interview Lobby">
        <ErrorStateCard kind="invalid_session" />
      </AppShell>
    );
  const info = statusQuery.data;
  return (
    <AppShell title="Interview Lobby">
      <div className="mx-auto max-w-3xl space-y-5">
        <Card className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle>{info?.target_role ?? "Technical Interview"}</CardTitle>
            <Badge tone="primary">{info?.planned_rounds ?? 8} Planned Rounds</Badge>
          </div>
          <CardDescription>
            Status: <strong>{info?.interview_status ?? "loading"}</strong> • Completed:{" "}
            {info?.completed_scored_rounds ?? 0} / {info?.planned_rounds ?? 8}
          </CardDescription>
        </Card>
        <Card className="space-y-4">
          <CardTitle>Select Interview Mode</CardTitle>
          <ModeSelector inputMode={inputMode} onSelect={setInputMode} />
          {inputMode !== "text_to_text" && <VoiceReadinessBox />}
          <Button
            disabled={(inputMode !== "text_to_text" && !consentAccepted) || startMutation.isPending}
            onClick={() => startMutation.mutate()}
          >
            <Play className="h-4 w-4" />
            {info?.interview_status === "in_progress" ? "Resume Interview" : "Start Interview"}
          </Button>
        </Card>
      </div>
    </AppShell>
  );
}
