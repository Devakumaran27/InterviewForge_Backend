import { useEffect, useState } from "react";
import { CheckCircle2, Mic, MicOff, RotateCcw, Volume2 } from "lucide-react";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { useVoiceStore } from "@/stores/voiceStore";

interface VoiceControlsPanelProps {
  onStartRecording: () => void;
  onFinishAnswer: () => void;
  onCancelRecording: () => void;
  onConfirmTranscript: (editedText: string) => void;
  onRetryEvaluation?: () => void;
  onReplayAudio: () => void;
  onSwitchToText?: () => void;
  consentAccepted?: boolean;
  onToggleConsent?: (accepted: boolean) => void;
}

function WaveformBars({ recording, level }: { recording: boolean; level: number }) {
  const bars = [0.35, 0.7, 1, 0.6, 0.85, 0.45, 0.9, 0.5];
  const normalized = level <= 1 && level > 0 ? Math.round(level * 100) : level;
  return (
    <div className="flex h-10 items-end gap-1.5 px-2" aria-hidden="true">
      {bars.map((mult, idx) => {
        const pct = recording ? Math.max(18, Math.min(100, Math.round(mult * normalized))) : 14;
        return (
          <span
            key={idx}
            style={{ height: `${pct}%` }}
            className="w-2 rounded-full bg-[var(--accent)] transition-all duration-150 motion-reduce:transition-none"
          />
        );
      })}
    </div>
  );
}

function VoiceActionButtons(
  props: VoiceControlsPanelProps & { recordingState: string; hasAudio: boolean; canStart: boolean }
) {
  const isIdleLike =
    props.recordingState === "idle" ||
    props.recordingState === "completed" ||
    props.recordingState === "cancelled" ||
    props.recordingState === "failed";
  return (
    <div className="flex flex-wrap gap-2">
      {isIdleLike && (
        <Button size="sm" disabled={!props.canStart} onClick={props.onStartRecording}>
          <Mic className="h-4 w-4" /> Start Recording
        </Button>
      )}
      {props.recordingState === "recording" && (
        <>
          <Button size="sm" onClick={props.onFinishAnswer}>
            <CheckCircle2 className="h-4 w-4" /> Finish Answer
          </Button>
          <Button size="sm" variant="danger" onClick={props.onCancelRecording}>
            <MicOff className="h-4 w-4" /> Cancel Recording
          </Button>
        </>
      )}
      <Button
        size="sm"
        variant="secondary"
        disabled={!props.hasAudio}
        onClick={props.onReplayAudio}
      >
        <Volume2 className="h-4 w-4" /> Play Audio
      </Button>
      <Button size="sm" variant="ghost" onClick={props.onCancelRecording}>
        <RotateCcw className="h-4 w-4" /> Reset
      </Button>
    </div>
  );
}

function ConfirmationBox({
  transcript,
  expiresAtMs,
  disabled,
  onConfirm,
}: {
  transcript: string;
  expiresAtMs?: number;
  disabled: boolean;
  onConfirm: (edited: string) => void;
}) {
  const [draft, setDraft] = useState(transcript);
  const [remainingSec, setRemainingSec] = useState(() =>
    expiresAtMs ? Math.max(0, Math.ceil((expiresAtMs - Date.now()) / 1000)) : 300
  );
  useEffect(() => {
    if (!expiresAtMs) return undefined;
    const update = () => setRemainingSec(Math.max(0, Math.ceil((expiresAtMs - Date.now()) / 1000)));
    update();
    const id = setInterval(update, 1000);
    return () => clearInterval(id);
  }, [expiresAtMs]);
  const isExpired = expiresAtMs !== undefined && remainingSec <= 0;
  const mins = Math.floor(remainingSec / 60);
  const secs = String(remainingSec % 60).padStart(2, "0");
  return (
    <div className="space-y-2 rounded-xl border border-[var(--warning)]/40 bg-amber-500/10 p-3">
      <div className="flex items-center justify-between gap-2">
        <p className="text-xs font-semibold text-[var(--warning)]">Confirm Final Transcript</p>
        <span className="text-xs font-medium text-[var(--text-secondary)]">
          {isExpired ? "Confirmation expired" : `${mins}:${secs} remaining`}
        </span>
      </div>
      <textarea
        rows={3}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        className="w-full rounded-lg border border-[var(--border)] bg-[var(--surface)] p-2 text-sm text-[var(--text-primary)]"
      />
      <Button
        size="sm"
        disabled={disabled || isExpired || !draft.trim()}
        onClick={() => onConfirm(draft.trim())}
      >
        <CheckCircle2 className="h-4 w-4" /> Confirm & Submit
      </Button>
    </div>
  );
}

function RecordingTimer() {
  const [sec, setSec] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setSec((s) => s + 1), 1000);
    return () => clearInterval(id);
  }, []);
  return <span>• {sec}s</span>;
}

export function VoiceControlsPanel(props: VoiceControlsPanelProps) {
  const {
    connectionState,
    recordingState,
    partialTranscript,
    finalTranscript,
    pendingConfirmation,
    pendingRetry,
    lastAudioWavBase64,
    fallbackMessage,
    errorMessage,
    simulatedLevel,
  } = useVoiceStore();

  const canStart = props.consentAccepted !== false;
  const shownTranscript = finalTranscript || partialTranscript;
  return (
    <div className="space-y-4 rounded-2xl border border-[var(--border)] bg-[var(--surface-muted)] p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Badge tone={recordingState === "recording" ? "success" : "neutral"}>
          Voice State: {recordingState}
        </Badge>
        <span className="text-xs text-[var(--text-secondary)]">
          WS: {connectionState} {recordingState === "recording" && <RecordingTimer />}
        </span>
      </div>
      {props.onToggleConsent && !props.consentAccepted && (
        <label className="flex items-start gap-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-2.5 text-xs text-[var(--text-secondary)]">
          <input
            type="checkbox"
            checked={Boolean(props.consentAccepted)}
            onChange={(e) => props.onToggleConsent?.(e.target.checked)}
            className="mt-0.5"
          />
          <span>
            I consent to streaming audio to Gemini speech services for live transcription.
          </span>
        </label>
      )}
      <WaveformBars recording={recordingState === "recording"} level={simulatedLevel} />
      {shownTranscript && (
        <div className="max-h-40 overflow-y-auto rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3 text-sm text-[var(--text-primary)]">
          <p className="mb-1 text-xs font-semibold text-[var(--text-secondary)]">
            {finalTranscript ? "Final Transcript" : "Live Transcript"}
          </p>
          <p className="whitespace-pre-wrap break-words">{shownTranscript}</p>
        </div>
      )}
      {pendingConfirmation && (
        <ConfirmationBox
          key={`${pendingConfirmation.recordingId}-${pendingConfirmation.revision}`}
          transcript={pendingConfirmation.transcript}
          expiresAtMs={pendingConfirmation.expiresAtMs}
          disabled={recordingState !== "awaiting_confirmation"}
          onConfirm={props.onConfirmTranscript}
        />
      )}
      {errorMessage && (
        <div
          role="alert"
          className="space-y-2 rounded-xl border border-[var(--danger)]/40 bg-red-500/10 p-2.5 text-xs text-[var(--danger)]"
        >
          <p>{errorMessage}</p>
          {pendingRetry && props.onRetryEvaluation && (
            <Button
              size="sm"
              variant="secondary"
              disabled={recordingState === "evaluating"}
              onClick={props.onRetryEvaluation}
            >
              <RotateCcw className="h-4 w-4" /> Retry Evaluation
            </Button>
          )}
        </div>
      )}
      {fallbackMessage && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--warning)]/40 bg-amber-500/10 p-2.5 text-xs text-[var(--text-primary)]">
          <span>{fallbackMessage}</span>
          {props.onSwitchToText && (
            <Button size="sm" variant="secondary" onClick={props.onSwitchToText}>
              Use Text-to-Text
            </Button>
          )}
        </div>
      )}
      <VoiceActionButtons
        {...props}
        recordingState={recordingState}
        hasAudio={Boolean(lastAudioWavBase64)}
        canStart={canStart}
      />
    </div>
  );
}
