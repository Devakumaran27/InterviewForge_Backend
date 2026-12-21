import { CheckCircle2, Mic, MicOff, RotateCcw, Volume2 } from "lucide-react";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { useVoiceStore } from "@/stores/voiceStore";

interface VoiceControlsPanelProps {
  onStartRecording: () => void;
  onFinishAnswer: () => void;
  onCancelRecording: () => void;
  onConfirmTranscript: (editedText: string) => void;
  onReplayAudio: () => void;
}

function WaveformBars({ recording, level }: { recording: boolean; level: number }) {
  const bars = [0.35, 0.7, 1, 0.6, 0.85, 0.45, 0.9, 0.5];
  return (
    <div className="flex h-10 items-end gap-1.5 px-2" aria-hidden="true">
      {bars.map((mult, idx) => {
        const pct = recording ? Math.max(18, Math.round(mult * level)) : 14;
        return (
          <span
            key={idx}
            style={{ height: `${pct}%` }}
            className="w-2 rounded-full bg-[var(--accent)] transition-all duration-150"
          />
        );
      })}
    </div>
  );
}

function VoiceActionButtons(
  props: VoiceControlsPanelProps & { recordingState: string; hasAudio: boolean }
) {
  return (
    <div className="flex flex-wrap gap-2">
      {props.recordingState === "idle" && (
        <Button size="sm" onClick={props.onStartRecording}>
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
        <Volume2 className="h-4 w-4" /> Replay Audio
      </Button>
      <Button size="sm" variant="ghost" onClick={props.onCancelRecording}>
        <RotateCcw className="h-4 w-4" /> Reset
      </Button>
    </div>
  );
}

export function VoiceControlsPanel(props: VoiceControlsPanelProps) {
  const {
    recordingState,
    partialTranscript,
    pendingConfirmation,
    lastAudioWavBase64,
    simulatedLevel,
  } = useVoiceStore();
  return (
    <div className="space-y-4 rounded-2xl border border-[var(--border)] bg-[var(--surface-muted)] p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Badge tone={recordingState === "recording" ? "success" : "neutral"}>
          Voice State: {recordingState}
        </Badge>
        <span className="text-xs text-[var(--text-secondary)]">Simulated Waveform (Offline)</span>
      </div>
      <WaveformBars recording={recordingState === "recording"} level={simulatedLevel} />
      {partialTranscript && (
        <div className="rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3 text-sm text-[var(--text-primary)]">
          <p className="mb-1 text-xs font-semibold text-[var(--text-secondary)]">Live Transcript</p>
          <p>{partialTranscript}</p>
        </div>
      )}
      {pendingConfirmation && (
        <div className="space-y-2 rounded-xl border border-[var(--warning)]/40 bg-amber-500/10 p-3">
          <p className="text-xs font-semibold text-[var(--warning)]">Confirm Final Transcript</p>
          <p className="text-sm text-[var(--text-primary)]">{pendingConfirmation.transcript}</p>
          <Button
            size="sm"
            onClick={() => props.onConfirmTranscript(pendingConfirmation.transcript)}
          >
            <CheckCircle2 className="h-4 w-4" /> Confirm & Submit
          </Button>
        </div>
      )}
      <VoiceActionButtons
        {...props}
        recordingState={recordingState}
        hasAudio={Boolean(lastAudioWavBase64)}
      />
    </div>
  );
}
