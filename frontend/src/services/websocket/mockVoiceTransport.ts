import type {
  ClientVoiceEvent,
  ServerVoiceEvent,
  VoiceTransport,
} from "@/services/websocket/voiceContracts";

/**
 * Isolated offline WebSocket simulator for Phase 14 UI development.
 * Never opens a real network socket or calls live Gemini speech services.
 */
export class MockVoiceTransport implements VoiceTransport {
  private timers: number[] = [];
  private listener: ((ev: ServerVoiceEvent) => void) | null = null;
  private interviewId = "";
  private activeQuestionId = "q_demo_3";

  connect(interviewId: string, _token: string, onEvent: (ev: ServerVoiceEvent) => void): void {
    this.disconnect();
    this.interviewId = interviewId;
    this.listener = onEvent;
    this.schedule(120, {
      type: "session_ready",
      interview_id: interviewId,
      max_audio_seconds: 180,
      sample_rate: 16000,
      channels: 1,
      live_voice_enabled: false,
      cloud_processing_disclosure:
        "Simulated offline voice session. No audio is transmitted to external speech providers.",
    });
  }

  send(event: ClientVoiceEvent): void {
    if (!this.listener) return;
    if (event.type === "ping") {
      this.listener({ type: "pong", timestamp_ms: event.timestamp_ms });
      return;
    }
    if (event.type === "start_recording") {
      this.activeQuestionId = event.question_id;
      this.simulatePartials();
      return;
    }
    if (event.type === "stop_recording") {
      this.clearTimers();
      return;
    }
    if (event.type === "manual_complete") {
      this.clearTimers();
      this.schedule(250, {
        type: "transcript_confirmation_required",
        interview_id: this.interviewId,
        recording_id: "rec_demo_01",
        transcript:
          "A classmethod receives cls and can modify class state, while staticmethod receives no implicit first argument.",
        revision: 2,
      });
    }
  }

  disconnect(): void {
    this.clearTimers();
    this.listener = null;
  }

  private simulatePartials(): void {
    this.schedule(350, {
      type: "partial_transcript",
      transcript: "A classmethod receives cls...",
      revision: 1,
      is_final: false,
    });
    this.schedule(900, {
      type: "partial_transcript",
      transcript:
        "A classmethod receives cls and can access class state, while staticmethod receives no implicit argument.",
      revision: 2,
      is_final: false,
    });
  }

  private schedule(delayMs: number, event: ServerVoiceEvent): void {
    const id = window.setTimeout(() => {
      if (this.listener) this.listener(event);
    }, delayMs);
    this.timers.push(id);
  }

  private clearTimers(): void {
    this.timers.forEach((id) => window.clearTimeout(id));
    this.timers = [];
    void this.activeQuestionId;
  }
}
