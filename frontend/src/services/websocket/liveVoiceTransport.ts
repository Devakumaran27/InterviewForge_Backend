import { appEnv } from "@/config/env";
import type {
  ClientVoiceEvent,
  ServerVoiceEvent,
  VoiceTransport,
} from "@/services/websocket/voiceContracts";

export class VoiceTransportError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.name = "VoiceTransportError";
    this.code = code;
  }
}

const VALID_INTERVIEW_ID = /^[A-Za-z0-9_-]{3,128}$/;
const KNOWN_SERVER_TYPES = new Set<ServerVoiceEvent["type"]>([
  "session_ready",
  "recording_ready",
  "current_question",
  "audio_ack",
  "pong",
  "partial_transcript",
  "final_transcript",
  "transcript_confirmation_required",
  "concept_progress",
  "submission_started",
  "submission_accepted",
  "interview_response",
  "interview_completed",
  "audio_response",
  "voice_fallback",
  "error",
  "session_closed",
]);

export function buildVoiceWebSocketUrl(
  interviewId: string,
  baseUrl: string = appEnv.VITE_WS_BASE_URL
): string {
  if (!VALID_INTERVIEW_ID.test(interviewId)) {
    throw new VoiceTransportError("invalid_interview_id", "Invalid interview identifier.");
  }
  const normalizedBase = baseUrl.replace(/\/+$/, "");
  return `${normalizedBase}/interviews/${encodeURIComponent(interviewId)}/voice`;
}

export function parseServerVoiceEvent(rawJson: string): ServerVoiceEvent | null {
  try {
    const parsed: unknown = JSON.parse(rawJson);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const record = parsed as Record<string, unknown>;
    const evType = record.type;
    if (typeof evType !== "string" || !KNOWN_SERVER_TYPES.has(evType as ServerVoiceEvent["type"])) {
      return null;
    }
    if (evType === "session_ready" && typeof record.interview_id !== "string") return null;
    if (evType === "error" && typeof record.message !== "string") return null;
    return parsed as ServerVoiceEvent;
  } catch {
    return null;
  }
}

export class LiveVoiceTransport implements VoiceTransport {
  private ws: WebSocket | null = null;
  private authTimer: ReturnType<typeof setTimeout> | null = null;
  private authenticated = false;
  private onEventCb: ((ev: ServerVoiceEvent) => void) | null = null;
  private readonly authTimeoutMs: number;

  constructor(authTimeoutMs: number = 10_000) {
    this.authTimeoutMs = authTimeoutMs;
  }

  connect(interviewId: string, token: string, onEvent: (ev: ServerVoiceEvent) => void): void {
    void this.connectAndAuthenticate(interviewId, token, onEvent).catch((err: unknown) => {
      const msg = err instanceof Error ? err.message : "Voice connection failed.";
      const code = err instanceof VoiceTransportError ? err.code : "ws_connection_failed";
      onEvent({ type: "error", error_code: code, message: msg, recoverable: true });
    });
  }

  connectAndAuthenticate(
    interviewId: string,
    token: string,
    onEvent: (ev: ServerVoiceEvent) => void
  ): Promise<Extract<ServerVoiceEvent, { type: "session_ready" }>> {
    this.disconnect();
    if (!token.trim()) {
      return Promise.reject(new VoiceTransportError("missing_token", "Session token is required."));
    }
    const url = buildVoiceWebSocketUrl(interviewId);
    this.onEventCb = onEvent;
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    return new Promise((resolve, reject) => {
      let settled = false;
      const fail = (code: string, message: string) => {
        if (settled) return;
        settled = true;
        this.disconnect();
        reject(new VoiceTransportError(code, message));
      };
      this.authTimer = setTimeout(
        () => fail("auth_timeout", "Voice authentication timed out."),
        this.authTimeoutMs
      );
      ws.onopen = () => {
        ws.send(JSON.stringify({ type: "auth", token }));
      };
      ws.onerror = () => fail("ws_error", "WebSocket connection error.");
      ws.onclose = (ev) => {
        this.authenticated = false;
        if (!settled) {
          fail(
            ev.code === 4401 || ev.code === 4403 ? "auth_failed" : "ws_closed",
            `Closed (${ev.code}).`
          );
        } else {
          this.onEventCb?.({
            type: "session_closed",
            reason: ev.reason || "closed",
            completed_safely: ev.code === 1000,
          });
        }
      };
      ws.onmessage = (msg) => {
        if (typeof msg.data !== "string") return;
        const ev = parseServerVoiceEvent(msg.data);
        if (!ev) {
          this.onEventCb?.({
            type: "error",
            error_code: "malformed_event",
            message: "Malformed server voice event.",
            recoverable: true,
          });
          return;
        }
        if (!this.authenticated && ev.type === "session_ready") {
          settled = true;
          this.authenticated = true;
          if (this.authTimer) clearTimeout(this.authTimer);
          this.authTimer = null;
          this.onEventCb?.(ev);
          resolve(ev);
          return;
        }
        if (!this.authenticated && ev.type === "error") {
          fail(ev.error_code, ev.message);
          return;
        }
        this.onEventCb?.(ev);
      };
    });
  }

  send(event: ClientVoiceEvent): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    if (event.type !== "auth" && !this.authenticated) {
      throw new VoiceTransportError("unauthenticated", "Cannot send events before session_ready.");
    }
    this.ws.send(JSON.stringify(event));
  }

  sendBinary(pcm16Bytes: ArrayBuffer): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      throw new VoiceTransportError("not_connected", "WebSocket connection is not open.");
    }
    if (!this.authenticated) {
      throw new VoiceTransportError("unauthenticated", "Cannot stream audio before session_ready.");
    }
    this.ws.send(pcm16Bytes);
  }

  getBufferedAmount(): number {
    return this.ws?.bufferedAmount ?? 0;
  }

  isAuthenticated(): boolean {
    return this.authenticated;
  }

  disconnect(): void {
    if (this.authTimer) {
      clearTimeout(this.authTimer);
      this.authTimer = null;
    }
    this.authenticated = false;
    if (this.ws) {
      const target = this.ws;
      this.ws = null;
      target.onopen = null;
      target.onmessage = null;
      target.onerror = null;
      target.onclose = null;
      if (target.readyState === WebSocket.OPEN || target.readyState === WebSocket.CONNECTING) {
        target.close(1000, "client_disconnect");
      }
    }
  }
}
