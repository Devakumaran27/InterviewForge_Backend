import type { AnswerInputMode } from "@/types/interview";

export type ClientVoiceEvent =
  | { type: "auth"; token: string }
  | {
      type: "start_recording";
      question_id: string;
      input_mode: Exclude<AnswerInputMode, "text_to_text">;
      consent_accepted: boolean;
      sample_rate: 16000;
      channels: 1;
      require_recording_ready?: boolean;
    }
  | { type: "audio_chunk"; sequence: number; pcm16_base64: string; sample_rate: 16000 }
  | { type: "manual_complete"; question_id: string }
  | { type: "stop_recording"; question_id: string }
  | {
      type: "confirm_transcript";
      interview_id: string;
      recording_id: string;
      question_id: string;
      revision: number;
      transcript?: string;
    }
  | {
      type: "retry_evaluation";
      interview_id: string;
      submission_id: string;
      question_id: string;
      recording_id: string;
    }
  | { type: "ping"; timestamp_ms?: number };

export type ServerVoiceEvent =
  | {
      type: "session_ready";
      interview_id: string;
      max_audio_seconds: number;
      sample_rate: 16000;
      channels: 1;
      live_voice_enabled: boolean;
      cloud_processing_disclosure: string;
    }
  | {
      type: "recording_ready";
      interview_id: string;
      recording_id: string;
      question_id: string;
      sample_rate: 16000;
      channels: 1;
    }
  | {
      type: "current_question";
      interview_id: string;
      question_id: string;
      question_text: string;
      difficulty: string;
      round_number: number;
      response_id: string;
      timestamp: string;
    }
  | { type: "audio_ack"; sequence: number; queued_chunks: number; total_bytes: number }
  | { type: "pong"; timestamp_ms?: number }
  | { type: "partial_transcript"; transcript: string; revision: number; is_final: false }
  | { type: "final_transcript"; transcript: string; revision: number; is_final: true }
  | {
      type: "transcript_confirmation_required";
      interview_id: string;
      recording_id: string;
      transcript: string;
      revision: number;
    }
  | { type: "submission_started"; recording_id: string; question_id: string; submission_id: string }
  | {
      type: "submission_accepted";
      submission_id: string;
      consumed_scored_round: boolean;
      completed_scored_rounds: number;
    }
  | {
      type: "interview_response";
      interview_id: string;
      question_id: string | null;
      submission_id: string;
      interview_status: string;
      candidate_safe_feedback: string;
      adaptive_decision_explanation: string;
      next_question_text: string | null;
      difficulty: string | null;
      round_number: number | null;
      completed_scored_rounds: number;
      planned_rounds: number;
      is_completed: boolean;
    }
  | {
      type: "audio_response";
      response_id: string;
      audio_content: string;
      mime_type: "audio/wav";
      duration_ms: number;
    }
  | {
      type: "concept_progress";
      interview_id: string;
      recording_id: string;
      question_id: string;
      status: "tracking_active" | "tracking_disabled";
      revision: number;
      timestamp: string;
    }
  | {
      type: "interview_completed";
      interview_id: string;
      submission_id: string;
      completed_scored_rounds: number;
      planned_rounds: number;
      timestamp: string;
    }
  | {
      type: "voice_fallback";
      degraded_to: "text_to_text" | "voice_to_text";
      reason_code?: string;
      message: string;
    }
  | {
      type: "error";
      error_code: string;
      message: string;
      recoverable: boolean;
      retryable_evaluation?: boolean;
      submission_id?: string;
      question_id?: string;
      recording_id?: string;
    }
  | { type: "session_closed"; reason: string; completed_safely: boolean };

export interface VoiceTransport {
  connect: (interviewId: string, token: string, onEvent: (ev: ServerVoiceEvent) => void) => void;
  send: (event: ClientVoiceEvent) => void;
  sendBinary?: (pcm16Bytes: ArrayBuffer) => void;
  disconnect: () => void;
}
