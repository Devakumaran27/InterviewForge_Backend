# Phase 13A — Gemini Cloud Voice Integration Contracts & WebSocket Specification

## 1. Authentication & Session Ownership

- **Endpoint:** `WS /interviews/{interview_id}/voice`
- **Authorization:** Reuses `InterviewAccessService.verify_session_token(token, expected_interview_id=interview_id)`.
- **Token Transport (No Query Strings):**
  1. Preferred: `Authorization: Bearer <session_token>` header on WebSocket handshake.
  2. Browser fallback: First JSON frame within `5s` of connect: `{"type": "auth", "token": "<session_token>"}` (reject invalid/expired/mismatched tokens with WS close `4401` / `4403`).
  3. **Forbidden:** Never accept `?token=...` in the WebSocket URL query string.
- **Lifecycle Check:** Reject connections if `interview_id` does not exist (`4404`) or `interview_status == "completed"` (`4409`).

## 2. WebSocket Event Contract

All JSON frames use strict Pydantic schemas (`extra="forbid"`). Audio input is `16 kHz`, mono, little-endian `PCM16` (`audio/pcm;rate=16000`), `<= 64 KB` per frame, max `180s` per turn.

### 2.1 Client -> Server Events

| `type` | Payload Fields | Purpose |
| :--- | :--- | :--- |
| `auth` | `token: str` | Handshake auth fallback if `Authorization` header not sent |
| `session_config` | `input_mode: "voice_to_text" \| "voice_to_voice"`, `question_id: str`, `consent_accepted: bool` | Bind turn modality, question ID, and explicit cloud-audio consent |
| `audio_chunk` | `sequence: int`, `pcm16_base64: str`, `sample_rate: 16000` | PCM16 audio chunk (or raw WS binary frame) |
| `manual_complete` | `question_id: str` | Manual end-of-speech fallback (`was_manual_completion=True`) |
| `cancel_turn` | `question_id: str` | Cancel active Live turn and discard partial transcript |

### 2.2 Server -> Client Events

| `type` | Payload Fields | Purpose |
| :--- | :--- | :--- |
| `auth_ok` | `interview_id: str` | Confirms authenticated session binding |
| `partial_transcript` | `question_id: str`, `text: str`, `sequence: int`, `is_finalized: false` | Live non-scored partial transcript from Gemini Live |
| `preliminary_concepts` | `question_id: str`, `matched_concepts: list[str]` | Local keyword-only concept hints (zero Gemini LLM calls, no rubric leak) |
| `final_transcript` | `question_id: str`, `final_transcript_text: str`, `was_manual_completion: bool`, `is_finalized: true` | Finalized transcript before workflow submission |
| `evaluation_result` | `interview_id: str`, `candidate_snapshot: dict` | Candidate-safe response from `InterviewWorkflowService.submit_answer()` |
| `tts_audio_chunk` | `sequence: int`, `audio_base64: str`, `sample_rate: 24000`, `mime_type: "audio/wav" \| "audio/pcm"` | Synthesized approved text from `gemini-3.8-flash-lite-tts` (`voice_to_voice` only) |
| `tts_complete` | `question_id: str` | Signals TTS playback stream completion |
| `backpressure` | `queue_depth: int`, `message: str` | Advises client to pace audio frames |
| `voice_fallback` | `degraded_to: "text_to_text" \| "voice_to_text"`, `reason_code: str`, `message: str` | Safe degradation on quota, timeout, disconnect, or TTS failure |
| `error` | `error_code: str`, `message: str`, `recoverable: bool` | Sanitized error frame (no stack traces, raw audio, or secrets) |

## 3. Provider Interfaces (Python Protocols)

```python
class StreamingSTTProvider(Protocol):
    async def open_session(self, *, question_id: str) -> AsyncIterator[TranscriptEvent]: ...
    async def send_audio_chunk(self, pcm16_bytes: bytes, *, sample_rate: int = 16000) -> None: ...
    async def end_turn(self) -> None: ...
    async def close(self) -> None: ...

class TTSProvider(Protocol):
    async def synthesize(self, text: str, *, voice_name: str = "Kore") -> bytes: ...
    async def health_check(self) -> bool: ...
```

## 4. Compatibility with `UnifiedCandidateAnswer` & LangGraph

1. Only finalized speech (`VAD end-of-speech` or `manual_complete` with non-empty text) constructs:
   ```python
   UnifiedCandidateAnswer(
       session_id=interview_id,
       question_id=active_question_id,
       input_mode=session_input_mode,  # "voice_to_text" or "voice_to_voice"
       final_transcript_text=final_text,
       is_finalized=True,
       was_manual_completion=was_manual,
   )
   ```
2. `InterviewWorkflowService.submit_answer(interview_id=interview_id, answer=answer)` enforces PostgreSQL advisory locking and `payload_fingerprint` idempotency, preventing duplicate scored rounds.
3. In `voice_to_voice`, only the candidate-safe prompt/explanation returned by `submit_answer()` is passed to `TTSProvider.synthesize()`. If TTS fails or quota is exhausted, emit `voice_fallback(degraded_to="voice_to_text")` and still deliver `evaluation_result`.
