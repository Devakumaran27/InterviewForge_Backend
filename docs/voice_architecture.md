# Phase 13A — Gemini Cloud Multimodal Voice Architecture & Compatibility Specification

## 1. Scope and Core Principles

Phase 13A adds real-time **Voice-to-Text (`voice_to_text`)** and **Voice-to-Voice (`voice_to_voice`)** support alongside **Text-to-Text (`text_to_text`)** using **Google Gemini Cloud Speech APIs** (`google-genai==3.7.0`, `v1beta`) while preserving all core CFRSI evaluation rules:

- **LangGraph Remains Sole Orchestration Authority:** Gemini speech models (`gemini-transcribe-live-1`, `gemini-3.8-flash-lite-tts`) never generate interview questions, follow-ups, or candidate scores.
- **Finalized Evaluation Only:** Partial transcripts and local preliminary concept tracking never enter `InterviewWorkflowService.submit_answer()` or LangGraph scoring. Only `UnifiedCandidateAnswer(is_finalized=True, ...)` triggers evaluation.
- **Zero Additional LLM Calls During Streaming:** Preliminary concept tracking runs **locally** in memory (keyword/concept matching against active competency hints, zero Gemini LLM calls).
- **TTS Synthesizes Approved Text Only:** `gemini-3.8-flash-lite-tts` only synthesizes candidate-facing prompts/explanations already approved by LangGraph.
- **No Biometric/Style Scoring:** Accent, pitch, speaking rate, and inferred emotion are never collected or scored (`UnifiedCandidateAnswer` enforces `extra="forbid"`).
- **Free-Tier Only / Zero Paid Fallback:** Strict quota guards and automatic safe degradation to `text_to_text` / `voice_to_text` on quota exhaustion or failure.

## 2. Installed SDK & Official Model Compatibility Matrix

Verified against installed `.venv` (`google-genai==3.7.0`, Python `3.13.13` on Windows) and official Google Gemini API documentation (`https://ai.google.dev/gemini-api/docs`):

| Capability | Official Model ID | API Version | SDK Support (`google-genai==3.7.0`) | Documented Status | Runtime-Tested Status | Source Reference |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Streaming STT & VAD | `gemini-transcribe-live-1` | `v1beta` | `aio.live.connect`, `LiveConnectConfig`, `AudioTranscriptionConfig`, `RealtimeInputConfig`, `AutomaticActivityDetection` | Free Tier ($0.00), `8/16 kHz` 16-bit PCM, `response_modalities=["TEXT"]` | **Live connectivity & partial recognition verified; provider-confirmed `FINAL_TRANSCRIPT` unverified** (explicit confirmation fallback operational) | [Live API Docs](https://ai.google.dev/gemini-api/docs/live) |
| Speech Synthesis (TTS) | `gemini-3.8-flash-lite-tts` | `v1beta` (mandatory) | `aio.models.generate_content`, `SpeechConfig`, `VoiceConfig`, `PrebuiltVoiceConfig` | Free Tier available, text-only input -> `24 kHz` PCM/WAV output, `8,192` input token cap | **Live WAV synthesis & playback verified** (Stage B Config 1 & Phase 13A.8.1) | [Speech Generation Docs](https://ai.google.dev/gemini-api/docs/speech-generation) |
| Interview Intelligence | `gemini-3.5-flash-lite` | Existing | `GeminiLLMProvider` (existing) | Free Tier (`15` RPM / `250k` TPM / `500` RPD) | Existing Phase 5 integration | Existing `app/ai/llm/providers/gemini.py` |
| RAG Embeddings | `gemini-embedding-001` | Existing | `GeminiEmbeddingService` (existing) | Free Tier (`100` RPM / `30k` TPM / `1000` RPD) | Existing Phase 4 integration | Existing `app/ai/rag/embeddings/` |

**Important Distinction:**
- **Documented Compatibility:** `google-genai==3.7.0` already includes all required Live API and TTS types (`LiveConnectConfig`, `AutomaticActivityDetection`, `AudioTranscriptionConfig`, `SpeechConfig`, `VoiceConfig`, `PrebuiltVoiceConfig`) without requiring an SDK upgrade.
- **Runtime-Tested Compatibility:** **Pending.** Neither `gemini-transcribe-live-1` nor `gemini-3.8-flash-lite-tts` has been called against the live API yet. Model availability, project-specific Free Tier RPM/RPD enforcement, and `v1beta` Live API behavior must be verified via a bounded live smoke test before enabling `VOICE_LIVE_ENABLED=true`.

## 3. Free-Tier Quota, Session Limits & Resource Constraints

- **Live API Session Limits (Documented):**
  - Audio-only Live sessions: ~**15 minutes** default without context window compression; single WebSocket connection cap ~**10 minutes**; **120 seconds** client inactivity timeout.
  - Because an 8+ round interview spans multiple turns, each voice turn (or bounded group of turns) opens/reuses a short-lived Live session well below the 10-minute cap, with explicit inactivity and turn-duration caps (`180s` max per turn).
- **Rate Limits & Quota Management:**
  - Dashboard "unlimited" or high RPM/RPD figures must **not** be treated as unlimited free usage; Google AI Studio enforces project-level RPM, TPM, and RPD caps (and newer 3.8 TTS models may have tighter project-tier RPD enforcement).
  - Voice requests use a dedicated **Voice Quota & Concurrency Guard** (separate from embedding and core LLM quotas, reusing the persistent ledger pattern in `app/ai/llm/`):
    - Enforce `VOICE_MAX_CONCURRENCY` (default `1`), `VOICE_LIVE_ENABLED=false` fail-closed default, and configurable `VOICE_STT_DAILY_LIMIT` / `VOICE_TTS_DAILY_LIMIT` safety ceilings.
    - Never auto-retry quota exhaustion (`429` / daily quota exhausted); immediately emit `voice_fallback` and degrade to `text_to_text` or `voice_to_text`.
- **Local Footprint:** Zero local speech models (`tiny.en`/`piper`/`torch`) are downloaded, preserving the `2.96 GB` free disk space and `7.79 GB` RAM on the Windows host.

## 4. Proposed Configuration (`app/config.py` & `.env.example`)

All values below are configuration keys; project-specific quota ceilings must be populated from the owner's Google AI Studio dashboard rather than invented:

```env
VOICE_PROVIDER=gemini
VOICE_STT_MODEL=gemini-transcribe-live-1
VOICE_TTS_MODEL=gemini-3.8-flash-lite-tts
VOICE_TTS_VOICE_NAME=Kore
VOICE_API_VERSION=v1beta
VOICE_MAX_AUDIO_SECONDS=180
VOICE_MAX_CONCURRENCY=1
VOICE_CONNECT_TIMEOUT_SECONDS=15
VOICE_IDLE_TIMEOUT_SECONDS=120
VOICE_AUDIO_QUEUE_MAXSIZE=32
VOICE_STT_DAILY_LIMIT=0
VOICE_TTS_DAILY_LIMIT=0
VOICE_LIVE_ENABLED=false
```

*(Setting `VOICE_LIVE_ENABLED=false` and `*_DAILY_LIMIT=0` ensures fail-closed behavior until the owner explicitly authorizes live verification and sets confirmed AI Studio limits.)*

## 5. Proposed Backend Folder Structure

```text
app/
├── ai/
│   └── speech/
│       ├── __init__.py
│       ├── interfaces.py          # StreamingSTTProvider, TTSProvider protocols
│       ├── gemini_live_stt.py     # gemini-transcribe-live-1 async WebSocket adapter
│       ├── gemini_tts.py          # gemini-3.8-flash-lite-tts v1beta adapter
│       ├── concept_tracker.py     # Local non-LLM preliminary concept matcher
│       └── audio_utils.py         # PCM16 validation & byte/duration bounds
├── api/
│   └── routes/
│       └── voice.py               # Authenticated WS /interviews/{interview_id}/voice
├── schemas/
│   └── voice.py                   # Strict Pydantic WebSocket frames (extra="forbid")
└── services/
    └── voice_session_service.py   # Concurrent send/receive tasks, backpressure, fallback
tests/
└── test_voice_integration.py      # 3 essential tests per implementation batch
```

## 6. Parallel Listening & Streaming Architecture

```text
Client Mic (16 kHz PCM16, <= 64 KB/frame, max 180s/turn)
   │  WS binary / JSON audio_chunk
   ▼
[WS Receiver Task] ──► [audio_queue: asyncio.Queue(maxsize=32)]
   │                          │
   │                          ▼
   │                 [Gemini Live Sender Task]
   │                   └─► session.send_realtime_input(audio=Blob(..., mime_type="audio/pcm;rate=16000"))
   │                       (or activity_end / audio_stream_end on manual_complete)
   │
   │                 [Gemini Live Receiver Task]  (concurrent)
   │                   └─► session.receive() -> server_content.input_transcription
   │                          │
   │                          ├──► partial_transcript ──► [Local Concept Tracker]
   │                          │                           (zero Gemini LLM calls)
   │                          └──► finalized utterance ──► UnifiedCandidateAnswer(is_finalized=True)
   │                                                            │
   │                                                            ▼
   │                                              InterviewWorkflowService.submit_answer()
   │                                                            │
   │                                                            ▼ (if voice_to_voice)
   └────────────────────────────────────────────── [Gemini TTS Service] ──► tts_audio_chunk
```

### Key Reliability Controls
1. **Dedicated Transcription Pipeline:** `gemini-transcribe-live-1` is configured with `response_modalities=["TEXT"]` and `input_audio_transcription=types.AudioTranscriptionConfig()` so it streams transcriptions without generating unsolicited conversational audio/answers.
2. **Concurrent Send & Receive Tasks:** `sender_task` streams bounded `audio_queue` chunks to Gemini Live while `receiver_task` concurrently reads `input_transcription` events and updates local preliminary concepts.
3. **Automatic VAD + Manual Fallback:** Gemini Live `AutomaticActivityDetection` detects end-of-speech automatically; the candidate can also send `{"type": "manual_complete"}` which sends `activity_end` / `audio_stream_end=True` and sets `was_manual_completion=True`.
4. **Bounded Backpressure & Cleanup:** If `audio_queue` reaches `VOICE_AUDIO_QUEUE_MAXSIZE`, emit `backpressure` and drop oldest stale frames cleanly. All child tasks are cancelled and awaited in `finally`, re-raising `asyncio.CancelledError`.

## 7. Session Lifecycle, Recovery & Safe Fallback

| Failure Scenario | Handling & Recovery Strategy |
| :--- | :--- |
| `VOICE_LIVE_ENABLED=false` or missing API key | Reject live dispatch; emit `voice_fallback(degraded_to="text_to_text")` |
| Live API disconnect / 10-min cap / timeout | Close Live session cleanly, preserve any confirmed finalized transcript or discard partial buffer, emit `voice_fallback` or allow clean turn retry without advancing LangGraph round |
| Quota exhausted (`429` / daily ceiling) | Trip voice circuit for turn, emit `voice_fallback(degraded_to="text_to_text")`, never retry into paid billing |
| Empty / silent / incomplete transcription | Emit `error(error_code="empty_speech", recoverable=True)`; never submit to `InterviewWorkflowService` |
| TTS synthesis failure in `voice_to_voice` | Emit `voice_fallback(degraded_to="voice_to_text")` and still deliver `evaluation_result` text |
| Duplicate answer submission | Preserved by `InterviewWorkflowService` advisory lock + `payload_fingerprint` idempotency |

## 8. Cloud Audio Privacy, Consent & Security

- **Free-Tier Data Usage Disclosure & Consent:** Google AI Studio Free Tier terms permit Google to use submitted data for product improvement. Candidates **must** be shown an explicit microphone/cloud-processing consent notice before starting `voice_to_text` or `voice_to_voice`, with `text_to_text` always available as a non-audio alternative.
- **Server-Side Keys Only:** `GEMINI_API_KEY` never leaves the backend; no ephemeral client tokens are issued in Phase 13A.
- **Sanitized Logging & No Disk Retention:** Raw PCM audio, raw partial/final transcripts, and session tokens are never logged or written to disk/Git.

## 9. Revised Phase 13A Roadmap & Bounded Live Smoke-Test Plan

- **Phase 13A.1 (Current):** Gemini Cloud architecture revision, SDK/doc compatibility matrix, and contracts.
- **Phase 13A.2 (Pending Approval):** Configuration fields in `app/config.py` / `.env.example`, `StreamingSTTProvider` & `TTSProvider` interfaces, `gemini_live_stt.py`, `gemini_tts.py`, `concept_tracker.py`, and `3` mocked unit tests.
- **Phase 13A.3 (Pending Approval):** `VoiceSessionService`, authenticated `WS /interviews/{interview_id}/voice` endpoint, `UnifiedCandidateAnswer` bridge, safe fallback logic, and `3` mocked integration/security tests.
- **Bounded Live Smoke-Test Plan (Only After Explicit Owner Authorization):**
  1. Confirm AI Studio dashboard RPM/RPD limits for `gemini-transcribe-live-1` and `gemini-3.8-flash-lite-tts`.
  2. Use **synthetic generated audio only** (16 kHz mono PCM16 sine/TTS fixture, <= 5 seconds).
  3. Budget: maximum **1** Live STT session (`1` utterance) + **1** TTS synthesis (`<= 20` words), `0` retries on failure, `VOICE_LIVE_ENABLED` restored to `false` immediately after verification.
- **Mandatory Gate (Phase 13B):** Full manual backend acceptance testing (including live `n8n/workflows/error_handler.json` trigger verification) before initializing the Streamlit frontend repository.
- **Phase 19 Note:** Temporary Cloudflare Quick Tunnel replacement/reconsideration remains scheduled for Phase 19 deployment.

## 10. Manual CLI Voice Acceptance & Windows WASAPI Playback (Phase 13B.6.2)

- **Harness:** `scripts/manual_voice_acceptance.py` (optional audio dependencies pinned in `requirements-manual-voice.txt`: `sounddevice==0.5.6`, `numpy==2.5.5`).
- **Dynamic Windows WASAPI Routing & Cancellation:** `play_wav_bytes()` parses in-memory 16-bit PCM WAV bytes via `wave`, dynamically discovers the active `"Windows WASAPI"` default output device (overridable via `--output-device`), resamples to the device's `default_samplerate` (`48000 Hz`), adapts mono to stereo, and clips to `[-1.0, 1.0]`. `play_wav_async()` supervises `sounddevice.play(..., blocking=False)` using a thread-safe `stop_event` and `sd.stop()` in `finally`, awaiting worker cleanup on `asyncio.CancelledError`.
- **Explicit `winsound` Fallback Limitation:** Python `winsound.PlaySound(..., winsound.SND_MEMORY)` is synchronous and cannot be combined with `SND_ASYNC` or reliably purged; cancellation-sensitive WebSocket sessions (`allow_non_cancellable_fallback=False`) fail explicitly if WASAPI is unavailable rather than falling back to non-cancellable `winsound`.
- **Audio Queue Overflow & Incomplete Recording Protection:** `_on_audio` detects PortAudio `input_overflow` status and schedules `_enqueue_audio_frame()` exclusively on the event-loop thread (`asyncio.Queue(maxsize=64)`). On `asyncio.QueueFull` or `input_overflow`, the harness stops accepting frames, sends `stop_recording` (never `manual_complete` or `confirm_transcript`), and prompts the candidate to record again. *(Known limitations: (1) server-side automatic VAD finalization may occur before the client processes overflow and sends `stop_recording`; (2) client-side cancellation cannot undo an already finalized/evaluated server utterance; (3) a bounded `asyncio.Queue` alone does not establish an independent bound on pending `call_soon_threadsafe` callbacks — retained as a pending verification item.)*
- **Feedback Prevention & Automated Verification:** `run_voice_ws_session()` closes `sd.RawInputStream` before `play_wav_async()` runs. Automated harness/routing/safety coverage: **9 tests** (`tests/test_manual_voice_acceptance.py`, `tests/test_manual_voice_playback_routing.py`, `tests/test_manual_voice_safety_corrections.py`).
- **Local Verification Evidence:**
  - **Microphone (16000 Hz, Mono, Signed 16-bit PCM):** `5.00s`, `80000` samples, `RMS=529.54`, `Peak=6911`, `Clipped=0`.
  - **Speaker (Windows WASAPI Realtek, 48000 Hz, Stereo):** In-memory resampling & mono-to-stereo conversion; owner-confirmed audible, clear, and complete playback; zero permanent audio files.
- **Future Live Acceptance Commands (after setting `IF_VOICE_BEARER_TOKEN` in shell):**
  - Voice-to-Text: `.\.venv\Scripts\python.exe scripts\manual_voice_acceptance.py --interview-id <INTERVIEW_ID> --mode voice_to_text --consent`
  - Voice-to-Voice: `.\.venv\Scripts\python.exe scripts\manual_voice_acceptance.py --interview-id <INTERVIEW_ID> --mode voice_to_voice --consent`
- **Acceptance Status:** Local microphone (`PASSED`), Local speaker (`PASSED`), Owner audio confirmation (`PASSED`), Live Gemini STT (`PENDING`), Live Gemini TTS (`PENDING`), Live parallel listening (`PENDING`), Full backend manual acceptance (`PENDING`).
- **Troubleshooting:** If speaker playback is silent with default MME, verify Windows Sound settings point to Realtek WASAPI or pass `--output-device <index>` from `sounddevice.query_devices()`.
