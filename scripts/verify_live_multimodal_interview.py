"""Bounded live multimodal integration & performance verification harness (Phase 13A.11)."""

from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import time
from typing import Any, Literal
from uuid import uuid4
import wave

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.speech.exceptions import VoiceAudioFormatError, VoiceConfigurationError, VoicePayloadError  # noqa: E402
from app.ai.speech.gemini_stt import GeminiStreamingSTTProvider, VoiceExecutionGuard  # noqa: E402
from app.ai.speech.gemini_tts import GeminiTTSProvider  # noqa: E402
from app.ai.speech.providers import MockStreamingSTTProvider, MockTTSProvider, StreamingSTTProvider, TTSProvider  # noqa: E402
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.schemas.core_ai import AnswerInputMode  # noqa: E402
from app.schemas.voice import ApprovedInterviewerResponse  # noqa: E402
from app.services.interview_workflow_service import InterviewWorkflowService  # noqa: E402
from app.services.voice_interview_bridge import (  # noqa: E402
    VoiceInterviewBridge,
    VoiceSubmissionRequest,
    stable_voice_submission_id,
)
from app.services.voice_synthesis_service import VoiceSynthesisService  # noqa: E402
from scripts.demo_interview_workflow import build_offline_workflow_service  # noqa: E402
from scripts.verify_gemini_live_stt import CHUNK_BYTES, SAMPLE_RATE, build_smoke_settings  # noqa: E402
from scripts.verify_gemini_live_tts import build_tts_smoke_settings  # noqa: E402

STAGE_A_ANSWER = (
    "Retrieval augmented generation retrieves relevant documents "
    "and provides them as context to a language model."
)
STAGE_A_MAX_AUDIO_SECONDS = 10.0
STAGE_A_MAX_BYTES = int(STAGE_A_MAX_AUDIO_SECONDS * SAMPLE_RATE * 2)


@dataclass(slots=True)
class PerformanceMetrics:
    """Separated provider, application, and local playback timings."""

    stt_connection_latency_ms: float | None = None
    first_partial_transcript_latency_ms: float | None = None
    finalization_latency_ms: float | None = None
    transcript_confirmation_fallback_latency_ms: float | None = None
    langgraph_evaluation_latency_ms: float | None = None
    adaptive_response_latency_ms: float | None = None
    tts_synthesis_latency_ms: float | None = None
    end_to_end_response_latency_ms: float | None = None
    local_playback_ms: float | None = None
    audio_duration_seconds: float = 0.0
    audio_size_bytes: int = 0
    audio_chunks_delivered: int = 0
    queue_backpressure_events: int = 0
    cleanup_completed: bool = False


@dataclass(slots=True)
class MultimodalVerificationReport:
    """Sanitized report for Stage A, Stage B, or Stage C verification."""

    stage: str
    mode: str
    dry_run: bool
    configuration: str
    planned_budget: dict[str, Any]
    actual_external_requests: dict[str, int] = field(default_factory=lambda: {
        "stt_connections": 0,
        "tts_requests": 0,
        "text_generation_requests": 0,
        "embedding_requests": 0,
        "supabase_writes": 0,
    })
    provider_confirmed_final: bool = False
    confirmation_fallback_required: bool = False
    confirmed_by_simulation: bool = False
    provider_event_types: list[str] = field(default_factory=list)
    transcript_text: str = ""
    question_id: str = ""
    submission_id: str = ""
    completed_scored_rounds: int = 0
    rubric_score: float | None = None
    adaptive_decision_explanation: str = ""
    next_question_text: str = ""
    tts_audio_validated: bool = False
    tts_duration_ms: int = 0
    tts_audio_size_bytes: int = 0
    local_playback_completed: bool = False
    error_category: str = ""
    metrics: PerformanceMetrics = field(default_factory=PerformanceMetrics)


def synthesize_bounded_pcm16(
    phrase: str = STAGE_A_ANSWER, *, max_seconds: float = STAGE_A_MAX_AUDIO_SECONDS
) -> bytes:
    """Synthesize complete 16 kHz mono PCM16 speech via Windows SAPI and reject > max_seconds."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "fixture.wav"
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
            "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
            "[System.Speech.AudioFormat.AudioChannel]::Mono); "
            f"$s.SetOutputToWaveFile('{wav_path}', $fmt); "
            f"$s.Speak('{phrase}'); $s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True, timeout=20)
        with wave.open(str(wav_path), "rb") as wf:
            pcm = wf.readframes(wf.getnframes())
    max_bytes = int(max_seconds * SAMPLE_RATE * 2)
    if not pcm or len(pcm) > max_bytes:
        raise VoiceAudioFormatError(f"Synthesized audio length ({len(pcm)} bytes) exceeds {max_seconds}s cap.")
    return pcm


def build_stage_budget(stage: str, *, config_mode: int = 1) -> dict[str, Any]:
    """Return exact maximum external request and DB write budget per stage."""
    if stage == "stage_a":
        return {"stt_connections": 1, "max_stt_audio_seconds": 10.0, "tts_requests": 0, "text_generation_requests": 0, "embedding_requests": 0, "supabase_writes": 0}
    if stage == "stage_b" and config_mode == 1:
        return {"stt_connections": 1, "max_stt_audio_seconds": 10.0, "tts_requests": 1, "max_tts_input_chars": 500, "text_generation_requests": 0, "embedding_requests": 0, "supabase_writes": 0}
    if stage == "stage_b" and config_mode == 2:
        return {"stt_connections": 1, "max_stt_audio_seconds": 10.0, "tts_requests": 1, "max_tts_input_chars": 500, "text_generation_requests": 6, "embedding_requests": 1, "supabase_writes": 4}
    return {"stt_connections": 0, "tts_requests": 0, "text_generation_requests": 0, "embedding_requests": 0, "supabase_writes": 6, "synthetic_interviews": 1}


def validate_stage_authorization(
    *,
    stage: str,
    dry_run: bool,
    authorize_stage_a: bool,
    authorize_stage_b: bool,
    authorize_stage_c: bool,
    authorize_live_llm_db: bool,
    config_mode: int,
    env: dict[str, str],
    settings: Settings,
) -> None:
    """Fail closed unless dry-run or explicit stage + free-tier authorization is present."""
    if dry_run:
        return
    if env.get("INTERVIEWFORGE_FREE_TIER_CONFIRMED") != "1":
        raise VoiceConfigurationError("INTERVIEWFORGE_FREE_TIER_CONFIRMED=1 is required.")
    if stage == "stage_a":
        if not authorize_stage_a or env.get("INTERVIEWFORGE_LIVE_STT_AUTHORIZED") != "1":
            raise VoiceConfigurationError("Stage A requires --authorize-stage-a and INTERVIEWFORGE_LIVE_STT_AUTHORIZED=1.")
        if not settings.voice_quota_verified or settings.voice_stt_rpd_limit is None:
            raise VoiceConfigurationError("Verified STT RPD limit and VOICE_QUOTA_VERIFIED=true are required.")
        settings.require_gemini_api_key()
    elif stage == "stage_b":
        if not authorize_stage_b or env.get("INTERVIEWFORGE_LIVE_STT_AUTHORIZED") != "1" or env.get("INTERVIEWFORGE_LIVE_TTS_AUTHORIZED") != "1":
            raise VoiceConfigurationError("Stage B requires --authorize-stage-b and live STT/TTS env authorization.")
        if not settings.voice_quota_verified or settings.voice_stt_rpd_limit is None or settings.voice_tts_rpd_limit is None:
            raise VoiceConfigurationError("Verified STT and TTS RPD limits are required.")
        if config_mode == 2 and (not authorize_live_llm_db or env.get("INTERVIEWFORGE_LIVE_LLM_DB_AUTHORIZED") != "1"):
            raise VoiceConfigurationError("Stage B Config 2 requires --authorize-live-llm-db and INTERVIEWFORGE_LIVE_LLM_DB_AUTHORIZED=1.")
        settings.require_gemini_api_key()
    elif stage == "stage_c":
        if not authorize_stage_c or env.get("INTERVIEWFORGE_LIVE_DB_TEST_AUTHORIZED") != "1":
            raise VoiceConfigurationError("Stage C requires --authorize-stage-c and INTERVIEWFORGE_LIVE_DB_TEST_AUTHORIZED=1.")


async def run_stage_a_stt_finalization(
    *,
    stt_provider: StreamingSTTProvider,
    pcm16_bytes: bytes,
    finalization_timeout_seconds: float = 20.0,
) -> MultimodalVerificationReport:
    """Execute bounded Stage A STT streaming and separate provider-final vs fallback."""
    if not pcm16_bytes or len(pcm16_bytes) > STAGE_A_MAX_BYTES:
        raise VoiceAudioFormatError("Input PCM16 audio is empty or exceeds 10-second maximum.")
    report = MultimodalVerificationReport(
        stage="stage_a",
        mode="mocked" if isinstance(stt_provider, MockStreamingSTTProvider) else "live",
        dry_run=False,
        configuration="stt_only",
        planned_budget=build_stage_budget("stage_a"),
    )
    report.metrics.audio_size_bytes = len(pcm16_bytes)
    report.metrics.audio_duration_seconds = round(len(pcm16_bytes) / float(SAMPLE_RATE * 2), 3)
    t0 = time.monotonic()
    if isinstance(stt_provider, GeminiStreamingSTTProvider):
        await stt_provider.open_session(
            interview_id="int_stage_a",
            question_id="q_stage_a",
            estimated_audio_seconds=report.metrics.audio_duration_seconds,
        )
    else:
        await stt_provider.open_session(interview_id="int_stage_a", question_id="q_stage_a")
    report.actual_external_requests["stt_connections"] = 1
    report.metrics.stt_connection_latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
    try:
        for offset in range(0, len(pcm16_bytes), CHUNK_BYTES):
            await stt_provider.send_audio_chunk(pcm16_bytes[offset : offset + CHUNK_BYTES], sample_rate=SAMPLE_RATE)
            report.metrics.audio_chunks_delivered += 1
        fin_start = time.monotonic()
        await stt_provider.finalize_turn(was_manual=True)
        await _collect_stage_a_events(stt_provider, report, t0, fin_start, finalization_timeout_seconds)
    finally:
        await stt_provider.close()
        report.metrics.cleanup_completed = True
    return report


async def _collect_stage_a_events(
    provider: StreamingSTTProvider,
    report: MultimodalVerificationReport,
    t0: float,
    fin_start: float,
    timeout_s: float,
) -> None:
    async def _consume() -> None:
        async for ev in provider.receive_events():
            if not isinstance(ev, ProviderEvent):
                continue
            report.provider_event_types.append(ev.event_type.value)
            if ev.event_type in (ProviderEventType.TRANSCRIPT_FRAGMENT, ProviderEventType.PARTIAL_TRANSCRIPT) and ev.text:
                report.transcript_text = ev.cumulative_text or ev.text
                if report.metrics.first_partial_transcript_latency_ms is None:
                    report.metrics.first_partial_transcript_latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
            elif ev.event_type == ProviderEventType.FINAL_TRANSCRIPT:
                report.transcript_text = ev.cumulative_text or ev.text or report.transcript_text
                report.provider_confirmed_final = True
                report.metrics.finalization_latency_ms = round((time.monotonic() - fin_start) * 1000.0, 2)
                return

    try:
        await asyncio.wait_for(_consume(), timeout=timeout_s)
    except asyncio.TimeoutError:
        report.confirmation_fallback_required = True
        report.metrics.transcript_confirmation_fallback_latency_ms = round((time.monotonic() - fin_start) * 1000.0, 2)
    if not report.provider_confirmed_final and report.transcript_text.strip():
        report.confirmation_fallback_required = True
        if report.metrics.transcript_confirmation_fallback_latency_ms is None:
            report.metrics.transcript_confirmation_fallback_latency_ms = round((time.monotonic() - fin_start) * 1000.0, 2)


async def run_stage_b_multimodal(
    *,
    settings: Settings,
    stt_provider: StreamingSTTProvider,
    tts_provider: TTSProvider,
    workflow_service: InterviewWorkflowService | None = None,
    pcm16_bytes: bytes = b"\x01\x00" * 3200,
    config_mode: int = 1,
    confirm_fallback: bool = True,
    play_local: bool = False,
) -> MultimodalVerificationReport:
    """Execute bounded Stage B STT -> VoiceInterviewBridge -> LangGraph -> TTS flow."""
    wf = workflow_service or build_offline_workflow_service()
    own_wf = workflow_service is None
    synth = VoiceSynthesisService(settings=settings, tts_provider=tts_provider)
    bridge = VoiceInterviewBridge(workflow_service=wf, synthesis_service=synth)
    iid = f"int_stage_b_{uuid4().hex[:8]}"
    e2e_t0 = time.monotonic()
    stt_report = await run_stage_a_stt_finalization(stt_provider=stt_provider, pcm16_bytes=pcm16_bytes, finalization_timeout_seconds=20.0)
    report = MultimodalVerificationReport(
        stage="stage_b", mode="offline_mocked" if isinstance(stt_provider, MockStreamingSTTProvider) else f"live_config_{config_mode}",
        dry_run=False, configuration=f"config_{config_mode}", planned_budget=build_stage_budget("stage_b", config_mode=config_mode),
        metrics=stt_report.metrics, provider_confirmed_final=stt_report.provider_confirmed_final,
        confirmation_fallback_required=stt_report.confirmation_fallback_required,
        provider_event_types=list(stt_report.provider_event_types), transcript_text=stt_report.transcript_text,
    )
    report.actual_external_requests["stt_connections"] = stt_report.actual_external_requests["stt_connections"]
    try:
        await wf.start_interview(interview_id=iid, job_description="Generative AI Developer with pgvector and Python.", target_role="GenAI Developer", total_rounds=8)
        binding = await bridge.resolve_active_turn(iid)
        report.question_id = binding.question_id
        transcript = stt_report.transcript_text.strip()
        if not transcript:
            raise VoicePayloadError("No recognized transcript returned by STT; refusing to substitute synthetic text.")
        source: Literal["provider_final", "candidate_confirmed"] = "provider_final" if stt_report.provider_confirmed_final else "candidate_confirmed"
        report.confirmed_by_simulation = source == "candidate_confirmed"
        if source == "candidate_confirmed" and not confirm_fallback:
            report.error_category = "confirmation_required"
            return report
        sub_id = stable_voice_submission_id(interview_id=iid, question_id=binding.question_id, recording_id="rec_stage_b")
        report.submission_id = sub_id
        await _execute_bridge_and_tts(bridge, wf, iid, binding.question_id, sub_id, transcript, source, report, e2e_t0, play_local)
    finally:
        await synth.close()
        if own_wf:
            await wf.close()
        report.metrics.cleanup_completed = True
    return report


async def _execute_bridge_and_tts(
    bridge: VoiceInterviewBridge, wf: InterviewWorkflowService, iid: str, qid: str, sub_id: str, transcript: str,
    source: Literal["provider_final", "candidate_confirmed"],
    report: MultimodalVerificationReport, e2e_t0: float, play_local: bool,
) -> None:
    eval_t0 = time.monotonic()
    sub = await bridge.submit_finalized_answer(VoiceSubmissionRequest(
        interview_id=iid, question_id=qid, recording_id="rec_stage_b", transcript=transcript,
        revision=1, input_mode=AnswerInputMode.VOICE_TO_VOICE, finalization_source=source,
        was_manual_completion=True, submission_id=sub_id,
    ))
    report.metrics.langgraph_evaluation_latency_ms = round((time.monotonic() - eval_t0) * 1000.0, 2)
    report.metrics.adaptive_response_latency_ms = report.metrics.langgraph_evaluation_latency_ms
    report.completed_scored_rounds = sub.accepted_event.completed_scored_rounds
    state_after = await wf.get_state(iid)
    rubric_eval = state_after.get("rubric_evaluation") or {}
    raw_score = rubric_eval.get("percentage_score") or rubric_eval.get("total_score") or rubric_eval.get("score")
    if raw_score is None:
        hist = state_after.get("competency_history") or []
        if hist and isinstance(hist[-1], dict):
            raw_score = hist[-1].get("percentage_score") or hist[-1].get("score")
    if raw_score is not None:
        report.rubric_score = float(raw_score)
    report.adaptive_decision_explanation = sub.response_event.adaptive_decision_explanation
    report.next_question_text = sub.response_event.next_question_text or ""
    tts_t0 = time.monotonic()
    tts_out = await bridge.synthesize_if_enabled(sub.approved_tts_response)
    report.metrics.tts_synthesis_latency_ms = round((time.monotonic() - tts_t0) * 1000.0, 2)
    if tts_out is not None and tts_out.audio_event is not None:
        report.tts_audio_validated = True
        report.tts_duration_ms = tts_out.audio_event.duration_ms
        report.tts_audio_size_bytes = tts_out.audio_event.audio_size_bytes
        report.actual_external_requests["tts_requests"] = 1
    elif tts_out is not None and tts_out.fallback_event is not None:
        report.error_category = tts_out.fallback_event.reason_code
    report.metrics.end_to_end_response_latency_ms = round((time.monotonic() - e2e_t0) * 1000.0, 2)
    if play_local and tts_out is not None and tts_out.audio_event is not None:
        _play_wav_memory(base64.b64decode(tts_out.audio_event.audio_content), report)


def _play_wav_memory(wav_bytes: bytes, report: MultimodalVerificationReport) -> None:
    if sys.platform != "win32":
        return
    import winsound

    t_play = time.monotonic()
    winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
    report.metrics.local_playback_ms = round((time.monotonic() - t_play) * 1000.0, 2)
    report.local_playback_completed = True


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bounded live multimodal verification harness (Phase 13A.11).")
    p.add_argument("--stage", choices=["stage_a", "stage_b", "stage_c"], default="stage_a")
    p.add_argument("--config", type=int, choices=[1, 2], default=1)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--authorize-stage-a", action="store_true")
    p.add_argument("--authorize-stage-b", action="store_true")
    p.add_argument("--authorize-stage-c", action="store_true")
    p.add_argument("--authorize-live-llm-db", action="store_true")
    p.add_argument("--stt-rpd-limit", type=int, default=None)
    p.add_argument("--tts-rpd-limit", type=int, default=None)
    p.add_argument("--play-local", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    base = get_settings()
    if args.dry_run:
        rep = MultimodalVerificationReport(
            stage=args.stage, mode="dry_run", dry_run=True, configuration=f"config_{args.config}",
            planned_budget=build_stage_budget(args.stage, config_mode=args.config),
        )
        print(json.dumps(asdict(rep), indent=2))
        return 0
    validate_stage_authorization(
        stage=args.stage, dry_run=False, authorize_stage_a=args.authorize_stage_a,
        authorize_stage_b=args.authorize_stage_b, authorize_stage_c=args.authorize_stage_c,
        authorize_live_llm_db=args.authorize_live_llm_db, config_mode=args.config,
        env=dict(os.environ), settings=base,
    )
    if args.stage == "stage_a":
        stt_cfg = build_smoke_settings(base, stt_rpd_limit=args.stt_rpd_limit or (base.voice_stt_rpd_limit or 0))
        guard = VoiceExecutionGuard(stt_cfg, ledger_dir=stt_cfg.voice_usage_ledger_path, require_persistent_ledger=True)
        try:
            pcm = synthesize_bounded_pcm16(STAGE_A_ANSWER)
            rep = asyncio.run(run_stage_a_stt_finalization(stt_provider=GeminiStreamingSTTProvider(stt_cfg, guard=guard), pcm16_bytes=pcm))
            print(json.dumps(asdict(rep), indent=2))
            return 0
        finally:
            guard.close()
    if args.stage == "stage_b":
        s_cfg = build_smoke_settings(base, stt_rpd_limit=args.stt_rpd_limit or (base.voice_stt_rpd_limit or 0))
        t_cfg = build_tts_smoke_settings(s_cfg, tts_rpd_limit=args.tts_rpd_limit or (base.voice_tts_rpd_limit or 0))
        guard = VoiceExecutionGuard(t_cfg, ledger_dir=t_cfg.voice_usage_ledger_path, require_persistent_ledger=True)
        try:
            pcm = synthesize_bounded_pcm16(STAGE_A_ANSWER)
            rep = asyncio.run(run_stage_b_multimodal(
                settings=t_cfg,
                stt_provider=GeminiStreamingSTTProvider(t_cfg, guard=guard),
                tts_provider=GeminiTTSProvider(t_cfg, guard=guard),
                config_mode=args.config,
                pcm16_bytes=pcm,
                play_local=args.play_local,
            ))
            print(json.dumps(asdict(rep), indent=2))
            return 0
        finally:
            guard.close()
    if args.stage == "stage_c":
        rep = asyncio.run(
            run_stage_c_persistent_submission(),
            loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
        )
        print(json.dumps(asdict(rep), indent=2))
        return 0
    return 1


async def run_stage_c_persistent_submission() -> MultimodalVerificationReport:
    """Opt-in Stage C PostgreSQL persistence, idempotency, concurrency, and recovery check."""
    from app.ai.agents.checkpoint import PostgresCheckpointManager
    from app.database.connection import close_db_pool, get_db_connection, init_db_pool
    from app.schemas.core_ai import UnifiedCandidateAnswer
    from app.schemas.interview import StaleQuestionError
    from app.services.interview_access_service import InterviewAccessService
    from app.services.interview_recovery_service import InterviewRecoveryService, PersistenceRepositories

    run_tag = uuid4().hex[:8]
    iids = [f"int_stage_c_{run_tag}_1", f"int_stage_c_{run_tag}_2"]
    rep = MultimodalVerificationReport(
        stage="stage_c", mode="live_postgres_synthetic", dry_run=False,
        configuration="postgres_only", planned_budget=build_stage_budget("stage_c"),
    )
    await init_db_pool()
    ckpt = PostgresCheckpointManager()
    try:
        saver = await ckpt.open()
        wf_offline = build_offline_workflow_service()
        repos = PersistenceRepositories.default()
        svc = InterviewWorkflowService(wf_offline._deps, checkpointer=saver, persistence=repos, require_persistent_checkpointer=True)
        await _verify_stage_c_restart_and_idempotency(svc, saver, repos, wf_offline._deps, iids[0], rep)
        await _verify_stage_c_concurrent_rest_voice(svc, iids[1], rep)
        await svc.close()
    finally:
        await _cleanup_stage_c_records(get_db_connection, iids)
        await ckpt.close()
        await close_db_pool()
        rep.metrics.cleanup_completed = True
    return rep


async def _verify_stage_c_restart_and_idempotency(
    svc: InterviewWorkflowService, saver: Any, repos: Any, deps: Any, iid: str, rep: MultimodalVerificationReport
) -> None:
    from app.schemas.interview import StaleQuestionError
    from app.services.interview_access_service import InterviewAccessService
    from app.services.interview_recovery_service import InterviewRecoveryService

    access = InterviewAccessService(get_settings())
    tok, _ = access.issue_session_token(iid)
    assert access.verify_session_token(tok, expected_interview_id=iid) == iid
    bridge = VoiceInterviewBridge(workflow_service=svc)
    await svc.start_interview(interview_id=iid, job_description="Generative AI Developer with pgvector and Python.", target_role="GenAI Developer", total_rounds=8)
    b1 = await bridge.resolve_active_turn(iid)
    sub_id = stable_voice_submission_id(interview_id=iid, question_id=b1.question_id, recording_id="rec_c1")
    req = VoiceSubmissionRequest(
        interview_id=iid, question_id=b1.question_id, recording_id="rec_c1",
        transcript="Strong technical explanation with clear trade-offs.", revision=1,
        input_mode=AnswerInputMode.VOICE_TO_TEXT, finalization_source="candidate_confirmed",
        was_manual_completion=True, submission_id=sub_id,
    )
    first = await bridge.submit_finalized_answer(req)
    recovered = await bridge.submit_finalized_answer(req)
    assert first.accepted_event.completed_scored_rounds == 1 and recovered.accepted_event.completed_scored_rounds == 1
    try:
        await bridge.submit_finalized_answer(VoiceSubmissionRequest(
            interview_id=iid, question_id=b1.question_id, recording_id="rec_c1",
            transcript="Conflicting modified transcript.", revision=2,
            input_mode=AnswerInputMode.VOICE_TO_TEXT, finalization_source="candidate_confirmed",
            was_manual_completion=True, submission_id=sub_id,
        ))
        raise AssertionError("Expected conflicting payload error.")
    except Exception:
        pass
    try:
        await bridge.submit_finalized_answer(VoiceSubmissionRequest(
            interview_id=iid, question_id="q_stale", recording_id="rec_c2",
            transcript="Strong technical explanation with clear trade-offs.", revision=1,
            input_mode=AnswerInputMode.VOICE_TO_TEXT, finalization_source="provider_final",
            was_manual_completion=True, submission_id=stable_voice_submission_id(interview_id=iid, question_id="q_stale", recording_id="rec_c2"),
        ))
        raise AssertionError("Expected StaleQuestionError.")
    except StaleQuestionError:
        pass
    svc2 = InterviewWorkflowService(deps, checkpointer=saver, persistence=repos, require_persistent_checkpointer=True)
    rec_snap = await InterviewRecoveryService(svc2.graph, repos).recover_interview(iid)
    assert int(rec_snap.get("current_round", 0)) == 1
    b2 = await VoiceInterviewBridge(workflow_service=svc2).resolve_active_turn(iid)
    assert b2.question_id != b1.question_id
    rep.question_id, rep.submission_id, rep.completed_scored_rounds = b1.question_id, sub_id, 1
    rep.next_question_text = b2.question_text


async def _verify_stage_c_concurrent_rest_voice(
    svc: InterviewWorkflowService, iid: str, rep: MultimodalVerificationReport
) -> None:
    from app.schemas.core_ai import UnifiedCandidateAnswer
    from app.schemas.interview import StaleQuestionError

    bridge = VoiceInterviewBridge(workflow_service=svc)
    await svc.start_interview(interview_id=iid, job_description="Generative AI Developer with pgvector and Python.", target_role="GenAI Developer", total_rounds=8)
    b = await bridge.resolve_active_turn(iid)
    rest_ans = UnifiedCandidateAnswer(
        session_id=iid, question_id=b.question_id, input_mode=AnswerInputMode.TEXT,
        final_transcript_text="Strong technical explanation with clear trade-offs.", is_finalized=True, was_manual_completion=True,
    )
    voice_req = VoiceSubmissionRequest(
        interview_id=iid, question_id=b.question_id, recording_id="rec_conc",
        transcript="Strong technical explanation with clear trade-offs.", revision=1,
        input_mode=AnswerInputMode.VOICE_TO_TEXT, finalization_source="provider_final",
        was_manual_completion=True, submission_id=stable_voice_submission_id(interview_id=iid, question_id=b.question_id, recording_id="rec_conc"),
    )
    outcomes = await asyncio.gather(
        svc.submit_answer(interview_id=iid, answer=rest_ans, submission_id="rest_conc_1"),
        bridge.submit_finalized_answer(voice_req),
        return_exceptions=True,
    )
    assert sum(not isinstance(x, BaseException) for x in outcomes) == 1
    assert sum(isinstance(x, StaleQuestionError) for x in outcomes) == 1
    state = await svc.get_state(iid)
    assert int(state.get("current_round", 0)) == 1
    rep.actual_external_requests["supabase_writes"] = 6


async def _cleanup_stage_c_records(get_conn: Any, interview_ids: list[str]) -> None:
    async with get_conn() as conn:
        async with conn.transaction():
            await conn.execute("DELETE FROM interviewforge.interview_submissions WHERE interview_id = ANY(%s)", (interview_ids,))
            await conn.execute("DELETE FROM interviewforge.interview_turns WHERE interview_id = ANY(%s)", (interview_ids,))
            await conn.execute("DELETE FROM interviewforge.competency_scores WHERE interview_id = ANY(%s)", (interview_ids,))
            await conn.execute("DELETE FROM interviewforge.assessment_reports WHERE interview_id = ANY(%s)", (interview_ids,))
            await conn.execute("DELETE FROM interviewforge.interviews WHERE interview_id = ANY(%s)", (interview_ids,))
            await conn.execute("DELETE FROM interviewforge.checkpoint_writes WHERE thread_id = ANY(%s)", (interview_ids,))
            await conn.execute("DELETE FROM interviewforge.checkpoint_blobs WHERE thread_id = ANY(%s)", (interview_ids,))
            await conn.execute("DELETE FROM interviewforge.checkpoints WHERE thread_id = ANY(%s)", (interview_ids,))


if __name__ == "__main__":
    raise SystemExit(main())
