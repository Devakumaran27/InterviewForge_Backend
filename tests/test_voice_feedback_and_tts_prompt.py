"""Phase 16.5.4 regression test for distinct spoken feedback and combined TTS prompt."""

from __future__ import annotations

from types import SimpleNamespace

from app.schemas.core_ai import AnswerInputMode
from app.services.voice_interview_bridge import VoiceInterviewBridge, VoiceSubmissionRequest


def test_voice_bridge_combines_distinct_candidate_safe_feedback_and_next_question() -> None:
    """Verify distinct candidate_safe_feedback and combined single-TTS prompt."""
    snap = {
        "current_round": 4,
        "consumed_scored_round": True,
        "is_completed": False,
        "rubric_evaluation": {"performance_band": "strong", "strengths": ["FastAPI yield"]},
        "knowledge_gaps": {"demonstrated_concepts": ["async generator cleanup"]},
        "prompt": {
            "decision_explanation": {"explanation": "Moving to another required skill."},
            "candidate_question": {
                "question_id": "q_5",
                "question_text": "How do LangGraph checkpoints persist state?",
                "difficulty": "easy",
            },
            "round_number": 5,
        },
    }
    bridge = VoiceInterviewBridge(
        workflow_service=SimpleNamespace(),  # type: ignore[arg-type]
        synthesis_service=SimpleNamespace(),  # type: ignore[arg-type]
    )
    req = VoiceSubmissionRequest(
        interview_id="int_tts_01",
        question_id="q_4",
        recording_id="rec_4",
        transcript="Yield runs teardown after response.",
        revision=1,
        input_mode=AnswerInputMode.VOICE_TO_VOICE,
        finalization_source="candidate_confirmed",
        was_manual_completion=True,
        submission_id="vsub_4",
    )
    res = bridge._project_result(req, snap, prev_round=3, planned_rounds=8)
    assert res.response_event.adaptive_decision_explanation == "Moving to another required skill."
    assert res.response_event.candidate_safe_feedback != res.response_event.adaptive_decision_explanation
    assert res.approved_tts_response is not None
    assert res.response_event.candidate_safe_feedback in res.approved_tts_response.text
    assert "How do LangGraph checkpoints persist state?" in res.approved_tts_response.text
