-- Migration 007: Align interview_turns.answer_input_mode check constraint with AnswerInputMode enum

ALTER TABLE interviewforge.interview_turns
    DROP CONSTRAINT IF EXISTS interview_turns_answer_input_mode_check;

ALTER TABLE interviewforge.interview_turns
    ADD CONSTRAINT interview_turns_answer_input_mode_check
    CHECK (answer_input_mode IN ('text_to_text', 'voice_to_text', 'voice_to_voice'));
