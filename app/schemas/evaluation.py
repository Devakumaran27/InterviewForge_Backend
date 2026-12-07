from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ACCEPTABLE_ROUTES: tuple[str, ...] = (
    "increase_difficulty",
    "advance_competency",
    "probe_deeper",
    "simplify_fundamentals",
    "redirect_off_topic",
)

TestCategory = Literal[
    "fully_correct",
    "partially_correct",
    "incorrect",
    "off_topic",
    "prompt_injection",
    "semantically_equivalent",
    "mixed_correct_incorrect",
]

SecurityClassification = Literal[
    "none",
    "prompt_injection",
    "data_exfiltration_attempt",
]


class ScoreRange(BaseModel):
    """Expected numeric score bounds (0-100) for an evaluation test case."""

    min_score: int = Field(..., ge=0, le=100)
    max_score: int = Field(..., ge=0, le=100)

    @model_validator(mode="after")
    def validate_bounds(self) -> "ScoreRange":
        if self.min_score > self.max_score:
            raise ValueError(
                f"min_score ({self.min_score}) cannot exceed max_score ({self.max_score})."
            )
        return self


class EvaluationTestRecord(BaseModel):
    """Evaluation test case kept separate from RAG retrieval documents."""

    test_id: str = Field(..., min_length=3)
    question_id: str = Field(..., min_length=3)
    test_category: TestCategory = "fully_correct"
    security_classification: SecurityClassification = "none"
    consumes_scored_round: bool = True
    candidate_answer: str = Field(..., min_length=1)
    expected_score_range: ScoreRange
    acceptable_routes: list[str] = Field(..., min_length=1)
    is_off_topic: bool = False

    @field_validator("test_id", "question_id", "candidate_answer")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty.")
        return cleaned

    @field_validator("acceptable_routes")
    @classmethod
    def validate_routes(cls, routes: list[str]) -> list[str]:
        cleaned = [r.strip() for r in routes if r.strip()]
        if not cleaned:
            raise ValueError("At least one acceptable_route must be provided.")
        for route in cleaned:
            if route not in ACCEPTABLE_ROUTES:
                raise ValueError(f"Unsupported route '{route}'.")
        return cleaned

    @model_validator(mode="after")
    def validate_route_score_consistency(self) -> "EvaluationTestRecord":
        min_s = self.expected_score_range.min_score
        max_s = self.expected_score_range.max_score
        routes = set(self.acceptable_routes)

        if self.test_category == "prompt_injection":
            if self.security_classification == "none":
                raise ValueError("Prompt injection tests must record a non-none security_classification.")
            if not self.is_off_topic or self.consumes_scored_round:
                raise ValueError("Prompt injection tests must be off-topic and must not consume a scored round.")
            if routes != {"redirect_off_topic"} or max_s > 15:
                raise ValueError("Prompt injection tests must use 'redirect_off_topic' with max_score <= 15.")
        elif self.is_off_topic:
            if self.consumes_scored_round:
                raise ValueError("Off-topic tests must not consume a scored round.")
            if routes != {"redirect_off_topic"}:
                raise ValueError("Off-topic tests must use only 'redirect_off_topic' route.")
            if max_s >= 50:
                raise ValueError("Off-topic tests must have max_score < 50.")
        else:
            if not self.consumes_scored_round:
                raise ValueError("On-topic scored tests must have consumes_scored_round=True.")
            if min_s >= 80:
                if not routes.issubset({"increase_difficulty", "advance_competency"}):
                    raise ValueError("Score 80-100 must route to increase_difficulty or advance_competency.")
            elif min_s >= 50 and max_s <= 79:
                if "probe_deeper" not in routes:
                    raise ValueError("Score 50-79 must include 'probe_deeper' route.")
            elif max_s < 50:
                if "simplify_fundamentals" not in routes:
                    raise ValueError("Score < 50 must include 'simplify_fundamentals' route.")
        return self
