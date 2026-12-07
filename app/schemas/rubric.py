from pydantic import BaseModel, Field, field_validator, model_validator


class RubricCriterion(BaseModel):
    """Individual scoring criterion with partial-credit guidance."""

    concept: str = Field(..., min_length=1)
    max_score: int = Field(..., ge=1, le=100)
    scoring_guidance: str = Field(
        default="Award full credit for accurate, semantically equivalent explanation; award partial credit for incomplete but directionally correct reasoning; award 0 for factually incorrect claims.",
        min_length=5,
    )
    partial_credit_rules: str = Field(
        default="50% credit if core intuition is stated without technical specifics or edge cases.",
        min_length=5,
    )

    @field_validator("concept", "scoring_guidance", "partial_credit_rules")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Rubric text field must not be empty.")
        return cleaned


class RubricRecord(BaseModel):
    """Structured rubric linked to a QuestionRecord via question_id."""

    rubric_id: str = Field(..., min_length=3)
    question_id: str = Field(..., min_length=3)
    criteria: list[RubricCriterion] = Field(..., min_length=1)
    maximum_score: int = Field(default=100, ge=100, le=100)
    requires_human_review: bool = True

    @model_validator(mode="after")
    def validate_total_score(self) -> "RubricRecord":
        total = sum(criterion.max_score for criterion in self.criteria)
        if total != self.maximum_score or self.maximum_score != 100:
            raise ValueError(
                f"Sum of rubric criterion scores ({total}) must equal 100."
            )
        concepts = [c.concept.lower() for c in self.criteria]
        if len(concepts) != len(set(concepts)):
            raise ValueError("Rubric criteria concepts must not overlap or duplicate.")
        return self
