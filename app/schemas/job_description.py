from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.taxonomy import normalize_skill

SeniorityLevel = Literal["junior", "mid", "senior"]


class JobDescriptionRecord(BaseModel):
    """Structured job description used to extract competencies and drive interviews."""

    job_id: str = Field(..., min_length=3)
    job_title: str = Field(..., min_length=2)
    seniority: SeniorityLevel
    description: str = Field(..., min_length=20)
    required_skills: list[str] = Field(..., min_length=1)

    @field_validator("job_id", "job_title", "description")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty.")
        return cleaned

    @field_validator("required_skills")
    @classmethod
    def validate_skills(cls, skills: list[str]) -> list[str]:
        cleaned = [normalize_skill(s) for s in skills if normalize_skill(s)]
        if not cleaned:
            raise ValueError("At least one required skill must be specified.")
        return cleaned
