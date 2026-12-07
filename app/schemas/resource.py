from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator

from app.schemas.question import DifficultyLevel
from app.schemas.taxonomy import normalize_skill


class LearningResourceRecord(BaseModel):
    """Free learning resource linked to a technical skill and difficulty level."""

    resource_id: str = Field(..., min_length=3)
    skill: str = Field(..., min_length=1)
    difficulty: DifficultyLevel
    title: str = Field(..., min_length=3)
    url: HttpUrl
    resource_type: str = Field(..., min_length=1)
    cost: Literal["free"] = "free"

    @field_validator("skill")
    @classmethod
    def normalize_skill(cls, value: str) -> str:
        normalized = normalize_skill(value)
        if not normalized:
            raise ValueError("Skill must not be empty.")
        return normalized

    @field_validator("resource_id", "title", "resource_type")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty.")
        return cleaned
