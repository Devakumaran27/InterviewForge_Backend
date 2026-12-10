"""Prompt template collections."""

from app.ai.prompts.templates.grounded_generation import (
    get_grounded_generation_templates,
    register_grounded_generation_templates,
)
from app.ai.prompts.templates.synthetic import (
    SyntheticClassificationOutput,
    get_synthetic_templates,
    register_synthetic_templates,
)

__all__ = [
    "SyntheticClassificationOutput",
    "get_grounded_generation_templates",
    "get_synthetic_templates",
    "register_grounded_generation_templates",
    "register_synthetic_templates",
]
