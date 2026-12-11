"""Prompt template collections."""

from app.ai.prompts.templates.core_ai import (
    JD_ANALYSIS_PROMPT_ID,
    JD_ANALYSIS_PROMPT_VERSION,
    get_core_ai_templates,
    register_core_ai_templates,
)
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
    "JD_ANALYSIS_PROMPT_ID",
    "JD_ANALYSIS_PROMPT_VERSION",
    "SyntheticClassificationOutput",
    "get_core_ai_templates",
    "get_grounded_generation_templates",
    "get_synthetic_templates",
    "register_core_ai_templates",
    "register_grounded_generation_templates",
    "register_synthetic_templates",
]
