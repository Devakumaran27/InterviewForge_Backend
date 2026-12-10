"""Centralized in-memory semantic-versioned PromptRegistry."""

from __future__ import annotations

from app.ai.prompts.exceptions import (
    DuplicatePromptVersionError,
    InvalidPromptTemplateError,
    PromptNotFoundError,
    PromptVersionNotFoundError,
)
from app.ai.prompts.renderer import PromptRenderer
from app.ai.prompts.validator import validate_template_definition
from app.schemas.prompt import (
    PromptIdentifier,
    PromptMetadata,
    PromptRenderRequest,
    PromptTemplate,
    PromptVersion,
    RenderedPrompt,
)


class PromptRegistry:
    """In-memory registry storing immutable, semantic-versioned PromptTemplates."""

    def __init__(self, *, renderer: PromptRenderer | None = None) -> None:
        self._templates: dict[str, dict[str, PromptTemplate]] = {}
        self._renderer = renderer or PromptRenderer()

    @property
    def renderer(self) -> PromptRenderer:
        return self._renderer

    def register(self, template: PromptTemplate) -> PromptTemplate:
        """Validate and register an immutable PromptTemplate without overwriting."""
        if not isinstance(template, PromptTemplate):
            raise InvalidPromptTemplateError(
                "PromptRegistry.register requires a PromptTemplate instance."
            )

        validate_template_definition(template)
        versions = self._templates.setdefault(template.prompt_id, {})
        if template.version in versions:
            raise DuplicatePromptVersionError(
                f"Prompt '{template.prompt_id}' version '{template.version}' is already registered.",
                prompt_id=template.prompt_id,
            )

        stored = template.model_copy(deep=True)
        versions[stored.version] = stored
        return stored

    def exists(self, prompt_id: str, version: str | None = None) -> bool:
        """Return True if prompt_id (and optional semantic version) is registered."""
        versions = self._templates.get(prompt_id)
        if not versions:
            return False
        if version is None:
            return True
        return version in versions

    def list_prompts(self) -> list[PromptMetadata]:
        """Return metadata for the latest version of each registered prompt."""
        items: list[PromptMetadata] = []
        for pid in sorted(self._templates.keys()):
            latest = self.get(pid)
            items.append(latest.to_metadata())
        return items

    def list_versions(self, prompt_id: str) -> list[str]:
        """Return semantic versions for prompt_id sorted ascending numerically."""
        versions = self._templates.get(prompt_id)
        if not versions:
            raise PromptNotFoundError(
                f"Prompt '{prompt_id}' is not registered.",
                prompt_id=prompt_id,
            )
        parsed = sorted(PromptVersion.model_validate(v) for v in versions.keys())
        return [pv.raw for pv in parsed]

    def get_latest_version(self, prompt_id: str) -> str:
        """Return the highest semantic version registered for prompt_id."""
        ordered = self.list_versions(prompt_id)
        return ordered[-1]

    def get(
        self, prompt_id: str, version: str | None = None
    ) -> PromptTemplate:
        """Retrieve a defensive copy of a registered PromptTemplate."""
        try:
            normalized_id = PromptIdentifier(value=prompt_id).value
        except ValueError as exc:
            raise PromptNotFoundError(
                f"Invalid or unknown prompt identifier '{prompt_id}'.",
                prompt_id=prompt_id,
            ) from exc

        versions = self._templates.get(normalized_id)
        if not versions:
            raise PromptNotFoundError(
                f"Prompt '{normalized_id}' is not registered.",
                prompt_id=normalized_id,
            )

        if version is None:
            target_version = self.get_latest_version(normalized_id)
        else:
            try:
                target_version = PromptVersion.model_validate(version).raw
            except ValueError as exc:
                raise PromptVersionNotFoundError(
                    f"Invalid version '{version}' for prompt '{normalized_id}'.",
                    prompt_id=normalized_id,
                ) from exc
            if target_version not in versions:
                raise PromptVersionNotFoundError(
                    f"Version '{target_version}' not found for prompt '{normalized_id}'.",
                    prompt_id=normalized_id,
                )

        return versions[target_version].model_copy(deep=True)

    def render(self, request: PromptRenderRequest) -> RenderedPrompt:
        """Resolve a prompt template and render it safely."""
        template = self.get(request.prompt_id, version=request.version)
        return self._renderer.render(template, request.variables)
