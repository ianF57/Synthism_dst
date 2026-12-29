"""Provider selection by configuration.

This is the single place that decides which backend the service talks to.
Tests exercise ``LLM_PROVIDER=openai_compat`` vs ``LLM_PROVIDER=ollama``
against a stub HTTP server to prove the switch is config-driven only.
"""

from __future__ import annotations

from .. import config as config_module
from ..interfaces import LLMProvider
from .base import BaseLLMProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider
from .opencode import OpenCodeProvider

_REGISTRY: dict[str, type[BaseLLMProvider]] = {
    "ollama": OllamaProvider,
    "openai_compat": OpenAICompatProvider,
    "opencode": OpenCodeProvider,
}


def build_provider(
    settings: config_module.Settings | None = None,
    name: str | None = None,
) -> LLMProvider:
    """Instantiate the configured provider.

    ``name`` overrides ``settings.llm_provider`` (used by the provider-switch test).
    """
    settings = settings or config_module.get_settings()
    key = (name or settings.llm_provider).strip().lower()
    try:
        cls = _REGISTRY[key]
    except KeyError:
        raise ValueError(
            f"unknown llm provider {key!r}; expected one of {sorted(_REGISTRY)}"
        ) from None
    return cls(settings)


def available_providers() -> list[str]:
    return sorted(_REGISTRY)
