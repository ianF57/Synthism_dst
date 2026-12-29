"""OpenCode Console provider.

OpenCode Console exposes an OpenAI-compatible chat-completions endpoint, but it
is not quite the generic ``openai_compat`` provider:

* the **Go** plan is served from ``/inference/go/...`` and requires a stable
  ``x-opencode-session`` header; without it the gateway returns
  ``400 MissingSessionID``;
* a reasoning model can return an empty ``content`` with its scratchpad in
  ``reasoning_content``, exactly like Ollama's ``message.thinking``. The
  provider records that failure mode rather than pretending the scratchpad is
  the answer.

The provider is selected by configuration alone (``LLM_PROVIDER=opencode``),
which is the same seam every other backend uses.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

import httpx

from .. import config as config_module
from ..interfaces import LLMCallContext, LLMResponse, ModelInfo
from ..schemas import RunParameters
from .base import BaseLLMProvider, estimate_tokens

log = logging.getLogger(__name__)


class OpenCodeProvider(BaseLLMProvider):
    """OpenAI-compatible client for OpenCode Console (Go or pay-as-you-go)."""

    name = "opencode"

    def __init__(self, settings: config_module.Settings) -> None:
        super().__init__(settings)
        self.base_url = settings.opencode_base_url.rstrip("/")
        self.model = settings.opencode_model
        self.api_key = settings.opencode_api_key
        # Go requires this header. A generated id is stable for the lifetime of
        # this provider, which is one simulation run (or one process), so the
        # gateway can reuse its prompt cache across that run's turns.
        self.session_id = settings.opencode_session_id or (
            "ses_" + uuid.uuid4().hex[:24]
        )

    @property
    def is_go(self) -> bool:
        return "/go/" in self.base_url or self.base_url.endswith("/go")

    def describe(self) -> ModelInfo:
        if self._model_cache is None:
            self._model_cache = ModelInfo(
                provider=self.name,
                model=self.model,
                # The gateway does not publish a model build digest.
                digest=None,
                extra={
                    "base_url": self.base_url,
                    "api": "chat.completions",
                    "plan": "go" if self.is_go else "pay_as_you_go",
                },
            )
        return self._model_cache

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "x-opencode-session": self.session_id,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _call_once(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
        }
        seed = (params.extra or {}).get("seed")
        if seed is not None:
            payload["seed"] = seed

        started = time.perf_counter()
        with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
            response.raise_for_status()
            data = response.json()
        latency_ms = (time.perf_counter() - started) * 1000.0

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""

        usage_obj = data.get("usage") or {}
        prompt_tokens = usage_obj.get("prompt_tokens")
        completion_tokens = usage_obj.get("completion_tokens")
        cached_tokens = (
            (usage_obj.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage_obj.get("cache_read_input_tokens")
            or 0
        )
        estimated = False
        if prompt_tokens is None or completion_tokens is None:
            prompt_tokens = estimate_tokens(prompt)
            completion_tokens = estimate_tokens(text)
            cached_tokens = 0
            estimated = True

        usage = self._usage(
            int(prompt_tokens),
            int(completion_tokens),
            latency_ms,
            estimated,
            cached_prompt_tokens=int(cached_tokens),
        )
        if data.get("model"):
            usage.model = data["model"]

        raw: dict[str, Any] = {
            "finish_reason": choice.get("finish_reason"),
            "provider_session": self.session_id,
        }
        if not text and reasoning:
            raw["empty_content_with_reasoning"] = True
            log.warning(
                "opencode returned empty content with %d chars of reasoning "
                "(finish_reason=%s); the model spent its budget reasoning. "
                "Raise max_tokens or use a non-reasoning model.",
                len(reasoning),
                choice.get("finish_reason"),
            )

        return LLMResponse(text=text, usage=usage, raw=raw)
