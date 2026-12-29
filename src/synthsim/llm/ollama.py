"""Ollama provider.

Uses the native ``/api/chat`` endpoint. Ollama reports ``prompt_eval_count``
and ``eval_count``, which map to prompt and completion tokens, and exposes a
content digest per model via ``/api/tags`` — that digest is recorded on every
call so a run can be attributed to an exact model build.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from .. import config as config_module
from ..interfaces import LLMCallContext, LLMResponse, ModelInfo
from ..schemas import RunParameters
from .base import BaseLLMProvider, estimate_tokens

log = logging.getLogger(__name__)


class OllamaProvider(BaseLLMProvider):
    name = "ollama"

    def __init__(self, settings: config_module.Settings) -> None:
        super().__init__(settings)
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self.api_key = settings.ollama_api_key

    @property
    def is_cloud(self) -> bool:
        """True when pointed at Ollama Cloud rather than a local daemon."""
        return bool(self.api_key) or "ollama.com" in self.base_url

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    # ------------------------------------------------------------------ model
    def describe(self) -> ModelInfo:
        if self._model_cache is not None:
            return self._model_cache

        digest: str | None = None
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.get(f"{self.base_url}/api/tags", headers=self._headers())
                resp.raise_for_status()
                for entry in resp.json().get("models", []):
                    if entry.get("name") == self.model or entry.get("model") == self.model:
                        digest = entry.get("digest")
                        break
        except Exception:  # noqa: BLE001 - digest is best-effort metadata
            digest = None

        self._model_cache = ModelInfo(
            provider=self.name,
            model=self.model,
            digest=digest,
            extra={
                "base_url": self.base_url,
                "api": "native",
                "cloud": self.is_cloud,
            },
        )
        return self._model_cache

    # ------------------------------------------------------------------- call
    def _call_once(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # User extras first, then the validated values. The other order let
            # ``parameters.extra.ollama_options.num_predict`` override
            # ``max_tokens``, so a client could ask for unbounded generation
            # while the reservation was computed without reference to it.
            "options": {
                **(params.extra.get("ollama_options", {}) or {}),
                "temperature": params.temperature,
                "top_p": params.top_p,
                "num_predict": params.max_tokens,
            },
        }
        # Reasoning models put their scratchpad in `thinking` and can return an
        # empty `content` when the budget runs out mid-thought. Omitting the
        # flag entirely (None) keeps this working against older daemons that
        # reject the parameter.
        think = self.settings.ollama_think
        if think is not None:
            payload["think"] = bool(think)

        started = time.perf_counter()
        with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/api/chat", json=payload, headers=self._headers()
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - started) * 1000.0

        message = data.get("message") or {}
        text = message.get("content", "") or ""
        thinking = message.get("thinking") or ""

        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        # Ollama reports how much of the prompt it served from its own cache, and
        # cached input is fifty times cheaper than uncached on this provider. It
        # arrives in the same response as the other two counts, so reading it costs
        # nothing and not reading it costs the accuracy of the whole price table.
        cached_tokens = data.get("prompt_eval_cached_count") or 0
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
            # Ollama echoes the resolved model name.
            usage.model = data["model"]

        raw: dict[str, Any] = {
            "done_reason": data.get("done_reason"),
            "think_requested": self.settings.ollama_think,
        }
        # Surface the failure mode explicitly rather than returning a silent "".
        if not text and thinking:
            raw["empty_content_with_thinking"] = True
            log.warning(
                "ollama returned empty content with %d chars of thinking "
                "(done_reason=%s); the model spent its budget reasoning. "
                "Set OLLAMA_THINK=false or raise max_tokens.",
                len(thinking),
                data.get("done_reason"),
            )

        return LLMResponse(text=text, usage=usage, raw=raw)
