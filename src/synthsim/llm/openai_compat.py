"""OpenAI-compatible chat-completions provider.

Works against any endpoint speaking the OpenAI wire format (OpenAI itself,
vLLM, LM Studio, a proxy, or Ollama's ``/v1`` shim). Usage comes from the
response's ``usage`` object.
"""

from __future__ import annotations

import time

import httpx

from .. import config as config_module
from ..interfaces import LLMCallContext, LLMResponse, ModelInfo
from ..schemas import RunParameters
from .base import BaseLLMProvider, estimate_tokens


class OpenAICompatProvider(BaseLLMProvider):
    name = "openai_compat"

    def __init__(self, settings: config_module.Settings) -> None:
        super().__init__(settings)
        self.base_url = settings.openai_base_url.rstrip("/")
        self.model = settings.openai_model
        self.api_key = settings.openai_api_key

    def describe(self) -> ModelInfo:
        if self._model_cache is None:
            self._model_cache = ModelInfo(
                provider=self.name,
                model=self.model,
                digest=None,  # OpenAI-compatible endpoints expose no model digest
                extra={"base_url": self.base_url, "api": "chat.completions"},
            )
        return self._model_cache

    def _call_once(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
        }
        # The engine passes a per-turn seed through ``extra``. Ollama reads it
        # from ``ollama_options``; this provider used to drop ``extra`` entirely,
        # so a same-seed run on openai_compat was not reproducible even though
        # the engine's determinism contract says it is. Servers that do not
        # support ``seed`` ignore it.
        seed = (params.extra or {}).get("seed")
        if seed is not None:
            payload["seed"] = seed

        started = time.perf_counter()
        with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - started) * 1000.0

        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content", "") or ""

        usage_obj = data.get("usage") or {}
        prompt_tokens = usage_obj.get("prompt_tokens")
        completion_tokens = usage_obj.get("completion_tokens")
        estimated = False
        if prompt_tokens is None or completion_tokens is None:
            prompt_tokens = estimate_tokens(prompt)
            completion_tokens = estimate_tokens(text)
            estimated = True

        usage = self._usage(
            int(prompt_tokens), int(completion_tokens), latency_ms, estimated
        )
        # The endpoint may resolve an alias (e.g. "gpt-4o-mini-2024-07-18").
        if data.get("model"):
            usage.model = data["model"]

        return LLMResponse(
            text=text,
            usage=usage,
            raw={
                "finish_reason": choice.get("finish_reason"),
                "system_fingerprint": data.get("system_fingerprint"),
            },
        )
