"""Shared provider machinery: timing, retries, usage accounting, cost lookup.

Providers are **sync** on purpose: a synchronous client keeps the simulation
call path deterministic, simple to reason about, and straightforward to account
for per agent-turn.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from .. import config as config_module
from ..interfaces import LLMCallContext, LLMResponse, ModelInfo
from ..schemas import RunParameters, TokenUsage

log = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """Rough local token estimate (~4 chars/token).

    Only used when a backend fails to report usage. The resulting
    :class:`TokenUsage` is flagged ``estimated=True`` so it is never mistaken
    for a measured figure.
    """
    return max(1, len(text) // 4)


class LLMError(RuntimeError):
    """Raised when a call fails after all retries are exhausted."""


class BaseLLMProvider:
    """Common behaviour for concrete providers."""

    name: str = "base"

    def __init__(self, settings: config_module.Settings) -> None:
        self.settings = settings
        self._model_cache: ModelInfo | None = None

    # ------------------------------------------------------------- accounting
    def describe(self) -> ModelInfo:  # pragma: no cover - overridden
        raise NotImplementedError

    def _cost(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cached_prompt_tokens: int = 0,
    ) -> float | None:
        """USD cost, or ``None`` when the price table is unset.

        Returning ``None`` rather than ``0.0`` is deliberate and is asserted by
        the test suite: an unset price table means "unknown", not "free".

        Cached prompt tokens are priced at their own rate. They are not a
        rounding error: on Ollama Cloud the cached input rate for the model this
        was built against is fifty times lower than the uncached one, and every
        turn of a run re-sends a transcript the previous turn already sent, so
        ignoring the distinction would have us pricing the product to cover a bill
        we do not pay.

        A price table that does not name a cached rate falls back to the full input
        rate, which is the conservative direction: it overstates cost rather than
        understating it.
        """
        prices = self.settings.price_for(self.name, self.describe().model)
        if not prices:
            return None
        in_rate = float(prices.get("input", 0.0))
        out_rate = float(prices.get("output", 0.0))
        cached_rate = float(prices.get("cached_input", in_rate))
        # Cached tokens are a subset of the prompt, so they are subtracted before
        # the uncached rate is applied rather than being charged twice.
        cached = max(0, min(cached_prompt_tokens, prompt_tokens))
        uncached = prompt_tokens - cached
        return round(
            (uncached / 1000.0) * in_rate
            + (cached / 1000.0) * cached_rate
            + (completion_tokens / 1000.0) * out_rate,
            8,
        )

    def _usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        estimated: bool,
        cached_prompt_tokens: int = 0,
    ) -> TokenUsage:
        info = self.describe()
        return TokenUsage(
            provider=self.name,
            model=info.model,
            model_digest=info.digest,
            prompt_tokens=prompt_tokens,
            cached_prompt_tokens=max(0, min(cached_prompt_tokens, prompt_tokens)),
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(latency_ms, 3),
            cost_usd=self._cost(prompt_tokens, completion_tokens, cached_prompt_tokens),
            estimated=estimated,
        )

    # ------------------------------------------------------------------- call
    def _call_once(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:  # pragma: no cover - overridden
        raise NotImplementedError

    def complete(
        self,
        prompt: str,
        params: RunParameters,
        ctx: LLMCallContext,
    ) -> LLMResponse:
        """Call the backend, retrying transient failures.

        Content is never validated here: an engine must be able to observe and
        record a malformed agent response rather than have it swallowed. Only
        transport failures raise (:class:`LLMError`).
        """
        attempts = max(1, self.settings.llm_max_retries + 1)
        last_exc: Exception | None = None
        started = time.perf_counter()

        for attempt in range(1, attempts + 1):
            try:
                return self._call_once(prompt, params, ctx)
            except Exception as exc:  # noqa: BLE001 - transport-agnostic retry
                last_exc = exc
                if attempt < attempts:
                    backoff = 0.5 * (2 ** (attempt - 1))
                    log.warning(
                        "llm call failed (%s attempt %d/%d), retrying in %.1fs: %s",
                        self.name,
                        attempt,
                        attempts,
                        backoff,
                        exc,
                    )
                    time.sleep(backoff)

        elapsed = (time.perf_counter() - started) * 1000.0
        raise LLMError(
            f"{self.name} call failed after {attempts} attempts in {elapsed:.0f}ms: "
            f"{last_exc}"
        ) from last_exc

    def health(self) -> dict[str, Any]:
        """Best-effort reachability probe. Never raises."""
        try:
            info = self.describe()
            return {"ok": True, "provider": self.name, "model": info.model}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "provider": self.name, "error": str(exc)}
