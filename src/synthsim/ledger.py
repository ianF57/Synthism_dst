"""TokenLedger — prompt tokens, completion tokens, latency and model per
agent-turn, and per run.

The ledger sits *below* the engine: an :class:`AccountingLLMProvider` wraps the
configured provider, so every call is accounted for regardless of what the
engine does internally. This is what makes the service engine-independent —
OASIS ships no token accounting at all (see docs/engine_selection.md §5), and
this layer supplies it anyway.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable

from .interfaces import LLMCallContext, LLMProvider, LLMResponse, ModelInfo
from .schemas import RunParameters, TokenTotals, TokenUsage, TurnRef

log = logging.getLogger(__name__)


@dataclass
class LedgerEntry:
    """One accounted LLM call."""

    run_id: str
    ref: TurnRef
    purpose: str
    usage: TokenUsage

    def to_row(self) -> dict:
        return {
            "run_id": self.run_id,
            "round_index": self.ref.round,
            "turn_index": self.ref.turn,
            "agent_id": self.ref.agent_id,
            "purpose": self.purpose,
            "provider": self.usage.provider,
            "model": self.usage.model,
            "model_digest": self.usage.model_digest,
            "prompt_tokens": self.usage.prompt_tokens,
            "completion_tokens": self.usage.completion_tokens,
            "total_tokens": self.usage.total_tokens,
            "latency_ms": self.usage.latency_ms,
            "cost_usd": self.usage.cost_usd,
            "estimated": self.usage.estimated,
        }


class TokenLedger:
    """Accumulates per-call usage for one run."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self._entries: list[LedgerEntry] = []

    # ------------------------------------------------------------------ write
    def record(self, ctx: LLMCallContext, usage: TokenUsage) -> LedgerEntry:
        entry = LedgerEntry(
            run_id=self.run_id,
            ref=TurnRef(round=ctx.round, turn=ctx.turn, agent_id=ctx.agent_id),
            purpose=ctx.purpose,
            usage=usage,
        )
        self._entries.append(entry)
        return entry

    # ------------------------------------------------------------------- read
    @property
    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def totals(self) -> TokenTotals:
        totals = TokenTotals()
        for e in self._entries:
            totals.prompt_tokens += e.usage.prompt_tokens
            totals.completion_tokens += e.usage.completion_tokens
            totals.total_tokens += e.usage.total_tokens
            totals.latency_ms += e.usage.latency_ms
            totals.calls += 1
            if e.usage.cost_usd is not None:
                totals.cost_usd = (totals.cost_usd or 0.0) + e.usage.cost_usd
        return totals

    def per_agent_turn(self) -> dict[tuple[int, int, str], TokenTotals]:
        """Group usage by ``(round, turn, agent_id)``."""
        out: dict[tuple[int, int, str], TokenTotals] = {}
        for e in self._entries:
            key = (e.ref.round, e.ref.turn, e.ref.agent_id)
            bucket = out.setdefault(key, TokenTotals())
            bucket.prompt_tokens += e.usage.prompt_tokens
            bucket.completion_tokens += e.usage.completion_tokens
            bucket.total_tokens += e.usage.total_tokens
            bucket.latency_ms += e.usage.latency_ms
            bucket.calls += 1
            if e.usage.cost_usd is not None:
                bucket.cost_usd = (bucket.cost_usd or 0.0) + e.usage.cost_usd
        return out

    def per_agent(self) -> dict[str, TokenTotals]:
        out: dict[str, TokenTotals] = {}
        for e in self._entries:
            bucket = out.setdefault(e.ref.agent_id, TokenTotals())
            bucket.prompt_tokens += e.usage.prompt_tokens
            bucket.completion_tokens += e.usage.completion_tokens
            bucket.total_tokens += e.usage.total_tokens
            bucket.latency_ms += e.usage.latency_ms
            bucket.calls += 1
            if e.usage.cost_usd is not None:
                bucket.cost_usd = (bucket.cost_usd or 0.0) + e.usage.cost_usd
        return out

    def _agent_turn_totals(self) -> dict[tuple[int, int, str], TokenTotals]:
        """Per-agent-turn totals for the calls that *are* agent turns.

        ``purpose`` is what separates a turn from a call the run made about a
        turn (the report overview synthesis, ``purpose="overview"``). The
        tokens-per-turn figure counts only the former, in the numerator and the
        denominator alike; the rest stays visible in :meth:`totals` and in the
        per-purpose rows of ``/runs/{id}/cost``.
        """
        out: dict[tuple[int, int, str], TokenTotals] = {}
        for e in self._entries:
            if e.purpose != "agent_turn":
                continue
            key = (e.ref.round, e.ref.turn, e.ref.agent_id)
            bucket = out.setdefault(key, TokenTotals())
            bucket.prompt_tokens += e.usage.prompt_tokens
            bucket.completion_tokens += e.usage.completion_tokens
            bucket.total_tokens += e.usage.total_tokens
            bucket.latency_ms += e.usage.latency_ms
            bucket.calls += 1
            if e.usage.cost_usd is not None:
                bucket.cost_usd = (bucket.cost_usd or 0.0) + e.usage.cost_usd
        return out

    def summary(self) -> dict:
        totals = self.totals()
        agent_turns = self._agent_turn_totals()
        turns = len(agent_turns)
        agent_turn_tokens = sum(bucket.total_tokens for bucket in agent_turns.values())
        return {
            "run_id": self.run_id,
            "calls": totals.calls,
            "agent_turns": turns,
            "prompt_tokens": totals.prompt_tokens,
            "completion_tokens": totals.completion_tokens,
            "total_tokens": totals.total_tokens,
            "agent_turn_tokens": agent_turn_tokens,
            "tokens_per_agent_turn": (
                round(agent_turn_tokens / turns, 3) if turns else None
            ),
            "mean_latency_ms": (
                round(totals.latency_ms / totals.calls, 3) if totals.calls else None
            ),
            "cost_usd": totals.cost_usd,
        }


class AccountingLLMProvider:
    """Wraps an :class:`LLMProvider` so every call lands in a ledger.

    Implements the same protocol, so an engine cannot tell the difference.
    """

    def __init__(self, inner: LLMProvider, ledger: TokenLedger) -> None:
        self.inner = inner
        self.ledger = ledger
        self.name = getattr(inner, "name", "unknown")
        self._describe_cache: ModelInfo | None = None

    def describe(self) -> ModelInfo:
        if self._describe_cache is None:
            self._describe_cache = self.inner.describe()
        return self._describe_cache

    def complete(
        self, prompt: str, params: RunParameters, ctx: LLMCallContext
    ) -> LLMResponse:
        response = self.inner.complete(prompt, params, ctx)
        self.ledger.record(ctx, response.usage)
        return response

    def health(self) -> dict:
        inner_health = getattr(self.inner, "health", None)
        if callable(inner_health):
            return inner_health()
        return {"ok": True, "provider": self.name}


def merge_totals(totals: Iterable[TokenTotals]) -> TokenTotals:
    merged = TokenTotals()
    for t in totals:
        merged.prompt_tokens += t.prompt_tokens
        merged.completion_tokens += t.completion_tokens
        merged.total_tokens += t.total_tokens
        merged.latency_ms += t.latency_ms
        merged.calls += t.calls
        if t.cost_usd is not None:
            merged.cost_usd = (merged.cost_usd or 0.0) + t.cost_usd
    return merged
