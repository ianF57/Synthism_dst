"""The seams. Every module in this service sits behind one of these protocols.

Nothing outside ``synthsim.engine.*`` imports a concrete engine;
nothing outside ``synthsim.llm.*`` imports a concrete provider. That is what
makes the engine (Phase 0's open risk R1/R2/R4) swappable and the POC runnable
even when the heavy engine cannot be installed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

from .schemas import (
    AgentTurn,
    Overview,
    Persona,
    PersonaArchetype,
    Report,
    RunParameters,
    RunSpec,
    SeedItem,
    SegmentSpec,
    TokenUsage,
    Trace,
)

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LLMCallContext:
    """Identifies *where* in the simulation an LLM call happened.

    This is the join key between the token ledger and the trace: every ledger
    row carries a ``TurnRef``-equivalent coordinate so any cost figure can be
    traced back to the agent-turn that incurred it.
    """

    run_id: str
    round: int
    turn: int
    agent_id: str
    purpose: str = "agent_turn"

    @property
    def coordinates(self) -> tuple[int, int, str]:
        return (self.round, self.turn, self.agent_id)


@dataclass
class ModelInfo:
    provider: str
    model: str
    digest: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str
    usage: TokenUsage
    raw: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    """A chat-completion backend.

    Implementations MUST report per-call usage. When the backend does not
    return token counts, the implementation estimates and sets
    ``TokenUsage.estimated = True`` — it must never silently report zero.
    """

    name: str

    def describe(self) -> ModelInfo:
        """Model id, digest (if the backend exposes one), and parameters."""

    def complete(
        self,
        prompt: str,
        params: RunParameters,
        ctx: LLMCallContext,
    ) -> LLMResponse:
        """Run one completion. Must not raise on malformed *content*."""


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


@dataclass
class RunContext:
    """Everything an engine needs, injected — no globals."""

    run_id: str
    seed: int
    personas: list[Persona]
    seed_items: list[SeedItem]
    llm: LLMProvider
    search: "SearchAdapter"
    parameters: RunParameters
    search_mode: str = "off"
    #: Free-form engine overrides.
    options: dict[str, Any] = field(default_factory=dict)
    #: Polled between turns. An engine that honours it stops within a turn of a
    #: cancellation being requested, rather than running to completion and
    #: having the result discarded. ``None`` means "never cancel", which is what
    #: the POC scripts pass.
    should_cancel: Callable[[], bool] | None = None
    #: Called by the engine for every turn it produces, immediately after the
    #: model's output has been parsed into an :class:`AgentTurn`. ``None`` means
    #: "nobody is watching", which is what the POC scripts and the unit tests
    #: pass. Engines that can produce an :class:`AgentTurn` should call
    #: :meth:`emit_turn`; the OASIS adapter cannot (it reads a whole round back
    #: out of OASIS's own store at the end of the round, so there is no
    #: per-turn moment to hook).
    on_turn: Callable[[AgentTurn], None] | None = None

    def emit_turn(self, turn: AgentTurn) -> None:
        """Hand one turn to the live consumer.

        Best-effort by construction. A viewer is a rendering of the run, not a
        participant in it, so a failure here must never abort a simulation
        somebody has already paid for. The failure is logged and swallowed, which
        is the same rule :meth:`cancellation_requested` follows for its probe.
        """
        if self.on_turn is None:
            return
        try:
            self.on_turn(turn)
        except Exception:  # noqa: BLE001 - a viewer must never break a run
            log.exception("on_turn hook failed for turn r%s.t%s", turn.round, turn.turn)

    def cancellation_requested(self) -> bool:
        """True when the caller has asked this run to stop.

        Engines call this at the top of each turn. A failing probe is treated as
        "do not cancel": a database hiccup must not silently truncate a run.
        """
        if self.should_cancel is None:
            return False
        try:
            return bool(self.should_cancel())
        except Exception:  # noqa: BLE001 - a probe failure must not abort the run
            return False

    def persona_by_id(self, persona_id: str) -> Persona | None:
        for p in self.personas:
            if p.persona_id == persona_id:
                return p
        return None


@runtime_checkable
class OverviewBuilderProtocol(Protocol):
    """Builds the generated overview at the top of a report.

    Behind an interface like everything else: the service asks for an overview
    and does not care whether a model wrote it or it was counted, only that the
    :class:`~synthsim.schemas.Overview` it gets back says which.

    ``provider`` and ``ledger`` are optional. Given them, the build makes one
    accounted LLM call (``purpose="overview"``); without them it must still
    return a schema-valid overview, which is what keeps the service runnable
    with no model reachable.
    """

    def build(
        self,
        trace: Trace,
        report: Report,
        *,
        provider: LLMProvider | None = None,
        ledger: Any | None = None,
    ) -> Overview:
        """Summarise ``report``, anchoring every statement to a claim id."""


@runtime_checkable
class EngineAdapter(Protocol):
    """Wraps a simulation engine. Takes a run spec, returns a trace."""

    name: str
    commit: str | None

    def run(self, spec: RunSpec, ctx: RunContext) -> Trace:
        """Execute the simulation. Returns a fully-cited :class:`Trace`."""

    def health(self) -> dict[str, Any]:
        """Report whether the underlying engine is importable and usable."""


# --------------------------------------------------------------------------- #
# Personas
# --------------------------------------------------------------------------- #


@runtime_checkable
class PersonaFactoryProtocol(Protocol):
    def build(
        self,
        seed: int,
        count: int,
        segments: list[SegmentSpec],
        *,
        archetypes: "Mapping[str, PersonaArchetype] | None" = None,
    ) -> list[Persona]:
        """Deterministically build ``count`` personas from broad segments.

        ``archetypes`` maps a segment name to the persona archetype for it (see
        :mod:`synthsim.archetypes`). It is optional, and omitting it must produce
        exactly the personas this factory produced before archetypes existed:
        a run with no industry and no region is a run whose panel is unchanged.
        """


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #


@runtime_checkable
class SeedIngestorProtocol(Protocol):
    def ingest(self, payload: dict[str, Any]) -> list[SeedItem]:
        """Normalise text / product sheets / URLs / videos / uploads into ``SeedItem``s.

        Recording a URL fetches nothing. A fetchable source is recorded with
        ``status="planned"`` and no text; it is retrieved only after the user has
        reviewed and enabled it, through :class:`synthsim.fetcher.GuardedFetcher`.
        """


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #


@dataclass
class SearchResult:
    title: str
    url: str | None
    snippet: str
    score: float = 0.0


@runtime_checkable
class SearchAdapter(Protocol):
    """Search is behind an interface, with a null default.

    The null adapter returns no results and performs no network I/O, so the
    service runs fully offline when no provider key is configured.
    ``enabled`` is the honest signal: ``False`` means "search is unavailable",
    and a caller must report that rather than presenting an empty result list,
    which reads as "nothing matched".
    """

    name: str
    enabled: bool
    #: Why search cannot be used, when ``enabled`` is ``False``.
    unavailable_reason: str | None

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        ...
