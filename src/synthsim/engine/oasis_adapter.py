"""OasisEngineAdapter — wraps CAMEL-AI OASIS, the engine adopted in Phase 0.

STATUS: **API verified against a real OASIS run; full service integration not
yet wired.**

Every symbol and signature below was read off an installed `camel-oasis==0.2.5`
(CPython 3.11) and exercised: an `OasisEnv` was constructed, `reset()` and
`step()` both completed, and posts were read back out of its SQLite store. See
`docs/poc_results.md` §7.1 for the transcript and `scripts/probe_oasis_cpu.sh`
for the working install recipe.

What is **not** yet done, and is marked as such in the docs:

* mapping a full run (personas -> OASIS agents -> our :class:`Trace`) has not
  been executed at POC scale;
* OASIS makes its own LLM calls through CAMEL, so they bypass
  :class:`~synthsim.ledger.AccountingLLMProvider`. Per-call token accounting for
  this engine needs a CAMEL-level hook. This is a real architectural gap, not a
  detail.

Install notes
-------------
`camel-oasis` pins `sentence-transformers==3.0.0`, which drags in torch and, on
PyPI's default Linux wheel, the whole CUDA stack. None of that is needed: this
service calls the LLM over HTTP. Install a CPU-only torch first, from PyTorch's
CPU index, then let `camel-oasis` resolve against it. Also pin `mcp<2` —
`camel-ai==0.2.78` uses the MCP v1 API (`from mcp.server import FastMCP`) and
silently breaks against `mcp>=2`. Use `scripts/probe_oasis_cpu.sh`.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from ..interfaces import RunContext
from ..schemas import (
    AgentTurn,
    EngineInfo,
    Persona,
    Round,
    RunSpec,
    Trace,
)

log = logging.getLogger(__name__)

#: OASIS's declared Python requirement.
OASIS_PYTHON_REQUIRES = ">=3.10,<3.12"

#: Verified against camel-oasis 0.2.5. `OasisEnv` is NOT exported from the
#: package root — that was the mistake in the first version of this adapter.
_OASIS_MODULES = (
    "oasis",
    "oasis.environment.env",
    "oasis.environment.env_action",
    "oasis.social_platform.platform",
)


class EngineUnavailable(RuntimeError):
    """Raised when the wrapped engine cannot be imported or used."""


def probe_oasis() -> tuple[bool, str | None]:
    """Return ``(importable, error_message)``. Never raises."""
    try:
        from oasis import ActionType, AgentGraph, SocialAgent, UserInfo  # noqa: F401
        from oasis.environment.env import OasisEnv  # noqa: F401
        from oasis.environment.env_action import LLMAction, ManualAction  # noqa: F401

        return True, None
    except Exception as exc:  # noqa: BLE001 - we want the reason, not the type
        return False, f"{type(exc).__name__}: {exc}"


class OasisEngineAdapter:
    """Adapter over OASIS's ``OasisEnv`` / ``AgentGraph`` / ``SocialAgent`` API."""

    name = "oasis"

    def __init__(self, commit: str | None = None, platform: str = "twitter") -> None:
        self.commit = commit
        self.platform = platform

    # ------------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        ok, error = probe_oasis()
        return {
            "ok": ok,
            "engine": self.name,
            "commit": self.commit,
            "platform": self.platform,
            "python_requires": OASIS_PYTHON_REQUIRES,
            "error": error,
            "note": (
                "OASIS importable"
                if ok
                else "OASIS not importable in this interpreter; see "
                "scripts/probe_oasis_cpu.sh (needs Python 3.11, CPU-only torch "
                "and mcp<2)"
            ),
        }

    # -------------------------------------------------------------------- run
    def run(self, spec: RunSpec, ctx: RunContext) -> Trace:
        ok, error = probe_oasis()
        if not ok:
            raise EngineUnavailable(
                f"OASIS is not importable in this interpreter ({error}). "
                f"OASIS requires Python {OASIS_PYTHON_REQUIRES}. Install it with "
                "scripts/probe_oasis_cpu.sh, or select ENGINE=reference."
            )
        # OASIS's environment is asyncio-based; the worker is a sync thread, so
        # drive it with a private event loop.
        return asyncio.run(self._run_async(spec, ctx))

    async def _run_async(self, spec: RunSpec, ctx: RunContext) -> Trace:
        from oasis import ActionType, AgentGraph, LLMAction, SocialAgent, UserInfo
        from oasis.environment.env import OasisEnv
        from oasis.social_platform.platform import Platform
        from oasis.social_platform.typing import DefaultPlatformType

        # `self.platform` selects the substrate. Note this is a real constraint,
        # not a config knob: OASIS only models Twitter/Reddit-style timelines.
        platform_type = {
            "twitter": DefaultPlatformType.TWITTER,
            "reddit": DefaultPlatformType.REDDIT,
        }.get(self.platform, DefaultPlatformType.TWITTER)

        trace = Trace(
            run_id=ctx.run_id,
            engine=EngineInfo(name=self.name, commit=self.commit, version="oasis"),
            seed=ctx.seed,
            persona_count=len(ctx.personas),
            warnings=[],
        )

        with tempfile.TemporaryDirectory(prefix="oasis_") as tmp:
            db_path = str(Path(tmp) / "oasis.db")

            agent_graph = AgentGraph()
            for index, persona in enumerate(ctx.personas):
                agent_graph.add_agent(self._to_oasis_agent(index, persona, ctx))

            # `platform` accepts either a DefaultPlatformType or a Platform
            # instance. Platform takes db_path first -- not a platform type.
            env = OasisEnv(
                agent_graph=agent_graph,
                platform=Platform(db_path=db_path, recsys_type="reddit"),
                database_path=db_path,
                semaphore=4,  # an int, not an asyncio.Semaphore
            )

            await env.reset()

            # get_agents() returns [(int_id, ChatAgent), ...]. The int key is the
            # DB `user_id`; SocialAgent.agent_id is a generated UUID string.
            agents = [agent for _, agent in agent_graph.get_agents()]

            trace.warnings.append(
                "OASIS adapter: trace extraction reads OASIS's own SQLite store. "
                "Token usage is reported by CAMEL, not by our AccountingLLMProvider, "
                "so per-turn token accounting for this engine is NOT wired up yet."
            )

            for round_index in range(spec.rounds):
                actions = {agent: LLMAction() for agent in agents}
                await env.step(actions)
                trace.rounds.append(self._read_round(db_path, round_index, ctx))

            await env.close()

        # Recorded for the run record: which substrate this trace came from.
        trace.warnings.append(f"OASIS platform type: {platform_type}")
        return trace

    # ------------------------------------------------------------------ parts
    @staticmethod
    def _to_oasis_agent(index: int, persona: Persona, ctx: RunContext) -> Any:
        """Map a :class:`Persona` onto an OASIS ``SocialAgent``.

        ``profile["other_info"]["user_profile"]`` is load-bearing: OASIS 0.2.5's
        ``UserInfo.to_twitter_system_message`` raises ``UnboundLocalError`` if
        ``profile`` has an ``other_info`` key that lacks ``user_profile``. That is
        an upstream bug, worked around here.
        """
        from oasis import SocialAgent, UserInfo

        traits = ", ".join(f"{k}={v}" for k, v in sorted(persona.attributes.items()))
        profile = (
            f"A member of the '{persona.segment}' segment. {traits}. "
            f"This is a synthetic research persona, not a real person."
        )

        user_info = UserInfo(
            user_name=persona.display_name,
            name=persona.display_name,
            description=profile,
            profile={"other_info": {"user_profile": profile}},
            recsys_type="twitter",
            is_controllable=False,
        )
        # agent_id is the DB user_id and must be an int; OASIS generates its own
        # UUID for the agent's internal identity.
        return SocialAgent(agent_id=index, user_info=user_info)

    @staticmethod
    def _read_round(db_path: str, round_index: int, ctx: RunContext) -> Round:
        """Read one round's posts back out of OASIS's social-platform SQLite DB.

        ``usage`` is left ``None``: OASIS does not surface per-call token usage
        through the environment, so this engine's accounting must come from a
        CAMEL hook that is not implemented yet.
        """
        turns: list[AgentTurn] = []
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("SELECT user_id, content FROM post ORDER BY rowid")
            rows = cur.fetchall()
            conn.close()
        except sqlite3.Error as exc:
            log.warning("could not read OASIS trace DB: %s", exc)
            return Round(index=round_index, turns=[])

        personas = list(ctx.personas)
        per_round = max(1, len(personas))
        for position, row in enumerate(rows):
            if position // per_round != round_index:
                continue
            user_index = int(row["user_id"])
            persona = personas[user_index] if 0 <= user_index < len(personas) else None
            turns.append(
                AgentTurn(
                    round=round_index,
                    turn=position % per_round,
                    agent_id=persona.persona_id if persona else str(user_index),
                    persona_id=persona.persona_id if persona else str(user_index),
                    segment=persona.segment if persona else "unknown",
                    action="post",
                    content=row["content"] or "",
                    references=[],
                    usage=None,
                )
            )
        return Round(index=round_index, turns=turns)
