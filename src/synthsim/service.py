"""RunService — orchestration for simulation creation, execution, and retrieval.

Wires together :class:`synthsim.persona.PersonaFactory`, the configured
:class:`synthsim.interfaces.LLMProvider` wrapped in
:class:`synthsim.ledger.AccountingLLMProvider`, the search/source adapters, the
simulation engine, and :class:`synthsim.report.ReportBuilder`.
"""

from __future__ import annotations

import logging
import subprocess
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import config as config_module
from . import models
from .archetypes import ArchetypeLibrary
from .engine import build_engine
from .errors import Conflict, NotFound
from .interfaces import RunContext
from .knowledge import KnowledgeCache
from .ledger import AccountingLLMProvider, TokenLedger
from .llm import build_provider
from .models import LedgerRow, ReportRow, Run, TraceRow
from .overview import OverviewBuilder
from .persona import DEFAULT_SEGMENTS, PersonaFactory
from .report import ReportBuilder
from .run_events import RunTimeline
from .schemas import (
    RUN_TERMINAL,
    ArchetypeRef,
    PersonaArchetype,
    RunCreated,
    RunParameters,
    RunRecord,
    RunSpec,
    SegmentSpec,
    TokenTotals,
    Trace,
)
from .search import build_search
from .sources import SourceGatherer, select_sources

log = logging.getLogger(__name__)

COST_UNSET_BASIS = "price table unset — cost not computed"
COST_SET_BASIS = "computed from PRICE_TABLE"


@lru_cache(maxsize=1)
def repo_commit() -> str | None:
    """Return the current git commit SHA if available, else ``None``."""
    repo_root = Path(__file__).resolve().parents[2]
    for binary in ("git", str(Path.home() / ".local" / "bin" / "git")):
        try:
            out = subprocess.run(
                [binary, "rev-parse", "HEAD"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    return None


class RunService:
    """Orchestration facade for creating, executing, and querying runs."""

    def __init__(self, settings: config_module.Settings | None = None) -> None:
        self._settings = settings

    @property
    def settings(self) -> config_module.Settings:
        return self._settings or config_module.get_settings()

    # ----------------------------------------------------------------- create
    def new_run_id(self) -> str:
        return f"run_{uuid.uuid4().hex[:20]}"

    def create_payload_to_spec(
        self, payload: dict, session: Session | None = None
    ) -> RunSpec:
        """Convert a raw dictionary payload into a validated :class:`RunSpec`.

        Sources are planned without fetching until execution time (preserving
        the inspect-then-enable-then-fetch SSRF boundary).
        """
        seeds_payload = payload.get("seeds")
        search_query = payload.get("search_query")
        if not seeds_payload and not search_query:
            seeds_payload = {"texts": ["(no seed material)"]}

        gatherer = SourceGatherer(self.settings, session=session)
        sources = gatherer.plan(seeds_payload, search_query=search_query)
        selected = select_sources(sources, payload.get("enabled_source_ids"))
        seed_items = [source.to_seed_item() for source in selected]

        raw_segments = payload.get("segments")
        segments = (
            [SegmentSpec(**s) for s in raw_segments]
            if raw_segments
            else list(DEFAULT_SEGMENTS)
        )

        persona_count = int(
            payload.get("persona_count", self.settings.default_persona_count)
        )
        rounds = int(payload.get("rounds", self.settings.default_round_count))
        if persona_count > self.settings.max_persona_count:
            raise ValueError(
                f"persona_count {persona_count} exceeds max {self.settings.max_persona_count}"
            )
        if rounds > self.settings.max_round_count:
            raise ValueError(
                f"rounds {rounds} exceeds max {self.settings.max_round_count}"
            )

        return RunSpec(
            seed=int(payload.get("seed", 0)),
            persona_count=persona_count,
            rounds=rounds,
            segments=segments,
            seed_items=seed_items,
            parameters=RunParameters(**(payload.get("parameters") or {})),
            search_mode=payload.get("search_mode", self.settings.search_mode),
            engine=payload.get("engine"),
            model=((payload.get("model") or "").strip() or None),
            label=payload.get("label"),
            industry=payload.get("industry"),
            region=payload.get("region"),
            segments_basis=payload.get("segments_basis"),
        )

    def create(self, session: Session, spec: RunSpec) -> RunCreated:
        """Persist a new queued simulation run."""
        run_id = self.new_run_id()
        engine_name = (spec.engine or self.settings.engine).lower()
        provider_name = self.settings.llm_provider
        model_id = spec.model or config_module.default_model_for(
            self.settings, provider_name
        )

        run = Run(
            run_id=run_id,
            status="queued",
            label=spec.label,
            seed=spec.seed,
            engine_name=engine_name,
            engine_commit=self.settings.engine_commit or repo_commit() or "unpinned",
            provider=provider_name,
            model_id=model_id,
            model_digest=None,
            parameters=spec.parameters.model_dump(),
            persona_count=spec.persona_count,
            round_count=spec.rounds,
            search_mode=spec.search_mode,
            config_hash=config_module.compute_config_hash(self.settings),
            spec=spec.model_dump(mode="json"),
            created_at=datetime.now(timezone.utc),
            attempts=0,
        )
        session.add(run)
        session.flush()

        RunTimeline.append(
            session,
            run_id,
            models.RUN_EVENT_QUEUED,
            "run queued",
            {
                "engine": engine_name,
                "persona_count": spec.persona_count,
                "rounds": spec.rounds,
                "provider": provider_name,
                "model_id": model_id,
            },
        )
        log.info(
            "created run %s (engine=%s personas=%d rounds=%d)",
            run_id,
            engine_name,
            spec.persona_count,
            spec.rounds,
        )
        return RunCreated(run_id=run_id, status="queued")

    def run_sync(self, session: Session, spec: RunSpec) -> RunRecord:
        """Create and immediately execute a simulation run synchronously."""
        created = self.create(session, spec)
        session.commit()
        self.execute(session, created.run_id)
        session.commit()
        run = session.get(Run, created.run_id)
        if run is None:  # pragma: no cover
            raise NotFound(f"run {created.run_id}")
        return self.to_record(run)

    # ---------------------------------------------------------------- execute
    def execute(self, session: Session, run_id: str) -> None:
        """Execute one queued run to completion, persisting trace, ledger, and report."""
        run = session.get(Run, run_id)
        if run is None:
            raise ValueError(f"unknown run {run_id}")
        if run.status in ("succeeded", "running", "cancelled"):
            log.warning("run %s already %s; skipping", run_id, run.status)
            return
        if run.cancel_requested:
            run.status = "cancelled"
            run.finished_at = datetime.now(timezone.utc)
            session.flush()
            RunTimeline.append(
                session, run_id, models.RUN_EVENT_CANCELLED, "cancelled before it started"
            )
            return

        try:
            run.status = "running"
            run.started_at = datetime.now(timezone.utc)
            run.attempts = (run.attempts or 0) + 1
            session.flush()
            RunTimeline.append(
                session,
                run_id,
                models.RUN_EVENT_STARTED,
                f"attempt {run.attempts} started",
                {"attempt": run.attempts, "engine": run.engine_name},
            )
            session.commit()
        except Exception as exc:  # noqa: BLE001
            self._fail_before_start(session, run_id, exc)
            raise

        try:
            spec = RunSpec(**run.spec)
            run_settings = config_module.with_model(self.settings, spec.model)
            base_provider = build_provider(run_settings)
            model_info = base_provider.describe()
            run.model_digest = model_info.digest
            run.provider = model_info.provider
            run.model_id = model_info.model

            ledger = TokenLedger(run_id)
            provider = AccountingLLMProvider(base_provider, ledger)

            # --- persona archetypes (optional, cached) --------------------
            archetypes: dict[str, PersonaArchetype] = {}
            archetype_warnings: list[str] = []
            if spec.industry and spec.region:
                library = ArchetypeLibrary(self.settings)
                grounding_search = build_search(
                    self.settings,
                    spec.search_mode,
                    cache=KnowledgeCache(self.settings, session=session, run_id=run_id),
                )
                archetypes, archetype_refs, archetype_warnings = library.ensure_for_run(
                    session,
                    spec,
                    segments=[s.name for s in (spec.segments or DEFAULT_SEGMENTS)],
                    provider=provider,
                    ledger=ledger,
                    run_id=run_id,
                    cache=KnowledgeCache(self.settings, session=session, run_id=run_id),
                    search=grounding_search,
                    commit_per_archetype=True,
                )
                run.spec = {
                    **run.spec,
                    "archetypes": [ref.model_dump() for ref in archetype_refs],
                }
                RunTimeline.append(
                    session,
                    run_id,
                    models.RUN_EVENT_NOTE,
                    (
                        f"{len(archetypes)} of "
                        f"{len(spec.segments or DEFAULT_SEGMENTS)} persona archetypes "
                        f"available for {spec.industry} in {spec.region}"
                    ),
                    {
                        "industry": spec.industry,
                        "region": spec.region,
                        "warnings": archetype_warnings,
                    },
                )

            factory = PersonaFactory(spec.segments or DEFAULT_SEGMENTS)
            personas = factory.build(
                spec.seed,
                spec.persona_count,
                spec.segments or None,
                archetypes=archetypes,
            )

            # --- search & sources -----------------------------------------
            search = build_search(
                self.settings,
                spec.search_mode,
                cache=KnowledgeCache(self.settings, run_id=run_id),
            )
            gatherer = SourceGatherer(self.settings, session=session, run_id=run_id)
            source_items, source_warnings = gatherer.hydrate_items(spec.seed_items)
            RunTimeline.append(
                session,
                run_id,
                models.RUN_EVENT_NOTE,
                (
                    f"{len(source_items)} of {len(spec.seed_items)} sources prepared "
                    f"({sum(i.chars for i in source_items)} characters)"
                ),
                {
                    "sources": [s.id for s in spec.seed_items],
                    "used": [s.id for s in source_items],
                    "warnings": source_warnings,
                    "chars": sum(i.chars for i in source_items),
                },
            )
            session.commit()

            # --- engine execution -----------------------------------------
            engine = build_engine(
                self.settings, name=run.engine_name, commit=run.engine_commit
            )
            run.engine_commit = engine.commit or run.engine_commit

            ctx = RunContext(
                run_id=run_id,
                seed=spec.seed,
                personas=personas,
                seed_items=source_items,
                llm=provider,
                search=search,
                parameters=spec.parameters,
                search_mode=spec.search_mode,
                should_cancel=self._cancellation_check(run_id),
            )

            trace: Trace = engine.run(spec, ctx)
            trace.finished_at = datetime.now(timezone.utc)
            trace.warnings.extend(source_warnings)
            trace.warnings.extend(archetype_warnings)

            session.add(
                TraceRow(
                    run_id=run_id,
                    trace=trace.model_dump(mode="json"),
                    persona_count=trace.persona_count,
                    round_count=len(trace.rounds),
                )
            )

            # --- report & overview synthesis ------------------------------
            builder = ReportBuilder(self.settings)
            report = builder.build(
                trace, token_totals=ledger.totals(), cost_usd=ledger.totals().cost_usd
            )

            cancelled = bool(
                session.execute(
                    select(Run.cancel_requested).where(Run.run_id == run_id)
                ).scalar_one_or_none()
            )
            overview_builder = OverviewBuilder(self.settings)
            try:
                report.overview = overview_builder.build(
                    trace,
                    report,
                    provider=None if cancelled else provider,
                    ledger=ledger,
                )
            except Exception:  # noqa: BLE001 - overview synthesis must not fail a run
                log.exception("could not build an overview for run %s", run_id)

            # --- persist token ledger -------------------------------------
            for entry in ledger.entries:
                session.add(LedgerRow(**entry.to_row()))

            totals = ledger.totals()
            report.token_totals = totals
            report.cost_usd = totals.cost_usd
            run.prompt_tokens = totals.prompt_tokens
            run.completion_tokens = totals.completion_tokens
            run.total_tokens = totals.total_tokens
            run.llm_calls = totals.calls
            run.latency_ms = totals.latency_ms
            run.cost_usd = totals.cost_usd

            schema_errors = builder.validate(report)
            session.add(
                ReportRow(
                    run_id=run_id,
                    report=report.model_dump(mode="json"),
                    markdown=builder.to_markdown(report),
                    schema_errors=schema_errors or None,
                )
            )

            run.status = "cancelled" if cancelled else "succeeded"
            run.finished_at = datetime.now(timezone.utc)
            RunTimeline.append(
                session,
                run_id,
                models.RUN_EVENT_CANCELLED if cancelled else models.RUN_EVENT_SUCCEEDED,
                "run cancelled" if cancelled else "run succeeded",
                {
                    "turns": sum(len(r.turns) for r in trace.rounds),
                    "total_tokens": totals.total_tokens,
                    "calls": totals.calls,
                },
            )
            log.info(
                "run %s %s: %d turns, %d tokens, %d calls",
                run_id,
                run.status,
                sum(len(r.turns) for r in trace.rounds),
                totals.total_tokens,
                totals.calls,
            )

        except Exception as exc:  # noqa: BLE001
            log.exception("run %s failed", run_id)
            session.rollback()
            run = session.get(Run, run_id)
            if run is None:  # pragma: no cover
                raise
            run.status = "failed"
            run.error = f"{type(exc).__name__}: {exc}"
            run.finished_at = datetime.now(timezone.utc)
            RunTimeline.append(
                session,
                run_id,
                models.RUN_EVENT_FAILED,
                f"run failed: {type(exc).__name__}",
                {"error": run.error, "attempt": run.attempts},
            )
            try:
                session.commit()
            except Exception:  # noqa: BLE001
                log.exception("could not persist failure of run %s", run_id)
                session.rollback()
            raise

    def _fail_before_start(
        self, session: Session, run_id: str, exc: Exception
    ) -> None:
        log.exception("run %s failed before it started", run_id)
        session.rollback()
        run = session.get(Run, run_id)
        if run is None:  # pragma: no cover
            return
        run.status = "failed"
        run.error = f"{type(exc).__name__}: {exc}"
        run.finished_at = datetime.now(timezone.utc)
        try:
            RunTimeline.append(
                session,
                run_id,
                models.RUN_EVENT_FAILED,
                f"run failed before start: {type(exc).__name__}",
                {"error": run.error, "attempt": run.attempts},
            )
            session.commit()
        except Exception:  # noqa: BLE001
            session.rollback()

    # ------------------------------------------------------ cancel and retry
    @staticmethod
    def _cancellation_check(run_id: str):
        from .db import session_scope

        def _should_cancel() -> bool:
            with session_scope() as probe:
                flag = probe.execute(
                    select(Run.cancel_requested).where(Run.run_id == run_id)
                ).scalar_one_or_none()
                return bool(flag)

        return _should_cancel

    def cancel(self, session: Session, run_id: str) -> Run:
        """Cancel a queued or running simulation."""
        run = session.get(Run, run_id)
        if run is None:
            raise NotFound(f"run {run_id}")
        if run.status in RUN_TERMINAL:
            raise Conflict(
                f"run {run_id} is {run.status} and cannot be cancelled",
                {"status": run.status},
            )

        run.cancel_requested = True
        if run.status == "queued":
            run.status = "cancelled"
            run.finished_at = datetime.now(timezone.utc)
            RunTimeline.append(
                session, run_id, models.RUN_EVENT_CANCELLED, "cancelled before start"
            )
        else:
            RunTimeline.append(
                session,
                run_id,
                models.RUN_EVENT_NOTE,
                "cancellation requested; engine will stop after current turn",
                {},
            )
        session.flush()
        return run

    def retry(self, session: Session, run_id: str) -> Run:
        """Re-queue a failed or cancelled run while under ``max_attempts``."""
        run = session.get(Run, run_id)
        if run is None:
            raise NotFound(f"run {run_id}")
        if run.status not in ("failed", "cancelled"):
            raise Conflict(
                f"run {run_id} is {run.status}; only failed or cancelled runs can retry",
                {"status": run.status},
            )
        if (run.attempts or 0) >= (run.max_attempts or 3):
            raise Conflict(
                f"run {run_id} has used all {run.max_attempts} attempts",
                {"attempts": run.attempts, "max_attempts": run.max_attempts},
            )

        previous_status = run.status
        run.status = "queued"
        run.cancel_requested = False
        run.error = None
        run.started_at = None
        run.finished_at = None
        session.flush()
        RunTimeline.append(
            session,
            run_id,
            models.RUN_EVENT_RETRIED,
            f"re-queued after {previous_status}",
            {"previous_status": previous_status, "attempts": run.attempts},
        )
        return run

    # ------------------------------------------------------------------- read
    @staticmethod
    def to_record(run: Run) -> RunRecord:
        totals = TokenTotals(
            prompt_tokens=run.prompt_tokens,
            completion_tokens=run.completion_tokens,
            total_tokens=run.total_tokens,
            calls=run.llm_calls,
            latency_ms=run.latency_ms,
            cost_usd=run.cost_usd,
        )
        raw_spec = run.spec if isinstance(run.spec, dict) else {}
        try:
            archetypes = [
                ArchetypeRef(**ref) for ref in (raw_spec.get("archetypes") or [])
            ]
        except (TypeError, ValueError):
            archetypes = []
        return RunRecord(
            run_id=run.run_id,
            status=run.status,
            label=run.label,
            seed=run.seed,
            engine_name=run.engine_name,
            engine_commit=run.engine_commit,
            provider=run.provider,
            model_id=run.model_id,
            model_digest=run.model_digest,
            parameters=run.parameters or {},
            persona_count=run.persona_count,
            round_count=run.round_count,
            search_mode=run.search_mode,
            industry=raw_spec.get("industry"),
            region=raw_spec.get("region"),
            archetypes=archetypes,
            token_totals=totals,
            cost_usd=run.cost_usd,
            cost_basis=COST_SET_BASIS if run.cost_usd is not None else COST_UNSET_BASIS,
            attempts=run.attempts or 0,
            max_attempts=run.max_attempts or 3,
            cancel_requested=bool(run.cancel_requested),
            can_retry=(
                run.status in ("failed", "cancelled")
                and (run.attempts or 0) < (run.max_attempts or 3)
            ),
            config_hash=run.config_hash,
            created_at=run.created_at,
            started_at=run.started_at,
            finished_at=run.finished_at,
            error=run.error,
        )

    @staticmethod
    def get(session: Session, run_id: str) -> Run | None:
        return session.get(Run, run_id)

    @staticmethod
    def get_trace(session: Session, run_id: str) -> Trace | None:
        row = session.get(TraceRow, run_id)
        return Trace(**row.trace) if row else None

    @staticmethod
    def get_report(session: Session, run_id: str) -> dict | None:
        row = session.get(ReportRow, run_id)
        return row.report if row else None

    @staticmethod
    def get_report_markdown(session: Session, run_id: str) -> str | None:
        row = session.get(ReportRow, run_id)
        return row.markdown if row else None

    def get_cost(self, session: Session, run_id: str) -> dict:
        run = session.get(Run, run_id)
        if run is None:
            raise ValueError(f"unknown run {run_id}")

        per_turn = session.execute(
            select(LedgerRow).where(LedgerRow.run_id == run_id)
        ).scalars().all()

        grouped: dict[tuple[int, int, str], dict] = {}
        purposes: dict[str, dict] = {}

        for row in per_turn:
            purpose = purposes.setdefault(
                row.purpose or "agent_turn",
                {
                    "purpose": row.purpose or "agent_turn",
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "latency_ms": 0.0,
                    "cost_usd": None,
                },
            )
            purpose["prompt_tokens"] += row.prompt_tokens
            purpose["completion_tokens"] += row.completion_tokens
            purpose["total_tokens"] += row.total_tokens
            purpose["latency_ms"] += row.latency_ms
            purpose["calls"] += 1
            if row.cost_usd is not None:
                purpose["cost_usd"] = (purpose["cost_usd"] or 0.0) + row.cost_usd

            if (row.purpose or "agent_turn") != "agent_turn":
                continue

            key = (row.round_index, row.turn_index, row.agent_id)
            bucket = grouped.setdefault(
                key,
                {
                    "round": row.round_index,
                    "turn": row.turn_index,
                    "agent_id": row.agent_id,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "latency_ms": 0.0,
                    "calls": 0,
                    "cost_usd": None,
                    "estimated": False,
                },
            )
            bucket["prompt_tokens"] += row.prompt_tokens
            bucket["completion_tokens"] += row.completion_tokens
            bucket["total_tokens"] += row.total_tokens
            bucket["latency_ms"] += row.latency_ms
            bucket["calls"] += 1
            bucket["estimated"] = bucket["estimated"] or row.estimated
            if row.cost_usd is not None:
                bucket["cost_usd"] = (bucket["cost_usd"] or 0.0) + row.cost_usd

        turns = sorted(grouped.values(), key=lambda b: (b["round"], b["turn"]))
        agent_turns = len(turns)
        agent_turn_tokens = sum(bucket["total_tokens"] for bucket in turns)
        return {
            "run_id": run_id,
            "provider": run.provider,
            "model_id": run.model_id,
            "model_digest": run.model_digest,
            "cost_usd": run.cost_usd,
            "cost_basis": COST_SET_BASIS if run.cost_usd is not None else COST_UNSET_BASIS,
            "price_table_set": self.settings.has_price_table,
            "totals": {
                "prompt_tokens": run.prompt_tokens,
                "completion_tokens": run.completion_tokens,
                "total_tokens": run.total_tokens,
                "llm_calls": run.llm_calls,
                "agent_turns": agent_turns,
                "agent_turn_tokens": agent_turn_tokens,
                "tokens_per_agent_turn": (
                    round(agent_turn_tokens / agent_turns, 3) if agent_turns else None
                ),
                "latency_ms": run.latency_ms,
            },
            "by_purpose": sorted(purposes.values(), key=lambda p: p["purpose"]),
            "per_agent_turn": turns,
        }

    @staticmethod
    def list_runs(
        session: Session, limit: int = 100, offset: int = 0
    ) -> list[Run]:
        """Return most recent simulation runs first."""
        stmt = select(Run).order_by(Run.created_at.desc(), Run.run_id.desc())
        return list(session.execute(stmt.limit(limit).offset(offset)).scalars().all())
