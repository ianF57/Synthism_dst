"""SQLAlchemy ORM models for the SynthSim research engine.

Uses portable SQL column types (``JSON``, ``String``, ``Float``, ``DateTime``)
so the schema runs identically on local SQLite or PostgreSQL. Contains only
simulation, provenance, backtest, knowledge-cache, and evaluation-study tables.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """A ``DateTime`` that is always timezone-aware UTC in Python.

    SQLite returns naive datetimes even for timezone-aware columns; coercing
    here keeps timestamp comparisons identical across backends.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):  # noqa: ANN001, ARG002
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value

    def process_result_value(self, value, dialect):  # noqa: ANN001, ARG002
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value


NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


# --------------------------------------------------------------------------- #
# Run lifecycle & provenance
# --------------------------------------------------------------------------- #

RUN_EVENT_QUEUED = "queued"
RUN_EVENT_CLAIMED = "claimed"
RUN_EVENT_STARTED = "started"
RUN_EVENT_PROGRESS = "progress"
RUN_EVENT_SUCCEEDED = "succeeded"
RUN_EVENT_FAILED = "failed"
RUN_EVENT_CANCELLED = "cancelled"
RUN_EVENT_RETRIED = "retried"
RUN_EVENT_NOTE = "note"


class RunEvent(Base):
    """Append-only timeline of lifecycle events for one simulation run."""

    __tablename__ = "run_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("runs.run_id", ondelete="CASCADE"), index=True
    )
    seq: Mapped[int] = mapped_column(Integer)
    event_type: Mapped[str] = mapped_column(String(32), index=True)
    message: Mapped[str] = mapped_column(String(500), default="")
    payload: Mapped[dict] = mapped_column(
        JSON, default=dict, server_default=text("'{}'")
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=_utcnow, index=True
    )

    __table_args__ = (
        UniqueConstraint("run_id", "seq", name="uq_run_events_run_seq"),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<RunEvent {self.run_id}#{self.seq} {self.event_type}>"


class Run(Base):
    """One simulation run with full reproducibility provenance and token totals."""

    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    label: Mapped[str | None] = mapped_column(String(255), nullable=True)

    attempts: Mapped[int] = mapped_column(Integer, default=0)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)

    # ---- provenance ------------------------------------------------------
    seed: Mapped[int] = mapped_column(Integer)
    engine_name: Mapped[str] = mapped_column(String(64))
    engine_commit: Mapped[str | None] = mapped_column(String(128), nullable=True)
    provider: Mapped[str] = mapped_column(String(64))
    model_id: Mapped[str] = mapped_column(String(128))
    model_digest: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # ---- shape -----------------------------------------------------------
    parameters: Mapped[dict] = mapped_column(
        JSON, default=dict, server_default=text("'{}'")
    )
    persona_count: Mapped[int] = mapped_column(Integer)
    round_count: Mapped[int] = mapped_column(Integer)
    search_mode: Mapped[str] = mapped_column(String(16), default="off")

    # ---- accounting ------------------------------------------------------
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    llm_calls: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    #: NULL when the price table is unset — never a misleading 0.0.
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)

    # ---- reproducibility -------------------------------------------------
    config_hash: Mapped[str] = mapped_column(String(64))
    spec: Mapped[dict] = mapped_column(
        JSON, default=dict, server_default=text("'{}'")
    )

    # ---- lifecycle -------------------------------------------------------
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    ledger_entries: Mapped[list["LedgerRow"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    trace: Mapped["TraceRow | None"] = relationship(
        back_populates="run", cascade="all, delete-orphan", uselist=False
    )
    backtest: Mapped["BacktestRow | None"] = relationship(
        back_populates="run", cascade="all, delete-orphan", uselist=False
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Run {self.run_id} {self.status}>"


class LedgerRow(Base):
    """One accounted LLM call, keyed to ``(run_id, round_index, turn_index, agent_id)``."""

    __tablename__ = "token_ledger"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("runs.run_id", ondelete="CASCADE"), index=True
    )

    round_index: Mapped[int] = mapped_column(Integer)
    turn_index: Mapped[int] = mapped_column(Integer)
    agent_id: Mapped[str] = mapped_column(String(64), index=True)
    purpose: Mapped[str] = mapped_column(String(32), default="agent_turn")

    provider: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(128))
    model_digest: Mapped[str | None] = mapped_column(String(128), nullable=True)

    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    estimated: Mapped[bool] = mapped_column(Boolean, default=False)

    run: Mapped[Run] = relationship(back_populates="ledger_entries")

    __table_args__ = (Index("ix_ledger_run_turn", "run_id", "round_index", "turn_index"),)


class TraceRow(Base):
    """The complete simulation trace stored as JSON alongside the run."""

    __tablename__ = "traces"

    run_id: Mapped[str] = mapped_column(
        ForeignKey("runs.run_id", ondelete="CASCADE"), primary_key=True
    )
    trace: Mapped[dict] = mapped_column(JSON)
    persona_count: Mapped[int] = mapped_column(Integer, default=0)
    round_count: Mapped[int] = mapped_column(Integer, default=0)

    run: Mapped[Run] = relationship(back_populates="trace")


class ReportRow(Base):
    """A built, schema-validated report (JSON) plus its rendered Markdown."""

    __tablename__ = "reports"

    run_id: Mapped[str] = mapped_column(
        ForeignKey("runs.run_id", ondelete="CASCADE"), primary_key=True
    )
    report: Mapped[dict] = mapped_column(JSON)
    markdown: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)
    schema_errors: Mapped[list | None] = mapped_column(JSON, nullable=True)


class BacktestRow(Base):
    """A pre-registered prediction set and its SHA-256 commitment."""

    __tablename__ = "backtests"

    run_id: Mapped[str] = mapped_column(
        ForeignKey("runs.run_id", ondelete="CASCADE"), primary_key=True
    )
    commitment_sha256: Mapped[str] = mapped_column(String(64))
    prediction_count: Mapped[int] = mapped_column(Integer, default=0)
    committed_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    predictions: Mapped[list] = mapped_column(
        JSON, default=list, server_default=text("'[]'")
    )
    is_fixture: Mapped[bool] = mapped_column(Boolean, default=False)

    run: Mapped[Run] = relationship(back_populates="backtest")
    outcomes: Mapped[list["OutcomeRow"]] = relationship(
        back_populates="backtest", cascade="all, delete-orphan"
    )


class OutcomeRow(Base):
    """A later-recorded outcome compared against a pre-registered commitment."""

    __tablename__ = "outcomes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("backtests.run_id", ondelete="CASCADE"), index=True
    )
    prediction_id: Mapped[str] = mapped_column(String(64))
    metric: Mapped[str] = mapped_column(String(128))
    observed_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    observed_direction: Mapped[str | None] = mapped_column(String(8), nullable=True)
    source: Mapped[str] = mapped_column(String(255), default="unknown")
    recorded_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)

    __table_args__ = (
        UniqueConstraint("run_id", "prediction_id", name="uq_outcomes_run_prediction"),
    )

    backtest: Mapped[BacktestRow] = relationship(back_populates="outcomes")


# --------------------------------------------------------------------------- #
# Knowledge cache & persona archetype library
# --------------------------------------------------------------------------- #

KNOWLEDGE_SEARCH_RESULT_SET = "search_result_set"
KNOWLEDGE_CONTEXT_SYNTHESIS = "context_synthesis"
KNOWLEDGE_PAGE_EXTRACT = "page_extract"

KNOWLEDGE_KINDS = (
    KNOWLEDGE_SEARCH_RESULT_SET,
    KNOWLEDGE_CONTEXT_SYNTHESIS,
    KNOWLEDGE_PAGE_EXTRACT,
)

KNOWLEDGE_SOURCE_BRAVE = "brave"
KNOWLEDGE_SOURCE_LLM = "llm"
KNOWLEDGE_SOURCE_USER = "user_supplied"

KNOWLEDGE_SOURCES = (
    KNOWLEDGE_SOURCE_BRAVE,
    KNOWLEDGE_SOURCE_LLM,
    KNOWLEDGE_SOURCE_USER,
)


class KnowledgeEntry(Base):
    """Reusable cached external retrieval or synthesis under a normalised key."""

    __tablename__ = "knowledge_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    cache_key: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    scope: Mapped[dict] = mapped_column(
        JSON, default=dict, server_default=text("'{}'")
    )
    content: Mapped[dict] = mapped_column(JSON, default=dict)
    source: Mapped[str] = mapped_column(String(32), index=True)
    source_urls: Mapped[list] = mapped_column(
        JSON, default=list, server_default=text("'[]'")
    )
    fetched_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime, index=True)
    hit_count: Mapped[int] = mapped_column(Integer, default=0)
    last_hit_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    run_id_first_seen: Mapped[str | None] = mapped_column(
        String(64), nullable=True, index=True
    )

    __table_args__ = (
        CheckConstraint(
            "kind IN ('search_result_set', 'context_synthesis', 'page_extract')",
            name="knowledge_kind_known",
        ),
        CheckConstraint(
            "source IN ('brave', 'llm', 'user_supplied')",
            name="knowledge_source_known",
        ),
    )

    @property
    def expired(self) -> bool:
        return self.expires_at is not None and self.expires_at <= _utcnow()

    def __repr__(self) -> str:  # pragma: no cover
        return f"<KnowledgeEntry {self.id} {self.kind} {self.cache_key[:48]}>"


ARCHETYPE_BASIS_GENERATED = "generated"
ARCHETYPE_BASIS_CACHED = "cached"
ARCHETYPE_BASES = (ARCHETYPE_BASIS_GENERATED, ARCHETYPE_BASIS_CACHED)


class PersonaArchetypeRow(Base):
    """Versioned population-level persona archetype for ``(industry, region, segment)``."""

    __tablename__ = "persona_archetypes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    archetype_key: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    industry: Mapped[str] = mapped_column(String(120), index=True)
    region: Mapped[str] = mapped_column(String(120), index=True)
    segment: Mapped[str] = mapped_column(String(128), index=True)
    attributes: Mapped[dict] = mapped_column(JSON, default=dict)
    evidence: Mapped[list] = mapped_column(
        JSON, default=list, server_default=text("'[]'")
    )
    basis: Mapped[str] = mapped_column(String(16), default=ARCHETYPE_BASIS_GENERATED)
    version: Mapped[int] = mapped_column(Integer, default=1)
    model_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    hit_count: Mapped[int] = mapped_column(Integer, default=0)
    last_used_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=_utcnow, onupdate=_utcnow
    )
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime, index=True)

    __table_args__ = (
        CheckConstraint(
            "basis IN ('generated', 'cached')", name="archetype_basis_known"
        ),
    )

    @property
    def expired(self) -> bool:
        return self.expires_at is not None and self.expires_at <= _utcnow()

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"<PersonaArchetype {self.id} {self.industry}/{self.region}/"
            f"{self.segment} v{self.version}>"
        )


# --------------------------------------------------------------------------- #
# Evaluation studies
# --------------------------------------------------------------------------- #

EVAL_STATUSES = ("draft", "running", "complete", "abandoned")
EVAL_DIRECTIONS = ("two_sided", "increase", "decrease")
EVAL_SCORE_SOURCES = ("deterministic", "judge", "human")


class EvaluationStudy(Base):
    """One pre-registered evaluation study."""

    __tablename__ = "evaluation_studies"

    study_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    question: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(24), default="draft", index=True)
    primary_metric: Mapped[str] = mapped_column(String(128))
    expected_direction: Mapped[str] = mapped_column(String(16), default="two_sided")
    min_effect: Mapped[float | None] = mapped_column(Float, nullable=True)
    n_planned: Mapped[int] = mapped_column(Integer, default=0)
    protocol: Mapped[dict] = mapped_column(
        JSON, default=dict, server_default=text("'{}'")
    )
    created_by: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (
        CheckConstraint(
            "status IN ('draft', 'running', 'complete', 'abandoned')",
            name="eval_study_status_known",
        ),
        CheckConstraint(
            "expected_direction IN ('two_sided', 'increase', 'decrease')",
            name="eval_study_direction_known",
        ),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<EvaluationStudy {self.study_id} {self.status} {self.name[:40]}>"


class EvaluationCondition(Base):
    """One arm of an evaluation study, optionally backed by a simulation run."""

    __tablename__ = "evaluation_conditions"

    condition_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    study_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_studies.study_id", ondelete="CASCADE"), index=True
    )
    label: Mapped[str] = mapped_column(String(120), index=True)
    run_id: Mapped[str | None] = mapped_column(
        ForeignKey("runs.run_id", ondelete="SET NULL"), nullable=True, index=True
    )
    config: Mapped[dict] = mapped_column(
        JSON, default=dict, server_default=text("'{}'")
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<EvaluationCondition {self.condition_id} {self.label}>"


class EvaluationItem(Base):
    """One unit being scored (turn, claim, run, or human-rating item)."""

    __tablename__ = "evaluation_items"

    item_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    study_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_studies.study_id", ondelete="CASCADE"), index=True
    )
    condition_id: Mapped[str | None] = mapped_column(
        ForeignKey("evaluation_conditions.condition_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    ref: Mapped[dict] = mapped_column(JSON, default=dict, server_default=text("'{}'"))
    payload: Mapped[dict] = mapped_column(
        JSON, default=dict, server_default=text("'{}'")
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<EvaluationItem {self.item_id} {self.kind}>"


class EvaluationScore(Base):
    """One metric value for an evaluation study, condition, or item."""

    __tablename__ = "evaluation_scores"

    score_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    study_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_studies.study_id", ondelete="CASCADE"), index=True
    )
    condition_id: Mapped[str | None] = mapped_column(
        ForeignKey("evaluation_conditions.condition_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    item_id: Mapped[int | None] = mapped_column(
        ForeignKey("evaluation_items.item_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    metric: Mapped[str] = mapped_column(String(128), index=True)
    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    n: Mapped[int] = mapped_column(Integer, default=0)
    ci_low: Mapped[float | None] = mapped_column(Float, nullable=True)
    ci_high: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(16), default="deterministic")
    detail: Mapped[dict] = mapped_column(
        JSON, default=dict, server_default=text("'{}'")
    )
    caveat: Mapped[str | None] = mapped_column(Text, nullable=True)
    computed_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)

    __table_args__ = (
        CheckConstraint(
            "source IN ('deterministic', 'judge', 'human')",
            name="eval_score_source_known",
        ),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<EvaluationScore {self.score_id} {self.metric}={self.value}>"


class EvaluationJudgment(Base):
    """A model-judge or human label for an evaluation item."""

    __tablename__ = "evaluation_judgments"

    judgment_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    study_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_studies.study_id", ondelete="CASCADE"), index=True
    )
    item_id: Mapped[int | None] = mapped_column(
        ForeignKey("evaluation_items.item_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    prompt_hash: Mapped[str] = mapped_column(String(64), default="")
    rubric: Mapped[str] = mapped_column(String(64))
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    rater_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_human: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_utcnow)

    __table_args__ = (
        CheckConstraint(
            "(is_human = true AND rater_id IS NOT NULL) OR "
            "(is_human = false AND model IS NOT NULL AND length(prompt_hash) = 64)",
            name="eval_judgment_provenance",
        ),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<EvaluationJudgment {self.judgment_id} {self.rubric}>"
