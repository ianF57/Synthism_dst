"""Pydantic schemas — the wire contract and the persisted shapes.

The report schema is the authoritative one: the API validates every built
report against it before returning it, and ``docs/report.schema.json`` is
generated from :class:`Report` so the two cannot drift.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import SYNTHETIC_NOT_VALIDATED

# --------------------------------------------------------------------------- #
# Seeds and personas
# --------------------------------------------------------------------------- #

SeedKind = Literal[
    "text",
    "product_sheet",
    #: A URL the user supplied, before it has been fetched. Kept in the
    #: vocabulary because a planned source and a stored-legacy row both use it.
    "url",
    #: A fetched web page with its readable text extracted.
    "web_page",
    #: A fetched PDF with its text extracted.
    "pdf",
    #: A YouTube video. Text is the caption track when one exists, and the title
    #: and description when one does not (see ``synthsim.extract``).
    "youtube",
    #: A document the user uploaded, extracted locally. Never fetched.
    "document",
    #: A result from the configured search provider.
    "search_result",
]

#: What a source's review status can be.
#:
#: ``planned`` is an addition to the brief's ``ok|blocked|error``: it is the
#: honest state of a source that passed every check but was not fetched, which is
#: what ``POST /seeds/inspect`` with ``fetch: false`` produces.
SourceStatus = Literal["ok", "blocked", "error", "planned"]

#: Where a source came from. ``search`` is a result the provider returned;
#: everything else was supplied by the user.
SourceOrigin = Literal["user", "search"]

#: Kinds that require a network fetch before they carry any text.
FETCHED_KINDS: frozenset[str] = frozenset({"url", "web_page", "pdf", "youtube"})

#: Kinds whose text is produced locally (no egress at all).
LOCAL_KINDS: frozenset[str] = frozenset({"text", "product_sheet", "document"})


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SeedItem(BaseModel):
    """One piece of seed material, from the user or from the search provider.

    Fetchable kinds (``url``/``web_page``/``pdf``/``youtube``) are **not fetched
    when they are recorded**. The flow is inspect, then enable, then fetch:

    * ``/seeds/inspect`` shows the user every source, with its status and why it
      would be used or refused;
    * ``POST /runs`` records which of those ids are enabled;
    * the worker fetches only the enabled ones, through
      :class:`synthsim.fetcher.GuardedFetcher`, and puts the extracted text in
      ``text`` before the engine sees it.

    The rule that replaced "seed URLs are stored, never fetched" is therefore:
    *nothing is fetched until the user has been shown it and enabled it, and
    everything fetched goes through the guard*. ``tests/test_ingest.py`` asserts
    both halves.
    """

    id: str
    kind: SeedKind
    text: str | None = None
    url: str | None = None
    #: Structured product-sheet fields, free-form but flat.
    structured: dict[str, Any] = Field(default_factory=dict)
    label: str | None = None

    # ---- source review (the toggle UI binds to these) --------------------
    #: ``user`` or ``search``.
    origin: SourceOrigin = "user"
    #: ``ok``, ``blocked``, ``error`` or ``planned``.
    status: SourceStatus = "ok"
    #: A short excerpt of the extracted text, for the review list.
    preview: str | None = None
    #: How many characters of text this source contributes.
    chars: int = 0
    #: Why this source is used, or why it was refused. The point of the feature:
    #: it is what the user shows a client to say where the material came from.
    reason: str = ""
    #: Anything the extractor could not get, stated plainly. A YouTube video
    #: whose captions could not be retrieved says so here, so its description is
    #: never mistaken for a transcript.
    notes: list[str] = Field(default_factory=list)
    #: Set when ``status`` is ``error`` or ``blocked``.
    error: str | None = None

    @model_validator(mode="after")
    def _check_payload(self) -> "SeedItem":
        if self.kind in ("url", "web_page", "youtube") and not self.url:
            raise ValueError(f"{self.kind} seed requires a url")
        # A PDF is either fetched (a url, no text yet) or uploaded (text, no
        # url). Both are the same kind, because the panel is given the same
        # thing either way: the document's text.
        if self.kind == "pdf" and not (self.url or (self.text or "").strip()):
            raise ValueError("pdf seed requires either a url or extracted text")
        if self.kind in ("text", "document") and not (self.text or "").strip():
            raise ValueError(f"{self.kind} seed requires non-empty text")
        if self.kind == "product_sheet" and not self.structured:
            raise ValueError("product_sheet seed requires structured fields")
        return self

    @property
    def needs_fetch(self) -> bool:
        """True when this source's text can only come from the network.

        A source with no URL has nothing to fetch, which is what keeps a scanned
        upload from being mistaken for a page waiting to be retrieved.
        """
        return (
            self.kind in FETCHED_KINDS
            and bool(self.url)
            and not (self.text or "").strip()
        )


class SegmentSpec(BaseModel):
    """A **broad category** of synthetic persona.

    Deliberately coarse. This system must not be used to model identifiable
    individuals or narrow demographic slices — segments are population-level
    categories such as "budget-conscious household shopper".
    """

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(max_length=2_000)
    #: ``allow_inf_nan=False`` because pydantic serialises ``Infinity`` as JSON
    #: that PostgreSQL's ``json`` type rejects, turning a bad request into a 500
    #: on the deployment target.
    weight: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    traits: dict[str, str] = Field(default_factory=dict)


class Persona(BaseModel):
    """A synthetic persona. Deterministically derived from (seed, segment, index)."""

    persona_id: str
    segment: str
    display_name: str
    attributes: dict[str, str]
    stance_prior: float = Field(ge=0.0, le=1.0)
    verbosity: float = Field(ge=0.0, le=1.0)
    #: Provenance for determinism auditing.
    derivation: dict[str, Any] = Field(default_factory=dict)


ArchetypeBasis = Literal["cached", "generated"]


class ArchetypeRef(BaseModel):
    """The compact reference to an archetype that a run record keeps.

    A run must be reproducible against the archetype it used, and personas are
    derived from ``(seed, segment, slot, archetype)``. Recording the id *and the
    version* is what makes that possible: the same seed against a regenerated
    archetype is a different population, and a record that named only the seed
    would claim a reproducibility it does not have.
    """

    archetype_id: str
    industry: str
    region: str
    segment: str
    version: int
    #: ``cached`` when this run reused one that already existed;
    #: ``generated`` when this run paid for it.
    basis: ArchetypeBasis
    #: The knowledge entry ids that informed it.
    evidence: list[int] = Field(default_factory=list)


class PersonaArchetype(BaseModel):
    """``what it is like to be X in Y``: a broad occupational/regional context.

    Extensive on purpose. This is not a demographic slice and never a person: it
    describes an occupation in a region as a population-level category, and it is
    checked for identifying data before it is stored or used.

    Every archetype records its ``basis`` (was a model called for it, or was it
    served from the library) and its ``evidence`` (the knowledge entries that
    informed it), because a persona has to be able to say where its character
    came from.
    """

    archetype_id: str
    industry: str
    region: str
    segment: str
    #: Free-form and industry-adapted: age band, household composition, income
    #: band, employment status and work pattern, years in the role, a typical
    #: working day, the tools and systems actually used, what they are measured
    #: on, recurring frustrations, how they hear about new products, who they ask
    #: before buying, what makes them distrust a supplier, their vocabulary and
    #: their first objections.
    attributes: dict[str, Any] = Field(default_factory=dict)
    #: Knowledge entry ids that informed this archetype.
    evidence: list[int] = Field(default_factory=list)
    basis: ArchetypeBasis = "generated"
    version: int = 1
    model_id: str | None = None

    def ref(self) -> ArchetypeRef:
        return ArchetypeRef(
            archetype_id=self.archetype_id,
            industry=self.industry,
            region=self.region,
            segment=self.segment,
            version=self.version,
            basis=self.basis,
            evidence=list(self.evidence),
        )

    def fingerprint(self) -> str:
        """A stable identity for the derivation digest.

        Id and version, not the whole attribute document: two archetypes with the
        same id and version are the same archetype, and hashing the attributes
        would make the fingerprint change if a field were merely reordered.
        """
        return f"{self.archetype_id}:v{self.version}"


# --------------------------------------------------------------------------- #
# Token accounting
# --------------------------------------------------------------------------- #


class TokenUsage(BaseModel):
    """One LLM call's accounting. Logged per agent-turn."""

    provider: str
    model: str
    #: Provider-reported model digest (Ollama) or system fingerprint, when known.
    model_digest: str | None = None
    prompt_tokens: int = Field(ge=0)
    #: Of ``prompt_tokens``, the ones the provider read from its own cache.
    #:
    #: Priced separately because the difference is not a rounding error: on
    #: Ollama Cloud, cached input for the model this was built against costs
    #: $0.006 per million against $0.30 uncached, a factor of fifty. Ignoring it
    #: overstates the cost of every run whose prompt repeats, which is all of
    #: them, and would have us price the product to cover a bill we do not pay.
    cached_prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    #: USD, or ``None`` when the price table is unset. Never a misleading 0.0.
    cost_usd: float | None = None
    #: True when the provider did not report usage and it was estimated locally.
    estimated: bool = False

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            provider=self.provider,
            model=self.model,
            model_digest=self.model_digest or other.model_digest,
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            cached_prompt_tokens=self.cached_prompt_tokens + other.cached_prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            latency_ms=self.latency_ms + other.latency_ms,
            cost_usd=(
                None
                if self.cost_usd is None and other.cost_usd is None
                else (self.cost_usd or 0.0) + (other.cost_usd or 0.0)
            ),
            estimated=self.estimated or other.estimated,
        )


class TokenTotals(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    latency_ms: float = 0.0
    cost_usd: float | None = None

    def as_usage(self) -> TokenUsage:
        return TokenUsage(
            provider="-",
            model="-",
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            latency_ms=self.latency_ms,
            cost_usd=self.cost_usd,
        )


# --------------------------------------------------------------------------- #
# Run spec and trace
# --------------------------------------------------------------------------- #


#: Message boards the reference engine can run, each key naming a profile of
#: norms and an action set (see ``synthsim.engine.boards``). The engine sees
#: the key; the report and the interface show the profile's display name.
#:
#: The first seven are named social platforms. The last four are the generic
#: profiles this build shipped before them; they remain valid so stored runs
#: and existing clients keep resolving, and they keep the recency feed.
PlatformKey = Literal[
    "linkedin",
    "x",
    "instagram",
    "tiktok",
    "youtube",
    "reddit",
    "facebook",
    "forum",
    "microblog",
    "professional",
    "visual",
]


class RunParameters(BaseModel):
    """LLM sampling parameters, recorded verbatim on the run record."""

    #: Bounded because these reach the provider directly. ``max_tokens=-1`` used
    #: to be accepted and sent as Ollama's ``num_predict=-1`` (generate until
    #: stopped), while the reservation was computed from personas and rounds
    #: only, so provider spend could exceed what the customer was charged.
    temperature: float = Field(default=0.8, ge=0.0, le=2.0, allow_inf_nan=False)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0, allow_inf_nan=False)
    max_tokens: int = Field(default=256, ge=1, le=8_192)
    #: Message boards the panel posts to. Empty runs a single timeline: the
    #: prompt, the feed and the trace are then exactly what they were before
    #: boards existed. When set, each turn is posted to one of these boards,
    #: the feed an agent reads is its board's, and the prompt asks for a stated
    #: stance. The assignment is deterministic (see the reference engine).
    platforms: list[PlatformKey] = Field(default_factory=list)
    #: Engine-specific extras, passed through untouched.
    extra: dict[str, Any] = Field(default_factory=dict)


class RunSpec(BaseModel):
    """Everything needed to execute one simulation run."""

    model_config = ConfigDict(extra="forbid")

    #: The database column is a 32-bit integer. Without the bound, a larger
    #: seed passed validation on SQLite and failed on PostgreSQL at insert.
    seed: int = Field(ge=0, le=2_147_483_647)
    persona_count: int = Field(ge=1)
    rounds: int = Field(ge=1)
    segments: list[SegmentSpec] = Field(default_factory=list)
    seed_items: list[SeedItem] = Field(default_factory=list)
    parameters: RunParameters = Field(default_factory=RunParameters)
    search_mode: Literal["off", "null", "brave", "auto"] = "off"
    #: Optional per-run engine override; falls back to settings. The vocabulary
    #: is closed here: an unknown name used to be accepted, recorded, and then
    #: fail in the worker after the run had already been created.
    engine: Literal["reference", "oasis"] | None = None
    #: Optional per-run model override, validated against what the organisation's
    #: plan permits and against the models the pricing document prices. ``None``
    #: means "the deployment's default", which is what every run used before a
    #: customer could choose.
    model: str | None = None
    label: str | None = None
    #: The occupation and the place the panel is standing in, when the caller
    #: says so. **Both are optional, and with neither set this spec behaves
    #: exactly as it did before archetypes existed**: no archetype is looked up,
    #: no model call is made for one, and the personas are byte-for-byte the ones
    #: the HMAC derivation produced before.
    industry: str | None = Field(default=None, max_length=120)
    region: str | None = Field(default=None, max_length=120)
    #: Which archetypes this run used, filled in when the run executes, because
    #: that is when they are looked up or generated. Recorded on the run so the
    #: population can be reproduced against the version it was derived from.
    archetypes: list[ArchetypeRef] = Field(default_factory=list)
    #: Where this run's ``segments`` came from: ``generated`` (a model suggested
    #: them for this prompt), ``cached`` (a suggestion reused) or ``fallback`` (the
    #: six, because no model was reachable). ``None`` when the caller did not say,
    #: which is the pre-existing behaviour: the six, unnamed. Recorded rather than
    #: inferred, because "the categories were suggested for this concept" is a
    #: provenance claim about the run and it should be readable from the run.
    segments_basis: str | None = Field(default=None, max_length=16)

    @field_validator("seed_items")
    @classmethod
    def _unique_seed_ids(cls, v: list[SeedItem]) -> list[SeedItem]:
        ids = [s.id for s in v]
        if len(ids) != len(set(ids)):
            raise ValueError("seed_items must have unique ids")
        return v

    @model_validator(mode="after")
    def _segments_are_usable(self) -> "RunSpec":
        """Reject a segment list that would silently duplicate or divide by zero.

        Persona ids are derived from ``(seed, segment.name, slot)``, so two
        segments with the same name produce the same ids twice: the roster has
        duplicate nodes and the report's per-segment counts describe one
        population as two. And a list whose weights sum to zero has no way to
        divide the requested persona count.
        """
        if not self.segments:
            return self
        names = [segment.name.strip() for segment in self.segments]
        if any(not name for name in names):
            raise ValueError("segment names must be non-empty")
        if len(names) != len(set(names)):
            raise ValueError("segment names must be unique")
        if sum(segment.weight for segment in self.segments) <= 0:
            raise ValueError("segment weights must sum to a positive number")
        return self


class TurnRef(BaseModel):
    """A citation into the trace: which round, which agent-turn."""

    round: int = Field(ge=0)
    turn: int = Field(ge=0)
    agent_id: str

    def key(self) -> str:
        return f"r{self.round}:t{self.turn}:{self.agent_id}"


class SourceSpan(BaseModel):
    """One piece of source material as it reached a turn prompt.

    This is provenance, not a retrieval record. ``start`` and ``end`` index the
    *included* text (the engine truncates long sources before it builds the
    prompt), and ``text_sha256`` lets an evaluation recompute exactly what the
    model was shown without storing the whole prompt twice.

    A span is attached to a turn so a report claim can be checked against the
    material the turn was given, not only against the turn itself. That is the
    difference between *traceability* (the claim cites a turn) and *grounding*
    (the turn was supported by a source).
    """

    #: ``SeedItem.id`` for a user/search source, or ``search:<n>`` for a live
    #: search snippet that is not a persisted seed item.
    source_id: str
    #: ``SeedItem.kind`` (``text``, ``web_page``, ...) or ``search_result``.
    kind: str = "text"
    #: Character offsets into the text that was included. The engine truncates;
    #: these offsets describe the truncated text that actually reached the model.
    start: int = Field(default=0, ge=0)
    end: int = Field(default=0, ge=0)
    #: SHA-256 of the included text. Enough to prove which bytes reached the
    #: prompt without duplicating potentially large source material in the trace.
    text_sha256: str
    #: How many characters of this source reached the prompt.
    chars: int = Field(default=0, ge=0)
    #: Where the source came from, when it has a URL. Never fetched here.
    url: str | None = None

    @model_validator(mode="after")
    def _offsets_are_ordered(self) -> "SourceSpan":
        if self.end < self.start:
            raise ValueError("source span end must not precede start")
        return self


class AgentTurn(BaseModel):
    """One agent's contribution at one point in a round."""

    round: int = Field(ge=0)
    turn: int = Field(ge=0)
    agent_id: str
    persona_id: str
    segment: str
    action: str
    content: str
    #: Turns this contribution reacts to (the social graph edge).
    references: list[TurnRef] = Field(default_factory=list)
    #: The board this turn was posted to when the run enabled message boards.
    #: ``None`` means the run had no boards (or the record predates them); it
    #: is not a board called "none".
    platform: str | None = None
    #: The visible score of the turn this one reacts to, at the moment it was
    #: chosen: likes minus dislikes among the turns already written. ``None``
    #: for a new post. This is what the agent could see, not what the target
    #: went on to earn.
    social_proof: int | None = None
    #: The number of comments already on the target when this turn was chosen.
    #: ``None`` for a new post or a run without boards. Recorded separately
    #: from the score because a busy comment thread is a different signal from
    #: a high score, and the report compares them separately.
    social_proof_comments: int | None = None
    #: The number of shares/reposts/quotes already on the target when this
    #: turn was chosen. ``None`` for a new post, a board without a share
    #: action, or a run without boards.
    social_proof_shares: int | None = None
    #: The mean stated stance of the board posts this agent could read before
    #: writing, and how many of those posts stated one. ``None`` when the feed
    #: carried no stated stances. This is the board-mood signal shown in the
    #: prompt, recorded so the report can compare movement with it.
    peer_stance_mean: float | None = None
    peer_stance_n: int | None = None
    #: How deep in a comment thread this turn sits: 0 for a top-level post,
    #: 1 for a comment on a post, 2 for a reply to a comment, and so on. A
    #: reaction carries the depth of the turn it reacts to.
    depth: int = Field(default=0, ge=0)
    #: The agent's stated stance to the product (−2..+2), when the run asks for
    #: one and the model states it. ``None`` is unstated, not neutral.
    stance: int | None = Field(default=None, ge=-2, le=2)
    usage: TokenUsage | None = None

    # ---- context provenance (evaluation, not behaviour) -------------------
    #: The seed items whose text reached this turn's prompt. Empty for a run
    #: with no seed material, and for traces written before this field existed.
    source_ids: list[str] = Field(default_factory=list)
    #: The exact included spans, with hashes. This is what makes a
    #: context-attribution or entailment metric computable after the fact.
    source_spans: list[SourceSpan] = Field(default_factory=list)
    #: Archetype id -> version for every library row that enriched the persona
    #: used in this turn. Empty when the run named no industry/region.
    archetype_versions: dict[str, int] = Field(default_factory=dict)
    #: SHA-256 of the exact prompt sent to the provider. A prompt change between
    #: two runs is then visible in the trace, not inferred from a code diff.
    prompt_hash: str | None = None
    #: Estimated prompt tokens (``len(prompt)//4``) for context-rot analysis.
    #: The provider's measured count is on ``usage.prompt_tokens`` when present.
    context_tokens: int = Field(default=0, ge=0)
    #: The query used for the per-persona search, when search was on.
    search_query: str | None = None
    #: How many search results were pasted into the prompt. Zero when search was
    #: off or returned nothing.
    search_result_count: int = Field(default=0, ge=0)

    @property
    def ref(self) -> TurnRef:
        return TurnRef(round=self.round, turn=self.turn, agent_id=self.agent_id)


class Round(BaseModel):
    index: int = Field(ge=0)
    turns: list[AgentTurn] = Field(default_factory=list)


class EngineInfo(BaseModel):
    name: str
    #: Pinned engine build, e.g. ``oasis@bc805a1``. Always recorded.
    commit: str | None = None
    version: str | None = None


class Trace(BaseModel):
    """The engine's output: a fully-cited record of what happened."""

    run_id: str
    engine: EngineInfo
    seed: int
    persona_count: int
    rounds: list[Round] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None
    warnings: list[str] = Field(default_factory=list)

    def iter_turns(self):
        for r in self.rounds:
            for t in r.turns:
                yield t

    def find_turn(self, ref: TurnRef) -> AgentTurn | None:
        for r in self.rounds:
            if r.index != ref.round:
                continue
            for t in r.turns:
                if t.turn == ref.turn and t.agent_id == ref.agent_id:
                    return t
        return None

    def usage_totals(self) -> TokenTotals:
        totals = TokenTotals()
        for t in self.iter_turns():
            if t.usage is None:
                continue
            totals.prompt_tokens += t.usage.prompt_tokens
            totals.completion_tokens += t.usage.completion_tokens
            totals.total_tokens += t.usage.total_tokens
            totals.latency_ms += t.usage.latency_ms
            totals.calls += 1
            if t.usage.cost_usd is not None:
                totals.cost_usd = (totals.cost_usd or 0.0) + t.usage.cost_usd
        return totals


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #

Confidence = Literal["low", "medium", "high"]

#: The family a claim belongs to. The report view groups findings by this and
#: the Markdown export sections on it, so it is part of the contract rather
#: than a presentation detail. ``generic`` is the default a claim built before
#: the families existed carries.
ClaimKind = Literal[
    "objection",  # something the panel pushed back on
    "highlight",  # something the panel reacted well to
    "intent",  # a stated intent to try or buy, or not to
    "contrast",  # how one signal splits across segments
    "phrase",  # wording that recurs without being background vocabulary
    "volume",  # how many turns each segment produced
    "action",  # what the panel did (post, reply, like, ...)
    "stance",  # lexicon polarity per segment
    "structure",  # threads and reactions
    "social",  # message-board activity, when boards are enabled
    "generic",
]


class Evidence(BaseModel):
    """A citation. Every claim must carry at least one."""

    ref: TurnRef
    #: The cited turn's own words. What the builder stores is a literal prefix
    #: of ``AgentTurn.content``, and :meth:`ReportBuilder.verify_traceability`
    #: rejects a quote that is not a substring of the turn it is attached to,
    #: so a quote shown beside a claim can always be found in the trace.
    quote: str | None = None


class Claim(BaseModel):
    """A single statement in the report, tied to the trace that produced it."""

    claim_id: str
    kind: ClaimKind = "generic"
    text: str
    confidence: Confidence
    #: Why this confidence level was assigned (e.g. "n=4 supporting turns").
    confidence_basis: str
    evidence: list[Evidence] = Field(min_length=1)
    caveats: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# The generated overview
# --------------------------------------------------------------------------- #
#
# The overview is the most-read part of a report, which makes it the most
# dangerous one: fluent prose about "the consensus" will manufacture a consensus
# when the trace has none. So every statement here carries ``evidence`` anchored
# to a **claim id**, and a statement whose citations do not resolve is dropped
# rather than shown (see ``synthsim.overview``).

OverviewMethod = Literal["llm", "deterministic_fallback"]
Agreement = Literal["strong", "mixed", "none"]
Tone = Literal["positive", "negative", "mixed"]

#: Recommendations are ranked and capped. The trace decides whether there are
#: five; this is the ceiling, not a target to pad up to.
MAX_RECOMMENDATIONS = 5


class OverviewEvidence(Evidence):
    """A citation from the overview: the existing evidence shape plus the claim.

    ``claim_id`` is the anchor. The ``ref`` names one of the turns that claim
    already cites, so a statement's provenance is ``claim -> turn`` and not a
    turn the model picked out of the air.
    """

    claim_id: str


class Consensus(BaseModel):
    """What the panel agrees on, and how strongly.

    ``agreement`` is allowed to be ``"none"``. A split trace is a finding, and
    the model must be free to report it rather than invent a majority.
    """

    text: str
    agreement: Agreement
    evidence: list[OverviewEvidence] = Field(default_factory=list)


class Feeling(BaseModel):
    """How the panel reads: its tone, and the turns that carry it."""

    text: str
    tone: Tone
    evidence: list[OverviewEvidence] = Field(default_factory=list)


class Theme(BaseModel):
    """A recurring subject and the number of cited turns supporting it."""

    text: str
    support: int = Field(default=0, ge=0)
    evidence: list[OverviewEvidence] = Field(default_factory=list)


class Recommendation(BaseModel):
    """One ranked recommendation. ``rank`` starts at 1."""

    rank: int = Field(ge=1)
    text: str
    rationale: str
    confidence: Confidence
    evidence: list[OverviewEvidence] = Field(default_factory=list)


class NextStep(BaseModel):
    text: str
    evidence: list[OverviewEvidence] = Field(default_factory=list)


class Overview(BaseModel):
    """The generated summary at the top of a report.

    Every field below ``method`` is optional, so a synthesis that produced
    nothing usable still validates instead of failing the run. ``dropped`` is
    the count of statements the citation check rejected: it is shown, because a
    summary that quietly discarded a third of its own output is misleading.
    """

    generated: bool = True
    method: OverviewMethod
    #: The model that wrote it. ``None`` for the counted fallback, which must
    #: never be mistaken for a generated summary.
    model_id: str | None = None
    consensus: Consensus | None = None
    feeling: Feeling | None = None
    themes: list[Theme] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(
        default_factory=list, max_length=MAX_RECOMMENDATIONS
    )
    next_steps: list[NextStep] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    #: Statements discarded because a citation did not resolve to a real claim
    #: and, through it, to a real turn.
    dropped: int = Field(default=0, ge=0)


class BoardSummary(BaseModel):
    """One board's activity and the signals it showed, counted from the trace.

    This is the structured companion to the "How the boards went" claims. It
    exists so the interface can show each board without parsing prose, and so
    every number a reader sees is the same number the claims are built from.

    **It is not a measurement of a real platform.** ``turns``, ``comments`` and
    the stance means are counts over this synthetic trace. The influence
    fields are comparisons between groups in the trace, not causal effects:
    the engine routes turns and picks reaction targets deterministically, so
    an association here is not evidence that a board would move a real person.
    """

    platform: str
    display_name: str
    #: Which feed model this board used: recency, or engagement-ranked.
    feed_mode: Literal["recency", "engagement"] = "recency"
    turns: int = Field(ge=0)
    agents: int = Field(ge=0)
    posts: int = Field(ge=0)
    comments: int = Field(ge=0)
    shares: int = Field(ge=0)
    likes: int = Field(ge=0)
    dislikes: int = Field(ge=0)
    ignores: int = Field(ge=0)
    #: Actions outside the canonical set (``raw``), if a model ignored the
    #: format. Counted rather than hidden.
    other_actions: int = Field(ge=0)
    max_depth: int = Field(ge=0)
    mean_depth: float = Field(ge=0.0)
    #: Mean stated stance in the first and last round that had any stated
    #: stance on this board. ``None`` when the board carried none.
    first_round_mean_stance: float | None = None
    final_round_mean_stance: float | None = None
    stance_delta: float | None = None
    #: How many agents stated at least one stance on this board.
    stance_agents: int = Field(ge=0)
    #: Reactions to posts whose visible score was +1 or more, versus 0 or
    #: lower, at the moment of the reaction. Both sides need at least
    #: ``SOCIAL_MIN_GROUP`` observations before the report states them.
    upvoted_reaction_stance_mean: float | None = None
    upvoted_reaction_n: int = Field(ge=0)
    unscored_reaction_stance_mean: float | None = None
    unscored_reaction_n: int = Field(ge=0)
    #: Agents whose first and last stated stance on this board differed, and
    #: how their direction compared with the board mood they last saw.
    movers: int = Field(ge=0)
    moved_with_board_mood: int = Field(ge=0)
    moved_against_board_mood: int = Field(ge=0)
    moved_without_board_mood: int = Field(ge=0)


DecisionVerdict = Literal[
    "proceed",
    "proceed_with_changes",
    "do_not_proceed",
    "test_further",
]


class DecisionDriver(BaseModel):
    """One reason behind the panel's verdict, with its citations."""

    label: str
    text: str
    evidence: list[Evidence] = Field(default_factory=list)
    claim_id: str | None = None


class DecisionCluster(BaseModel):
    """A group of agents that ended in the same place, or moved together."""

    key: str
    label: str
    agents: int = Field(ge=0)
    share: float = Field(ge=0.0, le=1.0)
    mean_stance: float | None = None
    representative: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)


class DecisionBoard(BaseModel):
    """One board's final stance split and its most engaged post."""

    platform: str
    display_name: str
    positive: int = Field(ge=0)
    negative: int = Field(ge=0)
    neutral: int = Field(ge=0)
    unstated: int = Field(ge=0)
    dominant_stance: Literal["positive", "negative", "neutral"] | None = None
    top_post_quote: str | None = None
    top_post_score: int | None = None
    top_segment: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)


class Decision(BaseModel):
    """The panel's verdict, computed from the trace before any model writes.

    This is deliberately not called a consensus. A panel can be divided and
    still produce a decision: the rule maps the final distribution to one of
    four actions, and ``agreement`` says how divided the panel was. The verdict
    is about generated agents, not real people.
    """

    method: str
    verdict: DecisionVerdict
    headline: str
    action: str
    confidence: Confidence
    confidence_score: float = Field(ge=0.0, le=1.0)
    agreement: Literal["strong", "lean", "divided", "none"]
    trend: Literal["improving", "worsening", "stable", "unknown"]
    n_stated: int = Field(ge=0)
    n_agents: int = Field(ge=0)
    positive: int = Field(ge=0)
    negative: int = Field(ge=0)
    neutral: int = Field(ge=0)
    unstated: int = Field(ge=0)
    mean_stance: float | None = None
    median_stance: float | None = None
    #: Koudenburg et al.'s opinion polarization index, 0 to 100, from the
    #: pairwise distances across the five stance categories. A diagnostic, not
    #: a verdict input.
    polarization: float = Field(default=0.0, ge=0.0, le=100.0)
    first_mean: float | None = None
    last_mean: float | None = None
    trend_delta: float | None = None
    dissent_share: float = Field(ge=0.0, le=1.0)
    drivers: list[DecisionDriver] = Field(default_factory=list)
    clusters: list[DecisionCluster] = Field(default_factory=list)
    movement: list[DecisionCluster] = Field(default_factory=list)
    boards: list[DecisionBoard] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class Report(BaseModel):
    """Structured research report.

    ``synthetic_not_validated`` is stamped on every report and is not
    configurable — see the package docstring.
    """

    run_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    synthetic_not_validated: bool = SYNTHETIC_NOT_VALIDATED
    engine: EngineInfo
    persona_count: int
    round_count: int
    seed: int
    token_totals: TokenTotals
    cost_usd: float | None = None
    claims: list[Claim] = Field(default_factory=list)
    #: Per-board structured activity. Empty when the run had no boards, so a
    #: plain run does not gain an empty board section. This is derived from
    #: the trace at build time, not stored on the run.
    boards: list[BoardSummary] = Field(default_factory=list)
    #: The panel's deterministic verdict, computed from the trace. Optional so
    #: that a report built before this field existed still validates; the
    #: summary endpoint computes it on demand for those.
    decision: Decision | None = None
    #: The generated summary. Optional so that a report built before the
    #: overview existed (or one whose synthesis produced nothing) still
    #: validates.
    overview: Overview | None = None
    caveats: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _must_be_flagged(self) -> "Report":
        if self.synthetic_not_validated is not True:
            raise ValueError(
                "synthetic_not_validated must be true; this system is not validated"
            )
        return self


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #


class DirectionProbabilities(BaseModel):
    """A committed probability for each direction, summing to one.

    This is what makes the prediction scorable with a proper rule. A direction
    alone can be counted but not calibrated; a probability can be checked
    against the outcome with the Brier score and a reliability table.
    """

    up: float = Field(ge=0.0, le=1.0)
    down: float = Field(ge=0.0, le=1.0)
    flat: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _sums_to_one(self) -> "DirectionProbabilities":
        total = self.up + self.down + self.flat
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"direction probabilities must sum to 1 (got {total!r})"
            )
        return self


class Prediction(BaseModel):
    """A pre-registered prediction. Committed before outcomes are entered."""

    prediction_id: str
    statement: str
    metric: str
    expected_direction: Literal["up", "down", "flat"]
    #: Optional numeric point prediction, for scoring later.
    expected_value: float | None = None
    #: Optional committed probabilities. When supplied, the prediction is
    #: scored with the multi-class Brier score, log loss and calibration bins
    #: as well as by direction. ``None`` is "no probability was committed", not
    #: a uniform forecast.
    probabilities: DirectionProbabilities | None = None

    def commitment_payload(self) -> dict[str, Any]:
        payload = {
            "prediction_id": self.prediction_id,
            "statement": self.statement,
            "metric": self.metric,
            "expected_direction": self.expected_direction,
            "expected_value": self.expected_value,
        }
        # Only include the new field when it was actually used. A commitment
        # written before probabilistic predictions existed must re-derive to
        # the same digest, or every stored backtest would read as tampered.
        if self.probabilities is not None:
            payload["probabilities"] = self.probabilities.model_dump()
        return payload


class Outcome(BaseModel):
    prediction_id: str
    metric: str
    observed_value: float | None = None
    observed_direction: Literal["up", "down", "flat"] | None = None
    source: str = "unknown"
    #: ``None`` means "stamp at recording time". Supply it only to declare an
    #: explicit observation date — the harness checks it against the commitment.
    recorded_at: datetime | None = None


class BacktestCommitment(BaseModel):
    """SHA-256 commitment over the ordered prediction set."""

    commitment_sha256: str
    prediction_count: int
    committed_at: datetime = Field(default_factory=utcnow)
    #: Free-form note (e.g. "fixture data — not real outcomes").
    note: str | None = None


class CalibrationBin(BaseModel):
    """One equal-width confidence bin of a reliability table."""

    lower: float
    upper: float
    n: int = Field(ge=0)
    #: Mean predicted confidence in the bin; ``None`` when the bin is empty.
    mean_confidence: float | None = None
    #: Share of the bin whose most likely direction was observed.
    accuracy: float | None = None


class MetricScore(BaseModel):
    """Scores for one committed metric.

    Metrics are not comparable: a share and a count do not share a unit, so the
    report scores each one separately rather than averaging them.
    """

    metric: str
    matched: int = Field(ge=0)
    direction_n: int = Field(ge=0)
    direction_accuracy: float | None = None
    direction_ci_low: float | None = None
    direction_ci_high: float | None = None
    #: Predictions that committed probabilities, and therefore carry a Brier
    #: and log-loss score. Fewer than ``direction_n`` when only some did.
    probability_n: int = Field(ge=0, default=0)
    brier_score: float | None = None
    log_loss: float | None = None
    ece: float | None = None
    value_pairs: int = Field(ge=0)
    value_mae: float | None = None
    value_rmse: float | None = None
    spearman: float | None = None


class ValidationReport(BaseModel):
    """Descriptive scores over matched predictions and outcomes.

    **This is not an accuracy claim.** ``status`` is ``no_outcomes``,
    ``insufficient`` or ``descriptive``; there is deliberately no ``validated``
    state. Every field may be ``None`` when its inputs are absent, and the
    caveats beside it say why.
    """

    status: Literal["no_outcomes", "insufficient", "descriptive"]
    matched: int = Field(ge=0)
    #: Below this many matched outcomes the status is ``insufficient``.
    display_floor: int = Field(ge=1)
    direction_n: int = Field(ge=0)
    direction_hits: int = Field(ge=0)
    direction_accuracy: float | None = None
    direction_ci_low: float | None = None
    direction_ci_high: float | None = None
    #: Predictions that committed probabilities, and therefore carry a Brier
    #: and log-loss score.
    probability_n: int = Field(ge=0, default=0)
    #: Multi-class Brier score over predictions that committed probabilities.
    brier_score: float | None = None
    brier_ci_low: float | None = None
    brier_ci_high: float | None = None
    log_loss: float | None = None
    ece: float | None = None
    calibration_bins: list[CalibrationBin] = Field(default_factory=list)
    value_pairs: int = Field(ge=0)
    value_mae: float | None = None
    value_rmse: float | None = None
    spearman: float | None = None
    majority_direction: Literal["up", "down", "flat"] | None = None
    majority_baseline_accuracy: float | None = None
    #: ``(accuracy - majority) / (1 - majority)``. ``None`` when the majority
    #: is the whole sample, where the denominator is zero.
    accuracy_skill: float | None = None
    brier_baseline: float | None = None
    brier_skill: float | None = None
    per_metric: list[MetricScore] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class Scorecard(BaseModel):
    """A user's pre-registered predictions, scored together.

    Pooled across runs, so it describes this collection of runs and not one
    validated setup. Fixtures are excluded by default and counted.
    """

    runs: int = Field(ge=0)
    predictions: int = Field(ge=0)
    outcomes: int = Field(ge=0)
    fixtures_excluded: int = Field(ge=0)
    tampered: int = Field(ge=0)
    generated_at: datetime = Field(default_factory=utcnow)
    validation: ValidationReport


class BacktestResult(BaseModel):
    commitment: BacktestCommitment
    prediction_count: int
    outcome_count: int
    matched: int
    correct_direction: int
    accuracy: float | None = None
    #: The scored view of the same pairs. ``accuracy`` is kept for existing
    #: clients; this is the field that carries intervals, baselines and
    #: calibration. It is descriptive, never a validation claim.
    validation: ValidationReport | None = None
    #: ``True`` when the stored predictions reproduce the commitment. ``None``
    #: when the endpoint did not check.
    commitment_verified: bool | None = None
    #: True when the commitment fails to re-verify against the stored predictions.
    tampered: bool = False
    is_fixture: bool = False
    details: list[dict[str, Any]] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


def commitment_hash(predictions: list[Prediction]) -> str:
    """SHA-256 over the canonical serialisation of an ordered prediction list.

    Order-sensitive and field-exhaustive on purpose: any edit, reorder,
    addition, or deletion after commitment changes the digest.
    """
    import json

    payload = [p.commitment_payload() for p in predictions]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------- #
# API shapes
# --------------------------------------------------------------------------- #

#: Every status a run can be observed in.
#:
#: ``claimed`` is the window between a worker atomically taking a queued run and
#: starting it. It is a real, observable state — a poll that lands in that window
#: sees it — so it is part of the contract rather than an internal detail. It was
#: missing at first, and a real concurrent poll turned that into a 500.
RunStatus = Literal["queued", "claimed", "running", "succeeded", "failed", "cancelled"]

#: Statuses from which a run will still make progress on its own.
RUN_IN_PROGRESS: frozenset[str] = frozenset({"queued", "claimed", "running"})

#: Statuses from which it will not, and which a client may therefore treat as
#: final. ``failed`` and ``cancelled`` are retryable; ``succeeded`` is not.
RUN_TERMINAL: frozenset[str] = frozenset({"succeeded", "failed", "cancelled"})


class RunRecord(BaseModel):
    """What the API returns for a run — mirrors the persisted columns."""

    run_id: str
    status: RunStatus
    label: str | None = None

    seed: int
    engine_name: str
    engine_commit: str | None = None
    provider: str
    model_id: str
    model_digest: str | None = None

    parameters: dict[str, Any] = Field(default_factory=dict)
    persona_count: int
    round_count: int
    search_mode: str
    #: The occupation and region the panel stood in, when the caller said so.
    industry: str | None = None
    region: str | None = None
    #: The archetypes the personas were derived from, with their versions. Empty
    #: for a run that named no industry or region, which is a run whose personas
    #: came from the HMAC derivation alone.
    archetypes: list[ArchetypeRef] = Field(default_factory=list)

    token_totals: TokenTotals = Field(default_factory=TokenTotals)
    cost_usd: float | None = None
    cost_basis: str = "price table unset — cost not computed"

    config_hash: str
    #: Worker bookkeeping, so a client can decide whether to offer "retry".
    attempts: int = 0
    max_attempts: int = 3
    cancel_requested: bool = False
    can_retry: bool = False

    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None


class RunCreated(BaseModel):
    run_id: str
    status: RunStatus


class RunList(BaseModel):
    runs: list[RunRecord]
    count: int



class CostTotals(BaseModel):
    """Roll-up of the token ledger for one run, including the per-turn average.

    ``total_tokens`` covers **every** call the run made, including calls that
    are not agent turns (the report overview synthesis). ``agent_turn_tokens``
    covers only the calls with ``purpose="agent_turn"``, and
    ``tokens_per_agent_turn`` is ``agent_turn_tokens / agent_turns``: one
    definition, the same grain on both sides of the division. Everything left
    out of the numerator is visible under ``by_purpose``.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    agent_turns: int = 0
    #: Total tokens of the agent-turn calls only (``by_purpose`` says what the
    #: rest of ``total_tokens`` was spent on).
    agent_turn_tokens: int = 0
    #: ``agent_turn_tokens / agent_turns``. ``None`` when there are no agent
    #: turns, rather than 0, which would read as "this run used nothing".
    tokens_per_agent_turn: float | None = None
    latency_ms: float = 0.0


class AgentTurnCost(BaseModel):
    """One agent-turn's accounting. The grain the spec asks to be recorded at."""

    round: int
    turn: int
    agent_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    calls: int = 0
    #: ``None`` when the price table is unset — never 0.0.
    cost_usd: float | None = None
    #: True when the provider did not report usage and it was estimated locally.
    estimated: bool = False


class PurposeCost(BaseModel):
    """One purpose's share of a run's LLM calls.

    The grain that makes a call impossible to hide. Every call the run made
    falls in exactly one of these, including the report overview synthesis
    (``purpose="overview"``), which is not an agent turn and would otherwise be
    missing from the bill entirely.
    """

    purpose: str
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    #: ``None`` when the price table is unset — never 0.0.
    cost_usd: float | None = None


class RunCostResponse(BaseModel):
    """The body of ``GET /runs/{id}/cost``."""

    run_id: str
    provider: str
    model_id: str
    model_digest: str | None = None
    cost_usd: float | None = None
    #: States which case applies, so "unknown" is never rendered as "free".
    cost_basis: str = "price table unset — cost not computed"
    price_table_set: bool = False
    totals: CostTotals = Field(default_factory=CostTotals)
    #: One row per purpose, including anything that is not an agent turn.
    by_purpose: list[PurposeCost] = Field(default_factory=list)
    per_agent_turn: list[AgentTurnCost] = Field(default_factory=list)



# --------------------------------------------------------------------------- #
# Source review: the shapes the toggle UI binds to
# --------------------------------------------------------------------------- #


class SourceSummary(BaseModel):
    """One gathered source, as ``POST /seeds/inspect`` returns it.

    ``reason`` is the field that makes this feature worth having: it is the
    sentence the user shows a client to say where the simulation's material came
    from, or why a URL they supplied was refused.

    Two additions to the brief's shape are worth naming. ``notes`` carries what
    the extractor could **not** get, stated in the artefact rather than only in
    prose (a YouTube source with no caption track says so here). ``url`` is the
    address a fetchable source resolved from, so the UI can link it.
    """

    id: str
    kind: str
    label: str
    #: ``user`` or ``search``.
    origin: str
    status: SourceStatus
    #: A short excerpt. Never the whole extraction: this is a review list.
    preview: str | None = None
    chars: int = 0
    error: str | None = None
    reason: str
    #: Whether this source would be passed to the engine. Defaults to True for
    #: every source that came back ``ok``.
    enabled: bool = False
    #: False when there is nothing to toggle: a blocked or failed source is not
    #: used either way, and a planned source is not fetched until it is enabled.
    can_disable: bool = False
    url: str | None = None
    notes: list[str] = Field(default_factory=list)


class SearchStatus(BaseModel):
    """Whether search is usable, and why not when it is not.

    ``available: false`` is a first-class answer. The UI must render it as
    "search is unavailable", never as "no results", because those mean different
    things to the person reading them.
    """

    available: bool
    #: ``brave``, ``null`` or ``off``.
    provider: str
    #: The queries actually run, in order. Empty when none were.
    queries: list[str] = Field(default_factory=list)
    note: str = ""


class SourceTotals(BaseModel):
    sources: int = 0
    enabled: int = 0
    chars: int = 0


class SeedInspectRequest(BaseModel):
    """The body of ``POST /seeds/inspect``.

    ``fetch: false`` answers "what would you fetch" without fetching anything.
    URL checks that need no connection (scheme, host, DNS, address allowlist)
    still run, so a refused URL is still reported as refused.
    """

    seeds: dict[str, Any] = Field(default_factory=dict)
    search_query: str | None = Field(default=None, max_length=400)
    fetch: bool = True
    #: Optional. When given, the response's ``enabled`` flags reflect these ids,
    #: so a UI can re-inspect while keeping the user's current toggles.
    enabled_source_ids: list[str] | None = None


class SeedInspectResponse(BaseModel):
    sources: list[SourceSummary]
    search: SearchStatus
    totals: SourceTotals
    #: Things the user must be told: a refusal, a source that produced no text,
    #: search that is off, a document that needed no fetch. Never silent.
    warnings: list[str] = Field(default_factory=list)
