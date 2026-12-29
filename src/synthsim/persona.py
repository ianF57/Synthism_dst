"""PersonaFactory — synthetic personas from broad segment definitions.

Determinism contract
--------------------
Every persona is derived by **HMAC-SHA256 keyed on the run seed**, over a
message that identifies the persona's ``(segment, slot)`` coordinate:

    digest = HMAC-SHA256(key=seed_bytes, msg=f"synthsim/persona/v1/{segment}/{slot}")

This is deliberately **order-independent**: persona *i* depends only on the
seed, its segment, and its slot — never on how many personas were generated
before it or in what order. Two runs with the same seed therefore produce
byte-identical personas even if the allocator's ordering changes.

The seed itself is only ever used through HMAC; it is never fed to
``random``/``numpy`` global state, so nothing can leak across runs.

Archetypes, and what they do to that contract
---------------------------------------------
A persona may be **enriched from a persona archetype** ("what it is like to be a
plumber in Cape Town", see :mod:`synthsim.archetypes`). Enrichment does not break
determinism; it extends the derivation's inputs:

    digest = HMAC-SHA256(seed, f"synthsim/persona/v2/{segment}/{slot}/{archetype fingerprint}")

with the fingerprint being ``<archetype_id>:v<version>``. So:

* **Same seed and same archetype version gives the same population**, exactly,
  because the derivation is still a pure function of the coordinate and the seed.
* **A regenerated archetype gives a different population from the same seed**,
  because its version changed. That is the intended behaviour, not a defect, and
  it is why a run records the archetype versions it used: the run is reproducible
  against the version it ran with, and a record that named only the seed would
  claim a reproducibility it does not have.
* **No archetype means v1**, the message this module has always used, so a run
  with no industry and no region produces byte-identical personas to before
  archetypes existed.

The variation inside an archetype is drawn from the same digest at higher byte
offsets, so two personas of one segment do not get the same age band, the same
frustration and the same objection. That is what makes a panel of unique
consumers rather than one consumer repeated fifty times.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Iterable, Mapping

from .schemas import Persona, PersonaArchetype, SegmentSpec

#: Bumping this invalidates all previously-derived personas. Recorded in
#: ``Persona.derivation`` so a trace can be attributed to a derivation scheme.
DERIVATION_VERSION = "v1"

#: The derivation used when an archetype is in play. It is a different version
#: because it is a different function: same seed, different message.
DERIVATION_VERSION_ARCHETYPE = "v2"

#: Broad population-level categories only. This system must not be used to
#: model identifiable individuals or narrow demographic slices.
DEFAULT_SEGMENTS: list[SegmentSpec] = [
    SegmentSpec(
        name="novelty_seeker",
        description="Tries new products early; low switching cost; enjoys being first.",
        weight=1.0,
        traits={"risk_appetite": "high", "price_sensitivity": "low"},
    ),
    SegmentSpec(
        name="value_shopper",
        description="Compares prices and alternatives before committing.",
        weight=1.4,
        traits={"risk_appetite": "low", "price_sensitivity": "high"},
    ),
    SegmentSpec(
        name="brand_loyalist",
        description="Prefers established brands; slow to change habits.",
        weight=1.2,
        traits={"risk_appetite": "low", "price_sensitivity": "medium"},
    ),
    SegmentSpec(
        name="skeptic",
        description="Distrusts marketing claims; looks for evidence and drawbacks.",
        weight=1.0,
        traits={"risk_appetite": "medium", "price_sensitivity": "medium"},
    ),
    SegmentSpec(
        name="convenience_first",
        description="Optimises for time and effort saved over marginal quality.",
        weight=1.2,
        traits={"risk_appetite": "medium", "price_sensitivity": "medium"},
    ),
    SegmentSpec(
        name="social_broadcaster",
        description="Shares opinions widely; influenced by and influences peers.",
        weight=0.9,
        traits={"risk_appetite": "high", "price_sensitivity": "low"},
    ),
]

#: Neutral, obviously-synthetic attribute vocabularies. No real names, no
#: real locations — personas are participants, not people.
_ADOPTION_STYLES = ["immediate", "early", "considered", "late", "reluctant"]
_PRICE_POSTURES = ["very_low", "low", "medium", "high", "very_high"]
_EVIDENCE_NEEDS = ["anecdote", "peer_opinion", "specification", "independent_review"]
_USAGE_CONTEXTS = ["daily", "weekly", "occasional", "trial_only"]
_CHANNELS = ["feed", "search", "peer_share", "direct"]

#: Archetype attribute family -> the persona attribute it fills. The left-hand
#: names are the persona's; the right-hand names are the archetype's. One is
#: picked per persona from each list, deterministically, so a segment's personas
#: differ from each other while a given seed always gives the same person.
_ARCHETYPE_LIST_FIELDS: tuple[tuple[str, str], ...] = (
    ("age_band", "age_bands"),
    ("household", "household_composition"),
    ("income_band", "income_bands"),
    ("employment", "employment_status"),
    ("work_pattern", "work_pattern"),
    ("years_in_role", "years_in_role"),
    ("working_day", "typical_working_day"),
    ("tools", "tools_and_systems"),
    ("measured_on", "measured_on"),
    ("frustration", "recurring_frustrations"),
    ("discovers_products_via", "how_they_discover_products"),
    ("asks_before_buying", "who_they_ask_before_buying"),
    ("distrust_trigger", "distrust_triggers"),
    ("vocabulary", "vocabulary"),
    ("first_objection", "first_objections"),
)

#: One sentence per archetype, carried onto every persona of that segment.
_ARCHETYPE_SINGLE_FIELDS: tuple[tuple[str, str], ...] = (
    ("occupation", "role_title"),
    ("role_summary", "role_summary"),
    ("local_context", "local_context"),
)

#: Digest offsets for the enriched fields. Above the offsets the base attributes
#: already use (0 to 7), so enrichment cannot shift what the seed used to mean
#: for them. The digest is 32 bytes, so 8 to 29 is the room available.
_ENRICH_OFFSET = 8

#: An attribute value is rendered into every prompt, so it is capped.
_MAX_ATTRIBUTE_CHARS = 300


class PersonaFactory:
    """Deterministic persona construction. See module docstring."""

    def __init__(self, segments: Iterable[SegmentSpec] | None = None) -> None:
        segs = list(segments) if segments else list(DEFAULT_SEGMENTS)
        if not segs:
            raise ValueError("at least one segment is required")
        if any(s.weight < 0 for s in segs):
            raise ValueError("segment weights must be non-negative")
        if sum(s.weight for s in segs) <= 0:
            raise ValueError("segment weights must not sum to zero")
        self.segments = segs

    # ------------------------------------------------------------------ core
    @staticmethod
    def _digest(
        seed: int, segment: str, slot: int, archetype_fingerprint: str | None = None
    ) -> bytes:
        """The HMAC for one coordinate.

        Without a fingerprint this is exactly the message this factory has always
        used, so a run with no archetype derives the same personas it derived
        before. With one, the version changes and the archetype's identity and
        version are part of what is hashed, which is what makes "same seed plus
        same archetype gives the same population" true by construction.
        """
        if archetype_fingerprint:
            version = DERIVATION_VERSION_ARCHETYPE
            message = (
                f"synthsim/persona/{version}/{segment}/{slot}/{archetype_fingerprint}"
            )
        else:
            message = f"synthsim/persona/{DERIVATION_VERSION}/{segment}/{slot}"
        key = str(int(seed)).encode()
        return hmac.new(key, message.encode(), hashlib.sha256).digest()

    @staticmethod
    def _pick(digest: bytes, choices: list[str], offset: int) -> str:
        return choices[digest[offset] % len(choices)]

    @staticmethod
    def _unit(digest: bytes, offset: int) -> float:
        """A reproducible float in [0, 1) from two digest bytes."""
        raw = int.from_bytes(digest[offset : offset + 2], "big")
        return raw / 65536.0

    def allocate(self, count: int) -> list[tuple[SegmentSpec, int]]:
        """Split ``count`` personas across segments by weight.

        Uses largest-remainder apportionment, so the allocation is stable and
        sums exactly to ``count``. Slots are numbered per-segment from 0.
        """
        if count < 1:
            raise ValueError("count must be >= 1")
        total_weight = sum(s.weight for s in self.segments)
        exact = [(s, count * s.weight / total_weight) for s in self.segments]
        floors = [(s, int(v)) for s, v in exact]
        assigned = sum(n for _, n in floors)
        remainder = count - assigned

        # Largest remainder wins; ties broken by segment order for stability.
        order = sorted(
            range(len(exact)),
            key=lambda i: (-(exact[i][1] - int(exact[i][1])), i),
        )
        allocation = [[s, n] for s, n in floors]
        for i in order[:remainder]:
            allocation[i][1] += 1

        out: list[tuple[SegmentSpec, int]] = []
        for s, n in allocation:
            for slot in range(n):
                out.append((s, slot))
        if len(out) != count:  # pragma: no cover - defensive
            raise AssertionError("apportionment failed to sum to count")
        return out

    def build(
        self,
        seed: int,
        count: int,
        segments: list[SegmentSpec] | None = None,
        *,
        archetypes: Mapping[str, PersonaArchetype] | None = None,
    ) -> list[Persona]:
        """Build ``count`` personas. Deterministic given ``(seed, count, segments)``.

        ``archetypes`` maps a segment name to the archetype for that segment, and
        is optional. A persona whose segment has an archetype is enriched from
        it; a persona whose segment does not is derived exactly as it was before
        archetypes existed. That fallback is load-bearing: a model outage, a
        capped run or a segment the library has never seen must all still produce
        a full panel rather than a failed run.
        """
        segs = list(segments) if segments else self.segments
        # A per-run factory so an explicit segment list is honoured.
        factory = PersonaFactory(segs) if segments else self
        by_segment = dict(archetypes or {})

        personas: list[Persona] = []
        for segment, slot in factory.allocate(count):
            archetype = by_segment.get(segment.name)
            fingerprint = archetype.fingerprint() if archetype else None
            d = self._digest(seed, segment.name, slot, fingerprint)
            persona_id = hashlib.sha256(d).hexdigest()[:16]
            derivation: dict[str, object] = {
                "version": (
                    DERIVATION_VERSION_ARCHETYPE
                    if archetype is not None
                    else DERIVATION_VERSION
                ),
                "algorithm": "hmac-sha256",
                "seed": int(seed),
                "segment": segment.name,
                "slot": slot,
            }
            if archetype is not None:
                # Recorded on every persona, not only on the run: a persona that
                # cannot say which archetype version it came from cannot be
                # reproduced, and the report has to be honest about its basis.
                derivation["archetype_id"] = archetype.archetype_id
                derivation["archetype_version"] = int(archetype.version)
                derivation["archetype_basis"] = archetype.basis
            personas.append(
                Persona(
                    persona_id=persona_id,
                    segment=segment.name,
                    display_name=f"{segment.name} #{slot:03d}",
                    attributes={
                        "adoption_style": self._pick(d, _ADOPTION_STYLES, 0),
                        "price_posture": self._pick(d, _PRICE_POSTURES, 1),
                        "evidence_need": self._pick(d, _EVIDENCE_NEEDS, 2),
                        "usage_context": self._pick(d, _USAGE_CONTEXTS, 3),
                        "primary_channel": self._pick(d, _CHANNELS, 4),
                        **segment.traits,
                        **self._from_archetype(archetype, d),
                    },
                    stance_prior=round(self._unit(d, 5), 6),
                    verbosity=round(self._unit(d, 7), 6),
                    derivation=derivation,
                )
            )
        return personas

    @staticmethod
    def _from_archetype(
        archetype: PersonaArchetype | None, digest: bytes
    ) -> dict[str, str]:
        """The persona's slice of the archetype, chosen deterministically.

        Each list-valued family contributes exactly one item per persona, picked
        from the same digest the persona's identity came from, so two personas of
        one segment do not share an age band, a frustration and an objection. The
        single-valued families are carried through unchanged.
        """
        if archetype is None:
            return {}
        source = archetype.attributes or {}
        out: dict[str, str] = {}

        for offset, (persona_field, archetype_field) in enumerate(
            _ARCHETYPE_LIST_FIELDS
        ):
            value = source.get(archetype_field)
            if not isinstance(value, list) or not value:
                continue
            choices = [str(item) for item in value if str(item).strip()]
            if not choices:
                continue
            picked = choices[
                digest[(_ENRICH_OFFSET + offset) % len(digest)] % len(choices)
            ]
            out[persona_field] = picked[:_MAX_ATTRIBUTE_CHARS]

        for persona_field, archetype_field in _ARCHETYPE_SINGLE_FIELDS:
            value = source.get(archetype_field)
            if isinstance(value, str) and value.strip():
                out[persona_field] = value.strip()[:_MAX_ATTRIBUTE_CHARS]

        # The region is part of what makes the persona local rather than generic,
        # and it is a broad category, never an address.
        out.setdefault("region", archetype.region)
        return out

    def build_map(
        self, seed: int, count: int, segments: list[SegmentSpec] | None = None
    ) -> dict[str, Persona]:
        return {p.persona_id: p for p in self.build(seed, count, segments)}
