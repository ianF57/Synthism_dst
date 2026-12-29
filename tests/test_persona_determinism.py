"""Persona determinism: same seed -> byte-identical personas."""

from __future__ import annotations

from synthsim.persona import DEFAULT_SEGMENTS, DERIVATION_VERSION, PersonaFactory


def test_same_seed_same_personas():
    a = PersonaFactory().build(seed=1234, count=50)
    b = PersonaFactory().build(seed=1234, count=50)
    assert a == b, "same seed must yield identical personas"
    assert [p.persona_id for p in a] == [p.persona_id for p in b]


def test_different_seed_different_personas():
    a = PersonaFactory().build(seed=1, count=50)
    b = PersonaFactory().build(seed=2, count=50)
    assert [p.persona_id for p in a] != [p.persona_id for p in b]
    # Segments should still cover the same vocabulary.
    assert {p.segment for p in a} == {p.segment for p in b}


def test_order_independence_of_derivation():
    """A persona depends on (seed, segment, slot) only — never on build order.

    Building a subset must reproduce the same persona objects as building the
    full population, which is what makes cached/partial generation safe.
    """
    full = PersonaFactory().build(seed=99, count=60)
    subset = PersonaFactory().build(seed=99, count=12)

    full_by_id = {p.persona_id: p for p in full}
    for p in subset:
        # Every persona in the subset must appear identically in the full build,
        # provided its (segment, slot) coordinate exists in both.
        same_coord = [
            q
            for q in full
            if q.derivation["segment"] == p.derivation["segment"]
            and q.derivation["slot"] == p.derivation["slot"]
        ]
        assert same_coord, "coordinate missing from full build"
        assert same_coord[0] == p, "derivation is not order-independent"
        assert full_by_id[p.persona_id] == p


def test_count_is_exact_and_allocation_sums():
    for count in (1, 7, 50, 137):
        personas = PersonaFactory().build(seed=5, count=count)
        assert len(personas) == count

    # allocate() yields one (segment, slot) entry per persona.
    factory = PersonaFactory()
    for count in (1, 7, 50, 137, 999):
        allocation = factory.allocate(count)
        assert len(allocation) == count

    # Slots are numbered per-segment from 0 with no gaps or repeats.
    from collections import Counter

    per_segment = Counter(s.name for s, _ in factory.allocate(999))
    for segment, n in per_segment.items():
        slots = sorted(slot for s, slot in factory.allocate(999) if s.name == segment)
        assert slots == list(range(n)), f"slot numbering broken for {segment}"


def test_segments_are_broad_categories_only():
    """Guard against the factory being repurposed to model narrow slices."""
    allowed_shapes = {"novelty_seeker", "value_shopper", "brand_loyalist",
                      "skeptic", "convenience_first", "social_broadcaster"}
    assert {s.name for s in DEFAULT_SEGMENTS} == allowed_shapes
    for segment in DEFAULT_SEGMENTS:
        # Broad categories are lowercase snake_case words, not
        # demographic attributes.
        assert segment.name.islower()
        assert " " not in segment.name


def test_derivation_metadata_is_recorded():
    p = PersonaFactory().build(seed=42, count=3)[0]
    assert p.derivation["seed"] == 42
    assert p.derivation["version"] == DERIVATION_VERSION
    assert p.derivation["algorithm"] == "hmac-sha256"
    assert 0.0 <= p.stance_prior <= 1.0
    assert 0.0 <= p.verbosity <= 1.0


def test_custom_segments_are_honoured():
    from synthsim.schemas import SegmentSpec

    segs = [SegmentSpec(name="only_one", description="a single broad category", weight=1.0)]
    personas = PersonaFactory(segs).build(seed=7, count=10, segments=segs)
    assert len(personas) == 10
    assert {p.segment for p in personas} == {"only_one"}
