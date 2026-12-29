"""Context fidelity: is the output actually driven by the supplied material?

The operational definition used here is deliberately falsifiable:

* changing **relevant** context moves the output in the predicted direction;
* changing **irrelevant** context does not move it more than the same-spec
  repeat noise;
* the claims are supported by the material the turn was given.

Nothing in this module decides whether a source is "relevant" for you. The
caller labels the condition; the module measures the difference and refuses to
hide it behind a single "accuracy" number.

All text metrics are lexical and deterministic. They are a **screen**, not an
entailment model. A high lexical score means the words overlap; it does not
mean the claim is true. The semantic version of this test needs human labels or
a validated judge (see ``judges.py``).
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ..schemas import SourceSpan, Trace
from ..tokenize import content_tokens, jaccard
from . import stats


@dataclass(frozen=True)
class ConditionObservation:
    """One metric value from one run under one condition.

    ``replicates`` is the same condition repeated with the same specification.
    Those repeats are what make the noise floor measurable; a study without
    them cannot distinguish an effect from sampling variation.
    """

    run_id: str
    condition: str
    metric: str
    value: float | None
    replicate: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SignPair:
    """A counterfactual pair: which way the output moved, and which way it should."""

    expected_direction: int  # +1 or -1
    observed_delta: float


# --------------------------------------------------------------------------- #
# Repeat noise and attribution
# --------------------------------------------------------------------------- #


def noise_floor(
    replicates: Mapping[str, Sequence[float]] | Sequence[float],
) -> dict[str, Any]:
    """Pooled within-condition standard deviation of repeated identical runs.

    Accepts either a mapping of condition -> values (each condition's repeats
    are its own group) or one sequence of repeats. The pooled estimate is

        sqrt( sum_g (n_g - 1) * s_g^2 / sum_g (n_g - 1) )

    which is the within-group SD you would get from a one-way layout. ``None``
    when no group has at least two observations: a single run has no measured
    noise, and pretending it has zero is the error this function exists to
    prevent.
    """
    groups: list[list[float]] = []
    if isinstance(replicates, Mapping):
        groups = [list(values) for values in replicates.values() if values]
    else:
        groups = [list(replicates)] if replicates else []

    numerator = 0.0
    degrees = 0
    per_group: dict[str, float | None] = {}
    if isinstance(replicates, Mapping):
        for name, values in replicates.items():
            sd = stats.sample_sd(list(values))
            per_group[name] = sd
            if sd is not None:
                numerator += (len(values) - 1) * sd * sd
                degrees += len(values) - 1
    else:
        sd = stats.sample_sd(groups[0]) if groups else None
        per_group["all"] = sd
        if sd is not None:
            numerator = (len(groups[0]) - 1) * sd * sd
            degrees = len(groups[0]) - 1

    if degrees <= 0:
        return {
            "pooled_sd": None,
            "degrees_of_freedom": 0,
            "groups": per_group,
            "reason": "no condition was repeated; the noise floor is unmeasured",
        }
    return {
        "pooled_sd": math.sqrt(numerator / degrees),
        "degrees_of_freedom": degrees,
        "groups": per_group,
        "reason": None,
    }


def attributable_effect(
    treatment: Sequence[float],
    control: Sequence[float],
    noise_sd: float | None,
) -> dict[str, Any]:
    """Difference between two conditions, expressed in repeat-noise units.

    Returns the raw difference, its bootstrap interval and
    ``effect_in_noise_units = |mean difference| / noise_sd``. The last field is
    ``None`` when there is no measured noise, which is the honest answer for a
    study with one run per condition.
    """
    treatment = [value for value in treatment if value is not None]
    control = [value for value in control if value is not None]
    if not treatment or not control:
        return {
            "n_treatment": len(treatment),
            "n_control": len(control),
            "mean_treatment": stats.mean(treatment),
            "mean_control": stats.mean(control),
            "difference": None,
            "ci_low": None,
            "ci_high": None,
            "effect_in_noise_units": None,
            "reason": "a condition has no observations",
        }

    mean_treatment = stats.mean(treatment)
    mean_control = stats.mean(control)
    assert mean_treatment is not None and mean_control is not None
    difference = mean_treatment - mean_control

    # Bootstrap the difference by resampling each side independently. Using
    # every cross-product difference would treat the two samples as paired when
    # they are not, and would overstate the interval.
    ci_low = ci_high = None
    if len(treatment) >= 2 and len(control) >= 2:
        import random

        rng = random.Random(stats.BOOTSTRAP_SEED)
        estimates: list[float] = []
        for _ in range(stats.BOOTSTRAP_ITERATIONS):
            sample_t = [
                treatment[rng.randrange(len(treatment))]
                for _ in range(len(treatment))
            ]
            sample_c = [
                control[rng.randrange(len(control))]
                for _ in range(len(control))
            ]
            estimates.append(sum(sample_t) / len(sample_t) - sum(sample_c) / len(sample_c))
        ci_low = stats.quantile(estimates, 0.025)
        ci_high = stats.quantile(estimates, 0.975)

    effect = (
        abs(difference) / noise_sd
        if noise_sd is not None and noise_sd > 0
        else None
    )
    return {
        "n_treatment": len(treatment),
        "n_control": len(control),
        "mean_treatment": mean_treatment,
        "mean_control": mean_control,
        "difference": difference,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "effect_in_noise_units": effect,
        "reason": (
            None
            if effect is not None
            else "no repeat noise measured; the effect cannot be distinguished from sampling variation"
        ),
    }


def invariance_ratio(
    relevant_effect: float | None, distractor_effect: float | None
) -> float | None:
    """How much of a relevant-context effect a distractor reproduces.

    ``distractor / relevant``. A value near 1 means the irrelevant source moved
    the output as much as the relevant one, so the model is responding to
    volume, style or novelty rather than content. ``None`` when the relevant
    effect is missing or zero (the ratio is undefined, not infinite).
    """
    if relevant_effect is None or distractor_effect is None:
        return None
    if abs(relevant_effect) < 1e-12:
        return None
    return abs(distractor_effect) / abs(relevant_effect)


def counterfactual_sign_accuracy(pairs: Sequence[SignPair]) -> dict[str, Any]:
    """Share of counterfactual pairs whose output moved the right way.

    Pairs with an exactly zero delta are counted as misses and reported
    separately: a tie is not a correct direction.
    """
    usable = [pair for pair in pairs if pair.observed_delta is not None]
    if not usable:
        return {
            "n": 0,
            "hits": 0,
            "ties": 0,
            "accuracy": None,
            "ci_low": None,
            "ci_high": None,
        }
    hits = 0
    ties = 0
    for pair in usable:
        if pair.observed_delta == 0:
            ties += 1
            continue
        observed = 1 if pair.observed_delta > 0 else -1
        if observed == pair.expected_direction:
            hits += 1
    n = len(usable)
    low, high = stats.wilson_interval(hits, n)
    return {
        "n": n,
        "hits": hits,
        "ties": ties,
        "accuracy": hits / n,
        "ci_low": low,
        "ci_high": high,
    }


# --------------------------------------------------------------------------- #
# Citation and entailment screening
# --------------------------------------------------------------------------- #


def lexical_support(claim: str, sources: Sequence[str]) -> float | None:
    """Fraction of claim content tokens that appear in the supplied sources.

    This is a **screen**, not entailment. It is useful for finding a claim that
    shares no vocabulary at all with its source (a strong hallucination signal);
    it cannot detect a claim made of the right words in the wrong relation. Use
    human labels for the real test.
    """
    claim_tokens = content_tokens(claim)
    if not claim_tokens:
        return None
    source_tokens: set[str] = set()
    for source in sources:
        source_tokens |= content_tokens(source)
    if not source_tokens:
        return 0.0
    return len(claim_tokens & source_tokens) / len(claim_tokens)


def lexical_support_rate(
    pairs: Sequence[tuple[str, Sequence[str]]],
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Share of claims whose lexical support clears ``threshold``."""
    scores = [
        score
        for claim, sources in pairs
        if (score := lexical_support(claim, sources)) is not None
    ]
    if not scores:
        return {
            "n": 0,
            "supported": 0,
            "rate": None,
            "ci_low": None,
            "ci_high": None,
            "mean_support": None,
        }
    supported = sum(1 for score in scores if score >= threshold)
    low, high = stats.wilson_interval(supported, len(scores))
    return {
        "n": len(scores),
        "supported": supported,
        "rate": supported / len(scores),
        "ci_low": low,
        "ci_high": high,
        "mean_support": stats.mean(scores),
    }


def entailment_rate(labels: Sequence[bool]) -> dict[str, Any]:
    """Human or validated-judge entailment labels as a rate with an interval."""
    values = [bool(label) for label in labels]
    if not values:
        return {
            "n": 0,
            "supported": 0,
            "rate": None,
            "ci_low": None,
            "ci_high": None,
        }
    supported = sum(values)
    low, high = stats.wilson_interval(supported, len(values))
    return {
        "n": len(values),
        "supported": supported,
        "rate": supported / len(values),
        "ci_low": low,
        "ci_high": high,
    }


def source_span_contains(span: SourceSpan, source_text: str) -> bool:
    """Check that a span's hash matches the text it claims to describe.

    This is the integrity test that makes ``source_spans`` evidence rather than
    decoration. The source text is required; the trace stores only the hash, so
    an evaluation needs the source itself (or a stored copy) to verify it.
    """
    included = (source_text or "")[span.start : span.end]
    return hashlib.sha256(included.encode("utf-8")).hexdigest() == span.text_sha256


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


def retrieval_metrics(
    retrieved: Sequence[str], relevant: Iterable[str], *, k: int | None = None
) -> dict[str, Any]:
    """Precision@k, Recall@k, MRR and nDCG for one query.

    ``retrieved`` is ranked. ``relevant`` is the set of gold ids. A duplicate id
    in ``retrieved`` is counted once for precision and recall, which is what a
    deduplicated retrieval list should have contained in the first place.
    """
    gold = set(relevant)
    ranked = list(dict.fromkeys(retrieved))
    cutoff = len(ranked) if k is None else max(0, min(k, len(ranked)))
    top = ranked[:cutoff]
    hits = sum(1 for item in top if item in gold)
    precision = hits / cutoff if cutoff else None
    recall = hits / len(gold) if gold else None

    mrr = None
    for index, item in enumerate(ranked, start=1):
        if item in gold:
            mrr = 1.0 / index
            break

    dcg = 0.0
    for index, item in enumerate(top, start=1):
        if item in gold:
            dcg += 1.0 / math.log2(index + 1)
    ideal_hits = min(len(gold), cutoff)
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg > 0 else None

    return {
        "k": cutoff,
        "retrieved": len(ranked),
        "relevant": len(gold),
        "hits": hits,
        "precision": precision,
        "recall": recall,
        "mrr": mrr,
        "ndcg": ndcg,
    }


# --------------------------------------------------------------------------- #
# Context rot and ablations
# --------------------------------------------------------------------------- #


def context_rot(points: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Fit a line to ``(context_tokens, score)`` and report the drop.

    A negative slope is the context-rot pattern. ``drop`` is the fitted change
    from the smallest to the largest observed context length, which is easier
    to read than a per-token coefficient.
    """
    usable = [(float(x), float(y)) for x, y in points if x is not None and y is not None]
    if len(usable) < 2:
        return {
            "n": len(usable),
            "slope_per_1k_tokens": None,
            "drop": None,
            "r2": None,
        }
    xs = [x for x, _ in usable]
    ys = [y for _, y in usable]
    mean_x = stats.mean(xs)
    mean_y = stats.mean(ys)
    assert mean_x is not None and mean_y is not None
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in usable)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator == 0:
        return {
            "n": len(usable),
            "slope_per_1k_tokens": None,
            "drop": None,
            "r2": None,
            "reason": "all points have the same context length",
        }
    slope = numerator / denominator
    intercept = mean_y - slope * mean_x
    predicted = [intercept + slope * x for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, predicted))
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else None
    smallest = min(xs)
    largest = max(xs)
    return {
        "n": len(usable),
        "slope_per_1k_tokens": slope * 1000.0,
        "drop": slope * (largest - smallest),
        "r2": r2,
        "smallest_context_tokens": smallest,
        "largest_context_tokens": largest,
    }


def ablation_delta(
    full: Sequence[float], ablated: Sequence[float], noise_sd: float | None
) -> dict[str, Any]:
    """Effect of removing a component, in noise units."""
    return attributable_effect(full, ablated, noise_sd)


# --------------------------------------------------------------------------- #
# Trace provenance summaries
# --------------------------------------------------------------------------- #


def manifest_integrity(trace: Trace) -> dict[str, Any]:
    """Structural checks on the per-turn provenance.

    It cannot verify a hash without the source text; it can verify that every
    span has a well-formed hash, ordered offsets, and a corresponding source id.
    ``source_span_contains`` performs the content check when the source is
    available.
    """
    turns = list(trace.iter_turns())
    total = len(turns)
    with_sources = sum(1 for turn in turns if turn.source_ids)
    with_spans = sum(1 for turn in turns if turn.source_spans)
    with_prompt_hash = sum(1 for turn in turns if turn.prompt_hash)
    bad_hashes = 0
    bad_offsets = 0
    orphan_spans = 0
    for turn in turns:
        for span in turn.source_spans:
            if len(span.text_sha256) != 64:
                bad_hashes += 1
            if span.end < span.start:
                bad_offsets += 1
            if span.source_id not in turn.source_ids:
                orphan_spans += 1
    return {
        "turns": total,
        "turns_with_sources": with_sources,
        "turns_with_spans": with_spans,
        "turns_with_prompt_hash": with_prompt_hash,
        "source_coverage": (with_sources / total) if total else None,
        "malformed_hashes": bad_hashes,
        "malformed_offsets": bad_offsets,
        "orphan_spans": orphan_spans,
        "complete": (
            total > 0
            and with_prompt_hash == total
            and bad_hashes == 0
            and bad_offsets == 0
            and orphan_spans == 0
        ),
    }


def turn_context_summary(trace: Trace) -> dict[str, Any]:
    """Counts and token statistics for the context each turn received."""
    turns = list(trace.iter_turns())
    tokens = [turn.context_tokens for turn in turns if turn.context_tokens]
    source_counts = Counter(
        source_id for turn in turns for source_id in turn.source_ids
    )
    prompt_hashes = Counter(
        turn.prompt_hash for turn in turns if turn.prompt_hash
    )
    duplicate_prompts = sum(
        count - 1 for count in prompt_hashes.values() if count > 1
    )
    return {
        "turns": len(turns),
        "turns_with_sources": sum(1 for turn in turns if turn.source_ids),
        "turns_with_search": sum(
            1 for turn in turns if turn.search_result_count > 0
        ),
        "distinct_sources": len(source_counts),
        "source_uses": dict(source_counts),
        "context_tokens_mean": stats.mean(tokens),
        "context_tokens_min": min(tokens) if tokens else None,
        "context_tokens_max": max(tokens) if tokens else None,
        "distinct_prompts": len(prompt_hashes),
        "duplicate_prompts": duplicate_prompts,
        "prompt_diversity": (
            len(prompt_hashes) / len(turns) if turns else None
        ),
    }


def planted_fact_recall(
    trace: Trace, fact: str, *, threshold: float = 0.5
) -> dict[str, Any]:
    """Share of turns whose text carries the planted fact's vocabulary.

    A low bar (default: half the fact's content tokens) makes this a recall
    screen, not a comprehension test. Use a human or judge label for the latter.
    """
    fact_tokens = content_tokens(fact)
    if not fact_tokens:
        return {
            "turns": 0,
            "recalled": 0,
            "rate": None,
            "ci_low": None,
            "ci_high": None,
        }
    turns = list(trace.iter_turns())
    recalled = 0
    for turn in turns:
        overlap = len(fact_tokens & content_tokens(turn.content))
        if overlap / len(fact_tokens) >= threshold:
            recalled += 1
    low, high = stats.wilson_interval(recalled, len(turns))
    return {
        "turns": len(turns),
        "recalled": recalled,
        "rate": (recalled / len(turns)) if turns else None,
        "ci_low": low,
        "ci_high": high,
    }


def trace_text_similarity(left: Trace, right: Trace) -> dict[str, Any]:
    """Token Jaccard between matched turns of two traces.

    Turns are matched by ``(round, turn, agent_id)``. A missing match is a
    mismatch, counted rather than skipped, because a different agent order is
    itself a reproducibility difference.
    """
    left_turns = {(t.round, t.turn, t.agent_id): t for t in left.iter_turns()}
    right_turns = {(t.round, t.turn, t.agent_id): t for t in right.iter_turns()}
    keys = sorted(set(left_turns) | set(right_turns))
    if not keys:
        return {
            "matched": 0,
            "mean_jaccard": None,
            "exact": None,
            "action_agreement": None,
        }
    similarities = []
    exact = 0
    action_matches = 0
    for key in keys:
        a = left_turns.get(key)
        b = right_turns.get(key)
        if a is None or b is None:
            similarities.append(0.0)
            continue
        similarities.append(jaccard(content_tokens(a.content), content_tokens(b.content)))
        exact += int(a.content.strip() == b.content.strip())
        action_matches += int(a.action == b.action)
    return {
        "matched": len(keys),
        "mean_jaccard": stats.mean(similarities),
        "exact": exact / len(keys),
        "action_agreement": action_matches / len(keys),
    }
