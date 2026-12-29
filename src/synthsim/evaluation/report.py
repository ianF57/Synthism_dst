"""Assemble an evaluation record from a trace (and optionally a report).

The record is deliberately a list of named metrics with their sample size,
interval and source, not a single score. A reader can see which numbers are
deterministic counts, which came from a judge, and which came from a human.

Every metric carries a caveat where the underlying method has one. The record
also carries ``synthetic_not_validated = true`` and refuses to be built
otherwise, matching the report contract.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from pydantic import BaseModel, Field, model_validator

from .. import SYNTHETIC_NOT_VALIDATED
from ..schemas import Trace
from . import context, dynamics, fidelity, reliability, stats
from .context import lexical_support_rate


class EvaluationMetric(BaseModel):
    """One measured quantity with its provenance."""

    metric: str
    value: float | None = None
    n: int = Field(default=0, ge=0)
    ci_low: float | None = None
    ci_high: float | None = None
    #: ``deterministic``, ``judge`` or ``human``. A judge score and a human
    #: label are different evidence and must not be pooled silently.
    source: str = "deterministic"
    detail: dict[str, Any] = Field(default_factory=dict)
    caveat: str | None = None


class EvaluationSection(BaseModel):
    name: str
    metrics: list[EvaluationMetric] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    """A machine-readable evaluation of one run or a repeat set."""

    run_id: str | None = None
    study_id: str | None = None
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    synthetic_not_validated: bool = SYNTHETIC_NOT_VALIDATED
    sections: list[EvaluationSection] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _must_be_flagged(self) -> "EvaluationReport":
        if self.synthetic_not_validated is not True:
            raise ValueError(
                "synthetic_not_validated must be true; this system is not validated"
            )
        return self

    def metric(self, name: str) -> EvaluationMetric | None:
        for section in self.sections:
            for item in section.metrics:
                if item.metric == name:
                    return item
        return None

    def flat(self) -> list[dict[str, Any]]:
        """The metrics as rows, for persistence or a table."""
        rows: list[dict[str, Any]] = []
        for section in self.sections:
            for item in section.metrics:
                rows.append({"section": section.name, **item.model_dump(mode="json")})
        return rows


def _metric(
    name: str,
    value: float | None,
    *,
    n: int = 0,
    ci: tuple[float | None, float | None] | None = None,
    source: str = "deterministic",
    detail: Mapping[str, Any] | None = None,
    caveat: str | None = None,
) -> EvaluationMetric:
    return EvaluationMetric(
        metric=name,
        value=value,
        n=n,
        ci_low=ci[0] if ci else None,
        ci_high=ci[1] if ci else None,
        source=source,
        detail=dict(detail or {}),
        caveat=caveat,
    )


def _claim_grounding(
    trace: Trace,
    report: Mapping[str, Any] | None,
    sources: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Lexical support of each claim by its cited turns and those turns' sources.

    This is a screen. A claim that shares no vocabulary with its evidence is a
    strong hallucination signal; a claim that shares vocabulary can still be
    wrong. The real entailment test is a human label or a validated judge.
    """
    if not report:
        return {"available": False, "claims": 0}
    source_map = dict(sources or {})
    turns = {(turn.round, turn.turn, turn.agent_id): turn for turn in trace.iter_turns()}
    claim_pairs: list[tuple[str, Sequence[str]]] = []
    turn_pairs: list[tuple[str, Sequence[str]]] = []
    for claim in report.get("claims") or []:
        text = claim.get("text") or ""
        evidence = claim.get("evidence") or []
        cited_turns = []
        cited_sources = []
        for item in evidence:
            ref = item.get("ref") or {}
            key = (ref.get("round"), ref.get("turn"), ref.get("agent_id"))
            turn = turns.get(key)
            if turn is None:
                continue
            cited_turns.append(turn.content)
            for source_id in turn.source_ids:
                source_text = source_map.get(source_id)
                if source_text:
                    cited_sources.append(source_text)
        if cited_turns:
            claim_pairs.append((text, cited_turns))
        if cited_sources:
            turn_pairs.append((text, cited_sources))

    claim_support = lexical_support_rate(claim_pairs)
    source_support = lexical_support_rate(turn_pairs)
    return {
        "available": True,
        "claims": len(report.get("claims") or []),
        "claims_with_cited_turns": len(claim_pairs),
        "claims_with_sources": len(turn_pairs),
        "claim_to_turn": claim_support,
        "claim_to_source": source_support,
        "note": (
            "Lexical coverage, not entailment. A high value means the words "
            "overlap; a low value is a strong signal that the claim is not "
            "supported by the evidence it cites."
        ),
    }


def evaluate_trace(
    trace: Trace,
    *,
    report: Mapping[str, Any] | None = None,
    sources: Mapping[str, str] | None = None,
    reference: Mapping[str, Any] | None = None,
    planted_fact: str | None = None,
) -> EvaluationReport:
    """Evaluate one trace.

    ``report`` is the built report JSON when available. ``sources`` maps seed
    item ids to their full text so claim-to-source support can be measured.
    ``reference`` can carry human distributions for a fidelity comparison, for
    example ``{"stance": {"labels": [...], "human": [...]}}``.
    """
    context_section = EvaluationSection(name="context")
    context_summary = context.turn_context_summary(trace)
    integrity = context.manifest_integrity(trace)
    context_section.metrics.extend(
        [
            _metric("context.turns", context_summary["turns"], n=context_summary["turns"]),
            _metric(
                "context.source_coverage",
                context_summary["turns_with_sources"] / context_summary["turns"]
                if context_summary["turns"]
                else None,
                n=context_summary["turns"],
                detail={"turns_with_sources": context_summary["turns_with_sources"]},
                caveat="A source in the prompt is not proof that the turn used it.",
            ),
            _metric(
                "context.prompt_diversity",
                context_summary["prompt_diversity"],
                n=context_summary["turns"],
                detail={
                    "distinct_prompts": context_summary["distinct_prompts"],
                    "duplicate_prompts": context_summary["duplicate_prompts"],
                },
                caveat="Low diversity can be legitimate (a small panel) or a sign of prompt collapse.",
            ),
            _metric(
                "context.tokens_mean",
                context_summary["context_tokens_mean"],
                n=context_summary["turns"],
                detail={
                    "min": context_summary["context_tokens_min"],
                    "max": context_summary["context_tokens_max"],
                },
                caveat="Estimated as len(prompt)//4, not the provider's measured count.",
            ),
            _metric(
                "context.manifest_complete",
                1.0 if integrity["complete"] else 0.0,
                n=integrity["turns"],
                detail=integrity,
                caveat="Structural check only; it does not verify a hash without the source text.",
            ),
        ]
    )
    if planted_fact:
        recall = context.planted_fact_recall(trace, planted_fact)
        context_section.metrics.append(
            _metric(
                "context.planted_fact_recall",
                recall["rate"],
                n=recall["turns"],
                ci=(recall["ci_low"], recall["ci_high"]),
                detail={"recalled": recall["recalled"], "fact": planted_fact},
                caveat="A lexical recall screen, not comprehension.",
            )
        )

    grounding = _claim_grounding(trace, report, sources)
    if grounding.get("available"):
        claim_support = grounding["claim_to_turn"]
        source_support = grounding["claim_to_source"]
        context_section.metrics.extend(
            [
                _metric(
                    "context.claim_to_turn_support",
                    claim_support["rate"],
                    n=claim_support["n"],
                    ci=(claim_support["ci_low"], claim_support["ci_high"]),
                    detail=claim_support,
                    caveat=grounding["note"],
                ),
                _metric(
                    "context.claim_to_source_support",
                    source_support["rate"],
                    n=source_support["n"],
                    ci=(source_support["ci_low"], source_support["ci_high"]),
                    detail=source_support,
                    caveat=grounding["note"],
                ),
            ]
        )

    social = dynamics.social_report(trace)
    dynamics_section = EvaluationSection(
        name="social",
        metrics=[
            _metric("social.boards", len(social["boards"]["boards"]), n=len(social["boards"]["boards"])),
            _metric(
                "social.turns_on_boards",
                social["boards"]["turns"],
                n=social["boards"]["turns"],
            ),
            _metric(
                "social.engagement_gini",
                social["engagement"]["gini"],
                n=social["engagement"]["turns"],
                detail=social["engagement"],
                caveat=dynamics.BOARD_CAVEAT,
            ),
            _metric(
                "social.max_depth",
                social["cascades"]["max_depth"],
                n=social["cascades"]["turns"],
                detail=social["cascades"],
                caveat=dynamics.BOARD_CAVEAT,
            ),
            _metric(
                "social.reaction_share",
                social["cascades"]["reaction_share"],
                n=social["cascades"]["turns"],
                caveat=dynamics.BOARD_CAVEAT,
            ),
            _metric(
                "social.stance_entropy",
                social["stance_diversity"]["entropy_bits"],
                n=social["stance_diversity"]["n"],
                detail=social["stance_diversity"],
                caveat=dynamics.BOARD_CAVEAT,
            ),
            _metric(
                "social.polarization",
                social["stance_diversity"]["polarization"],
                n=social["stance_diversity"]["n"],
                detail=social["stance_diversity"],
                caveat=dynamics.BOARD_CAVEAT,
            ),
            _metric(
                "social.herding_slope",
                social["herding"]["slope"],
                n=social["herding"]["n"],
                detail=social["herding"],
                caveat=(
                    "An association in the trace, not a causal effect. "
                    "The mood and the turn share the same routing rule."
                ),
            ),
            _metric(
                "social.board_separation_ratio",
                social["board_separation"]["separation_ratio"],
                n=social["board_separation"]["boards"],
                detail=social["board_separation"],
                caveat=(
                    "Between-board distance divided by within-board split-half "
                    "distance. Near or below 1 means the boards are not "
                    "distinguishable beyond their own noise."
                ),
            ),
        ],
    )

    reliability_section = EvaluationSection(
        name="reliability",
        metrics=[
            _metric(
                "reliability.distinct_prompt_hashes",
                context_summary["distinct_prompts"],
                n=context_summary["turns"],
                caveat="One run cannot measure test-retest reliability by itself.",
            ),
        ],
    )

    fidelity_section = EvaluationSection(name="fidelity")
    if reference:
        if "stance" in reference:
            spec = reference["stance"]
            comparison = fidelity.compare_categorical(
                spec.get("synthetic") or [],
                spec.get("human") or [],
                labels=spec.get("labels"),
            )
            fidelity_section.metrics.append(
                _metric(
                    "fidelity.stance_tv_distance",
                    comparison["tv_distance"],
                    n=comparison.get("synthetic_total", 0),
                    detail=comparison,
                    caveat=comparison["caveat"],
                )
            )
            fidelity_section.metrics.append(
                _metric(
                    "fidelity.stance_variance_ratio",
                    comparison["variance_ratio"],
                    n=comparison.get("synthetic_total", 0),
                    detail=comparison,
                    caveat="A ratio below 1 is the average-persona pattern: less variance than the reference.",
                )
            )
        if "numeric" in reference:
            spec = reference["numeric"]
            comparison = fidelity.compare_numeric(
                spec.get("synthetic") or [], spec.get("human") or []
            )
            fidelity_section.metrics.append(
                _metric(
                    "fidelity.numeric_ks",
                    comparison["ks_statistic"],
                    n=comparison["n_synthetic"],
                    detail=comparison,
                    caveat=comparison["caveat"],
                )
            )

    caveats = [
        "This is a descriptive evaluation of synthetic output, not a validation of the product.",
        "No metric here establishes that the output represents a real population or predicts an outcome.",
    ]
    return EvaluationReport(
        run_id=trace.run_id,
        sections=[
            context_section,
            dynamics_section,
            reliability_section,
            fidelity_section,
        ],
        caveats=caveats,
        provenance={
            "engine": trace.engine.model_dump(mode="json"),
            "seed": trace.seed,
            "personas": trace.persona_count,
            "rounds": len(trace.rounds),
            "grounding": grounding,
        },
    )


def evaluate_repeats(traces: Sequence[Trace], *, noise_metric: str | None = None) -> dict[str, Any]:
    """Reliability of a repeated specification, plus an optional noise floor."""
    result = reliability.repeated_trace_reliability(traces)
    if noise_metric and traces:
        # The caller supplies a per-run metric through the trace? There is no
        # generic extractor here; this hook is for a study that computes values
        # itself and calls ``context.noise_floor`` directly.
        result["noise_metric"] = noise_metric
    return result


def metric_table(report: EvaluationReport) -> list[dict[str, Any]]:
    """A compact table for a terminal or a Markdown appendix."""
    return [
        {
            "section": row["section"],
            "metric": row["metric"],
            "value": row["value"],
            "n": row["n"],
            "ci_low": row["ci_low"],
            "ci_high": row["ci_high"],
            "source": row["source"],
        }
        for row in report.flat()
    ]
