"""Evaluation toolkit for synthsim.

The package answers questions the product's standing claim depends on, without
turning any of them into an accuracy claim:

* ``context``: is the output driven by the supplied material?
* ``fidelity``: do agents resemble the groups they name?
* ``dynamics``: do the boards behave like more than a prompt?
* ``reliability``: does the same specification reproduce, and what is the noise?
* ``judges``: is a model judge a trustworthy instrument?
* ``power``: how many runs would a study need?
* ``report``: assemble the metrics into one flagged record.

Everything is descriptive. No function here says the system predicts anything.
"""

from .benchmark import (
    BenchmarkItem,
    evaluate_item as evaluate_benchmark_item,
    evaluate_items as evaluate_benchmark_items,
    group_summary as benchmark_group_summary,
    load_items as load_benchmark_items,
)
from .context import (
    ConditionObservation,
    SignPair,
    attributable_effect,
    context_rot,
    counterfactual_sign_accuracy,
    entailment_rate,
    invariance_ratio,
    lexical_support,
    lexical_support_rate,
    manifest_integrity,
    noise_floor,
    planted_fact_recall,
    retrieval_metrics,
    source_span_contains,
    trace_text_similarity,
    turn_context_summary,
)
from .dynamics import (
    board_metrics,
    board_separation,
    cascade_metrics,
    engagement_inequality,
    herding_slope,
    interaction_ablation,
    social_report,
    stance_diversity,
)
from .fidelity import (
    compare_categorical,
    compare_numeric,
    cronbach_consistency,
    distributional_collapse,
    nearest_centroid_accuracy,
    persona_swap_sensitivity,
    repeated_persona_reliability,
)
from .forecast import (
    compare_forecasts,
    planning_summary as forecast_planning_summary,
    score_pairs as score_forecast_pairs,
)
from .judges import (
    JudgeProvenance,
    majority_vote,
    position_flip_rate,
    prompt_hash,
    self_preference_rate,
    validate_binary_judge,
    validate_scalar_judge,
    verbosity_bias,
)
from .power import (
    achieved_power,
    minimum_detectable_effect,
    planning_table,
    required_n,
)
from .reliability import (
    injection_screen,
    injection_trace_scan,
    missing_context_effect,
    repeated_trace_reliability,
    robustness_delta,
    variance_decomposition,
)
from .report import (
    EvaluationMetric,
    EvaluationReport,
    EvaluationSection,
    evaluate_repeats,
    evaluate_trace,
    metric_table,
)
from .store import EvaluationStore
from .usability import (
    DIMENSIONS as USABILITY_DIMENSIONS,
    condition_comparison as usability_condition_comparison,
    decision_change_rate,
    dimension_summary as usability_dimension_summary,
    summary as usability_summary,
)

__all__ = [
    "ConditionObservation",
    "BenchmarkItem",
    "USABILITY_DIMENSIONS",
    "benchmark_group_summary",
    "compare_forecasts",
    "decision_change_rate",
    "evaluate_benchmark_item",
    "evaluate_benchmark_items",
    "forecast_planning_summary",
    "load_benchmark_items",
    "score_forecast_pairs",
    "usability_condition_comparison",
    "usability_dimension_summary",
    "usability_summary",
    "EvaluationMetric",
    "EvaluationReport",
    "EvaluationSection",
    "EvaluationStore",
    "JudgeProvenance",
    "SignPair",
    "achieved_power",
    "attributable_effect",
    "board_metrics",
    "board_separation",
    "cascade_metrics",
    "compare_categorical",
    "compare_numeric",
    "context_rot",
    "counterfactual_sign_accuracy",
    "cronbach_consistency",
    "distributional_collapse",
    "engagement_inequality",
    "entailment_rate",
    "evaluate_repeats",
    "evaluate_trace",
    "herding_slope",
    "injection_screen",
    "injection_trace_scan",
    "interaction_ablation",
    "invariance_ratio",
    "lexical_support",
    "lexical_support_rate",
    "majority_vote",
    "manifest_integrity",
    "metric_table",
    "minimum_detectable_effect",
    "missing_context_effect",
    "nearest_centroid_accuracy",
    "noise_floor",
    "persona_swap_sensitivity",
    "planning_table",
    "planted_fact_recall",
    "position_flip_rate",
    "prompt_hash",
    "repeated_persona_reliability",
    "repeated_trace_reliability",
    "required_n",
    "retrieval_metrics",
    "robustness_delta",
    "self_preference_rate",
    "social_report",
    "source_span_contains",
    "stance_diversity",
    "trace_text_similarity",
    "turn_context_summary",
    "validate_binary_judge",
    "validate_scalar_judge",
    "variance_decomposition",
    "verbosity_bias",
]
