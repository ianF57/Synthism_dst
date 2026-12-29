#!/usr/bin/env python
"""Re-measure same-seed similarity across the saved POC runs.

Reads every ``results/poc/runs/*/trace.json`` and reports, over all run pairs:

* **structural identity** — fraction of (round, turn) slots where two runs agree
  on ``(agent_id, action)``. This measures the determinism of the *engine*.
* **exact content identity** — fraction of slots where the generated text is
  byte-identical. This measures end-to-end reproducibility including sampling.
* **mean token Jaccard** — set overlap of normalised content tokens.
* **mean normalised edit similarity** — 1 - levenshtein/len.

All four are lexical and deterministic: they can be recomputed from the saved
traces alone, with no model, no network, and no embeddings.

Usage:  python scripts/compare_runs.py [--runs-dir results/poc/runs] [--json]
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from synthsim.engine.reference import content_similarity
from synthsim.tokenize import mean, normalized_edit_similarity, stdev

RUNS_DIR = Path(__file__).resolve().parents[1] / "results" / "poc" / "runs"


def load_trace(path: Path) -> dict:
    return json.loads((path / "trace.json").read_text(encoding="utf-8"))


def flatten(trace: dict) -> dict[tuple[int, int], dict]:
    """Index turns by (round, turn) — the structural slot."""
    out: dict[tuple[int, int], dict] = {}
    for rnd in trace["rounds"]:
        for turn in rnd["turns"]:
            out[(turn["round"], turn["turn"])] = turn
    return out


def compare(a: dict, b: dict) -> dict:
    fa, fb = flatten(a), flatten(b)
    shared = sorted(set(fa) & set(fb))
    if not shared:
        return {"slots": 0}

    same_agent = sum(fa[k]["agent_id"] == fb[k]["agent_id"] for k in shared)
    same_action = sum(fa[k]["action"] == fb[k]["action"] for k in shared)
    same_both = sum(
        fa[k]["agent_id"] == fb[k]["agent_id"] and fa[k]["action"] == fb[k]["action"]
        for k in shared
    )
    exact = sum(fa[k]["content"] == fb[k]["content"] for k in shared)

    jaccard = [content_similarity(fa[k]["content"], fb[k]["content"]) for k in shared]
    edit = [normalized_edit_similarity(fa[k]["content"], fb[k]["content"]) for k in shared]

    return {
        "slots": len(shared),
        "structural_identity": same_both / len(shared),
        "agent_identity": same_agent / len(shared),
        "action_identity": same_action / len(shared),
        "exact_content_identity": exact / len(shared),
        "mean_token_jaccard": mean(jaccard),
        "mean_edit_similarity": mean(edit),
        "stdev_token_jaccard": stdev(jaccard),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    args = parser.parse_args()

    run_dirs = sorted(p for p in args.runs_dir.glob("run_*") if (p / "trace.json").exists())
    if len(run_dirs) < 2:
        print(f"need at least 2 saved runs in {args.runs_dir}; found {len(run_dirs)}")
        return 1

    traces = [(p.name, load_trace(p)) for p in run_dirs]

    # Guard: similarity across *different* seeds is a control, not a result.
    seeds = {t["seed"] for _, t in traces}
    if len(seeds) != 1:
        print(f"WARNING: runs have differing seeds {sorted(seeds)}; "
              f"this is a cross-seed control, not a same-seed result")

    pairwise = []
    for (na, ta), (nb, tb) in itertools.combinations(traces, 2):
        result = compare(ta, tb)
        result["pair"] = [na, nb]
        pairwise.append(result)

    def agg(key: str) -> float:
        return mean([p[key] for p in pairwise if key in p])

    summary = {
        "runs": [n for n, _ in traces],
        "seed": sorted(seeds)[0] if len(seeds) == 1 else None,
        "pairs": len(pairwise),
        "mean_structural_identity": agg("structural_identity"),
        "mean_exact_content_identity": agg("exact_content_identity"),
        "mean_token_jaccard": agg("mean_token_jaccard"),
        "min_token_jaccard": min((p["mean_token_jaccard"] for p in pairwise), default=0.0),
        "mean_edit_similarity": agg("mean_edit_similarity"),
        "pairwise": pairwise,
    }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"runs compared : {len(traces)}  ({', '.join(summary['runs'])})")
        print(f"seed          : {summary['seed']}")
        print("")
        print(f"  structural identity (agent+action) : {summary['mean_structural_identity']:.4f}")
        print(f"  exact content identity             : {summary['mean_exact_content_identity']:.4f}")
        print(f"  mean token Jaccard                 : {summary['mean_token_jaccard']:.4f}"
              f"  (min pair {summary['min_token_jaccard']:.4f})")
        print(f"  mean normalised edit similarity    : {summary['mean_edit_similarity']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
