"""One-command offline reproduction of all DST481 processed artefacts, tables,
figures, and extended/operational/privacy metrics from stored traces.

By default this runs 100% offline with ZERO API calls, using the primary
`deepseek-v4.1-flash` traces (`results/raw/formal_deepseek.jsonl`,
`results/raw/direct_deepseek.jsonl`, `results/raw/ablations_deepseek.jsonl`).

Pass `--run-llm` ONLY if you intentionally want to re-run the live LLM API
calls (requires `OPENCODE_BASE_URL` and `OPENCODE_API_KEY` in the environment
or a local `.env` file).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    subprocess.run(args, check=True, cwd=ROOT, env=env)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce DST481 study artefacts.")
    ap.add_argument(
        "--run-llm",
        action="store_true",
        help="Re-run live LLM inference (requires API credentials).",
    )
    ap.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip regenerating matplotlib PNG figures.",
    )
    args = ap.parse_args()

    # 1. Deterministic data extraction & corpus construction
    run(PY, "pipeline/00_extract_ddi.py")
    run(PY, "pipeline/10_build_corpus.py")
    run(PY, "pipeline/11_build_context_passages.py")
    run(PY, "pipeline/12_build_verifier_set.py")

    # 2. Optional live LLM inference (OFF by default)
    if args.run_llm:
        run(
            PY,
            "-m",
            "pipeline.run_experiment",
            "--profiles",
            "300",
            "--seeds",
            "3",
            "--out",
            "results/raw/formal_deepseek.jsonl",
        )
        run(
            PY,
            "pipeline/24_direct_baseline.py",
            "--n",
            "100",
            "--out",
            "results/raw/direct_deepseek.jsonl",
        )
        run(PY, "pipeline/22_run_verifier.py")

    # 3. Deterministic primary analysis (DeepSeek primary trace + ablations)
    run(
        PY,
        "pipeline/20_analyse.py",
        "--trace",
        "results/raw/formal_deepseek.jsonl",
        "--ablations",
        "results/raw/ablations_deepseek.jsonl",
    )
    run(PY, "pipeline/25_profile_checks.py")
    run(
        PY,
        "pipeline/26_subgroups.py",
        "--trace",
        "results/raw/formal_deepseek.jsonl",
    )
    run(PY, "pipeline/23_privacy.py")

    # 4. Registry merges & CSV table exports
    run(PY, "tools/merge_verifier.py")
    run(PY, "tools/merge_all_registry.py")
    run(PY, "tools/export_tables.py")

    # 5. Figures (optional)
    if not args.skip_figures:
        run(PY, "pipeline/21_figures.py")
        run(PY, "pipeline/28_extra_figures.py")
        run(PY, "pipeline/29_architecture_figure.py")

    # 6. Extended statistical/qualitative (M1-M7) & operational/privacy (M8-M12) metrics
    ops_script = ROOT / "analysis" / "compute_ops_privacy_metrics.py"
    if ops_script.exists():
        run(PY, str(ops_script))

    resp_script = ROOT / "analysis" / "compute_response_metrics.py"
    if resp_script.exists():
        run(PY, str(resp_script), "--root", str(ROOT))

    print("done: all DST481 processed artefacts, tables, and metrics reproduced.")


if __name__ == "__main__":
    main()
