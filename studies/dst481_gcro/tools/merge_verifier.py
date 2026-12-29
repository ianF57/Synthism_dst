"""Merge verifier metrics into the registry and decide P5."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "results" / "registry.json"
VER = ROOT / "results" / "processed" / "verifier_metrics.json"


def main() -> None:
    reg = json.loads(REG.read_text())
    ver = json.loads(VER.read_text())
    llm = ver["llm"]
    baselines = [ver["flag_all"], ver["flag_none"], ver["random"], ver["lexical"]]
    best_f1 = max(b["f1"] for b in baselines)
    reg["p5_overall"] = (
        "SUPPORTED"
        if llm["f1"] > best_f1 and llm["fpr"] < ver["flag_all"]["fpr"]
        else "MIXED"
    )
    reg["p5_best_baseline_f1"] = best_f1
    reg["p5_llm_f1"] = llm["f1"]
    REG.write_text(json.dumps(reg, indent=2, ensure_ascii=False))
    print(f"P5: {reg['p5_overall']} (LLM F1 {llm['f1']:.3f} vs best baseline {best_f1:.3f})")


if __name__ == "__main__":
    main()
