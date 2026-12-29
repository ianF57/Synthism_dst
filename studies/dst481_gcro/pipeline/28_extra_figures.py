"""Extra figures: verifier confusion matrix and k-anonymity ladder."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#E69F00", "#009E73", "#666666"


def verifier_figure() -> None:
    path = ROOT / "results" / "processed" / "verifier_metrics.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())
    m = d["llm"]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=300)
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted supported", "Predicted unsupported"], fontsize=8)
    ax.set_yticklabels(["Actually supported", "Actually unsupported"], fontsize=8)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("LLM verifier confusion matrix", fontsize=10, fontweight="bold")

    ax = axes[1]
    names = ["LLM", "Flag all", "Flag none", "Random", "Lexical"]
    vals = [d["llm"]["f1"], d["flag_all"]["f1"], d["flag_none"]["f1"],
            d["random"]["f1"], d["lexical"]["f1"]]
    ax.bar(names, vals, color=[BLUE, GREY, GREY, GREY, ORANGE])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (unsupported class)", fontsize=8)
    ax.set_title("Verifier F1 against baselines", fontsize=10, fontweight="bold")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "fig_verifier.png", bbox_inches="tight")
    plt.close(fig)


def privacy_figure() -> None:
    path = ROOT / "results" / "processed" / "privacy.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())
    ladder = d.get("k_suppression_ladder", {})
    labels = list(ladder)
    mins = [ladder[k]["min_k"] for k in labels]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=300)
    ax.bar(labels, mins, color=BLUE)
    ax.axhline(5, color=ORANGE, ls="--", lw=1.4, label="k = 5 threshold")
    ax.set_ylabel("Minimum equivalence-class size", fontsize=9)
    ax.set_title("k-anonymity under progressive generalisation", fontsize=11, fontweight="bold")
    ax.set_xticklabels([l.replace("_", " ") for l in labels], rotation=20, ha="right", fontsize=8)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "fig_privacy.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    verifier_figure()
    privacy_figure()
    print("extra figures written")
