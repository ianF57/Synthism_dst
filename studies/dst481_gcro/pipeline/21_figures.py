"""Generate the dissertation figures from the processed results."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "results" / "processed"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-safe palette.
BLUE, ORANGE, GREEN, RED = "#0072B2", "#E69F00", "#009E73", "#D55E00"
GREY = "#666666"

SHORT = {
    "D1_life_satisfaction": "Life satisfaction",
    "D2_trust_national_government": "Trust in national government",
    "D3_basic_services_water": "Water-service satisfaction",
    "D4_household_financial_situation": "Money available",
}


def load_csv(name: str) -> list[dict]:
    path = PROC / name
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def dom_order() -> list[str]:
    return list(SHORT)


def fig_alignment(dist: list[dict], domains_meta: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=300)
    for ax, domain in zip(axes.ravel(), dom_order()):
        cats = [c["label"] for c in domains_meta[domain]["categories"]]
        p = [c["p"] for c in domains_meta[domain]["categories"]]
        q = {}
        for condition in ("C0", "C1"):
            rows = [r for r in dist if r["domain"] == domain and r["seed"] == "pooled" and r["condition"] == condition]
            q[condition] = [float(next((r["p"] for r in rows if r["category"] == c), 0.0)) for c in cats]
        ax.set_title(SHORT[domain], fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(max(p), max(q["C0"]), max(q["C1"]), 1/len(cats)) * 1.25 + 0.05)
        x = np.arange(len(cats))
        uniform = np.full(len(cats), 1 / len(cats))
        ax.bar(x - 0.27, p, width=0.18, color=GREY, alpha=0.7, label="Survey P")
        ax.bar(x - 0.09, q["C0"], width=0.18, color=BLUE, label="C0 demographic-only")
        ax.bar(x + 0.09, q["C1"], width=0.18, color=ORANGE, label="C1 local-context")
        ax.bar(x + 0.27, uniform, width=0.18, color=GREEN, alpha=0.8, label="Uniform")
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("Neither satisfied nor dissatisfied", "Neither")
                            .replace("Neither trust nor distrust", "Neither")
                            .replace("Very dissatisfied", "Very dissat.")
                            .replace("Very satisfied", "Very sat.")
                            .replace("Strongly distrust", "Strong distrust")
                            .replace("Strongly trust", "Strong trust")
                            for c in cats], fontsize=7, rotation=20, ha="right")
        ax.set_ylabel("Proportion", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", alpha=0.2)
        if domain == "D1_life_satisfaction":
            ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Survey benchmark and simulated distributions", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95], pad=1.5)
    fig.savefig(FIG / "fig_alignment.png", bbox_inches="tight")
    plt.close(fig)


def fig_delta(deltas: list[dict]) -> None:
    if not deltas:
        return
    decisions = {r["domain"]: r for r in load_csv("decision_table.csv")}
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)
    domains = dom_order()
    for i, domain in enumerate(domains):
        rows = [r for r in deltas if r["domain"] == domain]
        ys = [float(r["delta_js"]) for r in rows]
        xs = np.linspace(i - 0.16, i + 0.16, len(rows)) if len(rows) > 1 else [i]
        ax.scatter(xs, ys, s=30, color=BLUE, alpha=0.8, zorder=3, label="per-seed Δ" if i == 0 else None)
        d = decisions.get(domain, {})
        med = float(d.get("median_delta_js", np.median(ys)))
        lo = float(d.get("paired_ci_lo", min(ys)))
        hi = float(d.get("paired_ci_hi", max(ys)))
        ax.errorbar(i, med, yerr=[[med - lo], [hi - med]], fmt="D", color=ORANGE,
                    capsize=6, ms=8, lw=1.8, zorder=4, label="median and 95% paired CI" if i == 0 else None)
        ax.vlines(i, min(ys), max(ys), color=GREY, lw=0.8, alpha=0.5, zorder=2)
    ax.axhline(0, color=GREY, lw=1, ls="--")
    ax.set_xticks(range(len(domains)))
    ax.set_xticklabels([SHORT[d] for d in domains], fontsize=9)
    ax.set_ylabel("ΔJS = JS(C0) − JS(C1)", fontsize=9)
    ax.set_title("Paired change in distance to the survey benchmark", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7, frameon=False, loc="best")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_delta_js.png", bbox_inches="tight")
    plt.close(fig)


def fig_entropy(decisions: list[dict]) -> None:
    if not decisions:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=300)
    x = np.arange(len(decisions))
    c0 = [float(r["er_c0"]) for r in decisions]
    c1 = [float(r["er_c1"]) for r in decisions]
    ax.bar(x - 0.18, c0, width=0.34, color=BLUE, label="C0 demographic-only")
    ax.bar(x + 0.18, c1, width=0.34, color=ORANGE, label="C1 local-context")
    ax.axhline(1.0, color=GREEN, lw=1.4, ls="--", label="Perfect diversity (ER = 1)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[r["domain"]] for r in decisions], fontsize=9)
    ax.set_ylabel("Entropy ratio H(Q)/H(P)", fontsize=9)
    ax.set_title("Diversity fidelity relative to the survey benchmark", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_entropy_ratio.png", bbox_inches="tight")
    plt.close(fig)


def fig_framework() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
    boxes = [
        (0.3, 3.4, 2.4, 1.2, "Public evidence\nQoL 7 DDI marginals\n14 GCRO Data Briefs"),
        (3.0, 3.4, 2.1, 1.2, "Population builder\n300 profiles × 3 seeds\nmarginal sampling"),
        (5.4, 3.4, 2.2, 1.2, "Local context\n12 curated passages\nmunicipality priority"),
        (7.9, 3.4, 2.8, 1.2, "Simulation\nC0 vs C1\nbounded JSON task"),
        (5.4, 1.3, 2.2, 1.2, "Verifier\nSet A / Set B"),
        (7.9, 1.3, 2.8, 1.2, "Evaluation\nJS, KL, TV, EMD, ER\nbootstrap, registry"),
    ]
    for x, y, w, h, text in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor="#F2F2F2", edgecolor="#333333", lw=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)
    arrows = [
        (2.7, 4.0, 3.0, 4.0), (5.1, 4.0, 5.4, 4.0), (7.6, 4.0, 7.9, 4.0),
        (9.3, 3.4, 9.3, 2.5), (7.6, 1.9, 7.9, 1.9),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.4, color="#333333"))
    ax.text(0.3, 0.55, "Governance and privacy controls operate across every layer: licence register, variable minimisation, no raw records, leakage scan, egress log.",
            fontsize=8.5, style="italic")
    fig.tight_layout()
    fig.savefig(FIG / "fig_framework.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    domains_meta = json.loads((ROOT / "data" / "derived" / "domains.json").read_text())
    metrics = load_csv("domain_metrics.csv")
    dist = load_csv("distributions.csv")
    deltas = load_csv("paired_deltas.csv")
    decisions = load_csv("decision_table.csv")
    fig_alignment(dist, domains_meta)
    fig_delta(deltas)
    fig_entropy(decisions)
    fig_framework()
    print("figures written")


if __name__ == "__main__":
    main()
