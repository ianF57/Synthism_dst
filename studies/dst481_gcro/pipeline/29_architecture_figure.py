"""Six-layer architecture figure (Figure 2)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "fig_architecture.png"


def main() -> None:
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    layers = [
        ("1. Data governance", "DDI metadata, licence register,\nvariable minimisation, egress rule"),
        ("2. Population builder", "300 profiles × 3 seeds,\nmarginal sampling, profile hash"),
        ("3. Local context", "12 provenance-labelled passages,\ndomain filter, municipality priority"),
        ("4. Simulation", "C0 vs C1, bounded JSON task,\ndeepseek-v4.1-flash, T=0.7"),
        ("5. Verification", "Set A: 200 labelled claims,\nSet B: blind human export"),
        ("6. Evaluation", "JS, KL, TV, EMD, entropy,\nbootstrap, registry, figures"),
    ]
    y = 5.55
    for i, (title, body) in enumerate(layers):
        rect = plt.Rectangle((0.7, y - 0.62), 6.2, 0.62, facecolor="#F2F2F2", edgecolor="#333333", lw=1.1)
        ax.add_patch(rect)
        ax.text(0.9, y - 0.23, title, fontsize=10, fontweight="bold", va="center")
        ax.text(3.2, y - 0.23, body, fontsize=8.5, va="center")
        if i < len(layers) - 1:
            ax.annotate("", xy=(3.8, y - 0.68), xytext=(3.8, y - 0.78),
                        arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"))
        y -= 0.92

    # Governance side bar.
    rect = plt.Rectangle((7.2, 0.7), 2.3, 5.4, facecolor="#E8F1F8", edgecolor="#0072B2", lw=1.2)
    ax.add_patch(rect)
    ax.text(8.35, 5.55, "Governance\nand privacy", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0072B2")
    ax.text(8.35, 3.2,
            "Licence and provenance\n\nNo raw records in prompts\n\nIdentifier scan\n\nTarget-wording scan\n\nk-anonymity ladder\n\nPOPIA control matrix\n\nEgress log",
            ha="center", va="center", fontsize=7.6)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
