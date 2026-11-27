"""Creazione del grafico comparativo delle strategie."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_profit_comparison(hourly_averages: dict, destination: Path) -> Path:
    """Salva il grafico dei valori medi per ora, mantenendo palette e stile correnti."""
    fig, ax = plt.subplots(figsize=(12, 6.8), constrained_layout=True)
    for name, values in hourly_averages.items():
        ax.plot(
            range(24), values,
            linestyle="-", linewidth=2.8,
            label=name, zorder=3, solid_capstyle="round",
        )
    ax.set_title(
        "Net ancillary-service profit",
        loc="left", pad=18, fontsize=16, fontweight="bold",
    )
    ax.text(
        0, 1.015, "SSD vs baseline profiles",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=10, alpha=0.72,
    )
    ax.set_xlabel("Hour of day (UTC)", labelpad=10, fontsize=11)
    ax.set_ylabel("Estimated net value (USD/h)", labelpad=10, fontsize=11)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(0, 23)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="-", linewidth=0.7, alpha=0.20)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_alpha(0.25)
    ax.tick_params(axis="both", which="major", length=0, pad=8, labelsize=10)
    ax.legend(
        frameon=False, ncol=3, loc="upper center",
        bbox_to_anchor=(0.5, -0.13), columnspacing=2.2,
        handlelength=3.0, fontsize=10,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return destination
