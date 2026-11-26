from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_COLORS = [
    "#e31a1c", "#1f78b4", "#fb9a99", "#41b6c4", "#ff7f00",
    "#33a02c", "#6a3d9a", "#b15928", "#d95f02", "#222222", "#7f7f7f",
]
DEFAULT_MARKERS = ["o", "^", "s", "d", "D", "v", "p", "<", ">", "P", "x"]


def plot_scheduling_efficiency(
    summary: dict[str, Any],
    out_path: Path,
    *,
    stage: str = "all",
    y_min: float = -0.20,
    y_max: float = 0.72,
) -> Path:
    """Render the Scheduling Efficiency Benchmark chart with English assumptions & formula."""
    meta = summary["meta"]
    drs: list[int] = [int(d) for d in meta["target_drs"]]
    stage_data: dict[str, Any] = summary["stages"][stage]
    horizon = meta["follow_up_days"]
    mode = meta["mode"]
    n_users = meta["n_users_evaluated"]
    total_reviews = meta["total_test_reviews"]

    # Sort algorithms by mean_skill descending
    algos = sorted(
        stage_data.keys(),
        key=lambda a: stage_data[a]["scheduling"].get("mean_skill", float("-inf")),
        reverse=True,
    )

    x = np.arange(len(drs))
    fig = plt.figure(figsize=(12.2, 8.8), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[3.15, 1.55], hspace=0.24)
    ax = fig.add_subplot(gs[0])
    ax_txt = fig.add_subplot(gs[1])
    ax_txt.axis("off")

    for idx, algo in enumerate(algos):
        ys = [stage_data[algo]["scheduling"]["by_dr"][str(dr)]["skill"] for dr in drs]
        color = DEFAULT_COLORS[idx % len(DEFAULT_COLORS)]
        marker = DEFAULT_MARKERS[idx % len(DEFAULT_MARKERS)]
        lw = 2.6 if idx == 0 else 2.0
        ax.plot(x, ys, label=algo, color=color, marker=marker, linewidth=lw, markersize=6.0)

    mode_label = "Day-level (No Same-Day)" if mode == "day" else "Second-level (With Same-Day)"
    ax.set_title(
        f"Scheduling Efficiency Benchmark\n"
        f"{mode_label} | {n_users} Users, {total_reviews:,} Test Reviews, ≥{horizon}-Day Follow-up (stage={stage})",
        fontsize=13.0,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Desired Retention (DR = 1 − τ)", fontsize=11.5, fontweight="bold", labelpad=6)
    ax.set_ylabel("Scheduling Skill Score  (Higher is Better; 1.0 = Oracle)", fontsize=11.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{dr}%\n(τ={1 - dr / 100:.2f})" for dr in drs], fontsize=9.5)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, linestyle="--", alpha=0.32)
    ax.legend(loc="upper right", ncol=2, fontsize=8.6, framealpha=0.95, edgecolor="#cccccc")

    explanation = (
        "Assumptions, Reasoning & Formula\n"
        + r"• Core Intuition: Place the next review interval $I_i$ as close as possible to—yet strictly before—the card's latent forgetting time $T_i^*$ (target quantile $\tau = 1 - \mathrm{DR}$)." + "\n"
        + r"• Elementary Quantile Score (Ehm et al., 2016): On a logged review $(\Delta_i, Y_i)$, claiming $\Delta_i \leq I_i$ earns $+\tau$ if $Y_i = 1$ and pays $-(1-\tau)$ if $Y_i = 0$." + "\n"
        + r"• Future-Lapse Monotonicity Upper Bound: Extra successful reviews cannot shorten memory lifespan. If a card later lapses at cumulative time $\Delta_{\mathrm{lapse},i} \leq I_i$," + "\n"
        + r"  then $T_i^* \leq \Delta_{\mathrm{lapse},i} \leq I_i$ is proven—penalizing over-optimistic intervals (e.g., $I_i = +\infty$) with $-(1-\tau)$ instead of $+\tau$." + "\n"
        + rf"• Unbiased Follow-up Horizon: Only reviews occurring $\geq {horizon}$ days before each user's log ends are scored (calendar cutoff, never peeking at future outcomes)." + "\n\n"
        + r"• Formula:   $s_i(I_i, \tau) = \mathbf{1}[\Delta_i \leq I_i]\,\left[-(1-\tau)\,\mathbf{1}[I_i \geq \Delta_{\mathrm{lapse},i}] + \tau\,\mathbf{1}[Y_i = 1 \;\mathrm{and}\; I_i < \Delta_{\mathrm{lapse},i}]\right]$,    "
        + r"$\mathrm{Skill}(\tau) = \left(\sum_i s_i(I_i,\tau)\right) / \left(\sum_i \tau\, Y_i\right)$"
    )
    ax_txt.text(
        0.0, 0.98, explanation,
        transform=ax_txt.transAxes,
        fontsize=8.6,
        va="top", ha="left",
        linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.65", facecolor="#f7f9fc", edgecolor="#cbd5e1", linewidth=1.0),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path
