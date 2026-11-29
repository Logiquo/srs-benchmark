#!/usr/bin/env python3
"""Render Scheduling Efficiency charts into resources/ for README.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESOURCES_DIR = ROOT / "resources"

DEFAULT_COLORS = [
    "#e31a1c", "#1f78b4", "#33a02c", "#ff7f00", "#6a3d9a",
    "#b15928", "#41b6c4", "#fb9a99", "#d95f02", "#222222",
    "#7f7f7f", "#a6cee3", "#b2df8a", "#cab2d6", "#fdbf6f",
]
DEFAULT_MARKERS = ["o", "^", "s", "d", "D", "v", "p", "<", ">", "P", "x"]


def plot_scheduling_efficiency(
    summary: dict[str, Any],
    out_path: Path,
    *,
    stage: str = "all",
    y_min: float = -0.05,
    y_max: float | None = None,
    max_algos: int = 12,
) -> Path:
    """Render a tall, high-clarity Scheduling Efficiency Benchmark chart."""
    meta = summary["meta"]
    drs: list[int] = [int(d) for d in meta["target_drs"]]
    stage_data: dict[str, Any] = summary["stages"][stage]
    propensity = meta["propensity"]
    mode = meta["mode"]
    split = meta.get("split", "eval")
    n_users = meta["n_users_evaluated"]
    total_reviews = meta["total_test_reviews"]

    primary_dr = str(meta["primary_dr"])
    algos = [
        a
        for a in stage_data
        if any(
            np.isfinite(stage_data[a]["scheduling"][str(dr)]["skill"])
            for dr in drs
        )
    ]
    algos.sort(
        key=lambda a: stage_data[a]["scheduling"][primary_dr]["skill"],
        reverse=True,
    )
    if max_algos > 0:
        algos = algos[:max_algos]

    all_ys: list[float] = []
    x = np.arange(len(drs))
    fig, ax = plt.subplots(figsize=(11.5, 8.5), dpi=180, facecolor="white")

    for idx, algo in enumerate(algos):
        ys = [stage_data[algo]["scheduling"][str(dr)]["skill"] for dr in drs]
        all_ys.extend(ys)
        color = DEFAULT_COLORS[idx % len(DEFAULT_COLORS)]
        marker = DEFAULT_MARKERS[idx % len(DEFAULT_MARKERS)]
        lw = 2.7 if idx == 0 else 2.0
        ax.plot(x, ys, label=algo, color=color, marker=marker, linewidth=lw, markersize=6.2)

    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1.1, label="baseline (0.0)")
    mode_label = "Day-level (No Same-Day)" if mode == "day" else "Second-level (With Same-Day)"
    ax.set_title(
        f"Scheduling Efficiency Benchmark ({split})\n"
        f"{mode_label} | {n_users} Users, {total_reviews:,} Test Reviews, "
        f"propensity={propensity} (stage={stage})",
        fontsize=13.0,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Desired Retention (DR = 1 − τ)", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Scheduling Skill Score  (Higher is Better; 1.0 = Oracle)", fontsize=11.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{dr}%\n(τ={1 - dr / 100:.2f})" for dr in drs], fontsize=9.8)
    top = y_max if y_max is not None else max(0.38, max(all_ys, default=0.35) + 0.04)
    ax.set_ylim(y_min, top)
    ax.grid(True, linestyle="--", alpha=0.32)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        fontsize=9.0,
        framealpha=0.95,
        edgecolor="#cccccc",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate day & sec charts into resources/")
    parser.add_argument("--dev", action="store_true", help="Use dev split instead of eval split")
    parser.add_argument("--propensity", required=True, help="Propensity run name (e.g. mdn, resmlp_hist)")
    parser.add_argument("--stage", default="all", help="Lifecycle stage (all, early, mid, late)")
    parser.add_argument("--max-algos", type=int, default=12, help="Top-K models to plot (0 = all)")
    parser.add_argument("--y-min", type=float, default=-0.05, help="Lower y-axis limit")
    parser.add_argument("--out-dir", type=Path, default=RESOURCES_DIR)
    args = parser.parse_args()

    split = "dev" if args.dev else "eval"
    generated: list[Path] = []
    for mode in ("day", "sec"):
        summary_path = ROOT / "artifacts" / "results" / mode / split / f"summary_{args.propensity}.json"
        if not summary_path.exists():
            print(f"[skip] Missing {summary_path}")
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        out = args.out_dir / f"scheduling_efficiency_{mode}.png"
        plot_scheduling_efficiency(
            summary, out, stage=args.stage, y_min=args.y_min, max_algos=args.max_algos
        )
        generated.append(out)
        print(f"Saved {out}")

    if not generated:
        raise FileNotFoundError(f"No summary JSON found for split={split!r}, propensity={args.propensity!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
