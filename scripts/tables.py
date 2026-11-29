#!/usr/bin/env python3
"""Generate Markdown leaderboard tables and inject them into README.md."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README_PATH = ROOT / "README.md"
MARKERS = {
    "day": ("<!-- RESULTS_TABLE_DAY_START -->", "<!-- RESULTS_TABLE_DAY_END -->"),
    "sec": ("<!-- RESULTS_TABLE_SEC_START -->", "<!-- RESULTS_TABLE_SEC_END -->"),
}
MAX_ALGO_NAME_LEN = 26


def truncate_algo_name(name: str, max_len: int = MAX_ALGO_NAME_LEN) -> str:
    """Symmetrically truncate long algorithm names to <prefix>..<suffix>."""
    if len(name) <= max_len:
        return name
    if max_len <= 2:
        return name[:max_len]
    prefix_len = (max_len - 2) // 2
    suffix_len = max_len - 2 - prefix_len
    return f"{name[:prefix_len]}..{name[-suffix_len:]}"


def format_leaderboard_markdown(
    summary: dict[str, Any],
    *,
    stage: str = "all",
    max_name_len: int = MAX_ALGO_NAME_LEN,
) -> str:
    """Format a GitHub-Flavored Markdown leaderboard table from an evaluation summary."""
    meta = summary["meta"]
    stage_data: dict[str, Any] = summary["stages"][stage]
    if not stage_data:
        return "*No results available.*"

    def _finite(vals: list[float]) -> list[float]:
        return [v for v in vals if math.isfinite(v)]

    algos = sorted(
        stage_data.keys(),
        key=lambda a: (
            not math.isfinite(stage_data[a]["log_loss"]["mean"]),
            stage_data[a]["log_loss"]["mean"],
        ),
    )

    best_s90 = max(_finite([stage_data[a]["scheduling"]["90"]["skill"] for a in algos]), default=float("nan"))
    best_s80 = max(_finite([stage_data[a]["scheduling"]["80"]["skill"] for a in algos]), default=float("nan"))
    best_ll = min(_finite([stage_data[a]["log_loss"]["mean"] for a in algos]), default=float("nan"))
    best_auc = max(_finite([stage_data[a]["auc"]["mean"] for a in algos]), default=float("nan"))

    def fmt_ci(val: float, lo: float, hi: float, *, best: bool, signed: bool = False) -> str:
        if not math.isfinite(val):
            return "—"
        half = (hi - lo) / 2.0
        text = f"{val:+.4f} ± {half:.4f}" if signed else f"{val:.4f} ± {half:.4f}"
        return f"**{text}**" if best else text

    split = meta.get("split", "eval")
    n_users = meta["n_users_evaluated"]
    total_reviews = meta["total_test_reviews"]
    propensity = meta["propensity"]
    caption = (
        f"*{split} split ({n_users} users, {total_reviews:,} evaluated reviews, "
        f"propensity=`{propensity}`, stage=`{stage}`). Sorted by LogLoss ↓.*\n"
    )

    lines = [
        caption,
        "| Algorithm | Scheduling@90% ↑ | Scheduling@80% ↑ | LogLoss ↓ | AUC ↑ | Users |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for algo in algos:
        d = stage_data[algo]
        dr90 = d["scheduling"]["90"]
        dr80 = d["scheduling"]["80"]
        ll = d["log_loss"]
        auc = d["auc"]

        s90_str = fmt_ci(
            dr90["skill"],
            dr90["ci_low"],
            dr90["ci_high"],
            best=abs(dr90["skill"] - best_s90) < 1e-12,
            signed=True,
        )
        s80_str = fmt_ci(
            dr80["skill"],
            dr80["ci_low"],
            dr80["ci_high"],
            best=abs(dr80["skill"] - best_s80) < 1e-12,
            signed=True,
        )
        ll_str = fmt_ci(
            ll["mean"], ll["ci_low"], ll["ci_high"], best=abs(ll["mean"] - best_ll) < 1e-12
        )
        auc_str = fmt_ci(
            auc["mean"], auc["ci_low"], auc["ci_high"], best=abs(auc["mean"] - best_auc) < 1e-12
        )
        n_users_algo = max(
            [
                int(ll.get("n", 0)),
                int(auc.get("n", 0)),
                *(int(v.get("n", 0)) for v in d["scheduling"].values()),
            ],
            default=0,
        )
        display_algo = truncate_algo_name(algo, max_name_len)
        lines.append(
            f"| `{display_algo}` | {s90_str} | {s80_str} | {ll_str} | {auc_str} | {n_users_algo} |"
        )
    return "\n".join(lines)


def _replace_section(text: str, start_marker: str, end_marker: str, body: str) -> str:
    pattern = re.compile(
        rf"({re.escape(start_marker)}\n).*?(\n{re.escape(end_marker)})",
        flags=re.DOTALL,
    )
    updated, count = pattern.subn(lambda m: f"{m.group(1)}{body}{m.group(2)}", text, count=1)
    if count != 1:
        raise ValueError(f"Markers {start_marker!r} .. {end_marker!r} not found in {README_PATH}")
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description="Inject benchmark tables into README.md")
    parser.add_argument("--dev", action="store_true", help="Use dev split instead of eval split")
    parser.add_argument("--propensity", required=True, help="Propensity run name (e.g. mdn, resmlp_hist)")
    parser.add_argument("--stage", default="all", help="Lifecycle stage (all, early, mid, late)")
    parser.add_argument("--readme", type=Path, default=README_PATH)
    args = parser.parse_args()

    split = "dev" if args.dev else "eval"
    readme = args.readme.read_text(encoding="utf-8")
    updated_modes: list[str] = []

    for mode, (start_m, end_m) in MARKERS.items():
        summary_path = ROOT / "artifacts" / "results" / mode / split / f"summary_{args.propensity}.json"
        if not summary_path.exists():
            print(f"[skip] Missing {summary_path}")
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        table_md = format_leaderboard_markdown(summary, stage=args.stage)
        readme = _replace_section(readme, start_m, end_m, table_md)
        updated_modes.append(mode)

    if not updated_modes:
        raise FileNotFoundError(f"No summary JSON found for split={split!r}, propensity={args.propensity!r}")

    args.readme.write_text(readme, encoding="utf-8")
    print(f"Updated {args.readme} with {split} tables for modes: {', '.join(updated_modes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
