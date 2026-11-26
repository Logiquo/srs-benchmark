from __future__ import annotations

from typing import Any


def format_leaderboard_markdown(summary: dict[str, Any], *, stage: str = "all") -> str:
    """Format a GitHub-Flavored Markdown leaderboard table from an evaluation summary."""
    meta = summary["meta"]
    primary_dr = str(meta["primary_dr"])
    stage_data = summary["stages"][stage]

    algos = sorted(
        stage_data.keys(),
        key=lambda a: stage_data[a]["scheduling"]["by_dr"][primary_dr]["skill"],
        reverse=True,
    )

    lines = [
        f"| Algorithm | Skill@{primary_dr}% ↑ | Mean Skill ↑ | LogLoss ↓ | AUC ↑ | Users |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for algo in algos:
        d = stage_data[algo]
        sched = d["scheduling"]
        dr_d = sched["by_dr"][primary_dr]
        ll = d["log_loss"]["mean"]
        auc = d["auc"]["mean"]
        lines.append(
            f"| {algo} "
            f"| {dr_d['skill']:.4f} "
            f"| {sched['mean_skill']:.4f} "
            f"| {ll:.4f} "
            f"| {auc:.4f} "
            f"| {d['log_loss']['n']} |"
        )
    return "\n".join(lines)
