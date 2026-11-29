from __future__ import annotations

import argparse
import json
from pathlib import Path

from propensity.config import _load_split_ids, _resolve_path, load_propensity_config
from propensity.ensemble import run_ensemble
from propensity.registry import list_propensities
from propensity.runner import run_check, run_infer, run_train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="srs-propensity",
        description="Unified config-driven propensity model CLI (train / infer / check / ensemble)",
    )
    parser.add_argument("--list", action="store_true", help="List registered propensity models")
    sub = parser.add_subparsers(dest="command")

    p_train = sub.add_parser("train", help="Train a propensity model from a committed TOML config")
    p_train.add_argument("--config", type=Path, required=True, help="Path to propensity TOML config")

    p_infer = sub.add_parser("infer", help="Cache per-user propensity log-densities for a split")
    p_infer.add_argument("--config", type=Path, required=True, help="Path to propensity TOML config")
    p_infer.add_argument("--mode", choices=["day", "sec"], default="day")
    p_infer.add_argument("--split", default="eval", help="Split name ('eval', 'val', or configs/splits/<split>.txt)")
    p_infer.add_argument("--overwrite", action="store_true")

    p_check = sub.add_parser("check", help="Run the 6 anti-cheating and calibration sanity gates")
    p_check.add_argument("--config", type=Path, required=True, help="Path to propensity TOML config")
    p_check.add_argument("--mode", choices=["day", "sec"], default="day")
    p_check.add_argument("--compare", default=None, help="Optional second run_name for Gate 6 agreement")

    p_ens = sub.add_parser(
        "ensemble",
        help="Fit linear-mixture stacking weights on val split and materialize cached ensemble parquets",
    )
    p_ens.add_argument("--members", nargs="+", required=True, help="Base propensity run names (>= 2)")
    p_ens.add_argument("--mode", choices=["day", "sec"], default="day")
    p_ens.add_argument("--run-name", default="ensemble_stack", help="Output ensemble run name")
    p_ens.add_argument("--propensity-dir", type=Path, default=Path("artifacts/propensity"))
    p_ens.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory (defaults to propensity-dir)",
    )
    p_ens.add_argument("--val-split", default="val", help="Cached validation split name for fitting stacking weights")
    p_ens.add_argument("--splits", nargs="+", default=["eval"], help="Target splits to materialize")
    p_ens.add_argument("--min-weight", type=float, default=0.0, help="Optional defensive floor eps in [0, 1/K]")
    p_ens.add_argument("--uniform", action="store_true", help="Use uniform 1/K weights instead of val-NLL stacking")
    p_ens.add_argument("--overwrite", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        for name in list_propensities():
            print(name)
        return 0

    if not args.command:
        parser.error("A subcommand (train, infer, check, ensemble) is required unless --list is set.")

    if args.command == "ensemble":
        meta = run_ensemble(
            members=args.members,
            mode=args.mode,
            run_name=args.run_name,
            propensity_dir=args.propensity_dir,
            out_dir=args.out_dir,
            val_split=args.val_split,
            splits=args.splits,
            min_weight=args.min_weight,
            uniform=args.uniform,
            overwrite=args.overwrite,
        )
        print(json.dumps(meta, indent=2))
        return 0

    cfg = load_propensity_config(args.config)

    if args.command == "train":
        weights = run_train(cfg)
        print(f"Saved trained propensity weights to {weights}")
        return 0

    if args.command == "infer":
        user_ids: tuple[int, ...] | None = None
        if args.split == "val":
            user_ids = cfg.val_user_ids
        elif args.split != "eval":
            split_file = _resolve_path(Path("configs/splits") / f"{args.split}.txt")
            if split_file.exists():
                user_ids = _load_split_ids(split_file)
        stats = run_infer(cfg, mode=args.mode, split_name=args.split, user_ids=user_ids, overwrite=args.overwrite)
        print(json.dumps(stats, indent=2))
        return 0

    if args.command == "check":
        report = run_check(cfg, mode=args.mode, compare_run=args.compare)
        print(json.dumps(report, indent=2))
        return 0 if report["all_passed"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
