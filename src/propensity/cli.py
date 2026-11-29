from __future__ import annotations

import argparse
import json
from pathlib import Path

from propensity.config import load_propensity_config
from propensity.registry import list_propensities
from propensity.runner import run_check, run_infer, run_train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="srs-propensity",
        description="Unified config-driven propensity model CLI (train / infer / check)",
    )
    parser.add_argument("--list", action="store_true", help="List registered propensity models")
    sub = parser.add_subparsers(dest="command")

    p_train = sub.add_parser("train", help="Train a propensity model from a committed TOML config")
    p_train.add_argument("--config", type=Path, required=True, help="Path to propensity TOML config")

    p_infer = sub.add_parser("infer", help="Cache per-user propensity log-densities for eval split")
    p_infer.add_argument("--config", type=Path, required=True, help="Path to propensity TOML config")
    p_infer.add_argument("--mode", choices=["day", "sec"], default="day")
    p_infer.add_argument("--split", default="eval", help="Split name label for cache path")
    p_infer.add_argument("--overwrite", action="store_true")

    p_check = sub.add_parser("check", help="Run the 6 anti-cheating and calibration sanity gates")
    p_check.add_argument("--config", type=Path, required=True, help="Path to propensity TOML config")
    p_check.add_argument("--mode", choices=["day", "sec"], default="day")
    p_check.add_argument("--compare", default=None, help="Optional second run_name for Gate 6 agreement")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        for name in list_propensities():
            print(name)
        return 0

    if not args.command:
        parser.error("A subcommand (train, infer, check) is required unless --list is set.")

    cfg = load_propensity_config(args.config)

    if args.command == "train":
        weights = run_train(cfg)
        print(f"Saved trained propensity weights to {weights}")
        return 0

    if args.command == "infer":
        stats = run_infer(cfg, mode=args.mode, split_name=args.split, overwrite=args.overwrite)
        print(json.dumps(stats, indent=2))
        return 0

    if args.command == "check":
        report = run_check(cfg, mode=args.mode, compare_run=args.compare)
        print(json.dumps(report, indent=2))
        return 0 if report["all_passed"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
