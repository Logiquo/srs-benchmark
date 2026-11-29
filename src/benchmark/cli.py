from __future__ import annotations

import argparse
import json
from pathlib import Path

from algorithm.registry import list_schedulers
from benchmark.config import load_config
from benchmark.data import UserDataPreprocessor
from benchmark.evaluate import evaluate_predictions
from benchmark.infer import run_inference
from propensity.registry import list_propensities


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="srs-bench", description="Scheduling Efficiency SRS Benchmark")
    parser.add_argument("--config", default="configs/benchmark.toml", help="Path to benchmark TOML config")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List registered schedulers and propensity models")

    p_prep = sub.add_parser("prepare", help="Clean, join, sort, and cache raw users into processed/<id>.parquet")
    p_prep.add_argument("--workers", type=int, default=None)
    p_prep.add_argument("--overwrite", action="store_true")
    p_prep.add_argument("--split", default=None, help="Optional split name to prepare only a subset of users")

    p_inf = sub.add_parser("infer", help="Run prequential inference and cache prediction parquets")
    p_inf.add_argument("--algo", required=True, help="Registered scheduler name")
    p_inf.add_argument("--split", default="dev", help="User split name (e.g. dev, eval)")
    p_inf.add_argument("--mode", choices=["day", "sec"], default="day")
    p_inf.add_argument("--workers", type=int, default=None)
    p_inf.add_argument("--overwrite", action="store_true")

    p_ev = sub.add_parser("eval", help="Evaluate cached predictions across metrics and stages")
    p_ev.add_argument("--split", default="dev")
    p_ev.add_argument("--mode", choices=["day", "sec"], default="day")
    p_ev.add_argument("--horizon", type=int, default=None, help="Follow-up calendar horizon in days (0 = full log)")
    p_ev.add_argument("--algos", nargs="*", default=None, help="Subset of algorithms to evaluate")
    p_ev.add_argument("--propensity", default=None, help="Propensity run name for IPS-EQS (e.g. resmlp_hist)")
    p_ev.add_argument("--clip-max", type=float, default=20.0, help="IPS weight clipping threshold M")
    p_ev.add_argument("--predictions-dir", default=None, help="Optional override directory for cached predictions")
    p_ev.add_argument("--workers", type=int, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "list":
        algos = list_schedulers()
        props = list_propensities()
        print("Registered schedulers:", ", ".join(algos) if algos else "(none)")
        print("Registered propensity models:", ", ".join(props) if props else "(none)")
        return 0

    if args.command == "prepare":
        prep = UserDataPreprocessor(raw_dir=cfg.data_dir, processed_dir=cfg.processed_dir)
        uids = cfg.load_user_ids(args.split) if args.split else None
        stats = prep.process_all(
            user_ids=uids,
            workers=args.workers if args.workers is not None else cfg.workers,
            overwrite=args.overwrite,
        )
        print(json.dumps(stats, indent=2))
        return 0

    if args.command == "infer":
        stats = run_inference(
            cfg,
            algo_name=args.algo,
            split=args.split,
            mode=args.mode,
            workers=args.workers,
            overwrite=args.overwrite or None,
        )
        print(json.dumps(stats, indent=2))
        return 0

    if args.command == "eval":
        summary = evaluate_predictions(
            cfg,
            split=args.split,
            mode=args.mode,
            algos=args.algos,
            follow_up_days=args.horizon,
            propensity=args.propensity,
            clip_max=args.clip_max,
            predictions_dir=Path(args.predictions_dir) if args.predictions_dir else None,
            workers=args.workers,
        )
        print(json.dumps(summary["meta"], indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
