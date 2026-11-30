from __future__ import annotations

import argparse
from pathlib import Path

from training.config import load_training_config
from training.registry import list_trainers
from training.runner import run_training


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified SRS model training CLI (config-driven LitData + Lightning)"
    )
    parser.add_argument("--list", action="store_true", help="List available trainable algorithm variants")
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to TOML training config specifying algo, splits, and hyperparams",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming from checkpoints/last.ckpt",
    )
    args = parser.parse_args(argv)

    if args.list:
        for name in list_trainers():
            print(name)
        return 0

    if not args.config:
        parser.error("--config is required unless --list is set.")

    cfg = load_training_config(args.config)
    weights = run_training(cfg, resume=not args.no_resume)
    print(f"Saved trained weights to {weights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
