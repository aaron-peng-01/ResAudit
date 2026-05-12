#!/usr/bin/env python3
"""ResAudit entry point — run experiments from command line."""

import argparse
import warnings
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
from src.training.run_single import single_run

warnings.filterwarnings("ignore", message=".*scatter.*")
warnings.filterwarnings("ignore", message=".*Only one class.*")


def main():
    parser = argparse.ArgumentParser(description="ResAudit: Resource-Aware Smart Contract Vulnerability Detection")
    parser.add_argument("--model", choices=["resaudit", "gin_baseline"], default="resaudit")
    parser.add_argument("--ablation", choices=["full", "no_plugin", "no_dual"], default="full")
    parser.add_argument("--mode", choices=["single", "kfold"], default="single")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=95)

    args = parser.parse_args()

    print(f"ResAudit — Starting {args.mode} run")
    print(f"  Model: {args.model}, Ablation: {args.ablation}, Seed: {args.seed}")
    print(f"  Epochs: {args.epochs}, Batch: {args.batch_size}, LR: {args.lr}\n")

    if args.mode == "single":
        single_run(
            model_name=args.model,
            ablation=args.ablation,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            dropout=args.dropout,
            seed=args.seed,
            lr=args.lr,
        )


if __name__ == "__main__":
    main()
