"""CLI executable runner for MOSAIC Experiment 011: Dense vs. MoE Distillation."""

import argparse
from pathlib import Path
import sys

from mosaic.counterfactual.experiment_011_distillation import (
    Experiment011Config,
    Experiment011Runner,
)
from mosaic.utils.logging import get_logger

logger = get_logger("scripts.run_011_dense_vs_moe")


def parse_args():
    parser = argparse.ArgumentParser(
        description="MOSAIC Experiment 011: Unified Neural Model: Dense vs. Sparse MoE Distillation"
    )
    parser.add_argument(
        "--evaluations-path",
        type=Path,
        default=Path("data/processed/experiments/009a_dragon_dry_run/specialist_evaluations.jsonl"),
        help="Path to specialist_evaluations.jsonl from Experiment 009-A.",
    )
    parser.add_argument(
        "--sampled-positions-path",
        type=Path,
        default=Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl"),
        help="Path to sampled_positions.jsonl from Experiment 009-A.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/experiments/011_dense_vs_moe"),
        help="Directory to save experiment outputs.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Number of training epochs per model.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training and validation.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Initial learning rate for AdamW.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic game-disjoint partitioning.",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=None,
        help="Optional maximum positions to process for smoke tests.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training device ('cuda', 'cpu', or 'auto').",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    config = Experiment011Config(
        evaluations_path=args.evaluations_path,
        sampled_positions_path=args.sampled_positions_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        max_positions=args.max_positions,
        device=args.device,
    )

    logger.info("Initializing Experiment 011 Runner...")
    runner = Experiment011Runner(config)
    results = runner.run()

    logger.info("Experiment 011 finished successfully.")
    print(f"\n=======================================================")
    print(f"MOSAIC Experiment 011 Final Verdict: {results['verdict']['decision']}")
    print(f"Rationale: {results['verdict']['rationale']}")
    print(f"Results saved to: {args.output_dir.resolve()}")
    print(f"=======================================================\n")


if __name__ == "__main__":
    main()
