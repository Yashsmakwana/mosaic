"""CLI executable runner for MOSAIC Experiment 012: Compositional Generalization."""

import argparse
from pathlib import Path
import sys

from mosaic.compositional.experiment_012_runner import (
    Experiment012Config,
    Experiment012Runner,
)
from mosaic.utils.logging import get_logger

logger = get_logger("scripts.run_012_compositional")


def parse_args():
    parser = argparse.ArgumentParser(
        description="MOSAIC Experiment 012: Compositional Generalization & Novel Pattern Discovery"
    )
    parser.add_argument(
        "--exp011-dir",
        type=Path,
        default=Path("data/processed/experiments/011_dense_vs_moe"),
        help="Path to completed Experiment 011 artifacts directory.",
    )
    parser.add_argument(
        "--curated-positions-path",
        type=Path,
        default=Path("data/processed/experiments/008_multi_source_curation/multi_source_curated_positions.jsonl"),
        help="Path to Experiment 008 multi-source curated positions.",
    )
    parser.add_argument(
        "--evaluations-path",
        type=Path,
        default=Path("data/processed/experiments/009a_dragon_dry_run/specialist_evaluations.jsonl"),
        help="Path to specialist_evaluations.jsonl.",
    )
    parser.add_argument(
        "--sampled-positions-path",
        type=Path,
        default=Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl"),
        help="Path to sampled_positions.jsonl.",
    )
    parser.add_argument(
        "--stockfish-path",
        type=Path,
        default=Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe"),
        help="Path to Stockfish universal binary for offline reference grading.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/experiments/012_compositional_generalization"),
        help="Output directory to save reports, predictions, and manifests.",
    )
    parser.add_argument(
        "--track-size-each",
        type=int,
        default=40,
        help="Number of positions per evaluation track (default: 40 -> 160 total).",
    )
    parser.add_argument(
        "--train-balanced-moe",
        action="store_true",
        default=True,
        help="Whether to train and evaluate the exploration-regularized balanced MoE variant.",
    )
    parser.add_argument(
        "--no-balanced-moe",
        dest="train_balanced_moe",
        action="store_false",
        help="Skip training the balanced MoE variant.",
    )
    parser.add_argument(
        "--balanced-moe-epochs",
        type=int,
        default=20,
        help="Epochs to train Model E balanced MoE variant.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference and training device ('cpu' or 'cuda').",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    config = Experiment012Config(
        exp011_dir=args.exp011_dir,
        curated_positions_path=args.curated_positions_path,
        evaluations_path=args.evaluations_path,
        sampled_positions_path=args.sampled_positions_path,
        stockfish_path=args.stockfish_path,
        output_dir=args.output_dir,
        track_size_each=args.track_size_each,
        train_balanced_moe=args.train_balanced_moe,
        balanced_moe_epochs=args.balanced_moe_epochs,
        seed=args.seed,
        device=args.device,
    )

    logger.info("Initializing Experiment 012 Runner...")
    runner = Experiment012Runner(config)
    results = runner.run()

    print("\n=======================================================")
    print(f"MOSAIC Experiment 012 Final Verdict: {results['verdict']['decision']}")
    print(f"Rationale: {results['verdict']['rationale']}")
    print(f"Results saved to: {args.output_dir.resolve()}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
