"""CLI entrypoint for MOSAIC Experiment 016: Tactical Verification, Quiescence Search, and Value Distillation."""

import argparse
from pathlib import Path
import sys

from mosaic.search.experiment_016_runner import (
    Experiment016Config,
    Experiment016Runner,
)
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("scripts.run_016_tactical_verification")


def parse_args():
    parser = argparse.ArgumentParser(
        description="MOSAIC Experiment 016: Tactical Verification, Quiescence Search, and Value Distillation"
    )
    parser.add_argument(
        "--benchmark-positions-path",
        type=Path,
        default=Path("data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl"),
        help="Path to 160 benchmark positions from Experiment 012.",
    )
    parser.add_argument(
        "--counterfactual-pairs-path",
        type=Path,
        default=Path("data/processed/experiments/012_compositional_generalization/counterfactual_pairs.json"),
        help="Path to 20 counterfactual pairs from Experiment 012.",
    )
    parser.add_argument(
        "--sampled-positions-path",
        type=Path,
        default=Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl"),
        help="Path to disjoint sampled positions for baseline calibration.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path("data/processed/experiments/011_dense_vs_moe/checkpoints/moe_soft.pt"),
        help="Path to primary Soft-Gated MoE model checkpoint.",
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
        default=Path("data/processed/experiments/016_tactical_verification"),
        help="Output directory for reports, summaries, and predictions.",
    )
    parser.add_argument(
        "--offline-eval-cache-path",
        type=Path,
        default=None,
        help="Optional path to persistent Stockfish offline evaluation cache.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic evaluation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Hardware execution device ('cpu' strictly enforces standalone constraint).",
    )
    return parser.parse_args()


def main():
    setup_logging(level="INFO")
    args = parse_args()
    logger.info("Initializing MOSAIC Experiment 016 Runner...")

    config = Experiment016Config(
        benchmark_positions_path=args.benchmark_positions_path,
        counterfactual_pairs_path=args.counterfactual_pairs_path,
        sampled_positions_path=args.sampled_positions_path,
        checkpoint_path=args.checkpoint_path,
        stockfish_path=args.stockfish_path,
        output_dir=args.output_dir,
        offline_eval_cache_path=args.offline_eval_cache_path,
        seed=args.seed,
        device=args.device,
    )

    runner = Experiment016Runner(config)
    results = runner.run()

    verdict = results.get("decision_verdict", {}).get("verdict", "UNKNOWN")
    logger.info(f"MOSAIC Experiment 016 completed successfully with verdict: {verdict}")


if __name__ == "__main__":
    main()
