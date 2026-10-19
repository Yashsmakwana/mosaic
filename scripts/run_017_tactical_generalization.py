"""CLI entrypoint for MOSAIC Experiment 017: Generalization, Robustness, and Tactical Search Validation."""

import argparse
from pathlib import Path
import sys

from mosaic.search.experiment_017_runner import (
    Experiment017Config,
    Experiment017Runner,
)
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("scripts.run_017_tactical_generalization")


def parse_args():
    parser = argparse.ArgumentParser(
        description="MOSAIC Experiment 017: Generalization, Robustness, and Tactical Search Validation"
    )
    parser.add_argument(
        "--historical-benchmark-path",
        type=Path,
        default=Path("data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl"),
        help="Path to 160 historical benchmark positions from Experiment 012.",
    )
    parser.add_argument(
        "--historical-counterfactual-path",
        type=Path,
        default=Path("data/processed/experiments/012_compositional_generalization/counterfactual_pairs.json"),
        help="Path to 20 historical counterfactual pairs from Experiment 012.",
    )
    parser.add_argument(
        "--independent-benchmark-path",
        type=Path,
        default=Path("data/processed/experiments/017_tactical_generalization/independent_benchmark_positions.jsonl"),
        help="Path to 300 independent compositional positions.",
    )
    parser.add_argument(
        "--independent-counterfactual-path",
        type=Path,
        default=Path("data/processed/experiments/017_tactical_generalization/counterfactual_pairs_017.json"),
        help="Path to 20 new counterfactual pairs for Experiment 017.",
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
        default=Path("data/processed/experiments/017_tactical_generalization"),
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
    logger.info("Initializing MOSAIC Experiment 017 Runner...")

    config = Experiment017Config(
        historical_benchmark_path=args.historical_benchmark_path,
        historical_counterfactual_path=args.historical_counterfactual_path,
        independent_benchmark_path=args.independent_benchmark_path,
        independent_counterfactual_path=args.independent_counterfactual_path,
        checkpoint_path=args.checkpoint_path,
        stockfish_path=args.stockfish_path,
        output_dir=args.output_dir,
        offline_eval_cache_path=args.offline_eval_cache_path,
        seed=args.seed,
        device=args.device,
    )

    runner = Experiment017Runner(config)
    results = runner.run()

    verdict = results.get("decision_verdict", {}).get("verdict", "UNKNOWN")
    logger.info(f"MOSAIC Experiment 017 completed successfully with verdict: {verdict}")


if __name__ == "__main__":
    main()
