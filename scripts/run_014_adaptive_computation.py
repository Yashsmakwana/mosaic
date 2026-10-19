"""CLI entrypoint for MOSAIC Experiment 014: Adaptive Computation and Decision Quality."""

import argparse
from pathlib import Path
import sys

from mosaic.adaptive.experiment_014_runner import (
    Experiment014Config,
    Experiment014Runner,
)
from mosaic.utils.logging import get_logger

logger = get_logger("scripts.run_014_adaptive_computation")


def parse_args():
    parser = argparse.ArgumentParser(
        description="MOSAIC Experiment 014: Adaptive Computation and Decision Quality"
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
        help="Path to disjoint sampled positions for controller calibration.",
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
        default=Path("data/processed/experiments/014_adaptive_computation"),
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
        help="Device to run neural search inference on ('cpu' or 'cuda').",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    config = Experiment014Config(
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

    runner = Experiment014Runner(config)
    results = runner.run()

    verdict = results["verdict"]
    print("\n" + "=" * 80)
    print("MOSAIC EXPERIMENT 014 EXECUTION SUMMARY")
    print("=" * 80)
    print(f"Empirical Decision:        {verdict['decision']}")
    print(f"Rationale:                 {verdict['rationale']}")
    print(f"Adaptive Latency (Mean):   {verdict.get('mean_adaptive_latency_ms', 0.0):.1f} ms")
    print(f"Fixed Search Latency:      {verdict.get('mean_fixed_search_latency_ms', 0.0):.1f} ms")
    print(f"Latency Reduction:         {verdict.get('latency_reduction_pct', 0.0):.1f}%")
    print(f"Adaptive Median CPL:       {verdict.get('adaptive_median_cpl', 0.0):.1f} cp")
    print(f"Baseline Median CPL:       {verdict.get('baseline_median_cpl', 0.0):.1f} cp")
    print(f"Total Runtime:             {results['runtime_seconds']:.2f} s")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
