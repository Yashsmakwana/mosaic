"""CLI entrypoint for MOSAIC Experiment 015: Selective Search and Compositional Generalization."""

import argparse
from pathlib import Path
import sys

from mosaic.adaptive.experiment_015_runner import (
    Experiment015Config,
    Experiment015Runner,
)
from mosaic.utils.logging import get_logger

logger = get_logger("scripts.run_015_selective_search")


def parse_args():
    parser = argparse.ArgumentParser(
        description="MOSAIC Experiment 015: Selective Search and Compositional Generalization"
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
        help="Path to disjoint sampled positions for paired supervision & calibration.",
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
        default=Path("data/processed/experiments/015_selective_search"),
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

    config = Experiment015Config(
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

    runner = Experiment015Runner(config)
    results = runner.run()

    verdict = results["verdict"]
    print("\n" + "=" * 80)
    print("MOSAIC EXPERIMENT 015 EXECUTION SUMMARY")
    print("=" * 80)
    print(f"Empirical Decision:        {verdict['decision']}")
    print(f"Best Selective Config:     {verdict['best_selective_name']}")
    print(f"Rationale:                 {verdict['rationale']}")
    print(f"Level 2 Search Usage:      {verdict['l2_usage_pct']:.1f}% (Baseline Exp 014: {verdict['baseline_014_l2_usage_pct']:.1f}%)")
    print(f"Mean Latency:              {verdict['mean_latency_ms']:.1f} ms (Baseline Exp 014: {verdict['baseline_014_latency_ms']:.1f} ms)")
    print(f"Median CPL:                {verdict['median_cpl']:.1f} cp (Baseline Exp 014: {verdict['baseline_014_median_cpl']:.1f} cp)")
    print(f"Sound Move Rate:           {verdict['sound_moves_pct']:.1f}% (Baseline Exp 014: {verdict['baseline_014_sound_pct']:.1f}%)")
    print(f"Counterfactual Pair Acc:   {verdict['cf_pair_acc_pct']:.1f}% (Baseline Exp 014: {verdict['baseline_014_cf_pair_acc_pct']:.1f}%)")
    print(f"Total Runtime:             {results['runtime_seconds']:.2f} s")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
