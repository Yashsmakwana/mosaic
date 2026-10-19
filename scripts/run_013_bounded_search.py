"""CLI entrypoint for MOSAIC Experiment 013: Bounded Search and Neural Decision Quality."""

import argparse
from pathlib import Path
import sys

from mosaic.search.experiment_013_runner import (
    Experiment013Config,
    Experiment013Runner,
)
from mosaic.utils.logging import get_logger

logger = get_logger("scripts.run_013_bounded_search")


def parse_args():
    parser = argparse.ArgumentParser(
        description="MOSAIC Experiment 013: Bounded Search and Neural Decision Quality"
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
        default=Path("data/processed/experiments/013_bounded_search"),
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

    config = Experiment013Config(
        benchmark_positions_path=args.benchmark_positions_path,
        counterfactual_pairs_path=args.counterfactual_pairs_path,
        checkpoint_path=args.checkpoint_path,
        stockfish_path=args.stockfish_path,
        output_dir=args.output_dir,
        offline_eval_cache_path=args.offline_eval_cache_path,
        seed=args.seed,
        device=args.device,
    )

    runner = Experiment013Runner(config)
    results = runner.run()

    verdict = results["verdict"]
    print("\n" + "=" * 80)
    print("MOSAIC EXPERIMENT 013 EXECUTION SUMMARY")
    print("=" * 80)
    print(f"Empirical Decision: {verdict['decision']}")
    print(f"Rationale:          {verdict['rationale']}")
    print(f"Track C Soundness:  Baseline = {verdict['baseline_track_c_sound_pct']:.1f}% -> Best = {verdict['best_track_c_sound_pct']:.1f}% (+{verdict['track_c_soundness_gain']:.1f}%)")
    print(f"Track C CPL:        Baseline = {verdict['baseline_track_c_cpl']:.1f} cp -> Best = {verdict['best_track_c_cpl']:.1f} cp ({verdict['track_c_cpl_reduction']:+.1f} cp)")
    print(f"Overall CPL:        Baseline CPL reduced by {verdict['overall_cpl_reduction']:+.1f} cp")
    print(f"Best Configuration: {verdict['best_track_c_config']}")
    print(f"Total Runtime:      {results['runtime_seconds']:.2f} s")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
