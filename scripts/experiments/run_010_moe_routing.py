"""Command-line entrypoint for MOSAIC Experiment 010: MoE Routing Feasibility."""

import argparse
from pathlib import Path
import sys

from mosaic.counterfactual.experiment_010_moe import Experiment010Config, Experiment010MoERunner


def parse_args():
    parser = argparse.ArgumentParser(description="Run MOSAIC Experiment 010 (MoE Routing Feasibility)")
    parser.add_argument(
        "--evaluations-path",
        type=Path,
        default=Path("data/processed/experiments/009a_dragon_dry_run/specialist_evaluations.jsonl"),
        help="Path to specialist_evaluations.jsonl",
    )
    parser.add_argument(
        "--sampled-positions-path",
        type=Path,
        default=Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl"),
        help="Path to sampled_positions.jsonl",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/cache/specialists"),
        help="Path to specialist cache directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/experiments/010_moe_routing"),
        help="Directory to save experiment outputs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic reproducibility",
    )
    parser.add_argument(
        "--quality-threshold",
        type=float,
        default=25.0,
        help="Centipawn loss bound for objective soundness (CPL <= threshold)",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=None,
        help="Optional limit on positions to process (for debugging/smoke tests)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print("MOSAIC EXPERIMENT 010: HETEROGENEOUS MOE ROUTING FEASIBILITY")
    print("=" * 70)
    print(f"Evaluations Path: {args.evaluations_path}")
    print(f"Positions Path:   {args.sampled_positions_path}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Random Seed:      {args.seed}")
    print(f"Quality Bound:    CPL <= {args.quality_threshold} cp")
    if args.max_positions:
        print(f"Max Positions:    {args.max_positions}")
    print("=" * 70)

    config = Experiment010Config(
        evaluations_path=args.evaluations_path,
        sampled_positions_path=args.sampled_positions_path,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        quality_threshold=args.quality_threshold,
        max_positions=args.max_positions,
    )

    runner = Experiment010MoERunner(config)
    summary = runner.run()

    print("\n" + "=" * 70)
    print(f"EXPERIMENT 010 COMPLETE. Verdict: {summary['verdict']['decision']}")
    print(f"Rationale: {summary['verdict']['rationale']}")
    print("=" * 70)
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
