"""CLI Runner for MOSAIC Experiment 009-A: Dragon Specialist Dry Run."""

import argparse
from pathlib import Path
import time

from mosaic.counterfactual.experiment_009a_dragon import DragonDryRunConfig, DragonDryRunRunner
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("run_009a_dragon_dry_run")


def main() -> None:
    setup_logging(level="INFO")
    parser = argparse.ArgumentParser(
        description="MOSAIC Experiment 009-A: Dragon Specialist Dry Run / Marginal Information Value"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=300,
        help="Number of representative positions to sample from Exp 008 dataset (default: 300)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic sampling random seed (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/experiments/009a_dragon_dry_run",
        help="Output directory for evaluations and report",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/processed/experiments/008_multi_source_curation/multi_source_curated_positions.jsonl",
        help="Path to Exp 008 curated positions JSONL",
    )
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent.parent
    out_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else root_dir / args.output_dir
    data_path = Path(args.dataset) if Path(args.dataset).is_absolute() else root_dir / args.dataset

    print("\n" + "=" * 75)
    print("  MOSAIC Experiment 009-A: Dragon Specialist Dry Run")
    print("=" * 75)
    print(f"  Target Sample Size  : {args.sample_size}")
    print(f"  Sampling Seed       : {args.seed}")
    print(f"  Input Dataset       : {data_path}")
    print(f"  Output Directory    : {out_dir}")
    print("=" * 75 + "\n", flush=True)

    config = DragonDryRunConfig(
        sample_size=args.sample_size,
        seed=args.seed,
        output_dir=out_dir,
    )

    runner = DragonDryRunRunner(config=config)
    try:
        t0 = time.perf_counter()
        metrics = runner.run_dry_run(dataset_path=data_path)
        elapsed = time.perf_counter() - t0

        v = metrics["verdict"]
        nov = metrics["candidate_novelty"]
        agree = metrics["pairwise_agreement"]["top1_match_pct"]
        qual = metrics["unique_candidate_quality"]
        comp = metrics["marginal_comparison"]

        print("\n" + "=" * 75)
        print("  MOSAIC Experiment 009-A Completed Successfully!")
        print("=" * 75)
        print(f"  FINAL VERDICT       : {v['decision']}")
        print(f"  Rationale           : {v['rationale']}")
        print("-" * 75)
        print("  Key Empirical Findings:")
        print(f"    - Dragon Top-1 Novelty vs Baseline Top-1s : {nov['dragon_top1_novel_vs_top1_pct']}%")
        print(f"    - Dragon Top-1 Strong Novelty (vs Pool)   : {nov['dragon_top1_novel_vs_pool_pct']}%")
        print(f"    - Dragon vs Stockfish Top-1 Agreement     : {agree['dragon_vs_stockfish']}%")
        print(f"    - Sound Unique Moves Found (CPL <= 25)    : {qual['sound_unique_moves_count']} / {qual['total_unique_moves_evaluated']} ({qual['soundness_rate_pct']}%)")
        print(f"    - Marginal Human Move Coverage Gain       : +{comp['marginal_human_coverage_gain_pct']}% ({comp['baseline_human_coverage_pct']}% -> {comp['extended_human_coverage_pct']}%)")
        print(f"    - Total Runtime                           : {elapsed:.2f} s")
        print(f"    - Evaluations JSONL                       : {out_dir / 'specialist_evaluations.jsonl'}")
        print(f"    - Summary JSON                            : {out_dir / 'dragon_dry_run_summary.json'}")
        print(f"    - Research Report                         : {out_dir / 'dragon_dry_run_report.md'}")
        print("=" * 75 + "\n", flush=True)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
