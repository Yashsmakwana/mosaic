"""CLI runner for MOSAIC experiments with FAST/FULL modes and decoupled stage execution."""

import argparse
import sys
import time
from pathlib import Path

from mosaic.pipeline.runner import PipelineRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MOSAIC experiment with decoupled stages and caching.")
    parser.add_argument(
        "--experiment-id",
        type=str,
        default="001_human_sample",
        help="Experiment identifier (default: 001_human_sample)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["fast", "full"],
        default="fast",
        help="Execution mode: 'fast' (iteration with small sample & lower budgets) or 'full' (publication research)",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Stages to run, e.g. 'all', or comma-separated 'A,B,D,E,F', or 'E,F' to rerun meta/reporting only",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable specialist analysis caching (forces re-inference)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Override sample size for positions (e.g. 5, 10, 100)",
    )

    args = parser.parse_args()

    print("=" * 70)
    print(f"      MOSAIC EXPERIMENT RUNNER: {args.experiment_id.upper()}")
    print(f"      MODE: {args.mode.upper()} | CACHE: {'DISABLED' if args.no_cache else 'ENABLED'}")
    print("=" * 70)

    runner = PipelineRunner(
        experiment_id=args.experiment_id,
        mode=args.mode,
        use_cache=not args.no_cache,
    )

    stages_str = args.stages.strip().lower()
    t_start = time.perf_counter()

    if stages_str == "all":
        runner.stage_a_positions(sample_size=args.sample_size)
        runner.stage_b_specialists()
        runner.stage_d_permutations()
        runner.stage_e_meta()
        manifest = runner.stage_f_report()
    else:
        req_stages = [s.strip().upper() for s in stages_str.split(",")]
        manifest = {}

        if "A" in req_stages:
            runner.stage_a_positions(sample_size=args.sample_size)
        if "B" in req_stages or "C" in req_stages:
            runner.stage_b_specialists()
        if "D" in req_stages:
            runner.stage_d_permutations()
        if "E" in req_stages:
            runner.stage_e_meta()
        if "F" in req_stages:
            manifest = runner.stage_f_report()

    total_time = time.perf_counter() - t_start

    print("\n" + "=" * 70)
    print("                      EXECUTION SUMMARY")
    print("=" * 70)
    print(f"  Experiment ID     : {args.experiment_id}")
    print(f"  Mode              : {args.mode}")
    print(f"  Total Wall-Time   : {total_time:.2f}s")

    cache_stats = runner.cache.get_stats()
    print("\n  SPECIALIST CACHE TELEMETRY:")
    print(f"    - Queries       : {cache_stats['total_queries']}")
    print(f"    - Hits          : {cache_stats['hits']}")
    print(f"    - Misses        : {cache_stats['misses']}")
    print(f"    - Hit Rate      : {cache_stats['hit_rate_pct']:.1f}%")
    print(f"    - Time Saved    : {cache_stats['estimated_time_saved_seconds']:.2f}s")

    if manifest:
        print(f"\n  Manifest Artifact : {runner.output_manifest}")
    print("=" * 70)


if __name__ == "__main__":
    main()
