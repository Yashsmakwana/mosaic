"""CLI runner script for MOSAIC Experiment 008: Multi-Source Chess Data Integration."""

import argparse
from pathlib import Path
import time

from mosaic.curation.multi_source_manager import MultiSourceCurationManager
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("run_008_multi_source_curation")


def main() -> None:
    setup_logging(level="INFO")
    parser = argparse.ArgumentParser(
        description="MOSAIC Experiment 008 — Multi-Source Chess Data Integration & Curation"
    )
    parser.add_argument(
        "--target-elite",
        type=int,
        default=25000,
        help="Target curated positions from Lichess Elite Database (default: 25000)",
    )
    parser.add_argument(
        "--target-puzzles",
        type=int,
        default=20000,
        help="Target curated positions from Lichess Puzzle Database (default: 20000)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/experiments/008_multi_source_curation",
        help="Output directory",
    )
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent.parent
    out_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else root_dir / args.output_dir

    print("\n" + "=" * 70)
    print("  MOSAIC Experiment 008: Multi-Source Chess Data Integration & Curation")
    print("=" * 70)
    print(f"  Target Elite Positions  : {args.target_elite:,}")
    print(f"  Target Puzzle Positions : {args.target_puzzles:,}")
    print("  Human Standard Baseline : 105,226 (Exp 007)")
    print("  Opening Reference Target: ~3,800 (Canonical lines)")
    print(f"  Output Directory        : {out_dir}")
    print("=" * 70 + "\n", flush=True)

    mgr = MultiSourceCurationManager(
        output_dir=out_dir,
        target_elite_positions=args.target_elite,
        target_puzzle_positions=args.target_puzzles,
    )

    t0 = time.perf_counter()
    manifest = mgr.execute_full_integration()
    elapsed = time.perf_counter() - t0

    tot = manifest["total_positions"]
    sb = manifest["source_breakdown"]

    print("\n" + "=" * 70)
    print("  MOSAIC Experiment 008 Completed Successfully!")
    print("=" * 70)
    print(f"  Total Unified Positions : {tot:,}")
    print(f"  Total Unique Strata     : {manifest['total_unique_strata']:,}")
    print(f"  Cross-Source Matches    : {manifest['cross_source_co_occurrences']}")
    print(f"  Total Tracked Players   : {manifest['player_profiling']['total_tracked_players']:,}")
    print(f"  Players (>=5 games)     : {manifest['player_profiling']['players_gte_5_games']:,}")
    print("  Source Breakdown:")
    for s_name, s_data in sb.items():
        print(f"    - {s_name:<18}: {s_data['positions']:,} ({s_data['percentage']}%) [{s_data['strata']:,} strata]")
    print(f"  Runtime                 : {elapsed:.2f} s")
    print(f"  Unified JSONL           : {out_dir / 'multi_source_curated_positions.jsonl'}")
    print(f"  Manifest JSON           : {out_dir / 'source_manifest.json'}")
    print(f"  Research Report         : {out_dir / 'experiment_008_report.md'}")
    print("=" * 70 + "\n", flush=True)


if __name__ == "__main__":
    main()
