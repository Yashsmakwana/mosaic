"""Executes multiple sequential curation batches for MOSAIC Experiment 007."""

import argparse
from pathlib import Path
import time

from mosaic.curation.batch_manager import BatchManager
from mosaic.curation.curator import StreamingCurator
from mosaic.utils.logging import get_logger

logger = get_logger("run_sequential_batches")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sequential Experiment 007 batches.")
    parser.add_argument("--count", type=int, default=None, help="Number of sequential batches to run")
    parser.add_argument(
        "--target-total-positions",
        type=int,
        default=None,
        help="Target total curated positions across all batches (e.g., 100000). Stops once reached.",
    )
    parser.add_argument(
        "--max-games-per-batch",
        type=int,
        default=5000,
        help="Max games to scan per batch (default: 5000)",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=3300.0,
        help="Max duration per batch in seconds (default: 3300s = 55m)",
    )
    parser.add_argument(
        "--archive",
        type=str,
        default="Assets/lichess_db_standard_rated_2018-01.pgn.zst",
        help="Path to archive",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed/experiments/007_data_curation",
        help="Output directory",
    )
    args = parser.parse_args()

    # Default to 3 batches if neither count nor target-total-positions specified
    if args.count is None and args.target_total_positions is None:
        args.count = 3

    root_dir = Path(__file__).resolve().parent.parent
    archive_path = Path(args.archive) if Path(args.archive).is_absolute() else root_dir / args.archive
    out_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else root_dir / args.output_dir

    batch_mgr = BatchManager(out_dir)
    init_status = batch_mgr.get_status()
    print("\n" + "=" * 65)
    goal_desc = f"Until {args.target_total_positions:,} Total Positions" if args.target_total_positions else f"{args.count} Batches"
    print(f"  MOSAIC Experiment 007 — Running Sequential Batches ({goal_desc})")
    print("=" * 65)
    print(f"  Archive         : {archive_path.name}")
    print(f"  Output Directory: {out_dir}")
    print(f"  Games per Batch : {args.max_games_per_batch:,}")
    print(f"  Current Offset  : Game {init_status['current_stream_game_index']:,}")
    print(f"  Current Positions: {init_status['total_positions_curated']:,}")
    if args.target_total_positions:
        print(f"  Target Positions: {args.target_total_positions:,}")
    print("=" * 65 + "\n", flush=True)

    curator = StreamingCurator()
    batch_iteration = 0

    while True:
        current_status = batch_mgr.get_status()
        current_pos = current_status.get("total_positions_curated", 0)

        if args.target_total_positions is not None and current_pos >= args.target_total_positions:
            print(f"\n[TARGET REACHED] Curated positions ({current_pos:,}) reached target ({args.target_total_positions:,})!\n", flush=True)
            break

        if args.count is not None and batch_iteration >= args.count:
            print(f"\n[COUNT REACHED] Completed requested {args.count} batches.\n", flush=True)
            break

        batch_iteration += 1
        next_batch_id = batch_mgr.get_next_batch_id()
        ckpt = batch_mgr.load_latest_checkpoint()
        start_idx = ckpt.get("current_stream_game_index", 0) if ckpt else 0

        header_label = f"[{batch_iteration}]" if args.count is None else f"[{batch_iteration}/{args.count}]"
        print(f"{header_label} Starting Batch: {next_batch_id} (offset: Game {start_idx:,}, current pos: {current_pos:,})...", flush=True)
        t0 = time.perf_counter()

        record, stats = curator.run_batch(
            archive_path=archive_path,
            batch_id=next_batch_id,
            output_dir=out_dir,
            max_batch_duration_seconds=args.max_duration,
            max_games_this_batch=args.max_games_per_batch,
        )

        elapsed = time.perf_counter() - t0
        status = batch_mgr.get_status()

        print(f"{header_label} [OK] {record.batch_id} Committed Successfully!", flush=True)
        print(f"      - Stream Range   : Game {record.start_game_index:,} -> {record.end_game_index:,}", flush=True)
        print(f"      - Games Scanned  : {record.games_scanned:,} ({record.games_valid:,} valid)", flush=True)
        print(f"      - Retained Pos   : {record.positions_retained:,} (Consolidated Total: {status['total_positions_curated']:,})", flush=True)
        print(f"      - Runtime        : {record.elapsed_seconds:.2f}s ({record.games_per_second:.1f} games/s)", flush=True)
        print(f"      - Checkpoint     : {record.checkpoint_file}", flush=True)
        print(f"      - Report         : {record.report_file}\n", flush=True)

    print("=" * 65, flush=True)
    print(f"Sequential batch execution finished successfully!", flush=True)
    final_status = batch_mgr.get_status()
    print(f"Total Completed Batches : {final_status['completed_batches_count']}", flush=True)
    print(f"Current Stream Index    : Game {final_status['current_stream_game_index']:,}", flush=True)
    print(f"Total Games Scanned     : {final_status['total_games_scanned']:,}", flush=True)
    print(f"Total Curated Positions : {final_status['total_positions_curated']:,}", flush=True)
    print(f"Cumulative Runtime      : {final_status['total_runtime_seconds']:.1f} s", flush=True)
    print(f"Average Stream Rate     : {final_status['average_games_per_second']} games/s", flush=True)
    print("=" * 65 + "\n", flush=True)


if __name__ == "__main__":
    main()
