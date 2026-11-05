"""MOSAIC EXP-035: Full 11-Arm Ablation Matrix Runner across Arms A through K.

Runs all 11 arms against:
- Dataset B (80 held-out tactical benchmark positions)
- Dataset A (8 tactical sacrifice positions)

Under matched wall-clock budgets (300 ms).
Produces:
- experiments/exp035/results/position_level_results.jsonl (Deliverable 7)
- experiments/exp035/results/ablation_results.csv (Deliverable 8)
"""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, ".")

from experiments.exp035.evaluation_harness_exp035 import TacticalSuiteEvaluatorExp035


def run_full_ablation_matrix(
    output_dir: str = "experiments/exp035/results",
    budget_ms: float = 300.0,
    max_positions: int = 80,
) -> None:
    print("=" * 78)
    print("MOSAIC EXP-035: FULL 11-ARM ABLATION MATRIX (ARMS A THROUGH K)")
    print("Deeper Search, Selective Pruning & Sacrifice-Aware Verification")
    print("=" * 78)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    evaluator = TacticalSuiteEvaluatorExp035()
    print(f"Loaded {len(evaluator.benchmark_positions)} benchmark positions.")
    print(f"Loaded {len(evaluator.sacrifice_positions)} sacrifice positions.")

    arms = [
        ("Arm_A", "Verified EXP-034 Baseline (Depth 2)"),
        ("Arm_B", "Depth 4 Ordinary Search"),
        ("Arm_C", "Depth 5 Ordinary Search"),
        ("Arm_D", "Depth 6 Ordinary Search"),
        ("Arm_E", "Depth 4 + Null Move Pruning (R=2)"),
        ("Arm_F", "Depth 4 + Late Move Reductions (R=1)"),
        ("Arm_G", "Depth 4 + NMP + LMR"),
        ("Arm_H", "Depth 4 + Sacrifice Verification"),
        ("Arm_I", "Full Proposed Candidate (Depth 4 + NMP + LMR + SacVerify + MAP-Elites)"),
        ("Arm_J", "Conservative Safety Fallback (Depth 2, tau=0.15)"),
        ("Arm_K", "Oracle Reference (Stockfish 19 Depth 14)"),
    ]

    all_summaries: List[Dict[str, Any]] = []
    pos_level_file = out_path / "position_level_results.jsonl"
    csv_file = out_path / "ablation_results.csv"

    # Reset output files
    pos_level_file.write_text("", encoding="utf-8")

    total_start = time.time()

    for arm_id, desc in arms:
        print(f"\nEvaluating {arm_id}: {desc}...")
        t0 = time.time()
        records, summary = evaluator.evaluate_arm(
            arm_id=arm_id,
            budget_ms=budget_ms,
            include_sacrifices=True,
            max_positions=max_positions,
        )
        elapsed = time.time() - t0

        summary["description"] = desc
        summary["execution_time_s"] = round(elapsed, 2)
        all_summaries.append(summary)

        print(
            f"  -> Benchmark Sound: {summary['sound_moves']}/{summary['total_benchmark_positions']} ({summary['sound_rate_pct']}%), "
            f"Strict: {summary['strict_sound_moves']}, "
            f"Blunders: {summary['mate_blunders']}, "
            f"Severe: {summary['severe_blunders']}, "
            f"Nodes: {summary['total_nodes']} (Mean: {summary['mean_nodes_per_move']}), "
            f"EffDepth: {summary['mean_effective_depth']}, "
            f"SacRetain: {summary['sound_sacs_retained']}/{summary['sound_sacs_total']} ({summary['sound_sac_retention_pct']}%), "
            f"SacReject: {summary['unsound_sacs_rejected']}/{summary['unsound_sacs_total']} ({summary['unsound_sac_rejection_pct']}%), "
            f"Time: {summary['execution_time_s']}s"
        )

        # Append to position-level JSONL
        with open(pos_level_file, "a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(asdict(r)) + "\n")

    # Write summary CSV
    fieldnames = [
        "arm_id",
        "description",
        "total_benchmark_positions",
        "sound_moves",
        "sound_rate_pct",
        "strict_sound_moves",
        "strict_sound_rate_pct",
        "best_moves",
        "best_move_pct",
        "mate_blunders",
        "severe_blunders",
        "mate_in_1_executed",
        "mate_in_1_total",
        "median_cpl",
        "mean_cpl",
        "total_nodes",
        "mean_nodes_per_move",
        "mean_effective_depth",
        "median_latency_ms",
        "p95_latency_ms",
        "total_wallclock_s",
        "sound_sacs_retained",
        "sound_sacs_total",
        "sound_sac_retention_pct",
        "unsound_sacs_rejected",
        "unsound_sacs_total",
        "unsound_sac_rejection_pct",
        "execution_time_s",
    ]

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in all_summaries:
            writer.writerow(s)

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 78)
    print(f"EXP-035 ABLATION MATRIX COMPLETED IN {total_elapsed:.2f}s")
    print(f"Deliverables written to:")
    print(f"  - Deliverable 7: {pos_level_file}")
    print(f"  - Deliverable 8: {csv_file}")
    print("=" * 78)


if __name__ == "__main__":
    run_full_ablation_matrix()
