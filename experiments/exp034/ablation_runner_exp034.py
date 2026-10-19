"""MOSAIC EXP-034: Full 10-Arm Ablation Matrix Runner across Arms A through J.

Runs all 10 arms against the 80 held-out benchmark positions under matched budgets.
Produces:
- experiments/exp034/results/position_level_results.jsonl
- experiments/exp034/results/ablation_results.csv
"""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, ".")

from experiments.exp034.evaluation_harness_exp034 import TacticalSuiteEvaluatorExp034


def run_full_ablation_matrix(
    output_dir: str = "experiments/exp034/results",
    budget_ms: float = 300.0,
    max_positions: int = 80,
) -> None:
    print("=" * 75)
    print("MOSAIC EXP-034: RUNNING FULL 10-ARM ABLATION MATRIX (ARMS A THROUGH J)")
    print("=" * 75)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    evaluator = TacticalSuiteEvaluatorExp034()
    print(f"Loaded {len(evaluator.positions)} test positions from tactical benchmark.")

    arms = [
        ("Arm_A", "Verified Prime v1.1 Baseline"),
        ("Arm_B", "Simple Classical Baseline"),
        ("Arm_C", "Safety Gate Only"),
        ("Arm_D", "Quality-Diversity Only"),
        ("Arm_E", "Constrained Quality-Diversity"),
        ("Arm_F", "Arm E + Adaptive VoC"),
        ("Arm_G", "Arm E + Selective Search"),
        ("Arm_H", "Arm E + VoC + Selective Search"),
        ("Arm_I", "Arm E + Sequential Attribution"),
        ("Arm_J", "Full Proposed Candidate"),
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
        results, summary = evaluator.evaluate_arm(
            arm_id=arm_id,
            budget_ms=budget_ms,
            max_positions=max_positions,
        )
        elapsed = time.time() - t0

        summary["description"] = desc
        summary["execution_time_s"] = round(elapsed, 2)
        all_summaries.append(summary)

        print(
            f"  -> Sound: {summary['sound_moves']}/{summary['total_positions']} ({summary['sound_rate_pct']}%), "
            f"Strict: {summary['strict_sound_moves']}, "
            f"Mate Blunders: {summary['mate_blunders']}, "
            f"Severe: {summary['severe_blunders']}, "
            f"Nodes: {summary['total_nodes']} (Mean: {summary['mean_nodes_per_move']}), "
            f"Time: {summary['execution_time_s']}s"
        )

        # Append to position-level JSONL
        with open(pos_level_file, "a", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(asdict(r)) + "\n")

    # Write summary CSV
    fieldnames = [
        "arm_id",
        "description",
        "total_positions",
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
        "median_latency_ms",
        "p95_latency_ms",
        "total_wallclock_s",
        "execution_time_s",
    ]

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in all_summaries:
            writer.writerow(s)

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 75)
    print(f"ABLATION MATRIX COMPLETED IN {total_elapsed:.2f}s")
    print(f"Artifacts written to:")
    print(f"  - {pos_level_file}")
    print(f"  - {csv_file}")
    print("=" * 75)


if __name__ == "__main__":
    run_full_ablation_matrix()
