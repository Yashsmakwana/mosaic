"""MOSAIC EXP-036: Full 10-Arm Ablation Matrix Runner across Arms A through J (+ Arm K Oracle).

Runs all arms against:
- Dataset A: 80 held-out tactical benchmark positions (benchmark_80.jsonl)
- Dataset B: 16 expanded tactical sacrifice positions (expanded_sacrifice_suite.jsonl)
- Dataset C: 16 closed-structure diagnostic positions (closed_structure_suite.jsonl)

Under matched wall-clock budgets (300 ms).
Produces:
- experiments/exp036/results/position_level_results.jsonl (Deliverable 9)
- experiments/exp036/results/ablation_results.csv (Deliverable 9)
"""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, ".")

from experiments.exp036.evaluation_harness_exp036 import TacticalSuiteEvaluatorExp036


def run_full_ablation_matrix(
    output_dir: str = "experiments/exp036/results",
    budget_ms: float = 300.0,
    max_benchmark_positions: int = 80,
) -> None:
    print("=" * 80)
    print("MOSAIC EXP-036: FULL ABLATION MATRIX (ARMS A THROUGH J + ARM K ORACLE)")
    print("Tactical Volatility Gating, Quiescence Deadline Integrity & Closed Structures")
    print("=" * 80)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    evaluator = TacticalSuiteEvaluatorExp036()
    print(f"Loaded {len(evaluator.benchmark_positions)} benchmark positions.")
    print(f"Loaded {len(evaluator.sacrifice_positions)} sacrifice positions.")
    print(f"Loaded {len(evaluator.closed_positions)} closed-structure positions.")

    arms = [
        ("Arm_A", "EXP-035 Baseline Candidate (Depth 4, unconditional NMP/LMR, buggy Tier-2)"),
        ("Arm_B", "Depth 5 Unpruned Search (None, R=0)"),
        ("Arm_C", "Depth 5 Unconditional NMP+LMR (d>=3)"),
        ("Arm_D", "Depth 5 Depth/Node Gated Pruning (d>=5, N>50)"),
        ("Arm_E", "Depth 5 Volatility Gated Pruning (V_tactical <= 0.40)"),
        ("Arm_F", "Depth 5 Combined Gating (d>=5, N>50, V <= 0.40)"),
        ("Arm_G", "Arm F + Sacrifice Verification (Corrected Tier-2)"),
        ("Arm_H", "Arm G + Strict Universal Deadline Enforcement"),
        ("Arm_I", "Full Proposed Candidate (Combined Gating + SacVerify + Deadline + ClosedCoord)"),
        ("Arm_J", "Conservative Safety Fallback (Depth 2, minimal, tau=0.15)"),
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
            include_closed=True,
            max_benchmark_positions=max_benchmark_positions,
        )
        elapsed = time.time() - t0

        summary["description"] = desc
        summary["execution_time_s"] = round(elapsed, 2)
        all_summaries.append(summary)

        print(
            f"  -> Benchmark Sound: {summary['sound_moves']}/{summary['total_benchmark_positions']} ({summary['sound_rate_pct']}%), "
            f"Strict: {summary['strict_sound_moves']}, "
            f"Blunders: {summary['mate_blunders']}, "
            f"Nodes: {summary['total_nodes']} (Mean: {summary['mean_nodes_per_move']}), "
            f"Overruns (>350ms): {summary['overruns_over_350ms']} ({summary['overrun_rate_pct']}%), "
            f"MAP-Elites: {summary['map_elites_coverage_pct']}%, "
            f"SacRetain: {summary['sound_sacs_retained']}/{summary['sound_sacs_total']} ({summary['sound_sac_retention_pct']}%), "
            f"ClosedSound: {summary['closed_sound_moves']}/16 ({summary['closed_sound_rate_pct']}%), "
            f"G24Resolved: {summary['game24_recapture_resolved']}, "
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
        "max_latency_ms",
        "overruns_over_350ms",
        "overrun_rate_pct",
        "map_elites_coverage_pct",
        "map_elites_niches",
        "sound_sacs_retained",
        "sound_sacs_total",
        "sound_sac_retention_pct",
        "unsound_sacs_rejected",
        "unsound_sacs_total",
        "unsound_sac_rejection_pct",
        "closed_sound_moves",
        "closed_sound_rate_pct",
        "closed_blunders",
        "game24_recapture_resolved",
        "execution_time_s",
    ]

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in all_summaries:
            row = {k: s.get(k, "") for k in fieldnames}
            writer.writerow(row)

    total_time = round(time.time() - total_start, 2)
    print("\n" + "=" * 80)
    print(f"MOSAIC EXP-036: ABLATION MATRIX COMPLETE IN {total_time}s")
    print(f"Results saved to: {pos_level_file}")
    print(f"Summary table saved to: {csv_file}")
    print("=" * 80)


if __name__ == "__main__":
    run_full_ablation_matrix()
