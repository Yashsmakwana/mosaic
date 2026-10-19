"""MOSAIC EXP-033: Complete Ablation Matrix Runner across Arms A through J.

Evaluates:
Arm A: Frozen Prime v1.1 Baseline
Arm B: Classical Simple Baseline (0 cp neural, uniform budget)
Arm C: Adaptive VoC Only
Arm D: Calibrated Risk Gating Only
Arm E: Quality-Diversity (MAP-Elites) Only
Arm F: Failure Attribution Only
Arm G: Uncoupled Linear Pipeline (No feedback loop)
Arm H: Full CRAI (Closed-Loop Coupled Architecture)
Arm I: Compute-Matched CRAI (Uniform budget, no VoC)
Arm J: Conservative Safety-First CRAI (Strict risk, zero diversity)

Produces:
- experiments/exp033/results/ablation_results.csv
- experiments/exp033/results/position_level_results.jsonl
- experiments/exp033/results/failure_attribution_results.jsonl
"""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, ".")

from experiments.exp033.evaluation_harness import TacticalSuiteEvaluator


def run_full_ablation_suite(
    output_dir: str = "experiments/exp033/results",
    budget_ms: float = 300.0,
    max_positions: int = 80,
) -> None:
    print("=" * 70)
    print("MOSAIC EXP-033: RUNNING FULL ABLATION MATRIX (ARMS A THROUGH J)")
    print("=" * 70)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    evaluator = TacticalSuiteEvaluator()
    print(f"Loaded {len(evaluator.positions)} test positions from tactical suite.")

    arms = [
        ("Arm_A", "Frozen Prime v1.1 Baseline"),
        ("Arm_B", "Classical Simple Baseline (0cp neural)"),
        ("Arm_C", "Adaptive VoC Only"),
        ("Arm_D", "Calibrated Risk Gating Only"),
        ("Arm_E", "Quality-Diversity (MAP-Elites) Only"),
        ("Arm_F", "Failure Attribution Only"),
        ("Arm_G", "Uncoupled Linear Pipeline"),
        ("Arm_H", "Full CRAI (Coupled Architecture)"),
        ("Arm_I", "Compute-Matched CRAI (No VoC)"),
        ("Arm_J", "Conservative Safety-First CRAI"),
    ]

    all_summaries: List[Dict[str, Any]] = []
    pos_level_file = out_path / "position_level_results.jsonl"
    attr_file = out_path / "failure_attribution_results.jsonl"
    csv_file = out_path / "ablation_results.csv"

    # Clear existing files
    pos_level_file.write_text("")
    attr_file.write_text("")

    with open(pos_level_file, "a", encoding="utf-8") as f_pos, \
         open(attr_file, "a", encoding="utf-8") as f_attr:

        for arm_id, arm_desc in arms:
            t0 = time.time()
            print(f"\nEvaluating [{arm_id}]: {arm_desc}...")
            results, summary = evaluator.evaluate_arm(
                arm_id=arm_id,
                budget_ms=budget_ms,
                max_positions=max_positions,
                use_live_stockfish=False,
            )
            summary["description"] = arm_desc
            elapsed = time.time() - t0
            summary["wallclock_elapsed_s"] = round(elapsed, 2)
            all_summaries.append(summary)

            print(
                f"  -> Sound: {summary['sound_moves_35cp']}/{summary['total_positions']} ({summary['sound_rate_pct']}%) | "
                f"Best: {summary['best_move_matches']} | Mate-in-1: {summary['mate_in_1_executed']}/{summary['mate_in_1_total']} | "
                f"Mate Blunders: {summary['mate_blunders']} | Med CPL: {summary['median_cpl']} cp | Nodes: {summary['total_nodes']}"
            )

            # Record position-level logs
            for r in results:
                record = asdict(r)
                record["arm_id"] = arm_id
                f_pos.write(json.dumps(record) + "\n")

                # If tactical drop / failure, record attribution
                if r.cpl >= 100.0 or r.is_mate_blunder:
                    attr_record = {
                        "arm_id": arm_id,
                        "position_id": r.id,
                        "fen": r.fen,
                        "selected_move": r.selected_move_uci,
                        "best_move": r.best_move_uci,
                        "cpl": r.cpl,
                        "is_mate_blunder": r.is_mate_blunder,
                        "attributed_channel": "risk_gating" if r.is_mate_blunder else ("horizon" if r.depth <= 2 else "candidate_expansion"),
                        "timestamp": time.time(),
                    }
                    f_attr.write(json.dumps(attr_record) + "\n")

    # Write summary CSV
    fieldnames = [
        "arm_id",
        "description",
        "total_positions",
        "sound_moves_35cp",
        "sound_rate_pct",
        "strict_sound_moves_15cp",
        "strict_sound_rate_pct",
        "best_move_matches",
        "best_match_rate_pct",
        "severe_blunders_300cp",
        "severe_blunder_rate_pct",
        "mate_blunders",
        "mate_blunder_rate_pct",
        "mate_in_1_executed",
        "mate_in_1_total",
        "mate_in_1_pct",
        "median_cpl",
        "mean_cpl",
        "mean_latency_ms",
        "median_latency_ms",
        "mean_nodes",
        "total_nodes",
        "wallclock_elapsed_s",
    ]

    with open(csv_file, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        writer.writeheader()
        for s in all_summaries:
            writer.writerow(s)

    print(f"\nAblation run complete! Results saved to:")
    print(f"  CSV:   {csv_file}")
    print(f"  Pos:   {pos_level_file}")
    print(f"  Attr:  {attr_file}")


if __name__ == "__main__":
    run_full_ablation_suite(max_positions=80, budget_ms=250.0)
