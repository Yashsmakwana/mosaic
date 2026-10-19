"""MOSAIC EXP-032: Neural Evaluator Calibration & Positional Weight Ablation Study.

Evaluates neural positional scaling factors across 20 canonical benchmark positions:
1. Weight 300.0 cp (MOSAIC Prime v1.0.0 uncalibrated baseline)
2. Weight 150.0 cp
3. Weight 100.0 cp (MOSAIC Prime v1.1 calibrated candidate)
4. Weight 50.0 cp
5. Weight 0.0 cp (Pure classical Material + Mobility diagnostic)

Evaluated with Stockfish 19 at depth 14 (no heuristic fallbacks).
Outputs:
- experiments/exp032/evaluator_ablation_results.csv
- experiments/exp032/evaluator_ablation_details.json
"""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import chess
import chess.engine
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_evaluator import ReferenceEvaluator
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.prime_engine import MosaicPrimeEngine

BENCHMARK_POSITIONS = [
    # Openings / Early middlegame
    ("OPENING_01", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
    ("OPENING_02", "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
    ("OPENING_03", "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),
    ("OPENING_04", "r1bqk2r/pppp1ppp/2n5/4p3/2B1n3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5"),
    ("OPENING_05", "r1bqk2r/pppp1ppp/2n5/4p3/2B1n3/3P1Q2/PPP2PPP/RNB1K2R b KQkq - 0 6"),
    # Tactical / Attack
    ("TACTICAL_01", "r1b2rk1/pp3ppp/2n5/3q4/8/3B1N2/PPP2PPP/R2Q1RK1 w - - 0 13"),
    ("TACTICAL_02", "r4rk1/pp1b1ppp/1qn1p3/3pP3/3P4/3B1N2/PP1Q1PPP/R4RK1 w - - 0 14"),
    ("TACTICAL_03_ADV010", "r1b1k2r/pppp1ppp/8/2b1n3/2B1P2q/2NP4/PPP2PPP/R1BQK2R w KQkq - 0 8"),
    ("TACTICAL_04", "r2q1rk1/1pp1bppp/p1np4/4p3/2B1P1b1/2NPBN2/PPP1QP2/R4RK1 w - - 0 12"),
    ("TACTICAL_05", "6k1/5ppp/8/8/8/1q6/5PPP/R5K1 b - - 0 1"),
    # Endgames
    ("ENDGAME_01", "8/8/8/4k3/8/8/3P4/3K4 w - - 0 1"),
    ("ENDGAME_02", "8/5P2/8/8/8/6k1/8/6K1 w - - 0 1"),
    ("ENDGAME_03", "8/8/8/8/8/1k6/p7/K7 b - - 0 1"),
    ("ENDGAME_04", "6k1/5ppp/8/8/8/1q2q3/8/5K2 w - - 0 1"),
    ("ENDGAME_05", "8/8/8/8/8/5k2/7r/6K1 w - - 0 1"),
    # Positional / Defense
    ("POSITIONAL_01", "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R b - - 0 9"),
    ("POSITIONAL_02", "r1b1kb1r/pp1p1ppp/2n1pn2/q1p5/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 1 6"),
    ("POSITIONAL_03", "r2q1rk1/ppp1bppp/2np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 1 8"),
    ("POSITIONAL_04", "r1bq1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B1K2R w KQ - 4 8"),
    ("POSITIONAL_05", "r1bqr1k1/ppp2ppp/2np1n2/4p3/2PPP3/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 9"),
]


def run_ablation_study():
    print("=" * 60)
    print("MOSAIC EXP-032: NEURAL EVALUATOR CALIBRATION ABLATION STUDY")
    print("=" * 60)

    weights_to_test = [
        ("W300", "Prime v1.0.0 Baseline (300 cp)", 300.0),
        ("W150", "Intermediate Calibration (150 cp)", 150.0),
        ("W100", "Prime v1.1 Candidate (100 cp)", 100.0),
        ("W50", "Light Neural Influence (50 cp)", 50.0),
        ("W0", "Diagnostic Material+Mobility Only (0 cp)", 0.0),
    ]

    ref_eval = ReferenceEvaluator()
    summary_rows = []
    detailed_results = {}

    for var_id, var_name, weight in weights_to_test:
        print(f"\nEvaluating Variant {var_id}: {var_name}...")
        evaluator = PrimeNeuralEvaluator.from_checkpoint(
            "releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt",
            neural_weight_cp=weight,
        )
        engine = MosaicPrimeEngine(
            evaluator=evaluator,
            min_budget_ms=100.0,
            max_budget_ms=1000.0,
            creative_mode="competitive",
        )

        var_results = []
        sound_count = 0
        strict_sound_count = 0
        severe_blunder_count = 0
        mate_blunder_count = 0
        cpls = []
        latencies = []
        nodes_list = []

        for pos_id, fen in BENCHMARK_POSITIONS:
            board = chess.Board(fen)
            evaluator.clear_cache()
            engine.reset_game()

            # Stockfish reference evaluation
            root_ref = ref_eval.evaluate_root(board)

            # Engine move selection
            t0 = time.perf_counter()
            dec = engine.select_move(board, explicit_budget_ms=1000.0)
            latency = (time.perf_counter() - t0) * 1000.0

            chosen_m = chess.Move.from_uci(dec["move_uci"])
            judgement = ref_eval.judge_move(board, chosen_m, root_ref)

            cpl = judgement.cpl if judgement.cpl is not None else 0
            cpls.append(cpl)
            latencies.append(latency)
            nodes_list.append(dec["total_nodes"])

            if judgement.is_sound_35cp:
                sound_count += 1
            if judgement.is_strict_sound_15cp:
                strict_sound_count += 1
            if judgement.is_severe_blunder:
                severe_blunder_count += 1
            if judgement.is_mate_blunder:
                mate_blunder_count += 1

            var_results.append({
                "pos_id": pos_id,
                "fen": fen,
                "chosen_uci": dec["move_uci"],
                "chosen_san": dec["san"],
                "score_cp": dec["score_cp"],
                "latency_ms": round(latency, 1),
                "nodes": dec["total_nodes"],
                "depth": dec["depth_reached"],
                "judgement": asdict(judgement),
            })

        sound_rate = round(sound_count / len(BENCHMARK_POSITIONS) * 100.0, 1)
        strict_rate = round(strict_sound_count / len(BENCHMARK_POSITIONS) * 100.0, 1)
        median_cpl = round(float(np.median(cpls)), 1)
        mean_cpl = round(float(np.mean(cpls)), 1)
        mean_lat = round(float(np.mean(latencies)), 1)
        mean_nodes = round(float(np.mean(nodes_list)), 1)

        print(f"Results for {var_id}:")
        print(f"  Sound moves (<=35cp): {sound_count}/{len(BENCHMARK_POSITIONS)} ({sound_rate}%)")
        print(f"  Strict sound (<=15cp): {strict_sound_count}/{len(BENCHMARK_POSITIONS)} ({strict_rate}%)")
        print(f"  Severe blunders (>300cp): {severe_blunder_count}")
        print(f"  Mate blunders: {mate_blunder_count}")
        print(f"  Median CPL: {median_cpl} cp | Mean CPL: {mean_cpl} cp")

        summary_rows.append({
            "variant_id": var_id,
            "variant_name": var_name,
            "neural_weight_cp": weight,
            "sound_moves": sound_count,
            "total_positions": len(BENCHMARK_POSITIONS),
            "sound_rate_pct": sound_rate,
            "strict_sound_rate_pct": strict_rate,
            "severe_blunders": severe_blunder_count,
            "mate_blunders": mate_blunder_count,
            "median_cpl": median_cpl,
            "mean_cpl": mean_cpl,
            "mean_latency_ms": mean_lat,
            "mean_nodes": mean_nodes,
        })
        detailed_results[var_id] = var_results

    ref_eval.close()

    # Save CSV
    csv_file = Path("experiments/exp032/evaluator_ablation_results.csv")
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "variant_id",
            "variant_name",
            "neural_weight_cp",
            "sound_moves",
            "total_positions",
            "sound_rate_pct",
            "strict_sound_rate_pct",
            "severe_blunders",
            "mate_blunders",
            "median_cpl",
            "mean_cpl",
            "mean_latency_ms",
            "mean_nodes",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Save detailed JSON
    json_file = Path("experiments/exp032/evaluator_ablation_details.json")
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "summary": summary_rows,
            "details": detailed_results,
        }, f, indent=2)

    print(f"\nAblation study completed. Saved outputs to:")
    print(f"  - {csv_file}")
    print(f"  - {json_file}")


if __name__ == "__main__":
    run_ablation_study()
