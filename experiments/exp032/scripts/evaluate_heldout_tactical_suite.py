"""MOSAIC EXP-032: Held-Out Adversarial Tactical Suite Evaluator.

Evaluates 80 fresh, held-out tactical positions comparing:
1. Frozen MOSAIC v1.0.0 Baseline
2. Remediated MOSAIC Prime v1.1 Candidate

Each move is judged against Stockfish 19 Depth 14 ground truth (multipv=3).
Outputs:
- experiments/exp032/tactical_suite_results.jsonl
- experiments/exp032/tactical_suite_summary.json
"""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import chess
import numpy as np

# Ensure scripts dir is on sys.path for reference_evaluator
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path("releases/mosaic-v1.0.0/src").resolve()))
from reference_evaluator import ReferenceEvaluator
from mosaic_v1_engine import MosaicEngine
from mosaic.prime.prime_engine import MosaicPrimeEngine
from mosaic.prime.evaluator import PrimeNeuralEvaluator

MANIFEST_PATH = Path("experiments/exp032/tactical_suite_manifest.json")
OUTPUT_JSONL = Path("experiments/exp032/tactical_suite_results.jsonl")
OUTPUT_SUMMARY = Path("experiments/exp032/tactical_suite_summary.json")


def evaluate_tactical_suite():
    print("=" * 60)
    print("MOSAIC EXP-032: HELD-OUT ADVERSARIAL TACTICAL SUITE EVALUATION")
    print("=" * 60)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        positions = json.load(f)

    print(f"Loaded {len(positions)} positions from {MANIFEST_PATH}")

    ref_eval = ReferenceEvaluator()
    print("Stockfish 19 Reference Evaluator initialized at Depth 14.")

    # 1. Initialize Frozen v1.0.0 Baseline
    print("Loading Frozen MOSAIC v1.0.0 Baseline...")
    v1_engine = MosaicEngine.load_default(base_dir=Path("releases/mosaic-v1.0.0"))

    # 2. Initialize Remediated Prime v1.1 Candidate
    print("Loading Remediated MOSAIC Prime v1.1 Candidate (weight=100 cp)...")
    prime_evaluator = PrimeNeuralEvaluator.from_checkpoint(
        "releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt",
        neural_weight_cp=100.0,
    )
    prime_engine = MosaicPrimeEngine(
        evaluator=prime_evaluator,
        min_budget_ms=100.0,
        max_budget_ms=1000.0,
        creative_mode="competitive",
    )

    results: List[Dict[str, Any]] = []

    # Telemetry trackers
    v1_sound = 0
    v1_strict = 0
    v1_severe = 0
    v1_mate_blunders = 0
    v1_cpls = []
    v1_latencies = []

    prime_sound = 0
    prime_strict = 0
    prime_severe = 0
    prime_mate_blunders = 0
    prime_cpls = []
    prime_latencies = []
    prime_nodes = []

    mate_in_1_total = 0
    v1_m1_hits = 0
    prime_m1_hits = 0

    mate_threat_total = 0
    v1_mthreat_defended = 0
    prime_mthreat_defended = 0

    for idx, pos in enumerate(positions, 1):
        pos_id = pos["id"]
        cat = pos["category"]
        fen = pos["fen"]
        board = chess.Board(fen)

        # Ground truth evaluation
        root_ref = ref_eval.evaluate_root(board)

        has_mate_in_1 = root_ref.best_score_type == "mate" and root_ref.best_score_val == 1
        if has_mate_in_1:
            mate_in_1_total += 1

        is_mating_defense = cat in {"mating_threat_defense", "perpetual_defense"}
        if is_mating_defense:
            mate_threat_total += 1

        # 1. Evaluate Frozen v1.0.0
        t0_v1 = time.perf_counter()
        v1_res = v1_engine.select_move(board)
        v1_lat = (time.perf_counter() - t0_v1) * 1000.0
        v1_m = chess.Move.from_uci(v1_res["move_uci"])
        v1_judge = ref_eval.judge_move(board, v1_m, root_ref)

        v1_cpl = v1_judge.cpl if v1_judge.cpl is not None else 0
        v1_cpls.append(v1_cpl)
        v1_latencies.append(v1_lat)
        if v1_judge.is_sound_35cp:
            v1_sound += 1
        if v1_judge.is_strict_sound_15cp:
            v1_strict += 1
        if v1_judge.is_severe_blunder:
            v1_severe += 1
        if v1_judge.is_mate_blunder:
            v1_mate_blunders += 1
        if has_mate_in_1 and v1_judge.matches_best_move:
            v1_m1_hits += 1
        if is_mating_defense and not v1_judge.is_severe_blunder and not v1_judge.is_mate_blunder:
            v1_mthreat_defended += 1

        # 2. Evaluate Prime v1.1 Candidate
        prime_evaluator.clear_cache()
        prime_engine.reset_game()
        t0_p = time.perf_counter()
        prime_res = prime_engine.select_move(board, explicit_budget_ms=1000.0)
        prime_lat = (time.perf_counter() - t0_p) * 1000.0
        prime_m = chess.Move.from_uci(prime_res["move_uci"])
        prime_judge = ref_eval.judge_move(board, prime_m, root_ref)

        prime_cpl = prime_judge.cpl if prime_judge.cpl is not None else 0
        prime_cpls.append(prime_cpl)
        prime_latencies.append(prime_lat)
        prime_nodes.append(prime_res["total_nodes"])
        if prime_judge.is_sound_35cp:
            prime_sound += 1
        if prime_judge.is_strict_sound_15cp:
            prime_strict += 1
        if prime_judge.is_severe_blunder:
            prime_severe += 1
        if prime_judge.is_mate_blunder:
            prime_mate_blunders += 1
        if has_mate_in_1 and prime_judge.matches_best_move:
            prime_m1_hits += 1
        if is_mating_defense and not prime_judge.is_severe_blunder and not prime_judge.is_mate_blunder:
            prime_mthreat_defended += 1

        rec = {
            "id": pos_id,
            "category": cat,
            "fen": fen,
            "root_reference": asdict(root_ref),
            "v1_baseline": {
                "move_uci": v1_res["move_uci"],
                "san": v1_res.get("san"),
                "latency_ms": round(v1_lat, 1),
                "judgement": asdict(v1_judge),
            },
            "prime_v1_1": {
                "move_uci": prime_res["move_uci"],
                "san": prime_res.get("san"),
                "depth": prime_res["depth_reached"],
                "nodes": prime_res["total_nodes"],
                "latency_ms": round(prime_lat, 1),
                "judgement": asdict(prime_judge),
            },
        }
        results.append(rec)

        if idx % 10 == 0 or idx == len(positions):
            print(f"[{idx:2d}/{len(positions)}] Evaluated {pos_id:18} | Prime sound: {prime_sound}/{idx} | v1 sound: {v1_sound}/{idx}")

    ref_eval.close()

    # Save JSONL results
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Compute summary metrics
    n = len(positions)
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_positions": n,
        "oracle_depth": 14,
        "metrics": {
            "v1_baseline": {
                "sound_moves": v1_sound,
                "sound_rate_pct": round(v1_sound / n * 100.0, 2),
                "strict_sound_moves": v1_strict,
                "strict_sound_rate_pct": round(v1_strict / n * 100.0, 2),
                "severe_blunders": v1_severe,
                "severe_blunder_rate_pct": round(v1_severe / n * 100.0, 2),
                "mate_blunders": v1_mate_blunders,
                "median_cpl": round(float(np.median(v1_cpls)), 1),
                "mean_cpl": round(float(np.mean(v1_cpls)), 1),
                "mean_latency_ms": round(float(np.mean(v1_latencies)), 1),
                "mate_in_1_execution_rate": round(v1_m1_hits / max(1, mate_in_1_total) * 100.0, 1),
                "mating_threat_defense_rate": round(v1_mthreat_defended / max(1, mate_threat_total) * 100.0, 1),
            },
            "prime_v1_1": {
                "sound_moves": prime_sound,
                "sound_rate_pct": round(prime_sound / n * 100.0, 2),
                "strict_sound_moves": prime_strict,
                "strict_sound_rate_pct": round(prime_strict / n * 100.0, 2),
                "severe_blunders": prime_severe,
                "severe_blunder_rate_pct": round(prime_severe / n * 100.0, 2),
                "mate_blunders": prime_mate_blunders,
                "median_cpl": round(float(np.median(prime_cpls)), 1),
                "mean_cpl": round(float(np.mean(prime_cpls)), 1),
                "mean_latency_ms": round(float(np.mean(prime_latencies)), 1),
                "mean_nodes": round(float(np.mean(prime_nodes)), 1),
                "mate_in_1_execution_rate": round(prime_m1_hits / max(1, mate_in_1_total) * 100.0, 1),
                "mating_threat_defense_rate": round(prime_mthreat_defended / max(1, mate_threat_total) * 100.0, 1),
            },
        },
    }

    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("HELD-OUT TACTICAL SUITE SUMMARY")
    print("=" * 60)
    print(f"Total Positions: {n}")
    print(f"Frozen v1.0.0 Sound Moves:   {v1_sound}/{n} ({summary['metrics']['v1_baseline']['sound_rate_pct']}%) | Median CPL: {summary['metrics']['v1_baseline']['median_cpl']} cp | Severe Blunders: {v1_severe}")
    print(f"Prime v1.1 Sound Moves:      {prime_sound}/{n} ({summary['metrics']['prime_v1_1']['sound_rate_pct']}%) | Median CPL: {summary['metrics']['prime_v1_1']['median_cpl']} cp | Severe Blunders: {prime_severe}")
    print(f"Saved results to {OUTPUT_JSONL}")
    print(f"Saved summary to {OUTPUT_SUMMARY}")


if __name__ == "__main__":
    evaluate_tactical_suite()
