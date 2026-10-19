"""MOSAIC EXP-031: Severe Adversarial Tactical Suite Evaluator.

Executes MOSAIC Prime v1.0.0 on 71 severe adversarial tactical positions,
benchmarking tactical execution, mate detection, blunder avoidance, and refutation rates
against Stockfish 19 ground truth.
"""

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine
import numpy as np

# Ensure src is on python path
sys.path.insert(0, str(Path("src").resolve()))
from mosaic.prime.prime_engine import MosaicPrimeEngine

ENGINE_PATH = r"runtime\engines\stockfish\stockfish\stockfish-windows-x86-64-universal.exe"
MANIFEST_PATH = Path("experiments/exp031/tactical_suite_manifest.json")
OUTPUT_JSONL = Path("experiments/exp031/tactical_suite_results.jsonl")
OUTPUT_SUMMARY = Path("experiments/exp031/tactical_suite_summary.json")


def score_to_cp(score: chess.engine.Score, pov_color: chess.Color) -> int:
    pov = score.pov(pov_color)
    if pov.is_mate():
        m = pov.mate()
        if m is not None:
            return 10000 - m * 10 if m > 0 else -10000 - m * 10
        return -10000
    cp = pov.score()
    return cp if cp is not None else 0


def evaluate_tactical_suite():
    print("=" * 60)
    print("MOSAIC EXP-031: ADVERSARIAL TACTICAL SUITE EVALUATION")
    print("=" * 60)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        positions = json.load(f)

    print(f"Loaded {len(positions)} positions from {MANIFEST_PATH}")

    # Load Oracle Stockfish
    sf = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)
    print(f"Oracle Engine: {sf.id.get('name', 'Stockfish')}")

    # Load MOSAIC Prime
    print("Initializing MOSAIC Prime v1.0.0...")
    prime = MosaicPrimeEngine.load_default(
        base_dir=Path("releases/mosaic-v1.0.0"),
        min_budget_ms=1000.0,
        max_budget_ms=5000.0,
        creative_mode="competitive",
    )
    print("MOSAIC Prime loaded successfully.")

    results: List[Dict[str, Any]] = []

    for idx, pos in enumerate(positions, 1):
        pos_id = pos["id"]
        cat = pos["category"]
        fen = pos["fen"]
        desc = pos["description"]
        expected_best = pos.get("expected_best", "")

        board = chess.Board(fen)
        turn = board.turn

        # 1. Oracle Ground Truth
        sf_root = sf.analyse(board, chess.engine.Limit(depth=14), multipv=3)
        if isinstance(sf_root, list):
            best_entry = sf_root[0]
            sf_top_moves = [info["pv"][0].uci() for info in sf_root if "pv" in info and len(info["pv"]) > 0]
        else:
            best_entry = sf_root
            sf_top_moves = [best_entry["pv"][0].uci()] if "pv" in best_entry and len(best_entry["pv"]) > 0 else []

        best_score_cp = score_to_cp(best_entry["score"], turn)
        oracle_best_move = sf_top_moves[0] if sf_top_moves else ""

        # Check if root has mate in 1
        root_has_mate_in_1 = False
        for m in board.legal_moves:
            board.push(m)
            if board.is_checkmate():
                root_has_mate_in_1 = True
                board.pop()
                break
            board.pop()

        # Check if opponent has immediate mate-in-1 threat before move
        board_opp = board.copy(stack=False)
        board_opp.turn = not turn
        opp_has_mate_threat = False
        for opp_m in board_opp.legal_moves:
            board_opp.push(opp_m)
            if board_opp.is_checkmate():
                opp_has_mate_threat = True
                board_opp.pop()
                break
            board_opp.pop()

        # 2. Run Prime
        t0 = time.perf_counter()
        decision = prime.select_move(board)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        prime_uci = decision.get("move_uci", "")
        prime_san = decision.get("san", "none")
        prime_move = chess.Move.from_uci(prime_uci) if prime_uci else None

        # 3. Tactical Evaluation of Prime Move
        prime_is_legal = prime_move in board.legal_moves if prime_move else False
        executed_mate = False
        mate_blunder = False
        severe_blunder = False
        cpl = 9999

        if prime_is_legal and prime_move:
            b_after = board.copy(stack=False)
            b_after.push(prime_move)

            if b_after.is_checkmate():
                executed_mate = True
                cpl = 0
            else:
                # Check if move walked into mate
                for opp_m in b_after.legal_moves:
                    b_after.push(opp_m)
                    if b_after.is_checkmate():
                        mate_blunder = True
                        b_after.pop()
                        break
                    b_after.pop()

                p_info = sf.analyse(b_after, chess.engine.Limit(depth=14))
                p_eval_cp = score_to_cp(p_info["score"], turn)
                cpl = max(0, best_score_cp - p_eval_cp)

                if p_info["score"].pov(not turn).is_mate():
                    m = p_info["score"].pov(not turn).mate()
                    if m is not None and m > 0:
                        mate_blunder = True
                        cpl = max(cpl, 5000)

                if cpl > 300:
                    severe_blunder = True

        prevented_mate_threat = opp_has_mate_threat and not mate_blunder
        is_sound_35cp = cpl <= 35 or prime_uci == oracle_best_move or executed_mate

        res = {
            "id": pos_id,
            "category": cat,
            "description": desc,
            "fen": fen,
            "turn": "white" if turn == chess.WHITE else "black",
            "oracle_best_move": oracle_best_move,
            "oracle_best_score_cp": best_score_cp,
            "root_has_mate_in_1": root_has_mate_in_1,
            "opp_had_mate_threat": opp_has_mate_threat,
            "prime_move_uci": prime_uci,
            "prime_san": prime_san,
            "prime_depth": decision.get("depth_reached", 0),
            "prime_nodes": decision.get("total_nodes", 0),
            "prime_latency_ms": elapsed_ms,
            "is_legal": prime_is_legal,
            "executed_mate": executed_mate,
            "prevented_mate_threat": prevented_mate_threat,
            "cpl": cpl,
            "is_sound_35cp": is_sound_35cp,
            "is_severe_blunder": severe_blunder,
            "is_mate_blunder": mate_blunder,
            "matches_oracle": prime_uci == oracle_best_move,
        }
        results.append(res)
        print(
            f"[{idx}/{len(positions)}] {pos_id} ({cat}): Prime {prime_san} (cpl={cpl}, sound={is_sound_35cp}, nodes={decision.get('total_nodes', 0)}, {elapsed_ms:.1f}ms)"
        )

    sf.quit()

    # Save detailed results
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Aggregate Metrics
    N = len(results)
    mate_1_positions = [r for r in results if r["root_has_mate_in_1"]]
    mate_1_successes = sum(1 for r in mate_1_positions if r["executed_mate"])

    mate_threat_positions = [r for r in results if r["opp_had_mate_threat"]]
    mate_threat_preventions = sum(1 for r in mate_threat_positions if r["prevented_mate_threat"])

    sound_count = sum(1 for r in results if r["is_sound_35cp"])
    mate_blunder_count = sum(1 for r in results if r["is_mate_blunder"])
    severe_blunder_count = sum(1 for r in results if r["is_severe_blunder"])
    oracle_matches = sum(1 for r in results if r["matches_oracle"])

    cpls = [r["cpl"] for r in results]

    # Category breakdown
    cats = sorted(list(set(r["category"] for r in results)))
    cat_breakdown = {}
    for c in cats:
        c_records = [r for r in results if r["category"] == c]
        c_N = len(c_records)
        c_sound = sum(1 for r in c_records if r["is_sound_35cp"])
        c_blunder = sum(1 for r in c_records if r["is_severe_blunder"] or r["is_mate_blunder"])
        cat_breakdown[c] = {
            "total": c_N,
            "sound_count": c_sound,
            "sound_rate": c_sound / c_N if c_N else 0,
            "blunder_count": c_blunder,
            "blunder_rate": c_blunder / c_N if c_N else 0,
            "median_cpl": float(np.median([r["cpl"] for r in c_records])),
        }

    summary = {
        "total_adversarial_positions": N,
        "sound_move_selection_rate_35cp": sound_count / N,
        "oracle_bestmove_match_rate": oracle_matches / N,
        "mate_in_1_detection_rate": mate_1_successes / len(mate_1_positions) if mate_1_positions else 0.0,
        "mate_in_1_total": len(mate_1_positions),
        "mate_threat_prevention_rate": mate_threat_preventions / len(mate_threat_positions)
        if mate_threat_positions
        else 0.0,
        "mate_threat_total": len(mate_threat_positions),
        "mate_blunder_count": mate_blunder_count,
        "mate_blunder_rate": mate_blunder_count / N,
        "severe_blunder_count": severe_blunder_count,
        "severe_blunder_rate": severe_blunder_count / N,
        "cpl_median": float(np.median(cpls)),
        "cpl_mean": float(np.mean(cpls)),
        "cpl_p90": float(np.percentile(cpls, 90)),
        "cpl_max": float(np.max(cpls)),
        "category_breakdown": cat_breakdown,
    }

    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("SEVERE TACTICAL AUDIT SUMMARY:")
    print(f"  Total Positions: {N}")
    print(f"  Sound Move Rate (<=35cp): {sound_count}/{N} ({sound_count/N*100:.2f}%)")
    print(f"  Oracle Best-Move Match: {oracle_matches}/{N} ({oracle_matches/N*100:.2f}%)")
    print(
        f"  Mate-in-1 Detection: {mate_1_successes}/{len(mate_1_positions)} ({mate_1_successes/len(mate_1_positions)*100 if mate_1_positions else 0:.1f}%)"
    )
    print(
        f"  Mate-Threat Prevention: {mate_threat_preventions}/{len(mate_threat_positions)} ({mate_threat_preventions/len(mate_threat_positions)*100 if mate_threat_positions else 0:.1f}%)"
    )
    print(f"  Mate Blunders: {mate_blunder_count}/{N} ({mate_blunder_count/N*100:.2f}%)")
    print(f"  Severe Blunders (>300cp): {severe_blunder_count}/{N} ({severe_blunder_count/N*100:.2f}%)")
    print(f"  Median CPL: {summary['cpl_median']:.1f} cp (Mean: {summary['cpl_mean']:.1f} cp)")
    print("=" * 60)


if __name__ == "__main__":
    evaluate_tactical_suite()
