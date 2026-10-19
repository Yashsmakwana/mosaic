"""MOSAIC EXP-031: Independent Soundness Audit Script.

Performs rigorous, independent position-by-position chess evaluation using Stockfish 19
at depth 14 to audit the 95.83% soundness claim from EXP-030.
"""

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine
import numpy as np

ENGINE_PATH = r"runtime\engines\stockfish\stockfish\stockfish-windows-x86-64-universal.exe"
POSITIONS_FILE = Path("experiments/exp030/position_results.jsonl")
OUTPUT_CSV = Path("experiments/exp031/position_level_findings.csv")
OUTPUT_STATS = Path("experiments/exp031/soundness_audit_summary.json")


def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Calculates Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    z = 1.95996  # 95% confidence
    p = successes / total
    denom = 1.0 + (z**2) / total
    center = (p + (z**2) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) / total) + (z**2) / (4.0 * (total**2)))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def score_to_cp(score: chess.engine.Score, pov_color: chess.Color) -> int:
    """Converts a chess.engine.Score to centipawns from the perspective of pov_color."""
    pov = score.pov(pov_color)
    if pov.is_mate():
        mate_in = pov.mate()
        if mate_in is not None:
            if mate_in > 0:
                return 10000 - mate_in * 10
            else:
                return -10000 - mate_in * 10
        return -10000
    cp = pov.score()
    return cp if cp is not None else 0


def mcnemar_test(b: int, c: int) -> Tuple[float, float]:
    """Computes McNemar test statistic with continuity correction and exact two-tailed p-value.
    b: Prime success, Baseline fail
    c: Prime fail, Baseline success
    """
    total_disc = b + c
    if total_disc == 0:
        return 0.0, 1.0
    stat = ((abs(b - c) - 1.0) ** 2) / total_disc
    # Exact binomial p-value using math.comb
    k = min(b, c)
    # two-sided p-value: 2 * sum_{i=0}^k comb(n, i) * 0.5^n
    p_val = 2.0 * sum(math.comb(total_disc, i) * (0.5 ** total_disc) for i in range(k + 1))
    p_val = min(1.0, max(0.0, p_val))
    return stat, p_val


def run_independent_audit():
    print("=" * 60)
    print("MOSAIC EXP-031: INDEPENDENT ADVERSARIAL SOUNDNESS AUDIT")
    print("=" * 60)

    if not os.path.exists(ENGINE_PATH):
        raise FileNotFoundError(f"Stockfish engine not found at {ENGINE_PATH}")

    engine = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)
    print(f"Loaded Oracle Engine: {engine.id.get('name', 'Stockfish')}")

    with open(POSITIONS_FILE, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    print(f"Loaded {len(records)} test positions from {POSITIONS_FILE}")

    findings: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records, 1):
        pos_id = rec["position_id"]
        category = rec["category"]
        fen = rec["fen"]
        board = chess.Board(fen)
        turn = board.turn

        prime_move_uci = rec.get("prime_move_uci", "")
        v1_move_uci = rec.get("v1_baseline_move", "")

        # 1. Evaluate root position with Stockfish
        root_info = engine.analyse(board, chess.engine.Limit(depth=14), multipv=3)
        if isinstance(root_info, list):
            best_entry = root_info[0]
            sf_top_moves = [info["pv"][0].uci() for info in root_info if "pv" in info and len(info["pv"]) > 0]
        else:
            best_entry = root_info
            sf_top_moves = [best_entry["pv"][0].uci()] if "pv" in best_entry and len(best_entry["pv"]) > 0 else []

        best_score = score_to_cp(best_entry["score"], turn)
        best_move = sf_top_moves[0] if sf_top_moves else ""

        # 2. Evaluate Prime move
        prime_cpl = 9999
        prime_mate_blunder = False
        prime_severe_blunder = False
        prime_is_legal = False
        prime_eval_cp = -9999

        if prime_move_uci:
            try:
                m_prime = chess.Move.from_uci(prime_move_uci)
                if m_prime in board.legal_moves:
                    prime_is_legal = True
                    b_prime = board.copy(stack=False)
                    b_prime.push(m_prime)
                    # Check opponent mate in 1
                    for opp_m in b_prime.legal_moves:
                        b_prime.push(opp_m)
                        if b_prime.is_checkmate():
                            prime_mate_blunder = True
                            b_prime.pop()
                            break
                        b_prime.pop()

                    p_info = engine.analyse(b_prime, chess.engine.Limit(depth=14))
                    # Score after prime move, evaluated from turn's perspective
                    prime_eval_cp = score_to_cp(p_info["score"], turn)
                    prime_cpl = max(0, best_score - prime_eval_cp)

                    if p_info["score"].pov(not turn).is_mate():
                        m = p_info["score"].pov(not turn).mate()
                        if m is not None and m > 0:  # opponent has mate
                            prime_mate_blunder = True
                            prime_cpl = max(prime_cpl, 5000)

                    if prime_cpl > 300:
                        prime_severe_blunder = True
            except Exception as e:
                print(f"Error evaluating prime move {prime_move_uci}: {e}")

        # 3. Evaluate v1 baseline move
        v1_cpl = 9999
        v1_mate_blunder = False
        v1_severe_blunder = False
        v1_is_legal = False
        v1_eval_cp = -9999

        if v1_move_uci:
            try:
                m_v1 = chess.Move.from_uci(v1_move_uci)
                if m_v1 in board.legal_moves:
                    v1_is_legal = True
                    b_v1 = board.copy(stack=False)
                    b_v1.push(m_v1)
                    for opp_m in b_v1.legal_moves:
                        b_v1.push(opp_m)
                        if b_v1.is_checkmate():
                            v1_mate_blunder = True
                            b_v1.pop()
                            break
                        b_v1.pop()

                    v_info = engine.analyse(b_v1, chess.engine.Limit(depth=14))
                    v1_eval_cp = score_to_cp(v_info["score"], turn)
                    v1_cpl = max(0, best_score - v1_eval_cp)

                    if v_info["score"].pov(not turn).is_mate():
                        m = v_info["score"].pov(not turn).mate()
                        if m is not None and m > 0:
                            v1_mate_blunder = True
                            v1_cpl = max(v1_cpl, 5000)

                    if v1_cpl > 300:
                        v1_severe_blunder = True
            except Exception as e:
                print(f"Error evaluating v1 move {v1_move_uci}: {e}")

        # Record findings
        row = {
            "position_id": pos_id,
            "category": category,
            "turn": "white" if turn == chess.WHITE else "black",
            "fen": fen,
            "best_move_sf": best_move,
            "best_score_cp": best_score,
            "sf_top_3_moves": ";".join(sf_top_moves),
            "prime_move_uci": prime_move_uci,
            "prime_san": rec.get("prime_san", ""),
            "prime_cpl_true": prime_cpl,
            "prime_cpl_reported_exp030": rec.get("cpl", -1),
            "prime_reported_sound_exp030": rec.get("is_sound", False),
            "prime_true_sound_15cp": prime_cpl <= 15,
            "prime_true_sound_25cp": prime_cpl <= 25,
            "prime_true_sound_35cp": prime_cpl <= 35,
            "prime_true_sound_50cp": prime_cpl <= 50,
            "prime_mate_blunder": prime_mate_blunder,
            "prime_severe_blunder": prime_severe_blunder,
            "prime_matches_sf_top1": prime_move_uci == best_move,
            "prime_matches_sf_top3": prime_move_uci in sf_top_moves,
            "v1_baseline_move_uci": v1_move_uci,
            "v1_cpl_true": v1_cpl,
            "v1_true_sound_15cp": v1_cpl <= 15,
            "v1_true_sound_25cp": v1_cpl <= 25,
            "v1_true_sound_35cp": v1_cpl <= 35,
            "v1_true_sound_50cp": v1_cpl <= 50,
            "v1_mate_blunder": v1_mate_blunder,
            "v1_severe_blunder": v1_severe_blunder,
        }
        findings.append(row)

        if idx % 20 == 0 or idx == len(records):
            print(f"  Processed {idx}/{len(records)} positions...")

    engine.quit()

    # Write position-level CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(findings[0].keys()))
        writer.writeheader()
        writer.writerows(findings)
    print(f"Wrote position-level findings to {OUTPUT_CSV}")

    # Compute Statistical Metrics
    N = len(findings)
    prime_sound_35 = sum(1 for r in findings if r["prime_true_sound_35cp"])
    v1_sound_35 = sum(1 for r in findings if r["v1_true_sound_35cp"])

    prime_sound_15 = sum(1 for r in findings if r["prime_true_sound_15cp"])
    prime_sound_25 = sum(1 for r in findings if r["prime_true_sound_25cp"])
    prime_sound_50 = sum(1 for r in findings if r["prime_true_sound_50cp"])

    v1_sound_15 = sum(1 for r in findings if r["v1_true_sound_15cp"])
    v1_sound_25 = sum(1 for r in findings if r["v1_true_sound_25cp"])
    v1_sound_50 = sum(1 for r in findings if r["v1_true_sound_50cp"])

    prime_cpls = [r["prime_cpl_true"] for r in findings]
    v1_cpls = [r["v1_cpl_true"] for r in findings]

    prime_mates = sum(1 for r in findings if r["prime_mate_blunder"])
    v1_mates = sum(1 for r in findings if r["v1_mate_blunder"])

    prime_severes = sum(1 for r in findings if r["prime_severe_blunder"])
    v1_severes = sum(1 for r in findings if r["v1_severe_blunder"])

    # McNemar test for 35cp soundness
    # b: prime sound & v1 unsound; c: prime unsound & v1 sound
    b_35 = sum(1 for r in findings if r["prime_true_sound_35cp"] and not r["v1_true_sound_35cp"])
    c_35 = sum(1 for r in findings if not r["prime_true_sound_35cp"] and r["v1_true_sound_35cp"])
    mc_stat_35, mc_p_35 = mcnemar_test(b_35, c_35)

    ci_prime_35 = wilson_score_interval(prime_sound_35, N)
    ci_v1_35 = wilson_score_interval(v1_sound_35, N)
    ci_prime_mates = wilson_score_interval(prime_mates, N)

    # Discrepancy analysis: EXP-030 claimed 115 sound moves
    claimed_sound = sum(1 for r in findings if r["prime_reported_sound_exp030"])
    false_positives = sum(1 for r in findings if r["prime_reported_sound_exp030"] and not r["prime_true_sound_35cp"])
    false_negatives = sum(1 for r in findings if not r["prime_reported_sound_exp030"] and r["prime_true_sound_35cp"])

    summary = {
        "total_positions": N,
        "exp030_claimed_sound_count": claimed_sound,
        "exp030_claimed_sound_rate": claimed_sound / N,
        "independent_sf_depth": 14,
        "prime_true_sound_35cp_count": prime_sound_35,
        "prime_true_sound_35cp_rate": prime_sound_35 / N,
        "prime_true_sound_35cp_wilson_ci": ci_prime_35,
        "v1_true_sound_35cp_count": v1_sound_35,
        "v1_true_sound_35cp_rate": v1_sound_35 / N,
        "v1_true_sound_35cp_wilson_ci": ci_v1_35,
        "mcnemar_b": b_35,
        "mcnemar_c": c_35,
        "mcnemar_pvalue_35cp": mc_p_35,
        "threshold_sensitivity": {
            "15cp": {
                "prime_rate": prime_sound_15 / N,
                "v1_rate": v1_sound_15 / N,
                "diff": (prime_sound_15 - v1_sound_15) / N,
            },
            "25cp": {
                "prime_rate": prime_sound_25 / N,
                "v1_rate": v1_sound_25 / N,
                "diff": (prime_sound_25 - v1_sound_25) / N,
            },
            "35cp": {
                "prime_rate": prime_sound_35 / N,
                "v1_rate": v1_sound_35 / N,
                "diff": (prime_sound_35 - v1_sound_35) / N,
            },
            "50cp": {
                "prime_rate": prime_sound_50 / N,
                "v1_rate": v1_sound_50 / N,
                "diff": (prime_sound_50 - v1_sound_50) / N,
            },
        },
        "cpl_metrics": {
            "prime_median_cpl": float(np.median(prime_cpls)),
            "prime_mean_cpl": float(np.mean(prime_cpls)),
            "prime_p90_cpl": float(np.percentile(prime_cpls, 90)),
            "prime_max_cpl": float(np.max(prime_cpls)),
            "v1_median_cpl": float(np.median(v1_cpls)),
            "v1_mean_cpl": float(np.mean(v1_cpls)),
            "v1_p90_cpl": float(np.percentile(v1_cpls, 90)),
            "v1_max_cpl": float(np.max(v1_cpls)),
        },
        "blunder_metrics": {
            "prime_mate_blunders": prime_mates,
            "prime_mate_blunder_rate": prime_mates / N,
            "prime_mate_blunder_ci": ci_prime_mates,
            "v1_mate_blunders": v1_mates,
            "v1_mate_blunder_rate": v1_mates / N,
            "prime_severe_blunders": prime_severes,
            "prime_severe_blunder_rate": prime_severes / N,
            "v1_severe_blunders": v1_severes,
            "v1_severe_blunder_rate": v1_severes / N,
        },
        "heuristic_bias_audit": {
            "claimed_sound_in_exp030": claimed_sound,
            "true_sound_under_sf14": prime_sound_35,
            "heuristic_false_positives": false_positives,
            "heuristic_false_negatives": false_negatives,
            "inflation_magnitude_percentage_points": (claimed_sound - prime_sound_35) / N * 100.0,
        },
    }

    with open(OUTPUT_STATS, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote summary metrics to {OUTPUT_STATS}")

    print("\n" + "=" * 60)
    print("AUDIT FINDINGS SUMMARY:")
    print(f"  EXP-030 Claimed Sound Moves: {claimed_sound}/120 ({claimed_sound/N*100:.2f}%)")
    print(
        f"  TRUE Stockfish 14 Sound Moves (<=35cp): {prime_sound_35}/120 ({prime_sound_35/N*100:.2f}%) [95% CI: {ci_prime_35[0]*100:.1f}% - {ci_prime_35[1]*100:.1f}%]"
    )
    print(
        f"  V1 Baseline Sound Moves (<=35cp): {v1_sound_35}/120 ({v1_sound_35/N*100:.2f}%) [95% CI: {ci_v1_35[0]*100:.1f}% - {ci_v1_35[1]*100:.1f}%]"
    )
    print(f"  Paired Improvement: {(prime_sound_35 - v1_sound_35)/N*100:+.2f}% (McNemar p = {mc_p_35:.5f})")
    print(
        f"  Heuristic Inflation: +{summary['heuristic_bias_audit']['inflation_magnitude_percentage_points']:.2f}% percentage points"
    )
    print(f"  False Positives (moves claimed sound but CPL > 35cp): {false_positives}/120")
    print(f"  Prime Mate Blunders: {prime_mates}/120 ({prime_mates/N*100:.2f}%)")
    print(f"  Prime Severe Blunders (>300cp): {prime_severes}/120 ({prime_severes/N*100:.2f}%)")
    print(f"  Prime Median CPL: {summary['cpl_metrics']['prime_median_cpl']:.1f} cp vs V1 {summary['cpl_metrics']['v1_median_cpl']:.1f} cp")
    print("=" * 60)


if __name__ == "__main__":
    run_independent_audit()
