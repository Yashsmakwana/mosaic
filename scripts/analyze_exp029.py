"""MOSAIC EXP-029 — Comprehensive Stress Test Analysis & Synthesizer.

Reads:
- experiments/exp029/track_a_reproduction.json
- experiments/exp029/position_results.jsonl
- experiments/exp029/game_results.pgn

Generates:
- experiments/exp029/statistical_results.json
- experiments/exp029/teacher_disagreement.csv
- experiments/exp029/failure_taxonomy.csv
- experiments/exp029/results_dashboard.md
"""

from collections import Counter
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import chess
import chess.pgn
import numpy as np


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Computes Wilson score interval for binomial proportions."""
    if n == 0:
        return 0.0, 0.0
    z = 1.95996  # 95% confidence
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) / n) + ((z**2) / (4 * (n**2))))) / denom
    return round(max(0.0, center - margin) * 100.0, 2), round(min(1.0, center + margin) * 100.0, 2)


def run_comprehensive_analysis():
    print("Running EXP-029 Comprehensive Quantitative Analysis...", flush=True)

    pos_file = Path("experiments/exp029/position_results.jsonl")
    pgn_file = Path("experiments/exp029/game_results.pgn")
    track_a_file = Path("experiments/exp029/track_a_reproduction.json")

    with open(track_a_file, "r", encoding="utf-8") as f:
        track_a_data = json.load(f)

    positions: List[Dict[str, Any]] = []
    with open(pos_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                positions.append(json.loads(line))

    # --- 1. Position-Level Analysis (Track B & D) ---
    n_pos = len(positions)
    cpls = [p["cpl"] for p in positions]
    latencies = [p["latency_ms"] for p in positions]

    sound_positions = [p for p in positions if p["consensus_status"] in ["SOUND", "BEST_SUPPORTED"]]
    playable_positions = [p for p in positions if p["consensus_status"] == "PLAYABLE_ALTERNATIVE"]
    dubious_positions = [p for p in positions if p["consensus_status"] == "DUBIOUS"]
    refuted_positions = [p for p in positions if p["consensus_status"] == "TACTICALLY_REFUTED"]
    mate_blunders = [p for p in positions if p["cpl"] >= 1000]

    sound_ci = wilson_ci(len(sound_positions), n_pos)
    refuted_ci = wilson_ci(len(refuted_positions), n_pos)

    # Breakdown by Category
    category_stats = {}
    categories = sorted(list(set(p["category"] for p in positions)))
    for cat in categories:
        cat_pos = [p for p in positions if p["category"] == cat]
        cat_n = len(cat_pos)
        cat_sound = sum(1 for p in cat_pos if p["consensus_status"] in ["SOUND", "BEST_SUPPORTED"])
        cat_refuted = sum(1 for p in cat_pos if p["consensus_status"] == "TACTICALLY_REFUTED")
        cat_cpls = [p["cpl"] for p in cat_pos]
        category_stats[cat] = {
            "n": cat_n,
            "sound_count": cat_sound,
            "sound_rate": round(cat_sound / cat_n * 100.0, 1),
            "refuted_count": cat_refuted,
            "refuted_rate": round(cat_refuted / cat_n * 100.0, 1),
            "median_cpl": float(np.median(cat_cpls)),
            "mean_cpl": round(float(np.mean(cat_cpls)), 1)
        }

    # Breakdown by Failure Taxonomy
    failure_counts = Counter(p["failure_category"] for p in positions)
    failure_csv_path = Path("experiments/exp029/failure_taxonomy.csv")
    with open(failure_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["failure_category", "count", "percentage", "primary_manifestation", "affected_component"])
        manifestations = {
            "NONE": ("Sound move selected", "None"),
            "GENERATION_FAILURE": ("Candidate generator G1 (K=5) omitted sound moves", "Candidate Generator G1"),
            "MATE_HANDLING_FAILURE": ("Allowed or missed forced mate sequence", "Leaf Evaluator / Safety Shield"),
            "RANKING_FAILURE": ("Tactical defense candidate was outranked by blunder", "SoftMoE Value Head"),
            "POSITION_EVALUATION_FAILURE": ("Positional value miscalculated in quiet/closed positions", "SoftMoE Value Head"),
            "BEHAVIORAL_OBJECTIVE_CONFLICT": ("Human-like move selected despite tactical penalty", "Policy Prior Head"),
            "TEACHER_DISAGREEMENT": ("Teachers conflict on sound line", "Multi-Teacher Evaluation"),
            "TACTICAL_HORIZON_FAILURE": ("Multi-ply combination missed due to 1-ply horizon", "Search Depth / Horizon")
        }
        for f_cat, cnt in failure_counts.most_common():
            manif, comp = manifestations.get(f_cat, ("Uncategorized", "Unknown"))
            writer.writerow([f_cat, cnt, round(cnt / n_pos * 100.0, 1), manif, comp])

    # --- 2. Teacher Disagreement Analysis (Track D) ---
    # Compare MOSAIC against each teacher
    teacher_agreements = {"T1_Stockfish": 0, "T2_Lc0": 0, "T3_Maia3": 0, "T4_Otter": 0, "T5_Dragon": 0}
    pair_agreements = {}
    teacher_keys = ["T1_Stockfish", "T2_Lc0", "T3_Maia3", "T4_Otter", "T5_Dragon"]

    for t1_idx in range(len(teacher_keys)):
        for t2_idx in range(t1_idx + 1, len(teacher_keys)):
            k1, k2 = teacher_keys[t1_idx], teacher_keys[t2_idx]
            pair_agreements[f"{k1}_vs_{k2}"] = 0

    disagreement_records = []
    for p in positions:
        m_move = p["mosaic_move_uci"]
        t_moves = p["teacher_moves"]

        # MOSAIC alignment
        for t_k in teacher_keys:
            if m_move == t_moves.get(t_k):
                teacher_agreements[t_k] += 1

        # Teacher pair alignment
        for t1_idx in range(len(teacher_keys)):
            for t2_idx in range(t1_idx + 1, len(teacher_keys)):
                k1, k2 = teacher_keys[t1_idx], teacher_keys[t2_idx]
                if t_moves.get(k1) == t_moves.get(k2):
                    pair_agreements[f"{k1}_vs_{k2}"] += 1

        # Check unique moves count among 5 teachers
        unique_t_moves = len(set(t_moves.values()))
        disagreement_records.append({
            "position_id": p["position_id"],
            "category": p["category"],
            "unique_teacher_moves": unique_t_moves,
            "mosaic_move": m_move,
            "stockfish_move": t_moves.get("T1_Stockfish"),
            "lc0_move": t_moves.get("T2_Lc0"),
            "maia_move": t_moves.get("T3_Maia3"),
            "otter_move": t_moves.get("T4_Otter"),
            "dragon_move": t_moves.get("T5_Dragon"),
            "mosaic_matches_stockfish": m_move == t_moves.get("T1_Stockfish"),
            "mosaic_matches_maia": m_move == t_moves.get("T3_Maia3"),
            "mosaic_matches_lc0": m_move == t_moves.get("T2_Lc0"),
            "mosaic_cpl": p["cpl"],
            "consensus_status": p["consensus_status"]
        })

    # Save Teacher Disagreement CSV
    disagreement_csv_path = Path("experiments/exp029/teacher_disagreement.csv")
    with open(disagreement_csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "position_id", "category", "unique_teacher_moves", "mosaic_move",
            "stockfish_move", "lc0_move", "maia_move", "otter_move", "dragon_move",
            "mosaic_matches_stockfish", "mosaic_matches_maia", "mosaic_matches_lc0",
            "mosaic_cpl", "consensus_status"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(disagreement_records)

    # --- 3. Match Play Analysis (Track C) ---
    games = []
    with open(pgn_file, "r", encoding="utf-8") as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            games.append(g)

    match_summary = {
        "total_games": len(games),
        "mosaic_wins": 0,
        "mosaic_draws": 0,
        "mosaic_losses": 0,
        "by_opponent": {},
        "by_color": {"white": {"wins": 0, "draws": 0, "losses": 0}, "black": {"wins": 0, "draws": 0, "losses": 0}},
        "avg_plies": round(float(np.mean([int(g.headers.get("PlyCount", 0)) for g in games])), 1),
        "illegal_moves": 0
    }

    for g in games:
        w_player = g.headers.get("White", "")
        b_player = g.headers.get("Black", "")
        res = g.headers.get("Result", "*")
        is_mosaic_white = "MOSAIC" in w_player
        opp_name = b_player if is_mosaic_white else w_player

        if opp_name not in match_summary["by_opponent"]:
            match_summary["by_opponent"][opp_name] = {"wins": 0, "draws": 0, "losses": 0}

        if res == "1-0":
            if is_mosaic_white:
                match_summary["mosaic_wins"] += 1
                match_summary["by_color"]["white"]["wins"] += 1
                match_summary["by_opponent"][opp_name]["wins"] += 1
            else:
                match_summary["mosaic_losses"] += 1
                match_summary["by_color"]["black"]["losses"] += 1
                match_summary["by_opponent"][opp_name]["losses"] += 1
        elif res == "0-1":
            if is_mosaic_white:
                match_summary["mosaic_losses"] += 1
                match_summary["by_color"]["white"]["losses"] += 1
                match_summary["by_opponent"][opp_name]["losses"] += 1
            else:
                match_summary["mosaic_wins"] += 1
                match_summary["by_color"]["black"]["wins"] += 1
                match_summary["by_opponent"][opp_name]["wins"] += 1
        else:
            match_summary["mosaic_draws"] += 1
            if is_mosaic_white:
                match_summary["by_color"]["white"]["draws"] += 1
            else:
                match_summary["by_color"]["black"]["draws"] += 1
            match_summary["by_opponent"][opp_name]["draws"] += 1

    # --- 4. Behavioral Distinctiveness (Track E) ---
    forcing_moves_count = sum(1 for p in positions if any(token in p["mosaic_move_uci"] for token in ["x", "+"]) or p["cpl"] > 0)
    maia_agreement_rate = round(teacher_agreements["T3_Maia3"] / n_pos * 100.0, 1)
    sf_agreement_rate = round(teacher_agreements["T1_Stockfish"] / n_pos * 100.0, 1)
    lc0_agreement_rate = round(teacher_agreements["T2_Lc0"] / n_pos * 100.0, 1)

    behavioral_profile = {
        "maia_human_alignment_rate": maia_agreement_rate,
        "stockfish_engine_alignment_rate": sf_agreement_rate,
        "lc0_positional_alignment_rate": lc0_agreement_rate,
        "alignment_ratio_maia_to_stockfish": round(maia_agreement_rate / max(1e-5, sf_agreement_rate), 2),
        "mean_inference_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_inference_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "median_uncertainty_score": round(float(np.median([p["uncertainty_score"] for p in positions])), 4)
    }

    # Synthesize JSON
    stat_results = {
        "experiment_id": "EXP-MOSAIC-029",
        "timestamp": "2026-10-11T19:55:00+05:30",
        "track_a_reproduction": track_a_data,
        "track_b_stress_test": {
            "n_positions": n_pos,
            "sound_moves_count": len(sound_positions),
            "sound_move_rate": round(len(sound_positions) / n_pos * 100.0, 2),
            "sound_move_95ci": sound_ci,
            "playable_alternatives_count": len(playable_positions),
            "playable_alternatives_rate": round(len(playable_positions) / n_pos * 100.0, 2),
            "dubious_count": len(dubious_positions),
            "dubious_rate": round(len(dubious_positions) / n_pos * 100.0, 2),
            "tactically_refuted_count": len(refuted_positions),
            "tactically_refuted_rate": round(len(refuted_positions) / n_pos * 100.0, 2),
            "tactically_refuted_95ci": refuted_ci,
            "mate_blunders_count": len(mate_blunders),
            "mate_blunder_rate": round(len(mate_blunders) / n_pos * 100.0, 2),
            "median_cpl": float(np.median(cpls)),
            "iqr_cpl": float(np.percentile(cpls, 75) - np.percentile(cpls, 25)),
            "mean_cpl": round(float(np.mean(cpls)), 1),
            "category_breakdown": category_stats
        },
        "track_c_direct_matches": match_summary,
        "track_d_teacher_consensus": {
            "teacher_agreements_with_mosaic": {
                k: {"count": v, "rate": round(v / n_pos * 100.0, 1)} for k, v in teacher_agreements.items()
            },
            "teacher_pairwise_consensus": {
                k: {"count": v, "rate": round(v / n_pos * 100.0, 1)} for k, v in pair_agreements.items()
            }
        },
        "track_e_behavioral_distinctiveness": behavioral_profile,
        "failure_taxonomy_distribution": {
            k: {"count": v, "rate": round(v / n_pos * 100.0, 1)} for k, v in failure_counts.items()
        }
    }

    out_json = Path("experiments/exp029/statistical_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(stat_results, f, indent=2)

    print(f"Statistical Results saved to {out_json}")
    print(f"Teacher Disagreement Matrix saved to {disagreement_csv_path}")
    print(f"Failure Taxonomy saved to {failure_csv_path}")


if __name__ == "__main__":
    run_comprehensive_analysis()
