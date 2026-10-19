"""Statistical analysis suite and hypothesis testing for MOSAIC Experiment 004.

Tests:
- H1: Defensive Narrowness vs Human Defensive Gap within sound moves (CPL <= 25)
- H2: Maia-3 vs Stockfish predictive accuracy for actual human defenses
- H3: SF-vs-Maia disagreement as a marker of human behavioral divergence
- H4: High-challenge sound alternatives vs Stockfish #1 on human response difficulty
"""

import math
from pathlib import Path
import statistics
from typing import Any, Dict, List, Optional, Tuple

from mosaic.counterfactual.multi_specialist import MultiSpecialistResponseRecord


def pearson_corr(x: List[float], y: List[float]) -> float:
    """Calculate Pearson correlation coefficient between two equal-length lists."""
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    mean_x = statistics.mean(x)
    mean_y = statistics.mean(y)
    num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    den_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
    den_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return round(num / (den_x * den_y), 4)


def spearman_rank_corr(x: List[float], y: List[float]) -> float:
    """Calculate Spearman rank correlation coefficient."""
    if len(x) != len(y) or len(x) < 2:
        return 0.0

    def get_ranks(seq: List[float]) -> List[float]:
        sorted_indices = sorted(range(len(seq)), key=lambda i: seq[i])
        ranks = [0.0] * len(seq)
        for rank, idx in enumerate(sorted_indices, start=1):
            ranks[idx] = float(rank)
        return ranks

    rx = get_ranks(x)
    ry = get_ranks(y)
    return pearson_corr(rx, ry)


def cohen_d(group1: List[float], group2: List[float]) -> float:
    """Calculate Cohen's d effect size between two groups."""
    if len(group1) < 2 or len(group2) < 2:
        return 0.0
    m1, m2 = statistics.mean(group1), statistics.mean(group2)
    s1, s2 = statistics.stdev(group1), statistics.stdev(group2)
    n1, n2 = len(group1), len(group2)
    s_pooled = math.sqrt(((n1 - 1) * (s1 ** 2) + (n2 - 1) * (s2 ** 2)) / (n1 + n2 - 2))
    if s_pooled == 0.0:
        return 0.0
    return round((m1 - m2) / s_pooled, 4)


def analyze_experiment_004(
    records: List[MultiSpecialistResponseRecord],
    parent_positions: Dict[str, Dict[str, Any]],
    clusters: Dict[str, int],
) -> Dict[str, Any]:
    """Perform rigorous hypothesis testing and stratified statistical breakdown."""
    total_evals = len(records)

    # 1. OVERALL RESPONSE AGREEMENT (All Candidates)
    sf_maia_matches = sum(1 for r in records if r.sf_maia_top1_match)
    sf_maia_overlap_mean = round(statistics.mean(r.sf_maia_topk_overlap for r in records), 4) if records else 0.0

    agreement_counts: Dict[str, int] = {}
    for r in records:
        agreement_counts[r.agreement_category] = agreement_counts.get(r.agreement_category, 0) + 1

    # 2. FILTER DOWNSTREAM HUMAN CONTINUATIONS (Records where is_observed_human_move is True and actual reply exists)
    human_records = [
        r for r in records
        if r.is_observed_human_move and r.actual_opponent_reply is not None and r.actual_response_cpl is not None
    ]
    total_human = len(human_records)

    # 3. HYPOTHESIS H2: MAIA-3 VS STOCKFISH PREDICTION ACCURACY
    sf_top1_hits = sum(1 for r in human_records if r.actual_matches_sf_top1)
    maia_top1_hits = sum(1 for r in human_records if r.actual_matches_maia_top1)
    sf_topk_hits = sum(1 for r in human_records if r.actual_in_sf_topk)
    maia_topk_hits = sum(1 for r in human_records if r.actual_in_maia_topk)

    sf_top1_rate = round(sf_top1_hits / max(1, total_human), 4)
    maia_top1_rate = round(maia_top1_hits / max(1, total_human), 4)
    sf_topk_rate = round(sf_topk_hits / max(1, total_human), 4)
    maia_topk_rate = round(maia_topk_hits / max(1, total_human), 4)

    mean_maia_prob = round(statistics.mean(r.actual_maia_prob or 0.0 for r in human_records), 4) if human_records else 0.0

    h2_supported = maia_top1_rate > sf_top1_rate
    h2_verdict = "SUPPORTED" if (maia_top1_rate > sf_top1_rate and maia_topk_rate >= sf_topk_rate) else (
        "PARTIALLY SUPPORTED" if (maia_top1_rate > sf_top1_rate or maia_topk_rate > sf_topk_rate) else "NOT SUPPORTED"
    )

    # 4. HYPOTHESIS H1: DEFENSIVE NARROWNESS VS HUMAN DEFENSIVE GAP (SOUND MOVES CPL <= 25)
    sound_human_records = [r for r in human_records if r.stockfish_cpl <= 25.0]
    n_sound = len(sound_human_records)

    if n_sound >= 10:
        narrowness_sound = [r.sf_defensive_narrowness for r in sound_human_records]
        gap_sound = [r.human_defensive_gap for r in sound_human_records if r.human_defensive_gap is not None]
        h1_r_pearson = pearson_corr(narrowness_sound, gap_sound)
        h1_r_spearman = spearman_rank_corr(narrowness_sound, gap_sound)

        # High narrowness vs low narrowness blunder rate
        med_narrowness = statistics.median(narrowness_sound)
        high_nar_records = [r for r in sound_human_records if r.sf_defensive_narrowness >= med_narrowness]
        low_nar_records = [r for r in sound_human_records if r.sf_defensive_narrowness < med_narrowness]

        high_nar_gap_mean = statistics.mean(r.human_defensive_gap for r in high_nar_records if r.human_defensive_gap is not None) if high_nar_records else 0.0
        low_nar_gap_mean = statistics.mean(r.human_defensive_gap for r in low_nar_records if r.human_defensive_gap is not None) if low_nar_records else 0.0

        high_nar_blunder_rate = sum(1 for r in high_nar_records if (r.actual_response_cpl or 0) > 100) / max(1, len(high_nar_records))
        low_nar_blunder_rate = sum(1 for r in low_nar_records if (r.actual_response_cpl or 0) > 100) / max(1, len(low_nar_records))
        h1_cohen_d = cohen_d([r.human_defensive_gap for r in high_nar_records if r.human_defensive_gap is not None],
                            [r.human_defensive_gap for r in low_nar_records if r.human_defensive_gap is not None])
    else:
        h1_r_pearson = 0.0
        h1_r_spearman = 0.0
        high_nar_gap_mean = 0.0
        low_nar_gap_mean = 0.0
        high_nar_blunder_rate = 0.0
        low_nar_blunder_rate = 0.0
        h1_cohen_d = 0.0

    if h1_r_pearson > 0.15:
        h1_verdict = "SUPPORTED"
    elif h1_r_pearson > 0.05 or h1_r_spearman > 0.05:
        h1_verdict = "PARTIALLY SUPPORTED"
    elif h1_r_pearson < -0.05:
        h1_verdict = "NOT SUPPORTED (NEGATIVE CORRELATION)"
    else:
        h1_verdict = "NOT SUPPORTED (NO STATISTICAL CORRELATION)"

    # 5. HYPOTHESIS H3: SF-VS-MAIA DISAGREEMENT
    agree_human_records = [r for r in human_records if r.sf_maia_top1_match]
    disagree_human_records = [r for r in human_records if not r.sf_maia_top1_match]

    agree_human_cpl_mean = statistics.mean(r.actual_response_cpl for r in agree_human_records) if agree_human_records else 0.0
    disagree_human_cpl_mean = statistics.mean(r.actual_response_cpl for r in disagree_human_records) if disagree_human_records else 0.0

    # In disagreement positions, what does the human do?
    if disagree_human_records:
        disagree_follow_maia = sum(1 for r in disagree_human_records if r.actual_matches_maia_top1)
        disagree_follow_sf = sum(1 for r in disagree_human_records if r.actual_matches_sf_top1)
        disagree_follow_neither = len(disagree_human_records) - (disagree_follow_maia + disagree_follow_sf)
        disagree_follow_maia_rate = round(disagree_follow_maia / len(disagree_human_records), 4)
        disagree_follow_sf_rate = round(disagree_follow_sf / len(disagree_human_records), 4)
        disagree_follow_neither_rate = round(disagree_follow_neither / len(disagree_human_records), 4)
    else:
        disagree_follow_maia_rate = 0.0
        disagree_follow_sf_rate = 0.0
        disagree_follow_neither_rate = 0.0

    h3_cohen_d = cohen_d([r.actual_response_cpl for r in disagree_human_records],
                         [r.actual_response_cpl for r in agree_human_records])
    h3_verdict = "SUPPORTED" if disagree_human_cpl_mean > agree_human_cpl_mean and disagree_follow_maia_rate > disagree_follow_sf_rate else (
        "PARTIALLY SUPPORTED" if (disagree_human_cpl_mean > agree_human_cpl_mean or disagree_follow_maia_rate > disagree_follow_sf_rate) else "NOT SUPPORTED"
    )

    # 6. HYPOTHESIS H4: SOUND CHALLENGING ALTERNATIVES VS STOCKFISH #1
    # Among human moves that were Stockfish #1 vs sound alternatives:
    sf1_human_records = [r for r in sound_human_records if r.stockfish_cpl == 0.0]
    sound_alt_human_records = [r for r in sound_human_records if 0.0 < r.stockfish_cpl <= 25.0]

    sf1_gap_mean = statistics.mean(r.human_defensive_gap for r in sf1_human_records if r.human_defensive_gap is not None) if sf1_human_records else 0.0
    sound_alt_gap_mean = statistics.mean(r.human_defensive_gap for r in sound_alt_human_records if r.human_defensive_gap is not None) if sound_alt_human_records else 0.0

    h4_cohen_d = cohen_d([r.human_defensive_gap for r in sound_alt_human_records if r.human_defensive_gap is not None],
                         [r.human_defensive_gap for r in sf1_human_records if r.human_defensive_gap is not None])
    h4_verdict = "SUPPORTED" if sound_alt_gap_mean >= sf1_gap_mean else "NOT SUPPORTED"

    # 7. STRATIFIED BREAKDOWNS
    # A. Stratify by CPL quality band
    quality_band_stats: Dict[str, Dict[str, Any]] = {}
    for band in ["cpl_0_optimal", "cpl_le_10", "cpl_le_25", "cpl_le_50", "cpl_le_100", "cpl_gt_100_blunder"]:
        recs = [r for r in human_records if r.quality_band == band]
        if recs:
            gaps = [r.human_defensive_gap for r in recs if r.human_defensive_gap is not None]
            cpls = [r.actual_response_cpl for r in recs if r.actual_response_cpl is not None]
            narrownesses = [r.sf_defensive_narrowness for r in recs]
            quality_band_stats[band] = {
                "count": len(recs),
                "mean_human_gap": round(statistics.mean(gaps), 2) if gaps else 0.0,
                "mean_actual_cpl": round(statistics.mean(cpls), 2) if cpls else 0.0,
                "mean_narrowness": round(statistics.mean(narrownesses), 4) if narrownesses else 0.0,
                "maia_top1_match_rate": round(sum(1 for r in recs if r.actual_matches_maia_top1) / len(recs), 4),
                "sf_top1_match_rate": round(sum(1 for r in recs if r.actual_matches_sf_top1) / len(recs), 4),
            }

    # B. Stratify by position cluster
    cluster_stats: Dict[int, Dict[str, Any]] = {}
    for c_id in range(4):
        c_pos_ids = {pid for pid, cid in clusters.items() if cid == c_id}
        c_recs = [r for r in human_records if r.position_id in c_pos_ids]
        if c_recs:
            gaps = [r.human_defensive_gap for r in c_recs if r.human_defensive_gap is not None]
            cluster_stats[c_id] = {
                "count": len(c_recs),
                "mean_human_gap": round(statistics.mean(gaps), 2) if gaps else 0.0,
                "maia_top1_match_rate": round(sum(1 for r in c_recs if r.actual_matches_maia_top1) / len(c_recs), 4),
                "sf_top1_match_rate": round(sum(1 for r in c_recs if r.actual_matches_sf_top1) / len(c_recs), 4),
            }

    # C. Stratify by game phase
    phase_stats: Dict[str, Dict[str, Any]] = {}
    for phase, ply_min, ply_max in [("Opening", 0, 15), ("Middlegame", 16, 40), ("Endgame", 41, 999)]:
        p_recs = []
        for r in human_records:
            pos_data = parent_positions.get(r.position_id, {})
            ply = pos_data.get("ply", 20)
            if ply_min <= ply <= ply_max:
                p_recs.append(r)
        if p_recs:
            gaps = [r.human_defensive_gap for r in p_recs if r.human_defensive_gap is not None]
            phase_stats[phase] = {
                "count": len(p_recs),
                "mean_human_gap": round(statistics.mean(gaps), 2) if gaps else 0.0,
                "maia_top1_match_rate": round(sum(1 for r in p_recs if r.actual_matches_maia_top1) / len(p_recs), 4),
                "sf_top1_match_rate": round(sum(1 for r in p_recs if r.actual_matches_sf_top1) / len(p_recs), 4),
            }

    # D. Stratify by rating tier
    tier_stats: Dict[str, Dict[str, Any]] = {}
    for tier, r_min, r_max in [("Club (<1500)", 0, 1499), ("Intermediate (1500-1800)", 1500, 1800), ("Advanced (>1800)", 1801, 3000)]:
        t_recs = []
        for r in human_records:
            pos_data = parent_positions.get(r.position_id, {})
            opp_elo = pos_data.get("black_elo" if pos_data.get("side_to_move") == "white" else "white_elo", 1500)
            if r_min <= opp_elo <= r_max:
                t_recs.append(r)
        if t_recs:
            gaps = [r.human_defensive_gap for r in t_recs if r.human_defensive_gap is not None]
            tier_stats[tier] = {
                "count": len(t_recs),
                "mean_human_gap": round(statistics.mean(gaps), 2) if gaps else 0.0,
                "maia_top1_match_rate": round(sum(1 for r in t_recs if r.actual_matches_maia_top1) / len(t_recs), 4),
                "sf_top1_match_rate": round(sum(1 for r in t_recs if r.actual_matches_sf_top1) / len(t_recs), 4),
            }

    return {
        "sample_overview": {
            "total_candidates_evaluated": total_evals,
            "total_human_continuations_evaluated": total_human,
            "total_sound_human_candidates": n_sound,
            "sf_maia_exact_top1_matches": sf_maia_matches,
            "sf_maia_exact_top1_rate": round(sf_maia_matches / max(1, total_evals), 4),
            "sf_maia_topk_overlap_mean": sf_maia_overlap_mean,
            "agreement_categories": agreement_counts,
        },
        "hypothesis_testing": {
            "H1_defensive_narrowness_vs_human_gap": {
                "verdict": h1_verdict,
                "sound_candidates_count": n_sound,
                "pearson_r": h1_r_pearson,
                "spearman_rho": h1_r_spearman,
                "high_narrowness_mean_gap_cp": round(high_nar_gap_mean, 2),
                "low_narrowness_mean_gap_cp": round(low_nar_gap_mean, 2),
                "high_narrowness_blunder_rate": round(high_nar_blunder_rate, 4),
                "low_narrowness_blunder_rate": round(low_nar_blunder_rate, 4),
                "cohen_d": h1_cohen_d,
            },
            "H2_maia_vs_stockfish_prediction": {
                "verdict": h2_verdict,
                "total_observations": total_human,
                "maia_top1_match_rate": maia_top1_rate,
                "sf_top1_match_rate": sf_top1_rate,
                "maia_topk_inclusion_rate": maia_topk_rate,
                "sf_topk_inclusion_rate": sf_topk_rate,
                "maia_accuracy_advantage_top1": round(maia_top1_rate - sf_top1_rate, 4),
                "maia_accuracy_advantage_topk": round(maia_topk_rate - sf_topk_rate, 4),
                "mean_maia_prob_for_human_move": mean_maia_prob,
            },
            "H3_disagreement_divergence_signal": {
                "verdict": h3_verdict,
                "agree_count": len(agree_human_records),
                "disagree_count": len(disagree_human_records),
                "mean_actual_cpl_when_agree": round(agree_human_cpl_mean, 2),
                "mean_actual_cpl_when_disagree": round(disagree_human_cpl_mean, 2),
                "cohen_d": h3_cohen_d,
                "when_disagree_follow_maia_rate": disagree_follow_maia_rate,
                "when_disagree_follow_sf_rate": disagree_follow_sf_rate,
                "when_disagree_follow_neither_rate": disagree_follow_neither_rate,
            },
            "H4_challenging_sound_moves_pressure": {
                "verdict": h4_verdict,
                "sf1_count": len(sf1_human_records),
                "sound_alt_count": len(sound_alt_human_records),
                "sf1_mean_gap_cp": round(sf1_gap_mean, 2),
                "sound_alt_mean_gap_cp": round(sound_alt_gap_mean, 2),
                "cohen_d": h4_cohen_d,
            },
        },
        "stratification": {
            "by_quality_band": quality_band_stats,
            "by_position_cluster": cluster_stats,
            "by_game_phase": phase_stats,
            "by_rating_tier": tier_stats,
        },
    }
