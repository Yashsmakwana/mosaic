"""Statistical analysis and formal hypothesis testing for MOSAIC Experiment 006.

Evaluates:
- H1: Otter vs Maia-3 predictive accuracy on human defensive blunders under time pressure.
- H2: Defensive Narrowness magnification under severe and moderate time pressure.
- H3: Disagreement resolution between Stockfish, Maia-3, and Otter under time pressure.
- H4: Time-aware conditioning within the engagement policy selector on held-out test games.
"""

from collections import defaultdict
import math
from pathlib import Path
import statistics
from typing import Any, Dict, List, Optional, Tuple


def _mean(values: List[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _median(values: List[float]) -> float:
    return statistics.median(values) if values else 0.0


def _stdev(values: List[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _two_prop_z_test(p1: float, n1: int, p2: float, n2: int) -> Tuple[float, float]:
    """Two-proportion z-test returning (z_stat, p_value approx)."""
    if n1 <= 0 or n2 <= 0:
        return (0.0, 1.0)
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)) if 0.0 < p_pool < 1.0 else 0.0
    if se <= 1e-9:
        return (0.0, 1.0)
    z = (p1 - p2) / se
    # Approx two-tailed p-value from standard normal
    p_val = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))
    return (round(z, 4), round(p_val, 4))


def analyze_experiment_006(
    records: List[Dict[str, Any]],
    test_game_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Perform comprehensive statistical analysis of Experiment 006 records."""
    total_candidates = len(records)
    unique_positions = len(set(r["position_id"] for r in records))
    unique_games = len(set(r["game_id"] for r in records))

    # Partition records
    human_records = [r for r in records if r.get("is_observed_human_move") and r.get("actual_opponent_reply") is not None]

    # Stratification by time-pressure tier
    tier_counts: Dict[str, int] = defaultdict(int)
    for r in records:
        tier_counts[r.get("time_pressure_tier", "normal")] += 1

    human_tier_counts: Dict[str, int] = defaultdict(int)
    for r in human_records:
        human_tier_counts[r.get("time_pressure_tier", "normal")] += 1

    # -------------------------------------------------------------
    # 1. TIME TIER CHARACTERISTICS
    # -------------------------------------------------------------
    tier_stats: Dict[str, Any] = {}
    for tier in ["severe", "moderate", "normal"]:
        t_recs = [r for r in records if r.get("time_pressure_tier") == tier]
        t_hum = [r for r in human_records if r.get("time_pressure_tier") == tier]

        actual_cpls = [float(r["actual_response_cpl"]) for r in t_hum if r.get("actual_response_cpl") is not None]
        blunder_100 = [c for c in actual_cpls if c >= 100.0]
        blunder_200 = [c for c in actual_cpls if c >= 200.0]

        tier_stats[tier] = {
            "candidate_count": len(t_recs),
            "human_continuation_count": len(t_hum),
            "mean_candidate_cpl": round(_mean([float(r.get("stockfish_cpl", 0.0)) for r in t_recs]), 2),
            "mean_actual_human_cpl": round(_mean(actual_cpls), 2),
            "median_actual_human_cpl": round(_median(actual_cpls), 2),
            "blunder_rate_100": round(len(blunder_100) / max(1, len(actual_cpls)), 4),
            "blunder_rate_200": round(len(blunder_200) / max(1, len(actual_cpls)), 4),
            "maia_top1_match_overall": round(
                sum(1 for r in t_hum if r.get("actual_matches_maia_top1")) / max(1, len(t_hum)), 4
            ),
            "otter_top1_match_overall": round(
                sum(1 for r in t_hum if r.get("actual_matches_otter_top1")) / max(1, len(t_hum)), 4
            ),
            "sf_top1_match_overall": round(
                sum(1 for r in t_hum if r.get("actual_matches_sf_top1")) / max(1, len(t_hum)), 4
            ),
            "otter_topk_match_overall": round(
                sum(1 for r in t_hum if r.get("actual_in_otter_topk")) / max(1, len(t_hum)), 4
            ),
            "maia_topk_match_overall": round(
                sum(1 for r in t_hum if r.get("actual_in_maia_topk")) / max(1, len(t_hum)), 4
            ),
        }

    # -------------------------------------------------------------
    # 2. HYPOTHESIS H1: BLUNDER PREDICTION UNDER TIME PRESSURE
    # -------------------------------------------------------------
    # Test whether Otter predicts defensive blunders (CPL >= 100) better than Maia-3 under time pressure
    h1_analysis: Dict[str, Any] = {}
    for tier in ["all", "severe", "moderate", "normal", "severe_and_moderate", "time_forfeit"]:
        if tier == "all":
            pool = human_records
        elif tier == "severe_and_moderate":
            pool = [r for r in human_records if r.get("time_pressure_tier") in ("severe", "moderate")]
        elif tier == "time_forfeit":
            pool = [r for r in human_records if r.get("is_time_forfeit_game")]
        else:
            pool = [r for r in human_records if r.get("time_pressure_tier") == tier]

        blunders = [r for r in pool if (r.get("actual_response_cpl") or 0.0) >= 100.0]
        n_blunders = len(blunders)

        otter_blunder_matches = sum(1 for r in blunders if r.get("actual_matches_otter_top1"))
        maia_blunder_matches = sum(1 for r in blunders if r.get("actual_matches_maia_top1"))
        sf_blunder_matches = sum(1 for r in blunders if r.get("actual_matches_sf_top1"))

        otter_topk_matches = sum(1 for r in blunders if r.get("actual_in_otter_topk"))
        maia_topk_matches = sum(1 for r in blunders if r.get("actual_in_maia_topk"))

        otter_rate = round(otter_blunder_matches / max(1, n_blunders), 4)
        maia_rate = round(maia_blunder_matches / max(1, n_blunders), 4)
        sf_rate = round(sf_blunder_matches / max(1, n_blunders), 4)

        z_stat, p_val = _two_prop_z_test(otter_rate, n_blunders, maia_rate, n_blunders)

        # Average probability assigned to the blunder move
        otter_probs = [float(r.get("actual_otter_prob") or 0.0) for r in blunders]
        maia_probs = [float(r.get("actual_maia_prob") or 0.0) for r in blunders]

        h1_analysis[tier] = {
            "total_blunders": n_blunders,
            "otter_top1_match_rate": otter_rate,
            "maia_top1_match_rate": maia_rate,
            "sf_top1_match_rate": sf_rate,
            "otter_advantage_pct": round((otter_rate - maia_rate) * 100.0, 2),
            "otter_topk_match_rate": round(otter_topk_matches / max(1, n_blunders), 4),
            "maia_topk_match_rate": round(maia_topk_matches / max(1, n_blunders), 4),
            "mean_otter_prob_on_blunder": round(_mean(otter_probs), 4),
            "mean_maia_prob_on_blunder": round(_mean(maia_probs), 4),
            "z_stat": z_stat,
            "p_value": p_val,
        }

    # H1 verdict determination
    sev_mod = h1_analysis["severe_and_moderate"]
    if sev_mod["otter_top1_match_rate"] > sev_mod["maia_top1_match_rate"] and sev_mod["p_value"] < 0.05:
        h1_verdict = "SUPPORTED"
    elif sev_mod["otter_top1_match_rate"] >= sev_mod["maia_top1_match_rate"]:
        h1_verdict = "PARTIALLY SUPPORTED"
    else:
        h1_verdict = "NOT SUPPORTED"

    # -------------------------------------------------------------
    # 3. HYPOTHESIS H2: DEFENSIVE NARROWNESS DANGER UNDER TIME PRESSURE
    # -------------------------------------------------------------
    # Test whether High Defensive Narrowness (>= 0.5) induces higher human blunder rates under time pressure
    h2_analysis: Dict[str, Any] = {}
    for tier in ["all", "severe", "moderate", "normal"]:
        if tier == "all":
            pool = human_records
        else:
            pool = [r for r in human_records if r.get("time_pressure_tier") == tier]

        high_narrow = [r for r in pool if float(r.get("sf_defensive_narrowness", 0.0)) >= 0.5]
        low_narrow = [r for r in pool if float(r.get("sf_defensive_narrowness", 0.0)) < 0.5]

        high_cpls = [float(r["actual_response_cpl"]) for r in high_narrow if r.get("actual_response_cpl") is not None]
        low_cpls = [float(r["actual_response_cpl"]) for r in low_narrow if r.get("actual_response_cpl") is not None]

        high_blunders = sum(1 for c in high_cpls if c >= 100.0)
        low_blunders = sum(1 for c in low_cpls if c >= 100.0)

        high_b_rate = round(high_blunders / max(1, len(high_cpls)), 4)
        low_b_rate = round(low_blunders / max(1, len(low_cpls)), 4)
        risk_ratio = round(high_b_rate / max(1e-4, low_b_rate), 2)
        blunder_gap = round((high_b_rate - low_b_rate) * 100.0, 2)

        z_stat, p_val = _two_prop_z_test(high_b_rate, len(high_cpls), low_b_rate, len(low_cpls))

        h2_analysis[tier] = {
            "high_narrowness_count": len(high_narrow),
            "low_narrowness_count": len(low_narrow),
            "high_narrow_blunder_rate": high_b_rate,
            "low_narrow_blunder_rate": low_b_rate,
            "blunder_gap_percentage_points": blunder_gap,
            "risk_ratio": risk_ratio,
            "mean_cpl_high_narrow": round(_mean(high_cpls), 2),
            "mean_cpl_low_narrow": round(_mean(low_cpls), 2),
            "cpl_difference_cp": round(_mean(high_cpls) - _mean(low_cpls), 2),
            "z_stat": z_stat,
            "p_value": p_val,
        }

    # H2 verdict: compare severe vs normal blunder gap
    sev_gap = h2_analysis["severe"]["blunder_gap_percentage_points"]
    norm_gap = h2_analysis["normal"]["blunder_gap_percentage_points"]
    if h2_analysis["severe"]["risk_ratio"] > 1.2 and sev_gap >= norm_gap:
        h2_verdict = "SUPPORTED"
    elif h2_analysis["severe"]["risk_ratio"] > 1.0:
        h2_verdict = "PARTIALLY SUPPORTED"
    else:
        h2_verdict = "NOT SUPPORTED"

    # -------------------------------------------------------------
    # 4. HYPOTHESIS H3: CROSS-SPECIALIST DISAGREEMENT UNDER TIME PRESSURE
    # -------------------------------------------------------------
    # When Stockfish and Otter disagree under time pressure, who does the human follow?
    h3_analysis: Dict[str, Any] = {}
    for tier in ["all", "severe_and_moderate", "severe", "normal"]:
        if tier == "all":
            pool = human_records
        elif tier == "severe_and_moderate":
            pool = [r for r in human_records if r.get("time_pressure_tier") in ("severe", "moderate")]
        else:
            pool = [r for r in human_records if r.get("time_pressure_tier") == tier]

        # 1. SF != Otter disagreement
        sf_otter_disagree = [r for r in pool if not r.get("sf_otter_top1_match")]
        n_dis = len(sf_otter_disagree)
        follow_otter = sum(1 for r in sf_otter_disagree if r.get("actual_matches_otter_top1"))
        follow_sf = sum(1 for r in sf_otter_disagree if r.get("actual_matches_sf_top1"))
        follow_maia = sum(1 for r in sf_otter_disagree if r.get("actual_matches_maia_top1"))

        # 2. Maia != Otter disagreement (behavioral specialist divergence)
        maia_otter_disagree = [r for r in pool if not r.get("maia_otter_top1_match")]
        n_mo_dis = len(maia_otter_disagree)
        mo_follow_otter = sum(1 for r in maia_otter_disagree if r.get("actual_matches_otter_top1"))
        mo_follow_maia = sum(1 for r in maia_otter_disagree if r.get("actual_matches_maia_top1"))

        # 3. Three-way disagreement (SF != Maia and SF != Otter and Maia != Otter)
        three_way_dis = [
            r for r in pool
            if not r.get("sf_otter_top1_match")
            and not r.get("sf_maia_top1_match")
            and not r.get("maia_otter_top1_match")
        ]
        n_3w = len(three_way_dis)
        tw_follow_otter = sum(1 for r in three_way_dis if r.get("actual_matches_otter_top1"))
        tw_follow_maia = sum(1 for r in three_way_dis if r.get("actual_matches_maia_top1"))
        tw_follow_sf = sum(1 for r in three_way_dis if r.get("actual_matches_sf_top1"))

        h3_analysis[tier] = {
            "sf_otter_disagreement_count": n_dis,
            "human_follows_otter_rate": round(follow_otter / max(1, n_dis), 4),
            "human_follows_sf_rate": round(follow_sf / max(1, n_dis), 4),
            "human_follows_maia_rate": round(follow_maia / max(1, n_dis), 4),
            "otter_vs_sf_ratio": round((follow_otter / max(1, n_dis)) / max(1e-4, follow_sf / max(1, n_dis)), 2),
            "maia_otter_disagreement_count": n_mo_dis,
            "in_mo_disagreement_human_follows_otter": round(mo_follow_otter / max(1, n_mo_dis), 4),
            "in_mo_disagreement_human_follows_maia": round(mo_follow_maia / max(1, n_mo_dis), 4),
            "three_way_disagreement_count": n_3w,
            "three_way_human_follows_otter": round(tw_follow_otter / max(1, n_3w), 4),
            "three_way_human_follows_maia": round(tw_follow_maia / max(1, n_3w), 4),
            "three_way_human_follows_sf": round(tw_follow_sf / max(1, n_3w), 4),
        }

    # H3 verdict: In SF-Otter disagreement under time pressure, does human follow Otter more than SF, and how does it compare to Maia?
    h3_tp = h3_analysis["severe_and_moderate"]
    if h3_tp["human_follows_otter_rate"] > h3_tp["human_follows_sf_rate"]:
        if h3_tp["in_mo_disagreement_human_follows_otter"] > h3_tp["in_mo_disagreement_human_follows_maia"]:
            h3_verdict = "SUPPORTED"
        else:
            h3_verdict = "PARTIALLY SUPPORTED"
    else:
        h3_verdict = "NOT SUPPORTED"

    # -------------------------------------------------------------
    # 5. HYPOTHESIS H4: TIME-AWARE POLICY SELECTOR BENCHMARK ON HELD-OUT TEST GAMES
    # -------------------------------------------------------------
    # Group candidates by position
    pos_candidates: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        pos_candidates[r["position_id"]].append(r)

    # Filter to held-out test positions
    if test_game_ids:
        test_set_ids = set(test_game_ids)
        test_pos_candidates = {
            pid: cands for pid, cands in pos_candidates.items()
            if cands and cands[0]["game_id"] in test_set_ids
        }
    else:
        test_pos_candidates = pos_candidates

    # Define selectors for evaluation
    def select_baseline_a(cands: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Stockfish #1."""
        return min(cands, key=lambda c: float(c.get("stockfish_cpl", 9999.0)))

    def select_heuristic_maia(cands: List[Dict[str, Any]], q_thresh: float = 25.0) -> Dict[str, Any]:
        """Exp 005 Baseline F Heuristic (Maia-based)."""
        gated = [c for c in cands if float(c.get("stockfish_cpl", 9999.0)) <= q_thresh]
        if not gated:
            gated = cands
        def score(c: Dict[str, Any]) -> float:
            narrow = float(c.get("sf_defensive_narrowness", 0.0))
            gap = max(float(c.get("maia_top_cpl", 0.0)), float(c.get("eval_disagreement_cp", 0.0)))
            div = (
                (0.0 if c.get("sf_maia_top1_match") else 0.4)
                + (1.0 - float(c.get("sf_maia_topk_overlap", 0.0))) * 0.3
                + min(1.0, float(c.get("maia_entropy", 0.0)) / 3.0) * 0.3
            )
            cpl = float(c.get("stockfish_cpl", 0.0))
            return 0.35 * narrow + 0.35 * (gap / 100.0) + 0.20 * div - 0.10 * (cpl / 25.0)
        return max(gated, key=score)

    def select_heuristic_otter(cands: List[Dict[str, Any]], q_thresh: float = 25.0) -> Dict[str, Any]:
        """Otter-conditioned Heuristic Selector."""
        gated = [c for c in cands if float(c.get("stockfish_cpl", 9999.0)) <= q_thresh]
        if not gated:
            gated = cands
        def score(c: Dict[str, Any]) -> float:
            narrow = float(c.get("sf_defensive_narrowness", 0.0))
            gap = max(float(c.get("otter_top_cpl", 0.0)), float(c.get("eval_disagreement_cp_otter", 0.0)))
            div = (
                (0.0 if c.get("sf_otter_top1_match") else 0.4)
                + (1.0 - float(c.get("sf_otter_topk_overlap", 0.0))) * 0.3
                + min(1.0, float(c.get("otter_entropy", 0.0)) / 3.0) * 0.3
            )
            cpl = float(c.get("stockfish_cpl", 0.0))
            return 0.35 * narrow + 0.35 * (gap / 100.0) + 0.20 * div - 0.10 * (cpl / 25.0)
        return max(gated, key=score)

    def select_adaptive_mosaic(cands: List[Dict[str, Any]], q_thresh: float = 25.0) -> Dict[str, Any]:
        """Adaptive Selector: uses Otter in severe/moderate time pressure, Maia in normal time."""
        if not cands:
            return {}
        tier = cands[0].get("time_pressure_tier", "normal")
        if tier in ("severe", "moderate"):
            return select_heuristic_otter(cands, q_thresh=q_thresh)
        return select_heuristic_maia(cands, q_thresh=q_thresh)

    selectors = {
        "Baseline_A_Stockfish_Top1": select_baseline_a,
        "Baseline_F_Heuristic_Maia": select_heuristic_maia,
        "Baseline_F_Heuristic_Otter": select_heuristic_otter,
        "Baseline_G_Time_Adaptive_Mosaic": select_adaptive_mosaic,
    }

    h4_analysis: Dict[str, Any] = {}
    for sel_name, sel_fn in selectors.items():
        chosen_records: List[Dict[str, Any]] = []
        for pid, cands in test_pos_candidates.items():
            if cands:
                chosen = sel_fn(cands)
                chosen_records.append(chosen)

        cpls = [float(c.get("stockfish_cpl", 0.0)) for c in chosen_records]
        sound_pct = sum(1 for c in cpls if c <= 25.0) / max(1, len(cpls))
        opt_pct = sum(1 for c in cpls if c == 0.0) / max(1, len(cpls))

        # Practical human response metrics on observed subsets
        hum_chosen = [c for c in chosen_records if c.get("is_observed_human_move") and c.get("actual_response_cpl") is not None]
        hum_cpls = [float(c["actual_response_cpl"]) for c in hum_chosen]
        hum_blunders = sum(1 for c in hum_cpls if c >= 100.0)

        # Severe time pressure subset
        sev_chosen = [c for c in chosen_records if c.get("time_pressure_tier") == "severe"]
        sev_cpls = [float(c.get("stockfish_cpl", 0.0)) for c in sev_chosen]
        sev_hum = [c for c in sev_chosen if c.get("is_observed_human_move") and c.get("actual_response_cpl") is not None]
        sev_hum_cpls = [float(c["actual_response_cpl"]) for c in sev_hum]

        h4_analysis[sel_name] = {
            "test_positions_evaluated": len(chosen_records),
            "mean_candidate_cpl": round(_mean(cpls), 2),
            "pct_sound_le_25": round(sound_pct * 100.0, 2),
            "pct_sf_optimal": round(opt_pct * 100.0, 2),
            "pct_divergence_from_sf": round((1.0 - opt_pct) * 100.0, 2),
            "human_continuation_evaluated": len(hum_chosen),
            "mean_practical_human_gap": round(_mean(hum_cpls), 2),
            "human_blunder_inducement_rate": round(hum_blunders / max(1, len(hum_cpls)) * 100.0, 2),
            "severe_time_pressure": {
                "count": len(sev_chosen),
                "mean_candidate_cpl": round(_mean(sev_cpls), 2),
                "mean_practical_human_gap": round(_mean(sev_hum_cpls), 2),
            },
        }

    # H4 verdict
    base_f = h4_analysis["Baseline_F_Heuristic_Maia"]
    adapt_g = h4_analysis["Baseline_G_Time_Adaptive_Mosaic"]
    if adapt_g["pct_sound_le_25"] >= 90.0 and adapt_g["mean_practical_human_gap"] >= base_f["mean_practical_human_gap"]:
        h4_verdict = "SUPPORTED"
    elif adapt_g["pct_sound_le_25"] >= 85.0:
        h4_verdict = "PARTIALLY SUPPORTED"
    else:
        h4_verdict = "NOT SUPPORTED"

    # Assemble comprehensive summary
    summary: Dict[str, Any] = {
        "dataset_metadata": {
            "total_candidates": total_candidates,
            "unique_positions": unique_positions,
            "unique_games": unique_games,
            "human_continuations_evaluated": len(human_records),
            "clock_annotation_reality": {
                "inline_clk_tags_present": False,
                "dataset_source": "lichess_db_standard_rated_2013-01.pgn.zst",
                "time_control_headers_present": True,
                "time_pressure_derived_from": "PGN TimeControl header (effective_time = base + 40*inc)",
                "severe_time_pressure_definition": "Bullet / UltraBullet (effective < 180s)",
                "moderate_time_pressure_definition": "Blitz (180s <= effective < 480s)",
                "normal_time_definition": "Rapid / Classical (effective >= 480s)",
            },
        },
        "time_pressure_stratification": tier_stats,
        "hypothesis_verdicts": {
            "H1_otter_blunder_prediction_under_time_pressure": h1_verdict,
            "H2_defensive_narrowness_magnification": h2_verdict,
            "H3_disagreement_resolution_under_time_pressure": h3_verdict,
            "H4_time_aware_policy_selector_conditioning": h4_verdict,
        },
        "hypothesis_details": {
            "H1": h1_analysis,
            "H2": h2_analysis,
            "H3": h3_analysis,
            "H4": h4_analysis,
        },
    }

    return summary
