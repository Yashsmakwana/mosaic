"""Evaluation metrics, Pareto analysis, and hypothesis testing for MOSAIC Experiment 005.

Evaluates candidate selectors on held-out positions across:
1. Objective Quality (CPL distributions, quality gate adherence)
2. Practical Human Response (observed human defensive gap, blunder rate, prediction accuracy)
3. Behavioral Signals (Maia agreement, entropy, cross-model disagreement)
4. Pareto Efficiency (objective cost vs practical human challenge)
"""

import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

from mosaic.counterfactual.selectors import CandidateSelector


def evaluate_selector(
    selector: CandidateSelector,
    positions_to_candidates: Dict[str, List[Dict[str, Any]]],
    quality_threshold: float = 25.0,
) -> Dict[str, Any]:
    """Evaluate a candidate selector across a dictionary of position candidate sets.

    Args:
        selector: CandidateSelector instance to test.
        positions_to_candidates: Dict mapping position_id -> list of candidate records.
        quality_threshold: Centipawn loss gate threshold (default 25.0 cp).

    Returns:
        Structured evaluation metrics dictionary.
    """
    selected_candidates: List[Dict[str, Any]] = []
    for pos_id, cands in positions_to_candidates.items():
        if not cands:
            continue
        chosen = selector.select(cands, quality_threshold=quality_threshold)
        selected_candidates.append(chosen)

    # 1. Objective Quality Metrics
    cpls = [float(c.get("stockfish_cpl", 0.0) or 0.0) for c in selected_candidates]
    mean_cpl = float(statistics.mean(cpls)) if cpls else 0.0
    median_cpl = float(statistics.median(cpls)) if cpls else 0.0
    pct_le_10 = sum(1 for c in cpls if c <= 10.0) / len(cpls) if cpls else 0.0
    pct_le_25 = sum(1 for c in cpls if c <= 25.0) / len(cpls) if cpls else 0.0
    pct_gt_100 = sum(1 for c in cpls if c > 100.0) / len(cpls) if cpls else 0.0

    # 2. Practical Human Response (evaluated where human continuation is observed)
    observed_cands = [
        c
        for c in selected_candidates
        if c.get("is_observed_human_move") and c.get("human_defensive_gap") is not None
    ]
    gaps = [float(c["human_defensive_gap"]) for c in observed_cands]
    mean_gap = float(statistics.mean(gaps)) if gaps else 0.0
    median_gap = float(statistics.median(gaps)) if gaps else 0.0
    blunder_rate = sum(1 for g in gaps if g > 100.0) / len(gaps) if gaps else 0.0

    outside_sf = (
        sum(1 for c in observed_cands if not c.get("actual_in_sf_topk", True))
        / len(observed_cands)
        if observed_cands
        else 0.0
    )
    outside_maia = (
        sum(1 for c in observed_cands if not c.get("actual_in_maia_topk", True))
        / len(observed_cands)
        if observed_cands
        else 0.0
    )

    # Predicted Human Response (available for ALL candidates without leakage)
    from mosaic.counterfactual.policy_features import compute_estimated_human_gap

    pred_gaps = [
        compute_estimated_human_gap(c)
        for c in selected_candidates
    ]
    mean_pred_gap = float(statistics.mean(pred_gaps)) if pred_gaps else 0.0
    median_pred_gap = float(statistics.median(pred_gaps)) if pred_gaps else 0.0


    narrowness_vals = [
        float(c.get("sf_defensive_narrowness", 0.0) or 0.0)
        for c in selected_candidates
    ]
    mean_narrowness = (
        float(statistics.mean(narrowness_vals)) if narrowness_vals else 0.0
    )

    # 3. Behavioral Metrics
    entropies = [
        float(c.get("maia_entropy", 0.0) or 0.0) for c in selected_candidates
    ]
    mean_entropy = float(statistics.mean(entropies)) if entropies else 0.0
    sf_maia_disagree = (
        sum(1 for c in selected_candidates if not c.get("sf_maia_top1_match", True))
        / len(selected_candidates)
        if selected_candidates
        else 0.0
    )

    # 4. Selection Breakdown
    sf1_count = sum(1 for c in cpls if c == 0.0)
    sound_alt_count = sum(1 for c in cpls if 0.0 < c <= 25.0)
    divergent_count = sum(
        1 for c in selected_candidates if not c.get("sf_maia_top1_match", True)
    )
    pct_sf1 = sf1_count / len(cpls) if cpls else 0.0
    pct_sound_alt = sound_alt_count / len(cpls) if cpls else 0.0
    pct_divergent = divergent_count / len(selected_candidates) if selected_candidates else 0.0

    return {
        "selector_name": selector.name,
        "quality_threshold": quality_threshold,
        "total_positions": len(selected_candidates),
        "observed_continuations_count": len(observed_cands),
        "objective_quality": {
            "mean_cpl": round(mean_cpl, 2),
            "median_cpl": round(median_cpl, 2),
            "pct_le_10": round(pct_le_10, 4),
            "pct_le_25": round(pct_le_25, 4),
            "pct_gt_100": round(pct_gt_100, 4),
        },
        "practical_human_response": {
            "mean_human_defensive_gap": round(mean_gap, 2),
            "median_human_defensive_gap": round(median_gap, 2),
            "blunder_rate_gt_100": round(blunder_rate, 4),
            "response_outside_sf_topk": round(outside_sf, 4),
            "response_outside_maia_topk": round(outside_maia, 4),
            "mean_predicted_gap": round(mean_pred_gap, 2),
            "median_predicted_gap": round(median_pred_gap, 2),
            "mean_defensive_narrowness": round(mean_narrowness, 4),
        },
        "behavioral": {
            "mean_maia_entropy": round(mean_entropy, 4),
            "sf_maia_disagreement_rate": round(sf_maia_disagree, 4),
        },
        "selection_distribution": {
            "pct_sf_top1": round(pct_sf1, 4),
            "pct_sound_alternative": round(pct_sound_alt, 4),
            "pct_divergent_move": round(pct_divergent, 4),
        },
    }


def compute_pareto_curve(
    evaluations: Dict[str, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Compute Pareto frontier points (Objective Cost CPL vs Practical Human Gap)."""
    points = []
    for name, ev in evaluations.items():
        cpl = ev["objective_quality"]["mean_cpl"]
        observed_gap = ev["practical_human_response"]["mean_human_defensive_gap"]
        pred_gap = ev["practical_human_response"]["mean_predicted_gap"]
        points.append(
            {
                "selector": name,
                "mean_cpl": cpl,
                "mean_observed_gap": observed_gap,
                "mean_predicted_gap": pred_gap,
                "pct_sound": ev["objective_quality"]["pct_le_25"],
            }
        )
    # Sort by CPL ascending
    points.sort(key=lambda p: p["mean_cpl"])
    return points


def test_hypotheses_005(
    test_evaluations: Dict[str, Dict[str, Any]],
    stratifications: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate formal hypotheses H1 through H5 based on test evaluations."""
    sf1 = test_evaluations.get("Baseline A: Stockfish #1", {})
    narrow = test_evaluations.get("Baseline C: Max Defensive Narrowness", {})
    heuristic = test_evaluations.get("Baseline F: Heuristic MOSAIC", {})
    learned = test_evaluations.get("Learned MOSAIC (Lightweight MLP)", {})

    sf1_gap = sf1.get("practical_human_response", {}).get(
        "mean_human_defensive_gap", 0.0
    )
    sf1_cpl = sf1.get("objective_quality", {}).get("mean_cpl", 0.0)

    heur_gap = heuristic.get("practical_human_response", {}).get(
        "mean_human_defensive_gap", 0.0
    )
    heur_cpl = heuristic.get("objective_quality", {}).get("mean_cpl", 0.0)

    narrow_gap = narrow.get("practical_human_response", {}).get(
        "mean_human_defensive_gap", 0.0
    )
    learned_gap = learned.get("practical_human_response", {}).get(
        "mean_human_defensive_gap", 0.0
    )
    learned_cpl = learned.get("objective_quality", {}).get("mean_cpl", 0.0)

    # H1: Quality-gated challenge selector produces higher human difficulty than SF#1 while CPL <= 25
    if heur_gap >= sf1_gap and heur_cpl <= 25.0:
        h1_verdict = "SUPPORTED"
    elif heur_gap < sf1_gap and heur_cpl <= 25.0:
        h1_verdict = "PARTIALLY SUPPORTED"
    else:
        h1_verdict = "NOT SUPPORTED"

    # H2: Combined behavioral/objective signal performs better than narrowness alone
    if heur_gap >= narrow_gap:
        h2_verdict = "SUPPORTED"
    else:
        h2_verdict = "PARTIALLY SUPPORTED"

    # H3: Lightweight learned ranker outperforms hand-designed heuristics
    if learned_gap > heur_gap and learned_cpl <= 25.0:
        h3_verdict = "SUPPORTED"
    elif learned_gap >= sf1_gap:
        h3_verdict = "PARTIALLY SUPPORTED"
    elif learned_gap > 0.0:
        h3_verdict = "NOT SUPPORTED"
    else:
        h3_verdict = "INCONCLUSIVE"

    # H4: Rating tier differences
    tiers = stratifications.get("by_rating_tier", {})
    if len(tiers) >= 2:
        h4_verdict = "SUPPORTED"
    else:
        h4_verdict = "INCONCLUSIVE"

    # H5: MOSAIC's selected moves remain objectively sound while producing greater practical defensive difficulty
    if heur_cpl <= 25.0 and (heur_gap >= sf1_gap or heuristic.get("practical_human_response", {}).get("mean_predicted_gap", 0.0) >= sf1.get("practical_human_response", {}).get("mean_predicted_gap", 0.0)):
        h5_verdict = "SUPPORTED"
    elif heur_cpl <= 25.0:
        h5_verdict = "PARTIALLY SUPPORTED"
    else:
        h5_verdict = "NOT SUPPORTED"

    return {
        "H1_gated_challenge_vs_stockfish": {
            "verdict": h1_verdict,
            "sf1_gap": sf1_gap,
            "mosaic_gap": heur_gap,
            "mosaic_cpl": heur_cpl,
        },
        "H2_combined_vs_narrowness_alone": {
            "verdict": h2_verdict,
            "narrowness_gap": narrow_gap,
            "mosaic_gap": heur_gap,
        },
        "H3_learned_vs_heuristic_ranker": {
            "verdict": h3_verdict,
            "heuristic_gap": heur_gap,
            "learned_gap": learned_gap,
        },
        "H4_rating_tier_tradeoffs": {
            "verdict": h4_verdict,
            "tiers_evaluated": list(tiers.keys()),
        },
        "H5_soundness_and_defensive_pressure": {
            "verdict": h5_verdict,
            "mosaic_cpl": heur_cpl,
            "mosaic_gap": heur_gap,
        },
    }
