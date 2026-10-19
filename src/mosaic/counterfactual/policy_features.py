"""Anti-leakage feature representation and extraction for candidate selection.

Strictly isolates candidate evaluation signals (Stockfish, Maia-3, structural complexity)
from ground-truth downstream human continuation outcomes.
"""

from typing import Any, Dict, List, Set

# Fields that represent downstream actual human continuations and outcomes.
# These MUST NEVER be present in candidate features during selection or inference.
FORBIDDEN_LEAKAGE_FIELDS: Set[str] = {
    "actual_opponent_reply",
    "actual_response_eval",
    "actual_response_cpl",
    "actual_matches_sf_top1",
    "actual_matches_maia_top1",
    "actual_in_sf_topk",
    "actual_in_maia_topk",
    "actual_maia_prob",
    "actual_sf_rank",
    "actual_maia_rank",
    "human_defensive_gap",
    "maia_realization_gap",
    "is_observed_human_move",
}

FEATURE_NAMES: List[str] = [
    "stockfish_cpl",
    "sf_defensive_narrowness",
    "sf_eval_spread",
    "maia_top1_prob",
    "maia_entropy",
    "maia_top_cpl",
    "eval_disagreement_cp",
    "sf_maia_top1_match",
    "sf_maia_topk_overlap",
    "maia_is_sound",
    "estimated_human_defensive_gap",
    "behavioral_divergence_score",
]


def compute_estimated_human_gap(candidate: Dict[str, Any]) -> float:
    """Compute the a priori expected human defensive gap before any move is played.

    Based strictly on counterfactual specialist divergence:
    the evaluation difference between Stockfish's optimal response
    and Maia's predicted human response.
    """
    maia_cpl = float(candidate.get("maia_top_cpl", 0.0) or 0.0)
    disagree_cp = float(candidate.get("eval_disagreement_cp", 0.0) or 0.0)
    return max(maia_cpl, disagree_cp)


def extract_candidate_features(candidate: Dict[str, Any]) -> Dict[str, float]:
    """Extract strictly non-leaking features for a candidate move intervention.

    Raises:
        AssertionError: If any forbidden outcome leakage field is accidentally injected.
    """
    cpl = float(candidate.get("stockfish_cpl", 0.0) or 0.0)
    narrowness = float(candidate.get("sf_defensive_narrowness", 0.0) or 0.0)
    eval_spread = float(candidate.get("sf_eval_spread", 0.0) or 0.0)
    maia_top1_p = float(candidate.get("maia_top1_prob", 0.0) or 0.0)
    maia_ent = float(candidate.get("maia_entropy", 0.0) or 0.0)
    maia_cpl = float(candidate.get("maia_top_cpl", 0.0) or 0.0)
    eval_disagree = float(candidate.get("eval_disagreement_cp", 0.0) or 0.0)
    top1_match = 1.0 if candidate.get("sf_maia_top1_match") else 0.0
    topk_overlap = float(candidate.get("sf_maia_topk_overlap", 0.0) or 0.0)
    maia_sound = 1.0 if candidate.get("maia_is_sound") else 0.0
    est_gap = compute_estimated_human_gap(candidate)

    # Behavioral divergence: composite signal reflecting cross-specialist disagreement
    divergence = (
        (1.0 - top1_match) * 0.4
        + (1.0 - topk_overlap) * 0.3
        + min(1.0, maia_ent / 3.0) * 0.3
    )

    features: Dict[str, float] = {
        "stockfish_cpl": cpl,
        "sf_defensive_narrowness": narrowness,
        "sf_eval_spread": eval_spread,
        "maia_top1_prob": maia_top1_p,
        "maia_entropy": maia_ent,
        "maia_top_cpl": maia_cpl,
        "eval_disagreement_cp": eval_disagree,
        "sf_maia_top1_match": top1_match,
        "sf_maia_topk_overlap": topk_overlap,
        "maia_is_sound": maia_sound,
        "estimated_human_defensive_gap": est_gap,
        "behavioral_divergence_score": divergence,
    }

    # Anti-leakage guardrail assertion
    for forbidden in FORBIDDEN_LEAKAGE_FIELDS:
        if forbidden in features:
            raise AssertionError(f"CRITICAL LEAKAGE: Forbidden field '{forbidden}' found in candidate features!")

    return features
