"""Objective disagreement quantification between specialist chess models."""

from typing import Any, Dict, List, Optional, Set


def calculate_disagreement(
    analyses: Dict[str, Any],
    human_move: Optional[str] = None,
    fen: Optional[str] = None,
) -> Dict[str, Any]:
    """Calculates objective divergence metrics across specialist models.

    Preserves disagreement without flattening into a single composite score.
    Captures:
    - Pairwise top-move agreements (SF vs Lc0, SF vs Maia, SF vs Otter, Maia vs Otter)
    - Four-way unanimous agreement
    - Probabilities assigned by human models to Stockfish's candidate move
    - Relative ranks of candidates across engines
    - Human move agreement per model
    - Stockfish centipawn loss (CPL) for the played human move
    """
    models = list(analyses.keys())
    candidate_moves: Dict[str, Optional[str]] = {}
    top_move_sets: Dict[str, Set[str]] = {}
    top_moves_ordered: Dict[str, List[str]] = {}
    probabilities_map: Dict[str, Dict[str, float]] = {}
    eval_by_move: Dict[str, Dict[str, float]] = {}

    for model_name, res in analyses.items():
        if isinstance(res, dict):
            c_move = res.get("candidate_move")
            candidate_moves[model_name] = c_move
            tm_list = res.get("top_moves", [])
            ordered = []
            prob_dict = {}
            score_dict = {}
            for tm in tm_list:
                m_uci = tm.get("move") if isinstance(tm, dict) else getattr(tm, "move", None)
                if m_uci:
                    ordered.append(m_uci)
                    # Probability
                    prob = tm.get("probability") if isinstance(tm, dict) else getattr(tm, "probability", None)
                    if prob is not None:
                        prob_dict[m_uci] = float(prob)
                    # Score
                    sc = tm.get("score") if isinstance(tm, dict) else getattr(tm, "score", None)
                    if isinstance(sc, dict) and "value" in sc:
                        score_dict[m_uci] = float(sc["value"])
                    elif isinstance(sc, (int, float)):
                        score_dict[m_uci] = float(sc)
            top_moves_ordered[model_name] = ordered
            top_move_sets[model_name] = set(ordered)
            probabilities_map[model_name] = prob_dict
            eval_by_move[model_name] = score_dict

            # Check full policy distributions in engine_specific if present
            eng_spec = res.get("engine_specific", {})
            if isinstance(eng_spec, dict):
                full_probs = eng_spec.get("all_move_probabilities") or eng_spec.get("move_probabilities")
                if isinstance(full_probs, dict):
                    probabilities_map[model_name].update(full_probs)

        elif hasattr(res, "candidate_move"):
            c_move = res.candidate_move
            candidate_moves[model_name] = c_move
            tm_list = getattr(res, "top_moves", [])
            ordered = [tm.move for tm in tm_list if hasattr(tm, "move")]
            top_moves_ordered[model_name] = ordered
            top_move_sets[model_name] = set(ordered)
            prob_dict = {tm.move: tm.probability for tm in tm_list if hasattr(tm, "probability") and tm.probability is not None}
            score_dict = {}
            for tm in tm_list:
                if hasattr(tm, "score"):
                    if isinstance(tm.score, dict) and "value" in tm.score:
                        score_dict[tm.move] = float(tm.score["value"])
                    elif isinstance(tm.score, (int, float)):
                        score_dict[tm.move] = float(tm.score)
            probabilities_map[model_name] = prob_dict
            eval_by_move[model_name] = score_dict

            eng_spec = getattr(res, "engine_specific", {})
            if isinstance(eng_spec, dict):
                full_probs = eng_spec.get("all_move_probabilities") or eng_spec.get("move_probabilities")
                if isinstance(full_probs, dict):
                    probabilities_map[model_name].update(full_probs)

    valid_candidate_moves = [m for m in candidate_moves.values() if m is not None]
    unique_moves = sorted(list(set(valid_candidate_moves)))
    unanimous = len(unique_moves) == 1 if unique_moves else False

    # Pairwise top-move agreements
    sf_move = candidate_moves.get("stockfish")
    lc0_move = candidate_moves.get("lc0")
    maia_move = candidate_moves.get("maia")
    otter_move = candidate_moves.get("otter")

    sf_lc0_agreement = bool(sf_move and lc0_move and sf_move == lc0_move)
    sf_maia_agreement = bool(sf_move and maia_move and sf_move == maia_move)
    sf_otter_agreement = bool(sf_move and otter_move and sf_move == otter_move)
    maia_otter_agreement = bool(maia_move and otter_move and maia_move == otter_move)
    lc0_maia_agreement = bool(lc0_move and maia_move and lc0_move == maia_move)
    lc0_otter_agreement = bool(lc0_move and otter_move and lc0_move == otter_move)

    four_way_agreement = bool(
        sf_move and lc0_move and maia_move and otter_move and
        sf_move == lc0_move == maia_move == otter_move
    )
    four_way_disagreement = not four_way_agreement

    # Calculate average pairwise Jaccard similarity across candidate move sets
    pairwise_jaccards = []
    model_list = [m for m in models if m in top_move_sets and top_move_sets[m]]
    for i in range(len(model_list)):
        for j in range(i + 1, len(model_list)):
            s1 = top_move_sets[model_list[i]]
            s2 = top_move_sets[model_list[j]]
            union = s1.union(s2)
            if union:
                pairwise_jaccards.append(len(s1.intersection(s2)) / len(union))

    avg_jaccard = round(sum(pairwise_jaccards) / len(pairwise_jaccards), 4) if pairwise_jaccards else 0.0

    # Probabilities assigned by human models to Stockfish's top move
    maia_prob_for_sf = probabilities_map.get("maia", {}).get(sf_move) if sf_move else None
    otter_prob_for_sf = probabilities_map.get("otter", {}).get(sf_move) if sf_move else None

    # Candidate rank differences (1-indexed rank, or None if outside top_moves)
    def _rank_of(model: str, move: Optional[str]) -> Optional[int]:
        if not move or model not in top_moves_ordered:
            return None
        try:
            return top_moves_ordered[model].index(move) + 1
        except ValueError:
            return None

    rank_differences = {
        "sf_move_rank_in_lc0": _rank_of("lc0", sf_move),
        "sf_move_rank_in_maia": _rank_of("maia", sf_move),
        "sf_move_rank_in_otter": _rank_of("otter", sf_move),
        "maia_move_rank_in_sf": _rank_of("stockfish", maia_move),
        "otter_move_rank_in_sf": _rank_of("stockfish", otter_move),
    }

    # Human move comparisons
    human_metrics = {}
    if human_move:
        human_played_sf = bool(sf_move and human_move == sf_move)
        human_played_lc0 = bool(lc0_move and human_move == lc0_move)
        human_played_maia = bool(maia_move and human_move == maia_move)
        human_played_otter = bool(otter_move and human_move == otter_move)

        # Stockfish evaluations
        sf_scores = eval_by_move.get("stockfish", {})
        sf_best_val = sf_scores.get(sf_move) if sf_move else None
        sf_human_val = sf_scores.get(human_move)

        cpl = None
        if sf_best_val is not None and sf_human_val is not None:
            cpl = max(0.0, sf_best_val - sf_human_val)
        elif human_played_sf:
            cpl = 0.0

        human_metrics = {
            "human_move": human_move,
            "human_played_sf": human_played_sf,
            "human_played_lc0": human_played_lc0,
            "human_played_maia": human_played_maia,
            "human_played_otter": human_played_otter,
            "sf_eval_best_move": sf_best_val,
            "sf_eval_human_move": sf_human_val,
            "sf_cpl": round(cpl, 2) if cpl is not None else None,
        }

    return {
        "models_evaluated": models,
        "unanimous_move": unanimous,
        "four_way_agreement": four_way_agreement,
        "four_way_disagreement": four_way_disagreement,
        "unique_moves_count": len(unique_moves) if unique_moves else 1,
        "unique_candidate_moves": unique_moves,
        "candidate_moves_by_engine": candidate_moves,
        "top_moves_jaccard_overlap": avg_jaccard,
        "pairwise_agreements": {
            "stockfish_vs_lc0": sf_lc0_agreement,
            "stockfish_vs_maia": sf_maia_agreement,
            "stockfish_vs_otter": sf_otter_agreement,
            "maia_vs_otter": maia_otter_agreement,
            "lc0_vs_maia": lc0_maia_agreement,
            "lc0_vs_otter": lc0_otter_agreement,
        },
        "human_model_prob_for_sf_move": {
            "maia": maia_prob_for_sf,
            "otter": otter_prob_for_sf,
        },
        "rank_differences": rank_differences,
        "human_metrics": human_metrics,
    }
