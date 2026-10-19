"""Signal extraction for adaptive computation control in MOSAIC.

Extracts inexpensive, zero-engine signals from the board and neural models:
- Level 0 signals: Policy entropy, top-move margin, top-1 probability,
  challenge proxy, root value, check status, capture counts, tactical tension.
- Level 1 signals: Policy-value disagreement, value gap, top-2 value margin,
  candidate value spread, count of sound candidates.
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn.functional as F

from mosaic.search.evaluator_leaf import LeafEvaluation
from mosaic.search.reranker import CandidateMoveRecord, RerankResult


@dataclass
class PositionSignals:
    """Zero-engine signals extracted for adaptive computation decisions."""

    # Level 0 Signals (Root neural & board state)
    policy_entropy: float
    policy_margin: float  # P(m_1) - P(m_2)
    policy_top1_prob: float
    challenge_proxy: float
    root_value: float
    abs_root_value: float
    is_check: float
    legal_moves_count: int
    capture_count: int
    tactical_tension: float  # capture_count / max(legal_moves, 1)

    # Level 1 Signals (Available after candidate reranking)
    pv_disagreement: float = 0.0  # 1.0 if top policy move != top value move
    pv_value_gap: float = 0.0  # Q(m_val) - Q(m_pol)
    value_margin_1_2: float = 0.0  # Q(m_1*) - Q(m_2*)
    value_spread: float = 0.0  # max(Q) - min(Q)
    sound_candidate_count: int = 1

    # Experiment 015 Selective Signals
    checks_given_count: int = 0
    has_forcing_checks: float = 0.0
    search_instability_proxy: float = 0.0
    compositional_risk_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_level0_signals(board: chess.Board, leaf: LeafEvaluation) -> PositionSignals:
    """Extracts Level 0 signals from board and root leaf evaluation."""
    legal_moves = list(board.legal_moves)
    n_legal = len(legal_moves)

    # 1. Policy distribution metrics
    probs_list = [p for _, p in leaf.top_moves] if leaf.top_moves else [1.0 / max(n_legal, 1)]
    top1_prob = probs_list[0] if probs_list else 1.0
    top2_prob = probs_list[1] if len(probs_list) > 1 else 0.0
    policy_margin = max(0.0, top1_prob - top2_prob)

    # Shannon entropy over legal move probabilities
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs_list)

    # 2. Board tactical indicators
    is_check_val = 1.0 if board.is_check() else 0.0
    captures = sum(1 for m in legal_moves if board.is_capture(m))
    tactical_tension = captures / max(n_legal, 1)
    checks_given = sum(1 for m in legal_moves if board.gives_check(m))
    has_forcing_checks_val = 1.0 if checks_given > 0 else 0.0

    return PositionSignals(
        policy_entropy=round(entropy, 4),
        policy_margin=round(policy_margin, 4),
        policy_top1_prob=round(top1_prob, 4),
        challenge_proxy=round(leaf.challenge, 4),
        root_value=round(leaf.value, 4),
        abs_root_value=round(abs(leaf.value), 4),
        is_check=is_check_val,
        legal_moves_count=n_legal,
        capture_count=captures,
        tactical_tension=round(tactical_tension, 4),
        checks_given_count=checks_given,
        has_forcing_checks=has_forcing_checks_val,
    )


def augment_with_level1_signals(
    signals: PositionSignals,
    rerank_result: RerankResult,
    soundness_delta_v: float = 0.083,
) -> PositionSignals:
    """Augments signals with post-reranking candidate value metrics."""
    candidates = rerank_result.candidates
    if not candidates:
        return signals

    # Sort candidates by player_value descending
    sorted_by_val = sorted(candidates, key=lambda c: c.player_value, reverse=True)
    best_val_cand = sorted_by_val[0]
    second_val_cand = sorted_by_val[1] if len(sorted_by_val) > 1 else sorted_by_val[0]

    # Best policy candidate is candidates[0] since candidates were ordered by prior
    best_pol_cand = candidates[0]

    # Disagreement
    pv_disagrees = 1.0 if best_val_cand.move_uci != best_pol_cand.move_uci else 0.0
    pv_gap = max(0.0, best_val_cand.player_value - best_pol_cand.player_value)
    val_margin = max(0.0, best_val_cand.player_value - second_val_cand.player_value)
    val_spread = max(0.0, best_val_cand.player_value - min(c.player_value for c in candidates))

    # Sound candidate count
    sound_cands = [c for c in candidates if (best_val_cand.player_value - c.player_value) <= soundness_delta_v]

    # Instability proxy: root value vs candidate value divergence + close candidate spread
    instability = round(abs(signals.root_value - best_val_cand.player_value), 4)
    if val_margin < 0.015 and val_spread > 0.15:
        instability += 0.50

    # Compositional risk score:
    # High if high tactical tension without forcing checks (unresolved trades),
    # or subtle disagreement on quiet position (counterfactual trap),
    # or wide candidate ambiguity under high tension.
    comp_risk = 0.0
    if signals.tactical_tension > 0.20 and signals.has_forcing_checks == 0.0:
        comp_risk += 0.40
    if signals.tactical_tension <= 0.12 and pv_disagrees > 0.5:
        comp_risk += 0.35
    if len(sound_cands) >= 3 and signals.tactical_tension > 0.15:
        comp_risk += 0.25

    signals.pv_disagreement = pv_disagrees
    signals.pv_value_gap = round(pv_gap, 4)
    signals.value_margin_1_2 = round(val_margin, 4)
    signals.value_spread = round(val_spread, 4)
    signals.sound_candidate_count = len(sound_cands)
    signals.search_instability_proxy = round(instability, 4)
    signals.compositional_risk_score = round(min(1.0, comp_risk), 4)

    return signals
