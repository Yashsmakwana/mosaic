"""Strategic challenge and board feature analysis for MOSAIC candidate moves.

Computes 14 board/engine metrics before and after a candidate move,
and formulates 7 distinct challenge dimensions (Challenge A - G).
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import chess

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def get_material(board: chess.Board, color: chess.Color) -> int:
    """Calculate total material in centipawns for a given color."""
    total = 0
    for piece_type, val in PIECE_VALUES.items():
        total += len(board.pieces(piece_type, color)) * val
    return total


def get_king_zone(board: chess.Board, color: chess.Color) -> Set[chess.Square]:
    """Get the king square and surrounding 8 Chebyshev adjacent squares."""
    king_sq = board.king(color)
    if king_sq is None:
        return set()
    zone = {king_sq}
    r, f = chess.square_rank(king_sq), chess.square_file(king_sq)
    for dr in [-1, 0, 1]:
        for df in [-1, 0, 1]:
            nr, nf = r + dr, f + df
            if 0 <= nr <= 7 and 0 <= nf <= 7:
                zone.add(chess.square(nf, nr))
    return zone


def count_king_zone_attacks(
    board: chess.Board, attacker_color: chess.Color, defender_color: chess.Color
) -> int:
    """Count how many total attacks by attacker_color hit the defender's king zone."""
    zone = get_king_zone(board, defender_color)
    total_attacks = 0
    for sq in zone:
        attackers = board.attackers(attacker_color, sq)
        # Exclude king attacks on opponent king zone
        king_sq = board.king(attacker_color)
        if king_sq is not None and king_sq in attackers:
            total_attacks += len(attackers) - 1
        else:
            total_attacks += len(attackers)
    return total_attacks


def calculate_piece_tension(board: chess.Board) -> int:
    """Calculate total piece tension: sum of values of all pieces currently under attack."""
    tension = 0
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is not None and piece.piece_type != chess.KING:
            opp_color = not piece.color
            if board.is_attacked_by(opp_color, sq):
                tension += PIECE_VALUES[piece.piece_type]
    return tension


def count_direct_threats(
    board_before: chess.Board, board_after: chess.Board, move: chess.Move
) -> int:
    """Count newly attacked or higher-value opponent pieces threatened by the moved piece."""
    attacker_color = board_before.turn
    defender_color = not attacker_color
    to_sq = move.to_square
    moved_piece = board_after.piece_at(to_sq)
    if moved_piece is None:
        return 0

    moved_val = PIECE_VALUES[moved_piece.piece_type]
    threats = 0

    # Look at pieces attacked by the moved piece from its new square
    attacked_by_piece = board_after.attacks(to_sq)
    for target_sq in attacked_by_piece:
        target_piece = board_after.piece_at(target_sq)
        if target_piece is not None and target_piece.color == defender_color:
            target_val = PIECE_VALUES[target_piece.piece_type]
            # Threat 1: Target has higher or equal value
            if target_val >= moved_val:
                threats += 1
            else:
                # Threat 2: Target is undefended by opponent
                if not board_after.is_attacked_by(defender_color, target_sq):
                    threats += 1

    return threats


@dataclass
class CandidateChallengeFeatures:
    """Full set of measurable board, tactical, and specialist features for a candidate move."""

    # 1. Evaluation & Quality
    stockfish_cpl: float
    stockfish_eval: Optional[float]
    eval_change: float

    # 2. Material Imbalance
    material_before: int
    material_after: int
    material_delta: int
    is_capture: bool

    # 3 & 4 & 5. Mobility & Space
    own_mobility_before: int
    opponent_mobility_after: int
    opponent_mobility_restriction: float
    own_attacked_squares_before: int
    own_attacked_squares_after: int
    own_attacked_squares_delta: int

    # 6. Checks & Threats
    gives_check: bool
    direct_threats_count: int

    # 7. King Safety
    opp_king_zone_attacks_before: int
    opp_king_zone_attacks_after: int
    opp_king_zone_attacks_delta: int

    # 8. Tactical Sharpness
    opp_forcing_replies_count: int
    opp_forcing_ratio: float
    piece_tension_after: int

    # 9 & 10 & 11. Response Landscape
    meaningful_replies_estimate: int
    landscape_disruption_index: float

    # 12, 13 & 14. Specialist Alignment & Novelty
    specialist_agreement_count: int
    source_specialists: List[str]
    has_engine_support: bool
    has_behavioral_support: bool
    behavioral_engine_divergence: bool
    max_human_prob: float
    move_novelty_score: float

    # 7 Challenge Formulations (Challenge A - G)
    challenge_a_uncertainty: float
    challenge_b_disruption: float
    challenge_c_disagreement: float
    challenge_d_constraint: float
    challenge_e_tension: float
    challenge_f_asymmetry: float
    challenge_g_human_divergence: float
    composite_challenge_score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_challenge_features(
    board: chess.Board,
    move: chess.Move,
    stockfish_best_eval: float,
    candidate_eval: Optional[float],
    candidate_cpl: float,
    source_specialists: List[str],
    maia_prob: Optional[float] = None,
    otter_prob: Optional[float] = None,
) -> CandidateChallengeFeatures:
    """Extract all 14 measurable signals and compute 7 challenge scores for a candidate move."""
    side_to_move = board.turn
    opp_color = not side_to_move

    # Board before move
    mat_player_before = get_material(board, side_to_move)
    mat_opp_before = get_material(board, opp_color)
    mat_balance_before = mat_player_before - mat_opp_before

    own_mobility_before = board.legal_moves.count()
    is_cap = board.is_capture(move)

    # Attacks before move
    own_attacked_sqs_before = len(
        {sq for sq in chess.SQUARES if board.is_attacked_by(side_to_move, sq)}
    )
    king_zone_attacks_before = count_king_zone_attacks(
        board, side_to_move, opp_color
    )

    # Board after move
    board_after = board.copy()
    board_after.push(move)

    mat_player_after = get_material(board_after, side_to_move)
    mat_opp_after = get_material(board_after, opp_color)
    mat_balance_after = mat_player_after - mat_opp_after
    mat_delta = mat_balance_after - mat_balance_before

    opponent_mobility_after = board_after.legal_moves.count()
    opp_mobility_restriction = max(
        0.0,
        float(own_mobility_before - opponent_mobility_after)
        / max(1.0, float(own_mobility_before)),
    )

    own_attacked_sqs_after = len(
        {sq for sq in chess.SQUARES if board_after.is_attacked_by(side_to_move, sq)}
    )
    own_attacked_sqs_delta = own_attacked_sqs_after - own_attacked_sqs_before

    gives_chk = board_after.is_check()
    direct_threats = count_direct_threats(board, board_after, move)

    king_zone_attacks_after = count_king_zone_attacks(
        board_after, side_to_move, opp_color
    )
    king_zone_attacks_delta = (
        king_zone_attacks_after - king_zone_attacks_before
    )

    # Tactical Sharpness
    opp_forcing_replies = 0
    for reply in board_after.legal_moves:
        if board_after.is_capture(reply) or board_after.gives_check(reply):
            opp_forcing_replies += 1
    opp_forcing_ratio = (
        float(opp_forcing_replies) / max(1.0, float(opponent_mobility_after))
        if opponent_mobility_after > 0
        else 0.0
    )

    piece_tension = calculate_piece_tension(board_after)

    # Meaningful replies estimate
    meaningful_replies = opponent_mobility_after
    if gives_chk:
        meaningful_replies = min(meaningful_replies, 5)

    # Specialist alignment & probabilities
    spec_set = set(source_specialists)
    has_engine = bool(spec_set.intersection({"stockfish", "lc0"}))
    has_behav = bool(spec_set.intersection({"maia", "otter"}))
    behav_eng_diverge = has_behav and not has_engine

    prob_m = maia_prob or 0.0
    prob_o = otter_prob or 0.0
    max_h_prob = max(prob_m, prob_o)

    agreement_count = len(source_specialists)
    novelty_score = 1.0 - (agreement_count - 1) / 3.0  # 1.0 if unique, 0.0 if unanimous

    # Evaluation change
    eval_change = -float(candidate_cpl)

    # Landscape disruption index: captures dynamic shifts (material sacrifice, king attack surge, check)
    disruption = 0.0
    if gives_chk:
        disruption += 0.35
    if abs(mat_delta) > 0:
        disruption += 0.25
    if king_zone_attacks_delta > 0:
        disruption += min(0.30, king_zone_attacks_delta * 0.10)
    if direct_threats > 0:
        disruption += min(0.20, direct_threats * 0.10)
    landscape_disruption_index = min(1.0, disruption)

    # -------------------------------------------------------------
    # 7 Challenge Formulations (Normalized 0.0 to 1.0)
    # -------------------------------------------------------------

    # Challenge A: Opponent Response Uncertainty (Branching factor with tactical tension)
    # High opponent mobility + non-zero piece tension creates high branching uncertainty
    norm_mob = min(1.0, opponent_mobility_after / 45.0)
    norm_tension = min(1.0, piece_tension / 2500.0)
    challenge_a = 0.5 * norm_mob + 0.5 * norm_tension

    # Challenge B: Evaluation Landscape Disruption (Dynamic instability)
    challenge_b = landscape_disruption_index

    # Challenge C: Specialist Disagreement (Entropy among specialists)
    # Highest when specialists are split 2 vs 2 or 1 vs 3
    if agreement_count == 4:
        challenge_c = 0.0
    elif agreement_count == 3:
        challenge_c = 0.40
    elif agreement_count == 2:
        challenge_c = 0.85
    else:  # 1 specialist unique candidate
        challenge_c = 0.65

    # Challenge D: Reduction in Opponent's Strategically Obvious Choices (Constraint & Threat)
    # Gives check, attacks king zone, creates direct threats, restricts replies
    c_d = 0.0
    if gives_chk:
        c_d += 0.40
    c_d += min(0.30, direct_threats * 0.15)
    c_d += min(0.20, max(0, king_zone_attacks_delta) * 0.10)
    if opponent_mobility_after <= 15:
        c_d += 0.10
    challenge_d = min(1.0, c_d)

    # Challenge E: Tactical / Strategic Tension (Mutual captures & piece volatility)
    c_e = min(1.0, (piece_tension / 3000.0) * 0.7 + (opp_forcing_ratio * 0.3))
    challenge_e = c_e

    # Challenge F: Asymmetry Creation (Material imbalance and structural tension)
    c_f = 0.0
    if is_cap:
        c_f += 0.35
    if mat_delta != 0:
        c_f += 0.35
    if abs(own_attacked_sqs_delta) >= 3:
        c_f += 0.30
    challenge_f = min(1.0, c_f)

    # Challenge G: Human-Model Disagreement with Engine Consensus
    # Move favored by human models (Maia/Otter) but divergent from engines, with sound CPL
    c_g = 0.0
    if behav_eng_diverge:
        c_g = 0.5 + 0.5 * min(1.0, max_h_prob)
    elif has_behav and has_engine and agreement_count < 4:
        c_g = 0.3 * max_h_prob
    challenge_g = min(1.0, c_g)

    # Composite Challenge Score: balanced weighting across constraint, disruption, and tension
    composite = (
        0.25 * challenge_d  # Constraint & direct threats
        + 0.20 * challenge_b  # Dynamic landscape disruption
        + 0.20 * challenge_e  # Tactical tension
        + 0.15 * challenge_a  # Opponent branching uncertainty
        + 0.10 * challenge_c  # Specialist divergence
        + 0.10 * challenge_f  # Asymmetry
    )
    composite_challenge_score = round(min(1.0, composite), 4)

    return CandidateChallengeFeatures(
        stockfish_cpl=round(candidate_cpl, 2),
        stockfish_eval=candidate_eval,
        eval_change=round(eval_change, 2),
        material_before=mat_balance_before,
        material_after=mat_balance_after,
        material_delta=mat_delta,
        is_capture=is_cap,
        own_mobility_before=own_mobility_before,
        opponent_mobility_after=opponent_mobility_after,
        opponent_mobility_restriction=round(opp_mobility_restriction, 4),
        own_attacked_squares_before=own_attacked_sqs_before,
        own_attacked_squares_after=own_attacked_sqs_after,
        own_attacked_squares_delta=own_attacked_sqs_delta,
        gives_check=gives_chk,
        direct_threats_count=direct_threats,
        opp_king_zone_attacks_before=king_zone_attacks_before,
        opp_king_zone_attacks_after=king_zone_attacks_after,
        opp_king_zone_attacks_delta=king_zone_attacks_delta,
        opp_forcing_replies_count=opp_forcing_replies,
        opp_forcing_ratio=round(opp_forcing_ratio, 4),
        piece_tension_after=piece_tension,
        meaningful_replies_estimate=meaningful_replies,
        landscape_disruption_index=round(landscape_disruption_index, 4),
        specialist_agreement_count=agreement_count,
        source_specialists=source_specialists,
        has_engine_support=has_engine,
        has_behavioral_support=has_behav,
        behavioral_engine_divergence=behav_eng_diverge,
        max_human_prob=round(max_h_prob, 4),
        move_novelty_score=round(novelty_score, 4),
        challenge_a_uncertainty=round(challenge_a, 4),
        challenge_b_disruption=round(challenge_b, 4),
        challenge_c_disagreement=round(challenge_c, 4),
        challenge_d_constraint=round(challenge_d, 4),
        challenge_e_tension=round(challenge_e, 4),
        challenge_f_asymmetry=round(challenge_f, 4),
        challenge_g_human_divergence=round(challenge_g, 4),
        composite_challenge_score=composite_challenge_score,
    )


def pearson_corr(x: List[float], y: List[float]) -> float:
    """Calculate Pearson correlation coefficient between two equal-length lists."""
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    den_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
    den_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return round(num / (den_x * den_y), 4)


def cohen_d(group1: List[float], group2: List[float]) -> float:
    """Calculate Cohen's d effect size between two groups."""
    if len(group1) < 2 or len(group2) < 2:
        return 0.0
    m1, m2 = sum(group1) / len(group1), sum(group2) / len(group2)
    s1 = math.sqrt(sum((x - m1) ** 2 for x in group1) / (len(group1) - 1))
    s2 = math.sqrt(sum((x - m2) ** 2 for x in group2) / (len(group2) - 1))
    n1, n2 = len(group1), len(group2)
    s_pooled = math.sqrt(((n1 - 1) * (s1 ** 2) + (n2 - 1) * (s2 ** 2)) / (n1 + n2 - 2))
    if s_pooled == 0.0:
        return 0.0
    return round((m1 - m2) / s_pooled, 4)


def compute_mosaic_score(
    stockfish_cpl: float,
    composite_challenge: float,
    max_human_prob: float = 0.0,
    w_quality: float = 1.0,
    w_challenge: float = 0.35,
    w_human: float = 0.25,
    w_risk: float = 0.20,
) -> float:
    """Compute experimental MOSAIC score for a candidate move.
    
    Guarantees anti-leakage: ground-truth human played move is never passed or accessed.
    """
    quality = max(0.0, 1.0 - (stockfish_cpl / 100.0))
    risk = (stockfish_cpl / 100.0) ** 1.5 if stockfish_cpl > 25.0 else 0.0
    score = (
        w_quality * quality
        + w_challenge * composite_challenge
        + w_human * max_human_prob
        - w_risk * risk
    )
    return round(score, 4)
