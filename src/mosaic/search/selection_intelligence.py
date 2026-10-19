"""MOSAIC Experiment 026 — Selection Intelligence Engine.

Provides modular candidate selection architectures operating under a frozen candidate pool:
- S0: Frozen Baseline (SoftMoE selector + baseline bounded search)
- S1: Static Heuristic Ranker (0 forward passes; deterministic material, SEE, and tactical safety)
- S2: Improved Learned Ranker (Multi-signal contrastive scoring combining leaf value, policy logit, and material)
- S3: Confidence-Aware Ranker (Uncertainty-gated selection based on value dispersion and policy entropy)
- S4a: Ranking Only (Pure 0-ply candidate scoring)
- S4b: Ranking + Frozen Search (Depth 2, branch 2, quiescence 4)
- S4c: Ranking + Tactical Minimax (Depth 2, branch 3, quiescence 4, latency-bounded)
- S5: Diagnostic Oracle (Offline reference grader upper bound)

All selectors accept an invariant candidate pool and guarantee 100% legal moves.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np
import torch

from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.quiescence import PIECE_VALUES, compute_material_balance_normalized, mvv_lva_score
from mosaic.search.tactical_search import TacticalBoundedSearch, TacticalSearchResult
from mosaic.utils.logging import get_logger

logger = get_logger("search.selection_intelligence")


@dataclass
class SelectionResult:
    """Detailed result of move selection from a candidate pool."""

    selected_move_uci: str
    selected_move_san: str
    selected_score: float
    latency_ms: float
    nodes_evaluated: int
    quiescence_nodes: int
    total_nodes: int
    candidate_scores: Dict[str, float] = field(default_factory=dict)
    uncertainty_score: float = 0.0
    ranking_order: List[str] = field(default_factory=list)


def fast_see_proxy(board: chess.Board, move: chess.Move) -> float:
    """Fast 1-ply Static Exchange Evaluation (SEE) proxy in centipawns.
    
    Estimates the net material outcome on move.to_square after move is played.
    Positive: material gain. Negative: material loss (blunder/sacrifice).
    """
    to_sq = move.to_square
    from_sq = move.from_square
    moving_piece = board.piece_type_at(from_sq)
    if moving_piece is None:
        return 0.0

    piece_val = PIECE_VALUES.get(moving_piece, 100)
    target_piece = board.piece_type_at(to_sq)
    captured_val = PIECE_VALUES.get(target_piece, 0) if target_piece else 0

    if move.promotion:
        captured_val += PIECE_VALUES.get(move.promotion, 900) - 100

    # Test child position
    b_after = board.copy(stack=False)
    b_after.push(move)

    # Check if target square is attacked by opponent
    opp_color = b_after.turn  # opponent's turn
    opp_attackers = b_after.attackers(opp_color, to_sq)

    if not opp_attackers:
        # Destination square is completely safe
        return float(captured_val)

    # Destination is attacked: find lowest-value opponent attacker
    lowest_attacker_val = min(
        PIECE_VALUES.get(b_after.piece_type_at(sq), 1000) for sq in opp_attackers
    )

    friendly_defenders = b_after.attackers(not opp_color, to_sq)

    if not friendly_defenders:
        # Undefended piece on destination: net outcome = captured - moving piece
        return float(captured_val - piece_val)

    # Defended piece: opponent will capture if lowest attacker is less or equal to moving piece
    if lowest_attacker_val <= piece_val:
        # Opponent recaptures: net gain = captured - moving + friendly recapture
        return float(captured_val - piece_val + lowest_attacker_val)

    # Opponent cannot capture profitably
    return float(captured_val)


class StaticHeuristicRanker:
    """S1: Fast deterministic heuristic ranker without neural forward passes."""

    def __init__(
        self,
        w_capture: float = 1.0,
        w_see: float = 2.0,
        w_defense: float = 150.0,
        w_check: float = 80.0,
        w_center: float = 25.0,
    ):
        self.w_capture = w_capture
        self.w_see = w_see
        self.w_defense = w_defense
        self.w_check = w_check
        self.w_center = w_center

    def score_move(self, board: chess.Board, move: chess.Move) -> float:
        """Computes deterministic heuristic score for candidate move."""
        score = 0.0

        # 1. Capture / Promotion Score
        if board.is_capture(move):
            score += self.w_capture * mvv_lva_score(board, move)
        if move.promotion:
            score += PIECE_VALUES.get(move.promotion, 900)

        # 2. 1-Ply SEE Safety Proxy
        see_val = fast_see_proxy(board, move)
        score += self.w_see * see_val

        # 3. Hanging Defense: Did moving piece flee an attack?
        from_sq = move.from_square
        opp_color = not board.turn
        from_attackers = board.attackers(opp_color, from_sq)
        if from_attackers:
            piece_val = PIECE_VALUES.get(board.piece_type_at(from_sq), 100)
            score += self.w_defense * (piece_val / 300.0)

        # 4. Check Bonus
        if board.gives_check(move):
            score += self.w_check

        # 5. Center Control / Piece Activity Bonus
        to_sq = move.to_square
        if to_sq in [chess.E4, chess.D4, chess.E5, chess.D5]:
            score += self.w_center
        elif to_sq in [chess.C3, chess.F3, chess.C6, chess.F6]:
            score += self.w_center * 0.5

        # 6. King Safety: Castling bonus
        if board.is_castling(move):
            score += 120.0

        return score

    def select(self, board: chess.Board, candidates: List[str]) -> SelectionResult:
        t0 = time.perf_counter()
        scores: Dict[str, float] = {}

        legal_candidates = [m for m in candidates if chess.Move.from_uci(m) in board.legal_moves]
        if not legal_candidates:
            # Fallback to any legal move
            legal_moves = list(board.legal_moves)
            best_m = legal_moves[0].uci() if legal_moves else ""
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return SelectionResult(
                selected_move_uci=best_m,
                selected_move_san=board.san(chess.Move.from_uci(best_m)) if best_m else "",
                selected_score=0.0,
                latency_ms=lat_ms,
                nodes_evaluated=0,
                quiescence_nodes=0,
                total_nodes=0,
            )

        for m_uci in legal_candidates:
            m_obj = chess.Move.from_uci(m_uci)
            scores[m_uci] = self.score_move(board, m_obj)

        sorted_cands = sorted(legal_candidates, key=lambda m: scores[m], reverse=True)
        sel_uci = sorted_cands[0]
        sel_move = chess.Move.from_uci(sel_uci)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        return SelectionResult(
            selected_move_uci=sel_uci,
            selected_move_san=board.san(sel_move),
            selected_score=scores[sel_uci],
            latency_ms=lat_ms,
            nodes_evaluated=0,
            quiescence_nodes=0,
            total_nodes=0,
            candidate_scores=scores,
            ranking_order=sorted_cands,
        )


class ImprovedLearnedRanker:
    """S2: Multi-signal learned ranker combining neural value, policy, and material safety."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        w_neural_val: float = 1.0,
        w_mat_norm: float = 0.6,
        w_policy_prob: float = 0.4,
        w_see_safety: float = 0.5,
    ):
        self.evaluator = evaluator
        self.w_neural_val = w_neural_val
        self.w_mat_norm = w_mat_norm
        self.w_policy_prob = w_policy_prob
        self.w_see_safety = w_see_safety

    def select(self, board: chess.Board, candidates: List[str]) -> SelectionResult:
        t0 = time.perf_counter()
        legal_candidates = [m for m in candidates if chess.Move.from_uci(m) in board.legal_moves]

        if not legal_candidates:
            legal_moves = list(board.legal_moves)
            best_m = legal_moves[0].uci() if legal_moves else ""
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return SelectionResult(
                selected_move_uci=best_m,
                selected_move_san=board.san(chess.Move.from_uci(best_m)) if best_m else "",
                selected_score=0.0,
                latency_ms=lat_ms,
                nodes_evaluated=0,
                quiescence_nodes=0,
                total_nodes=0,
            )

        # 1. Root Evaluation for Policy Priors
        root_eval = self.evaluator.evaluate(board)
        policy_probs = root_eval.move_probs

        # 2. Batch Child Neural Evaluation
        child_boards = []
        child_moves = []
        for m_uci in legal_candidates:
            m_obj = chess.Move.from_uci(m_uci)
            b_c = board.copy(stack=False)
            b_c.push(m_obj)
            child_boards.append(b_c)
            child_moves.append(m_obj)

        child_evals = self.evaluator.evaluate_batch(child_boards)
        scores: Dict[str, float] = {}

        for m_obj, b_child, e_child in zip(child_moves, child_boards, child_evals):
            m_uci = m_obj.uci()

            # Negamax root perspective
            if b_child.is_checkmate():
                val_root = 1.0
            else:
                val_root = -e_child.value

            mat_norm = compute_material_balance_normalized(b_child)
            mat_root = -mat_norm  # root perspective

            prob = policy_probs.get(m_uci, 0.0)
            see_cp = fast_see_proxy(board, m_obj)
            see_norm = math.tanh(see_cp / 300.0)

            # Combined multi-signal score
            tot_score = (
                self.w_neural_val * val_root
                + self.w_mat_norm * mat_root
                + self.w_policy_prob * prob
                + self.w_see_safety * see_norm
            )
            scores[m_uci] = round(tot_score, 4)

        sorted_cands = sorted(legal_candidates, key=lambda m: scores[m], reverse=True)
        sel_uci = sorted_cands[0]
        sel_move = chess.Move.from_uci(sel_uci)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        return SelectionResult(
            selected_move_uci=sel_uci,
            selected_move_san=board.san(sel_move),
            selected_score=scores[sel_uci],
            latency_ms=lat_ms,
            nodes_evaluated=1 + len(child_boards),
            quiescence_nodes=0,
            total_nodes=1 + len(child_boards),
            candidate_scores=scores,
            ranking_order=sorted_cands,
        )


class ConfidenceAwareRanker:
    """S3: Uncertainty-gated ranker applying tactical safety shields under high dispersion."""

    def __init__(
        self,
        learned_ranker: ImprovedLearnedRanker,
        heuristic_ranker: StaticHeuristicRanker,
        dispersion_threshold: float = 0.25,
        margin_threshold: float = 0.10,
    ):
        self.learned_ranker = learned_ranker
        self.heuristic_ranker = heuristic_ranker
        self.dispersion_threshold = dispersion_threshold
        self.margin_threshold = margin_threshold

    def select(self, board: chess.Board, candidates: List[str]) -> SelectionResult:
        t0 = time.perf_counter()
        legal_candidates = [m for m in candidates if chess.Move.from_uci(m) in board.legal_moves]

        if not legal_candidates:
            return self.learned_ranker.select(board, candidates)

        # 1. Run learned ranker
        res_learned = self.learned_ranker.select(board, candidates)
        scores_arr = list(res_learned.candidate_scores.values())

        if len(scores_arr) > 1:
            dispersion = float(np.std(scores_arr))
            sorted_scores = sorted(scores_arr, reverse=True)
            margin = float(sorted_scores[0] - sorted_scores[1])
        else:
            dispersion = 0.0
            margin = 1.0

        # High uncertainty / sharp tactical risk condition
        is_uncertain = (dispersion > self.dispersion_threshold) or (margin < self.margin_threshold)

        if is_uncertain:
            # Tactical Safety Shield: Filter out moves with negative SEE
            safe_cands = []
            for m_uci in legal_candidates:
                m_obj = chess.Move.from_uci(m_uci)
                see_val = fast_see_proxy(board, m_obj)
                if see_val >= -50.0:  # Allow minimal tactical sacrifice
                    safe_cands.append(m_uci)

            if safe_cands:
                # Rank safe candidates using learned + heuristic ensemble
                best_safe = max(
                    safe_cands,
                    key=lambda m: res_learned.candidate_scores[m]
                    + 0.001 * self.heuristic_ranker.score_move(board, chess.Move.from_uci(m)),
                )
                sel_uci = best_safe
            else:
                sel_uci = res_learned.selected_move_uci
        else:
            sel_uci = res_learned.selected_move_uci

        sel_move = chess.Move.from_uci(sel_uci)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        return SelectionResult(
            selected_move_uci=sel_uci,
            selected_move_san=board.san(sel_move),
            selected_score=res_learned.candidate_scores.get(sel_uci, 0.0),
            latency_ms=lat_ms,
            nodes_evaluated=res_learned.nodes_evaluated,
            quiescence_nodes=0,
            total_nodes=res_learned.total_nodes,
            candidate_scores=res_learned.candidate_scores,
            uncertainty_score=round(dispersion, 4),
            ranking_order=res_learned.ranking_order,
        )


class BoundedSearchSelector:
    """S4: Bounded minimax search with learned candidate ordering."""

    def __init__(
        self,
        search_engine: TacticalBoundedSearch,
        ranker: Optional[ImprovedLearnedRanker] = None,
    ):
        self.search_engine = search_engine
        self.ranker = ranker

    def select(self, board: chess.Board, candidates: List[str]) -> SelectionResult:
        # Pre-order candidates using ranker if available
        if self.ranker is not None:
            res_rank = self.ranker.select(board, candidates)
            ordered_cands = res_rank.ranking_order
        else:
            ordered_cands = candidates

        search_res = self.search_engine.select_move(board, fixed_candidates=ordered_cands)

        return SelectionResult(
            selected_move_uci=search_res.selected_move_uci,
            selected_move_san=search_res.selected_move_san,
            selected_score=search_res.selected_score,
            latency_ms=search_res.latency_ms,
            nodes_evaluated=search_res.nodes_evaluated,
            quiescence_nodes=search_res.quiescence_nodes,
            total_nodes=search_res.total_nodes,
            ranking_order=ordered_cands,
        )
