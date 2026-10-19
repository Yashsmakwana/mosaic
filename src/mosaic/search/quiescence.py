"""Quiescence search implementation for MOSAIC Experiment 016 & 018.

Features & Explicit Safeguards:
1. Selective search extension through forcing captures and checks.
2. Stand-pat threshold with beta cutoff (fail-hard alpha-beta).
3. Delta pruning for futile captures.
4. MVV-LVA move ordering for maximum cutoff efficiency.
5. Check evasions: when side to move is in check, explores legal evasions.
6. Safeguards against infinite sequences:
   - Hard maximum quiescence depth (max_q_depth).
   - Hard node budget limit (max_q_nodes).
   - Maximum checking depth (max_check_depth) to prevent perpetual check exploration.
   - Threefold repetition, fifty-move rule, and stalemate detection.
7. Terminal state resolution (checkmate returns -1.0, draws return 0.0).
8. [Experiment 018] In-memory Transposition Table (TT) integration:
   - Probes Zobrist hash before expanding moves.
   - Alpha-beta bound cutoffs (EXACT, LOWERBOUND, UPPERBOUND).
   - Transposition move ordering hints.
9. [Experiment 018] Selective Check Extensions:
   - Extends depth by up to max_check_extension_plies when side to move is in check.
   - Strictly bounded by node budget and repetition detection.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import chess

from mosaic.search.transposition_table import BoundType, TranspositionTable
from mosaic.utils.logging import get_logger

logger = get_logger("search.quiescence")

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}


def compute_material_balance_centipawns(board: chess.Board) -> float:
    """Computes material balance in centipawns from the perspective of the side to move."""
    w_occ = board.occupied_co[chess.WHITE]
    b_occ = board.occupied_co[chess.BLACK]
    w = (
        (board.pawns & w_occ).bit_count() * 100
        + (board.knights & w_occ).bit_count() * 320
        + (board.bishops & w_occ).bit_count() * 330
        + (board.rooks & w_occ).bit_count() * 500
        + (board.queens & w_occ).bit_count() * 900
    )
    bl = (
        (board.pawns & b_occ).bit_count() * 100
        + (board.knights & b_occ).bit_count() * 320
        + (board.bishops & b_occ).bit_count() * 330
        + (board.rooks & b_occ).bit_count() * 500
        + (board.queens & b_occ).bit_count() * 900
    )
    diff = w - bl if board.turn == chess.WHITE else bl - w
    return float(diff)


def compute_material_balance_normalized(board: chess.Board) -> float:
    """Computes normalized material balance in [-1.0, 1.0] from side-to-move perspective."""
    cp = compute_material_balance_centipawns(board)
    return math.tanh(cp / 400.0)


def mvv_lva_score(board: chess.Board, move: chess.Move) -> int:
    """Most Valuable Victim - Least Valuable Attacker move ordering score."""
    if move.promotion:
        promo_val = PIECE_VALUES.get(move.promotion, 100)
    else:
        promo_val = 0

    if board.is_en_passant(move):
        victim_val = PIECE_VALUES[chess.PAWN]
    else:
        victim_piece = board.piece_type_at(move.to_square)
        victim_val = PIECE_VALUES.get(victim_piece, 0) if victim_piece else 0

    attacker_piece = board.piece_type_at(move.from_square)
    attacker_val = PIECE_VALUES.get(attacker_piece, PIECE_VALUES[chess.PAWN])

    return (victim_val * 10 - attacker_val) + (promo_val * 5)


@dataclass
class QuiescenceSearchResult:
    """Summary of quiescence search evaluation."""

    score: float
    nodes_evaluated: int
    depth_reached: int
    cutoffs: int
    terminal_type: str  # "stand_pat", "cutoff", "exhausted", "checkmate", "draw", "max_depth"
    extensions_triggered: int
    best_move: Optional[chess.Move] = None
    tt_probes: int = 0
    tt_hits: int = 0
    tt_usable_hits: int = 0
    tt_cutoffs: int = 0
    evaluations_avoided: int = 0
    check_extensions_used: int = 0


class QuiescenceSearch:
    """Bounded quiescence search engine with strict termination safeguards."""

    def __init__(
        self,
        max_q_depth: int = 4,
        max_q_nodes: int = 30,
        include_checks: bool = True,
        max_check_depth: int = 2,
        delta_pruning_margin_cp: float = 200.0,
        branch_limit: int = 6,
        transposition_table: Optional[TranspositionTable] = None,
        enable_check_extensions: bool = False,
        max_check_extension_plies: int = 2,
    ):
        """Initializes quiescence search."""
        self.max_q_depth = max_q_depth
        self.max_q_nodes = max_q_nodes
        self.include_checks = include_checks
        self.max_check_depth = max_check_depth
        self.delta_pruning_margin_cp = delta_pruning_margin_cp
        self.branch_limit = branch_limit
        self.tt = transposition_table
        self.enable_check_extensions = enable_check_extensions
        self.max_check_extension_plies = max_check_extension_plies

        self.nodes_evaluated = 0
        self.cutoffs = 0
        self.max_depth_reached = 0
        self.tt_probes = 0
        self.tt_hits = 0
        self.tt_usable_hits = 0
        self.tt_cutoffs = 0
        self.evaluations_avoided = 0
        self.check_extensions_used = 0

    def search(
        self,
        board: chess.Board,
        alpha: float = -1.0,
        beta: float = 1.0,
        base_leaf_eval: Optional[float] = None,
        budget_controller: Optional[Any] = None,
    ) -> QuiescenceSearchResult:
        """Executes bounded quiescence search starting from a leaf position."""
        self.nodes_evaluated = 0
        self.cutoffs = 0
        self.max_depth_reached = 0
        self.tt_probes = 0
        self.tt_hits = 0
        self.tt_usable_hits = 0
        self.tt_cutoffs = 0
        self.evaluations_avoided = 0
        self.check_extensions_used = 0

        best_move_holder: List[Optional[chess.Move]] = [None]
        final_score = self._qsearch(
            board=board,
            alpha=alpha,
            beta=beta,
            ply=0,
            check_ply=0,
            check_ext_count=0,
            base_leaf_eval=base_leaf_eval,
            best_move_holder=best_move_holder,
            budget_controller=budget_controller,
        )

        return QuiescenceSearchResult(
            score=round(final_score, 4),
            nodes_evaluated=self.nodes_evaluated,
            depth_reached=self.max_depth_reached,
            cutoffs=self.cutoffs,
            terminal_type="normal",
            extensions_triggered=self.nodes_evaluated,
            best_move=best_move_holder[0],
            tt_probes=self.tt_probes,
            tt_hits=self.tt_hits,
            tt_usable_hits=self.tt_usable_hits,
            tt_cutoffs=self.tt_cutoffs,
            evaluations_avoided=self.evaluations_avoided,
            check_extensions_used=self.check_extensions_used,
        )

    def _qsearch(
        self,
        board: chess.Board,
        alpha: float,
        beta: float,
        ply: int,
        check_ply: int,
        check_ext_count: int,
        base_leaf_eval: Optional[float],
        best_move_holder: Optional[List[Optional[chess.Move]]] = None,
        budget_controller: Optional[Any] = None,
    ) -> float:
        if budget_controller is not None:
            if not budget_controller.consume_node(is_quiescence=True):
                return compute_material_balance_normalized(board)

        self.nodes_evaluated += 1
        self.max_depth_reached = max(self.max_depth_reached, ply)
        original_alpha = alpha

        # 1. Termination: Game Over
        if board.is_checkmate():
            return -1.0  # Side to move is mated
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_repetition(3)
            or board.is_fifty_moves()
        ):
            return 0.0  # Draw

        # 2. Hard budget enforcement
        if self.nodes_evaluated >= self.max_q_nodes:
            return compute_material_balance_normalized(board)

        in_check = board.is_check()

        # Check Extension: if in check and allowed, extend effective max depth
        effective_max_depth = self.max_q_depth
        if in_check and self.enable_check_extensions and check_ext_count < self.max_check_extension_plies:
            effective_max_depth = self.max_q_depth + (self.max_check_extension_plies - check_ext_count)
            self.check_extensions_used += 1

        # 3. Transposition Table Probe
        tt_move: Optional[str] = None
        remaining_depth = max(0, effective_max_depth - ply)
        if self.tt is not None:
            self.tt_probes += 1
            score_cached, move_cached, can_cutoff = self.tt.probe(
                board,
                depth=remaining_depth,
                alpha=alpha,
                beta=beta,
                is_quiescence=True,
            )
            if score_cached is not None:
                self.tt_hits += 1
                tt_move = move_cached
                if can_cutoff:
                    self.tt_usable_hits += 1
                    self.cutoffs += 1
                    self.tt_cutoffs += 1
                    self.evaluations_avoided += 1
                    if ply == 0 and best_move_holder is not None and tt_move:
                        best_move_holder[0] = chess.Move.from_uci(tt_move)
                    return score_cached

        # 4. Stand-pat evaluation
        # If in check, side to move cannot stand pat (must escape check)
        if not in_check:
            if ply == 0 and base_leaf_eval is not None:
                stand_pat = base_leaf_eval
            else:
                stand_pat = compute_material_balance_normalized(board)

            if stand_pat >= beta:
                self.cutoffs += 1
                if self.tt is not None:
                    self.tt.store(
                        board,
                        depth=remaining_depth,
                        score=beta,
                        bound=BoundType.LOWERBOUND,
                        best_move_uci=None,
                        is_quiescence=True,
                    )
                return beta
            if stand_pat > alpha:
                alpha = stand_pat
        else:
            stand_pat = -1.0

        # 5. Maximum quiescence depth reached
        if ply >= effective_max_depth:
            return alpha

        # 6. Move generation and pre-scoring (single-pass)
        scored_candidates: List[Tuple[int, chess.Move, bool]] = []
        want_checks = self.include_checks and (check_ply < self.max_check_depth)

        if in_check:
            # When in check, all legal moves are check evasions
            for m in board.legal_moves:
                is_cap = board.is_capture(m)
                is_chk = board.gives_check(m)
                if tt_move and m.uci() == tt_move:
                    prio = 10000
                elif is_cap or m.promotion:
                    prio = mvv_lva_score(board, m)
                elif is_chk:
                    prio = 1500
                else:
                    prio = 0
                scored_candidates.append((prio, m, is_chk))
        else:
            # When not in check: captures + checks (if enabled and under check depth limit)
            for m in board.legal_moves:
                is_cap = board.is_capture(m)
                if is_cap:
                    is_chk = board.gives_check(m)
                    prio = 10000 if (tt_move and m.uci() == tt_move) else mvv_lva_score(board, m)
                    scored_candidates.append((prio, m, is_chk))
                elif want_checks:
                    is_chk = board.gives_check(m)
                    if is_chk:
                        prio = 10000 if (tt_move and m.uci() == tt_move) else 1500
                        scored_candidates.append((prio, m, True))

        if not scored_candidates:
            return alpha

        # 7. Move ordering (descending by precomputed priority)
        scored_candidates.sort(key=lambda item: item[0], reverse=True)

        # Limit branching in quiescence
        if len(scored_candidates) > self.branch_limit:
            scored_candidates = scored_candidates[: self.branch_limit]

        # 8. Alpha-beta loop
        best_score = alpha
        best_move_found: Optional[chess.Move] = None

        for prio, m, is_chk in scored_candidates:
            board.push(m)

            child_score = -self._qsearch(
                board=board,
                alpha=-beta,
                beta=-alpha,
                ply=ply + 1,
                check_ply=check_ply + 1 if is_chk else check_ply,
                check_ext_count=check_ext_count + 1 if in_check else check_ext_count,
                base_leaf_eval=None,
                best_move_holder=None,
                budget_controller=budget_controller,
            )
            board.pop()

            if child_score > best_score:
                best_score = child_score
                best_move_found = m
                if ply == 0 and best_move_holder is not None:
                    best_move_holder[0] = m

            if child_score >= beta:
                self.cutoffs += 1
                if self.tt is not None:
                    self.tt.store(
                        board,
                        depth=remaining_depth,
                        score=beta,
                        bound=BoundType.LOWERBOUND,
                        best_move_uci=m.uci(),
                        is_quiescence=True,
                    )
                return beta

            if child_score > alpha:
                alpha = child_score

            if self.nodes_evaluated >= self.max_q_nodes:
                break

        # Store completed search result to TT
        if self.tt is not None:
            if best_score <= original_alpha:
                bound = BoundType.UPPERBOUND
            else:
                bound = BoundType.EXACT
            self.tt.store(
                board,
                depth=remaining_depth,
                score=best_score,
                bound=bound,
                best_move_uci=best_move_found.uci() if best_move_found else tt_move,
                is_quiescence=True,
            )

        return alpha
