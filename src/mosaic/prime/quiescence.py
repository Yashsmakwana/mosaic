"""MOSAIC Prime Tactical Quiescence Search Module.

Provides bounded tactical resolution for captures, checks, and promotions at search leaves.
Prevents the 1-ply SEE horizon effect and departure-square unpin blunders.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import chess

from mosaic.prime.constants import MATE_SCORE, MATE_THRESHOLD
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.transposition_table import PrimeBoundType, PrimeTranspositionTable
from mosaic.search.quiescence import PIECE_VALUES, mvv_lva_score
from mosaic.utils.logging import get_logger

logger = get_logger("mosaic.prime.quiescence")


@dataclass
class PrimeQSearchResult:
    """Summary of quiescence evaluation."""

    score: float
    nodes: int
    best_move: Optional[chess.Move] = None
    cutoffs: int = 0
    max_depth: int = 0


class PrimeQuiescenceSearch:
    """Bounded quiescence search engine with strict termination safeguards."""

    def __init__(
        self,
        evaluator: PrimeNeuralEvaluator,
        transposition_table: Optional[PrimeTranspositionTable] = None,
        max_q_depth: int = 6,
        max_q_nodes: int = 150,
        include_checks: bool = True,
        max_check_depth: int = 2,
        delta_margin_cp: float = 200.0,
    ):
        self.evaluator = evaluator
        self.tt = transposition_table
        self.max_q_depth = max_q_depth
        self.max_q_nodes = max_q_nodes
        self.include_checks = include_checks
        self.max_check_depth = max_check_depth
        self.delta_margin_cp = delta_margin_cp

        # Operational telemetry
        self.total_nodes = 0
        self.cutoffs = 0

    def search(
        self,
        board: chess.Board,
        alpha: float,
        beta: float,
        ply: int = 0,
        budget: Any = None,
    ) -> Tuple[float, int, Optional[chess.Move]]:
        """Executes quiescence search from a given position.

        Returns:
            (score_cp, nodes_searched, best_move)
        """
        nodes_before = self.total_nodes
        cutoffs_before = self.cutoffs
        max_d_holder = [0]
        best_move_holder: List[Optional[chess.Move]] = [None]

        score = self._qsearch(
            board=board,
            alpha=alpha,
            beta=beta,
            q_ply=0,
            search_ply=ply,
            check_ply=0,
            max_d_holder=max_d_holder,
            best_move_holder=best_move_holder,
            budget=budget,
        )

        nodes_searched = self.total_nodes - nodes_before
        return score, nodes_searched, best_move_holder[0]

    def _qsearch(
        self,
        board: chess.Board,
        alpha: float,
        beta: float,
        q_ply: int,
        search_ply: int,
        check_ply: int,
        max_d_holder: List[int],
        best_move_holder: List[Optional[chess.Move]],
        budget: Any = None,
    ) -> float:
        self.total_nodes += 1
        if (self.total_nodes & 7) == 0 and budget is not None:
            if budget.should_terminate():
                return alpha

        if q_ply > max_d_holder[0]:
            max_d_holder[0] = q_ply

        # 1. Terminal / Draw checks
        if board.is_checkmate():
            return -MATE_SCORE + search_ply

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves()
        ):
            return 0.0

        in_check = board.is_check()

        # 2. Stand-pat evaluation (if not in check)
        if not in_check:
            stand_pat = self.evaluator.evaluate(board)

            if stand_pat >= beta:
                self.cutoffs += 1
                return beta

            if stand_pat > alpha:
                alpha = stand_pat
        else:
            # In check: must escape check, cannot stand pat
            stand_pat = -MATE_SCORE + search_ply

        # 3. Safeguard: depth and node budget limits
        if q_ply >= self.max_q_depth or self.total_nodes >= self.max_q_nodes:
            return stand_pat

        # 4. Generate candidate forcing moves
        candidates: List[Tuple[chess.Move, int]] = []

        if in_check:
            # In check: consider all legal evasions
            for m in board.legal_moves:
                score = mvv_lva_score(board, m) if board.is_capture(m) else 0
                candidates.append((m, score))
        else:
            # Not in check: consider captures, promotions, and selective checks
            for m in board.legal_moves:
                is_cap = board.is_capture(m)
                is_promo = m.promotion is not None
                gives_chk = board.gives_check(m) if self.include_checks and check_ply < self.max_check_depth else False

                if is_cap or is_promo or gives_chk:
                    score = mvv_lva_score(board, m) if is_cap else (1000 if is_promo else 100)
                    candidates.append((m, score))

        if not candidates:
            return stand_pat

        # Sort moves: highest MVV-LVA score first
        candidates.sort(key=lambda x: x[1], reverse=True)

        # 5. Search candidates
        best_move = None
        for move, _ in candidates:
            is_cap = board.is_capture(move)
            is_promo = move.promotion is not None

            # Delta pruning (only when not in check and stand_pat is valid)
            if not in_check and is_cap and not is_promo:
                # Value of captured piece
                cap_sq = move.to_square
                cap_piece = board.piece_type_at(cap_sq)
                victim_val = PIECE_VALUES.get(cap_piece, 100) if cap_piece else 100
                if stand_pat + victim_val + self.delta_margin_cp < alpha:
                    continue

            board.push(move)
            new_check_ply = check_ply + 1 if board.is_check() else check_ply

            score = -self._qsearch(
                board=board,
                alpha=-beta,
                beta=-alpha,
                q_ply=q_ply + 1,
                search_ply=search_ply + 1,
                check_ply=new_check_ply,
                max_d_holder=max_d_holder,
                best_move_holder=best_move_holder,
                budget=budget,
            )
            board.pop()

            if score >= beta:
                self.cutoffs += 1
                return beta

            if score > alpha:
                alpha = score
                best_move = move
                if q_ply == 0:
                    best_move_holder[0] = move

        return alpha
