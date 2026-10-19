"""MOSAIC Prime Adaptive Budget Allocator Module.

Computes Position Complexity Index (PCI) and allocates computation time between
1,000 ms (1.0 s) and 10,000 ms (10.0 s), with hard deadline and cancellation enforcement.
"""

from dataclasses import dataclass
import threading
import time
from typing import Any, Dict, List, Optional

import chess

from mosaic.utils.logging import get_logger

logger = get_logger("mosaic.prime.adaptive_budget")


@dataclass
class BudgetAllocation:
    """Allocated search time and complexity diagnostics."""

    pci: float  # Position Complexity Index [0.0, 1.0]
    target_time_ms: float
    min_time_ms: float
    max_time_ms: float
    reason: str


class PrimeBudgetController:
    """Manages computation time allocation and real-time execution bounds."""

    def __init__(
        self,
        min_budget_ms: float = 1000.0,
        max_budget_ms: float = 10000.0,
        safety_margin_ms: float = 50.0,
    ):
        self.min_budget_ms = min_budget_ms
        self.max_budget_ms = max_budget_ms
        self.safety_margin_ms = safety_margin_ms

        self.start_time: float = 0.0
        self.target_time_ms: float = min_budget_ms
        self.deadline: float = 0.0
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        """Signals search to terminate immediately and gracefully."""
        self._stop_event.set()

    def reset_stop(self) -> None:
        """Clears the stop signal."""
        self._stop_event.clear()

    def compute_pci(
        self,
        board: chess.Board,
        legal_moves_count: int,
        policy_top_prob: float = 0.5,
    ) -> float:
        """Computes Position Complexity Index (PCI) in [0.0, 1.0].
        
        Factors:
        - T_sharp: In check, queens on board, mutual attacks
        - D_cands: Number of legal moves / candidate choices
        - M_threat: Policy uncertainty (low top probability = high uncertainty)
        - K_safety: King castled or exposed
        """
        # 1. Tactical sharpness factor [0.0, 1.0]
        t_sharp = 0.0
        if board.is_check():
            t_sharp += 0.5
        w_queen = bool(board.queens & board.occupied_co[chess.WHITE])
        b_queen = bool(board.queens & board.occupied_co[chess.BLACK])
        if w_queen and b_queen:
            t_sharp += 0.3
        elif w_queen or b_queen:
            t_sharp += 0.15

        # 2. Candidate dispersion factor [0.0, 1.0]
        # 10 legal moves -> 0.1, 40 legal moves -> 0.7, 60+ legal moves -> 1.0
        d_cands = min(1.0, max(0.0, legal_moves_count / 50.0))

        # 3. Policy entropy / uncertainty factor [0.0, 1.0]
        # If top move prob is 0.9 -> uncertainty is 0.1; if top move prob is 0.2 -> uncertainty is 0.8
        m_threat = max(0.0, min(1.0, 1.0 - policy_top_prob))

        # 4. King safety factor [0.0, 1.0]
        k_safety = 0.2
        king_sq = board.king(board.turn)
        if king_sq is not None:
            # Check attacks near king
            opp = not board.turn
            surrounding = chess.SquareSet(chess.BB_KING_ATTACKS[king_sq])
            attacked_near_king = sum(1 for sq in surrounding if board.is_attacked_by(opp, sq))
            k_safety = min(1.0, attacked_near_king / 4.0)

        pci = 0.35 * t_sharp + 0.25 * d_cands + 0.25 * m_threat + 0.15 * k_safety
        return round(max(0.0, min(1.0, pci)), 3)

    def allocate(
        self,
        board: chess.Board,
        legal_moves_count: int,
        policy_top_prob: float = 0.5,
        explicit_budget_ms: Optional[float] = None,
    ) -> BudgetAllocation:
        """Determines target calculation time in milliseconds."""
        self.reset_stop()

        if explicit_budget_ms is not None:
            # Clamp to allowed minimum and maximum
            target_ms = max(self.min_budget_ms, min(self.max_budget_ms, explicit_budget_ms))
            pci = self.compute_pci(board, legal_moves_count, policy_top_prob)
            return BudgetAllocation(
                pci=pci,
                target_time_ms=target_ms,
                min_time_ms=self.min_budget_ms,
                max_time_ms=self.max_budget_ms,
                reason="explicit_request",
            )

        if legal_moves_count <= 1:
            # Only 1 legal move: allocate minimum budget (1,000 ms)
            return BudgetAllocation(
                pci=0.0,
                target_time_ms=self.min_budget_ms,
                min_time_ms=self.min_budget_ms,
                max_time_ms=self.max_budget_ms,
                reason="single_legal_move",
            )

        pci = self.compute_pci(board, legal_moves_count, policy_top_prob)
        # Linear interpolation between min and max budget
        target_ms = self.min_budget_ms + pci * (self.max_budget_ms - self.min_budget_ms)

        return BudgetAllocation(
            pci=pci,
            target_time_ms=round(target_ms, 1),
            min_time_ms=self.min_budget_ms,
            max_time_ms=self.max_budget_ms,
            reason="pci_adaptive",
        )

    def start(self, allocation: BudgetAllocation) -> None:
        """Starts timer for search execution."""
        self.start_time = time.perf_counter()
        self.target_time_ms = allocation.target_time_ms
        self.deadline = self.start_time + (self.target_time_ms / 1000.0)

    def elapsed_ms(self) -> float:
        """Returns elapsed search time in milliseconds."""
        return (time.perf_counter() - self.start_time) * 1000.0

    def should_terminate(self) -> bool:
        """Checks if search should stop immediately."""
        if self._stop_event.is_set():
            return True
        if self.deadline == 0.0:
            return False
        # Check against target deadline with safety margin
        now = time.perf_counter()
        if now >= self.deadline - (self.safety_margin_ms / 1000.0):
            return True
        return False

    def can_start_new_depth(self, last_iteration_duration_ms: float) -> bool:
        """Estimates whether next iterative deepening depth will finish within deadline."""
        if self._stop_event.is_set():
            return False
        # In minimax alpha-beta, branching factor is ~3.0x - 5.0x
        predicted_next_duration = last_iteration_duration_ms * 4.0
        time_left_ms = self.target_time_ms - self.elapsed_ms()
        return time_left_ms > predicted_next_duration
