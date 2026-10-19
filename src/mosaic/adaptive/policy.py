"""Adaptive decision policy engine for MOSAIC Experiment 014.

Dynamically routes inference among:
- Level 0: Direct neural policy prediction (~4 ms).
- Level 1: Candidate reranking with 1-ply value verification (~25-50 ms).
- Level 2: Bounded tree search (beam search or alpha-beta minimax, ~65-120 ms).
"""

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import chess

from mosaic.adaptive.controllers import AdaptiveController
from mosaic.adaptive.signals import (
    PositionSignals,
    augment_with_level1_signals,
    extract_level0_signals,
)
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.reranker import CandidateReranker, RerankResult
from mosaic.search.tree_search import (
    BoundedAlphaBetaSearch,
    BoundedBeamSearch,
    BoundedTreeSearchResult,
)
from mosaic.utils.logging import get_logger

logger = get_logger("adaptive.policy")


@dataclass
class AdaptiveDecisionResult:
    """Detailed record of an adaptive decision policy execution."""

    selected_move_uci: str
    selected_move_san: str
    level_selected: int  # 0, 1, or 2
    escalation_path: List[str]  # e.g. ["L0", "L1", "L2"]
    escalation_reasons: List[str]
    nodes_evaluated: int
    latency_ms: float
    signals: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_move_uci": self.selected_move_uci,
            "selected_move_san": self.selected_move_san,
            "level_selected": self.level_selected,
            "escalation_path": self.escalation_path,
            "escalation_reasons": self.escalation_reasons,
            "nodes_evaluated": self.nodes_evaluated,
            "latency_ms": round(self.latency_ms, 3),
            "signals": self.signals,
        }


class AdaptiveDecisionPolicy:
    """Orchestrates multi-level computation escalation for chess move selection."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        controller: AdaptiveController,
        level1_engine: CandidateReranker,
        level2_engine: Union[BoundedBeamSearch, BoundedAlphaBetaSearch],
    ):
        self.evaluator = evaluator
        self.controller = controller
        self.level1_engine = level1_engine
        self.level2_engine = level2_engine

    def select_move(self, board: chess.Board) -> AdaptiveDecisionResult:
        """Executes adaptive computation escalation and selects legal chess move."""
        t0 = time.perf_counter()
        escalation_path = ["L0"]
        escalation_reasons: List[str] = []
        total_nodes = 0

        if board.is_game_over():
            return AdaptiveDecisionResult(
                selected_move_uci="",
                selected_move_san="",
                level_selected=0,
                escalation_path=escalation_path,
                escalation_reasons=["game_over"],
                nodes_evaluated=0,
                latency_ms=0.0,
                signals={},
            )

        # -------------------------------------------------------------
        # Level 0: Direct neural leaf evaluation
        # -------------------------------------------------------------
        leaf_0 = self.evaluator.evaluate(board)
        total_nodes += 1
        signals = extract_level0_signals(board, leaf_0)

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            # Forced move
            m0 = legal_moves[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return AdaptiveDecisionResult(
                selected_move_uci=m0.uci(),
                selected_move_san=board.san(m0),
                level_selected=0,
                escalation_path=escalation_path,
                escalation_reasons=["forced_move"],
                nodes_evaluated=total_nodes,
                latency_ms=lat_ms,
                signals=signals.to_dict(),
            )

        # Check escalation from Level 0 to Level 1
        esc_l1, reason_l1 = self.controller.should_escalate_to_level_1(signals)

        if not esc_l1:
            # Settle at Level 0
            best_m = leaf_0.top_moves[0][0] if leaf_0.top_moves else legal_moves[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return AdaptiveDecisionResult(
                selected_move_uci=best_m.uci(),
                selected_move_san=board.san(best_m),
                level_selected=0,
                escalation_path=escalation_path,
                escalation_reasons=[reason_l1],
                nodes_evaluated=total_nodes,
                latency_ms=lat_ms,
                signals=signals.to_dict(),
            )

        # -------------------------------------------------------------
        # Level 1: Candidate reranking with 1-ply value head
        # -------------------------------------------------------------
        escalation_path.append("L1")
        escalation_reasons.append(reason_l1)

        rerank_res = self.level1_engine.select_move(board)
        # Avoid double-counting root evaluation node
        total_nodes += max(0, rerank_res.nodes_evaluated - 1)

        signals = augment_with_level1_signals(signals, rerank_res)

        # Check escalation from Level 1 to Level 2
        esc_l2, reason_l2 = self.controller.should_escalate_to_level_2(signals)

        if not esc_l2:
            # Settle at Level 1
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return AdaptiveDecisionResult(
                selected_move_uci=rerank_res.selected_move_uci,
                selected_move_san=rerank_res.selected_move_san,
                level_selected=1,
                escalation_path=escalation_path,
                escalation_reasons=escalation_reasons + [reason_l2],
                nodes_evaluated=total_nodes,
                latency_ms=lat_ms,
                signals=signals.to_dict(),
            )

        # -------------------------------------------------------------
        # Level 2: Bounded tree search (Beam or Alpha-Beta)
        # -------------------------------------------------------------
        escalation_path.append("L2")
        escalation_reasons.append(reason_l2)

        search_res = self.level2_engine.select_move(board)
        total_nodes += max(0, search_res.nodes_evaluated - 1)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return AdaptiveDecisionResult(
            selected_move_uci=search_res.selected_move_uci,
            selected_move_san=search_res.selected_move_san,
            level_selected=2,
            escalation_path=escalation_path,
            escalation_reasons=escalation_reasons,
            nodes_evaluated=total_nodes,
            latency_ms=lat_ms,
            signals=signals.to_dict(),
        )
