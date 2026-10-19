"""MOSAIC Prime Production Engine Interface.

High-level engine unifying SoftMoE neural evaluation, iterative-deepening alpha-beta search,
tactical quiescence, adaptive candidate expansion, history tracking, and creative diversity.
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Union

import chess
import torch

from mosaic.prime.adaptive_budget import BudgetAllocation, PrimeBudgetController
from mosaic.prime.alpha_beta import PrimeAlphaBetaSearch, PrimeSearchResult
from mosaic.prime.candidate_expansion import PrimeCandidateGenerator
from mosaic.prime.creative_selector import PrimeCreativeSelector, SelectionResult
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.history_tracker import PrimeHistoryTracker
from mosaic.prime.quiescence import PrimeQuiescenceSearch
from mosaic.prime.transposition_table import PrimeTranspositionTable
from mosaic.utils.logging import get_logger

logger = get_logger("mosaic.prime.engine")


class MosaicPrimeEngine:
    """MOSAIC Prime v1.0.0 High-Performance Standalone Chess Engine."""

    def __init__(
        self,
        evaluator: PrimeNeuralEvaluator,
        min_budget_ms: float = 1000.0,
        max_budget_ms: float = 10000.0,
        max_depth: int = 12,
        tt_entries: int = 250_000,
        creative_mode: str = "balanced",
        seed: int = 42,
    ):
        self.evaluator = evaluator
        self.min_budget_ms = min_budget_ms
        self.max_budget_ms = max_budget_ms
        self.default_creative_mode = creative_mode

        # Modular search components
        self.tt = PrimeTranspositionTable(max_entries=tt_entries)
        self.quiescence = PrimeQuiescenceSearch(
            evaluator=self.evaluator,
            transposition_table=self.tt,
            max_q_depth=6,
            max_q_nodes=30,
        )
        self.candidate_generator = PrimeCandidateGenerator(
            default_k=12,
            min_k=8,
            max_k=16,
            all_moves_threshold=20,
        )
        self.history_tracker = PrimeHistoryTracker()
        self.budget_controller = PrimeBudgetController(
            min_budget_ms=min_budget_ms,
            max_budget_ms=max_budget_ms,
            safety_margin_ms=40.0,
        )
        self.searcher = PrimeAlphaBetaSearch(
            evaluator=self.evaluator,
            tt=self.tt,
            quiescence=self.quiescence,
            candidate_generator=self.candidate_generator,
            history_tracker=self.history_tracker,
            max_depth=max_depth,
        )
        self.creative_selector = PrimeCreativeSelector(
            sound_threshold_cp=25.0,
            temperature=0.5,
            seed=seed,
        )

    @classmethod
    def load_default(
        cls,
        base_dir: Optional[Path] = None,
        device: Optional[torch.device] = None,
        min_budget_ms: float = 1000.0,
        max_budget_ms: float = 10000.0,
        creative_mode: str = "balanced",
    ) -> "MosaicPrimeEngine":
        """Loads engine with certified MOSAIC checkpoint."""
        if base_dir is None:
            # Try protected staging first, then release directory
            cand_dirs = [
                Path("releases/mosaic-v1.0.0"),
                Path("dist/protected_staging"),
                Path("../releases/mosaic-v1.0.0"),
            ]
            for d in cand_dirs:
                if (d / "model" / "MOSAIC-v1.0.0.pt").exists():
                    base_dir = d
                    break
                elif (d / "mosaic_v1_model.pt").exists():
                    base_dir = d
                    break

        if base_dir is None:
            base_dir = Path("releases/mosaic-v1.0.0")

        model_file = base_dir / "model" / "MOSAIC-v1.0.0.pt"
        if not model_file.exists():
            model_file = base_dir / "mosaic_v1_model.pt"

        if not model_file.exists():
            raise FileNotFoundError(f"Could not locate certified model checkpoint in {base_dir}")

        logger.info(f"Loading MOSAIC Prime neural evaluator from {model_file} on device {device or 'cpu'}")
        evaluator = PrimeNeuralEvaluator.from_checkpoint(model_file, device=device)
        return cls(
            evaluator=evaluator,
            min_budget_ms=min_budget_ms,
            max_budget_ms=max_budget_ms,
            creative_mode=creative_mode,
        )

    def request_stop(self) -> None:
        """Interrupts ongoing search immediately."""
        self.budget_controller.request_stop()

    def reset_game(self) -> None:
        """Clears transposition table and game move history."""
        self.tt.clear()
        self.history_tracker.reset()
        self.budget_controller.reset_stop()

    def sync_history(self, board: chess.Board, moves: Optional[List[chess.Move]] = None) -> None:
        """Synchronizes internal history tracker with a move sequence."""
        self.history_tracker.reset()
        if moves is None:
            self.history_tracker.record_state(board)
            return

        replay_board = chess.Board()
        self.history_tracker.record_state(replay_board)
        for m in moves:
            if m in replay_board.legal_moves:
                self.history_tracker.record_move(replay_board, m)
                replay_board.push(m)

    def select_move(
        self,
        board: chess.Board,
        explicit_budget_ms: Optional[float] = None,
        mode: Optional[str] = None,
        target_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Calculates and selects the best move for current board position.

        Args:
            board: Current chess.Board
            explicit_budget_ms: Optional override for calculation budget [1000..10000]
            mode: "balanced", "competitive", or "creative"
            target_k: Optional override for candidate count

        Returns:
            Dictionary with move_uci, san, score_cp, depth, latency_ms, telemetry.
        """
        if board.is_game_over():
            return {
                "move_uci": None,
                "san": None,
                "is_game_over": True,
                "latency_ms": 0.0,
            }

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return {
                "move_uci": None,
                "san": None,
                "is_game_over": True,
                "latency_ms": 0.0,
            }

        t0 = time.perf_counter()
        selection_mode = mode or self.default_creative_mode

        # 1. Evaluate top policy move for PCI computation
        policy_priors = self.evaluator.get_policy_priors(board)
        top_prob = policy_priors[0][1] if policy_priors else 0.5

        # 2. Allocate calculation budget (strictly 1,000 ms to 10,000 ms)
        allocation: BudgetAllocation = self.budget_controller.allocate(
            board=board,
            legal_moves_count=len(legal_moves),
            policy_top_prob=top_prob,
            explicit_budget_ms=explicit_budget_ms,
        )
        self.budget_controller.start(allocation)

        # 3. Iterative-deepening search
        search_res: PrimeSearchResult = self.searcher.search(
            board=board,
            budget=self.budget_controller,
            target_k=target_k,
        )

        # 4. Search completed within budget deadline

        # 5. Controlled creative selection among sound candidates
        if search_res.root_candidate_scores:
            evaluated_moves = search_res.root_candidate_scores
        else:
            evaluated_moves = [(search_res.best_move, search_res.score_cp, search_res.depth_reached)]

        sel_res: SelectionResult = self.creative_selector.select(
            board=board,
            evaluated_moves=evaluated_moves,
            mode=selection_mode,
        )

        final_move = sel_res.selected_move
        final_san = board.san(final_move) if final_move in board.legal_moves else None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # 6. Record move in history tracker
        self.history_tracker.record_move(board, final_move)

        pv_str = " ".join([m.uci() for m in search_res.pv])

        return {
            "move_uci": final_move.uci(),
            "san": final_san,
            "score_cp": round(sel_res.score_cp, 1),
            "depth_reached": search_res.depth_reached,
            "nodes_searched": search_res.nodes_searched,
            "qnodes_searched": search_res.qnodes_searched,
            "total_nodes": search_res.nodes_searched + search_res.qnodes_searched,
            "latency_ms": round(elapsed_ms, 1),
            "allocated_budget_ms": allocation.target_time_ms,
            "pci": allocation.pci,
            "pv": pv_str,
            "selection_mode": sel_res.mode,
            "is_divergent": sel_res.is_divergent,
            "soundness_gap_cp": sel_res.soundness_gap_cp,
            "sound_candidates_count": sel_res.sound_candidates_count,
            "tt_stats": self.tt.get_stats(),
        }
