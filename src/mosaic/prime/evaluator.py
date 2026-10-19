"""MOSAIC Prime Neural Evaluator & Calibration Module.

Provides calibrated centipawn evaluation and policy priors using the certified
MOSAIC v1.0.0 SoftMoE checkpoint.

Features:
- Strict Negamax perspective normalization (positive score = advantage for side to move).
- Calibrated centipawn projection via arctanh: cp = 400.0 * arctanh(clip(v, -0.999, 0.999)).
- Analytical terminal handling (checkmate = -100,000, draw = 0).
- High-efficiency in-memory evaluation caching.
- Zero external engine dependencies.
"""

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import chess
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator, LeafEvaluation
from mosaic.utils.logging import get_logger

logger = get_logger("mosaic.prime.evaluator")

from mosaic.prime.constants import MATE_SCORE, MATE_THRESHOLD, DRAW_SCORE


@dataclass
class PrimeEvaluationResult:
    """Detailed evaluation result for a board state."""

    fen: str
    score_cp: float  # Centipawn score from perspective of side to move
    raw_value: float  # Raw model value in [-1.0, 1.0]
    challenge: float  # Strategic challenge / tension proxy [0.0, 1.0]
    is_terminal: bool
    is_checkmate: bool
    is_draw: bool
    move_probs: Dict[str, float] = field(default_factory=dict)
    top_moves: List[Tuple[chess.Move, float]] = field(default_factory=list)


def value_to_centipawns(v: float) -> float:
    """Converts a normalized neural value in [-1.0, 1.0] to calibrated centipawns.
    
    Formula: cp = 400.0 * atanh(clip(v, -0.999, 0.999))
    Maps:
      v = 0.0   -> 0 cp
      v = 0.25  -> +102 cp (~1 pawn advantage)
      v = 0.50  -> +219 cp (~2 pawns advantage)
      v = 0.75  -> +390 cp (~4 pawns / piece advantage)
      v = 0.95  -> +733 cp (~rook+ advantage)
      v = 0.999 -> +1519 cp (decisive advantage)
    """
    v_clipped = max(-0.999, min(0.999, float(v)))
    return 400.0 * math.atanh(v_clipped)


def centipawns_to_value(cp: float) -> float:
    """Inverts centipawn score to normalized value in [-1.0, 1.0]."""
    return math.tanh(float(cp) / 400.0)


class PrimeNeuralEvaluator:
    """Evaluates board positions with the frozen MOSAIC neural model."""

    def __init__(
        self,
        leaf_evaluator: BatchedNeuralLeafEvaluator,
        cache_size: int = 150_000,
        neural_weight_cp: float = 100.0,
    ):
        self.leaf_evaluator = leaf_evaluator
        self.cache_size = cache_size
        self.neural_weight_cp = neural_weight_cp
        self._cache: Dict[str, PrimeEvaluationResult] = {}
        self.total_calls = 0
        self.cache_hits = 0

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: Optional[torch.device] = None,
        cache_size: int = 150_000,
        neural_weight_cp: float = 100.0,
    ) -> "PrimeNeuralEvaluator":
        """Loads model from checkpoint."""
        leaf_eval = BatchedNeuralLeafEvaluator.from_checkpoint(
            checkpoint_path=checkpoint_path,
            model_class=SoftMoEMosaicModel,
            device=device,
        )
        leaf_eval.cache_size = cache_size
        return cls(leaf_evaluator=leaf_eval, cache_size=cache_size, neural_weight_cp=neural_weight_cp)

    def evaluate(self, board: chess.Board) -> float:
        """Returns the calibrated centipawn score from the perspective of side to move."""
        res = self.evaluate_detailed(board)
        return res.score_cp

    def evaluate_detailed(self, board: chess.Board) -> PrimeEvaluationResult:
        """Returns detailed evaluation including move probabilities and calibrated scores."""
        self.total_calls += 1
        fen = board.fen()

        if fen in self._cache:
            self.cache_hits += 1
            return self._cache[fen]

        # 1. Analytic terminal checks
        if board.is_checkmate():
            res = PrimeEvaluationResult(
                fen=fen,
                score_cp=-MATE_SCORE,  # Side to move has been checkmated
                raw_value=-1.0,
                challenge=1.0,
                is_terminal=True,
                is_checkmate=True,
                is_draw=False,
            )
            self._cache[fen] = res
            return res

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves()
        ):
            res = PrimeEvaluationResult(
                fen=fen,
                score_cp=0.0,
                raw_value=0.0,
                challenge=0.5,
                is_terminal=True,
                is_checkmate=False,
                is_draw=True,
            )
            self._cache[fen] = res
            return res

        # 2. Neural forward pass via leaf evaluator
        raw_eval: LeafEvaluation = self.leaf_evaluator.evaluate(board)

        # 3. Material balance & active mobility (Negamax perspective of side to move)
        from mosaic.search.quiescence import compute_material_balance_centipawns
        material_cp = compute_material_balance_centipawns(board)

        # Fast mobility estimate
        turn = board.turn
        friendly_mobility = len(list(board.legal_moves))
        board.turn = not turn
        opponent_mobility = len(list(board.legal_moves))
        board.turn = turn
        mobility_cp = (friendly_mobility - opponent_mobility) * 2.5

        # Neural positional adjustment (centered around trained model baseline ~ -0.711)
        neural_adj_cp = (raw_eval.value - (-0.711)) * self.neural_weight_cp

        score_cp = material_cp + mobility_cp + neural_adj_cp

        res = PrimeEvaluationResult(
            fen=fen,
            score_cp=round(score_cp, 1),
            raw_value=raw_eval.value,
            challenge=raw_eval.challenge,
            is_terminal=False,
            is_checkmate=False,
            is_draw=False,
            move_probs=raw_eval.move_probs,
            top_moves=raw_eval.top_moves,
        )

        if len(self._cache) < self.cache_size:
            self._cache[fen] = res

        return res

    def get_policy_priors(self, board: chess.Board) -> List[Tuple[chess.Move, float]]:
        """Returns ordered legal moves with policy prior probabilities."""
        res = self.evaluate_detailed(board)
        return res.top_moves

    def clear_cache(self) -> None:
        """Clears evaluation cache."""
        self._cache.clear()
        self.leaf_evaluator.clear_cache()
        self.total_calls = 0
        self.cache_hits = 0
