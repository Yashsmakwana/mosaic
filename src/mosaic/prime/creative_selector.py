"""MOSAIC Prime Controlled Creative Diversity & Meaningful Chaos Module.

Enables surprising, dynamic, and non-repetitive chess play by selecting among
verified sound candidate moves without blundering or leaking evaluation.
"""

from dataclasses import dataclass
import math
import random
from typing import Any, Dict, List, Optional, Tuple

import chess

from mosaic.prime.evaluator import MATE_THRESHOLD
from mosaic.utils.logging import get_logger

logger = get_logger("mosaic.prime.creative_selector")


@dataclass
class CandidateMoveEvaluation:
    """Evaluation summary for a root candidate move."""

    move: chess.Move
    score_cp: float
    depth_reached: int
    is_sound: bool
    soundness_gap_cp: float
    interestingness_score: float
    features: Dict[str, Any]


@dataclass
class SelectionResult:
    """Result of creative move selection."""

    selected_move: chess.Move
    score_cp: float
    mode: str
    is_divergent: bool
    soundness_gap_cp: float
    sound_candidates_count: int
    all_evaluated: List[CandidateMoveEvaluation]


class PrimeCreativeSelector:
    """Selects moves balancing chess soundness with strategic surprise and creative dynamics."""

    def __init__(
        self,
        sound_threshold_cp: float = 25.0,
        temperature: float = 0.5,
        seed: Optional[int] = 42,
    ):
        self.sound_threshold_cp = sound_threshold_cp
        self.temperature = temperature
        self.rng = random.Random(seed)

    def select(
        self,
        board: chess.Board,
        evaluated_moves: List[Tuple[chess.Move, float, int]],
        mode: str = "balanced",
    ) -> SelectionResult:
        """Selects a move from searched candidates.

        Args:
            board: Current chess.Board
            evaluated_moves: List of (chess.Move, score_cp, depth) sorted descending by score.
            mode: "competitive", "balanced", or "creative"

        Returns:
            SelectionResult with chosen move and decision provenance.
        """
        if not evaluated_moves:
            legal = list(board.legal_moves)
            fallback = legal[0] if legal else chess.Move.null()
            return SelectionResult(
                selected_move=fallback,
                score_cp=0.0,
                mode=mode,
                is_divergent=False,
                soundness_gap_cp=0.0,
                sound_candidates_count=1 if legal else 0,
                all_evaluated=[],
            )

        best_move, best_score, best_depth = evaluated_moves[0]

        # 1. Evaluate soundness and interestingness of each candidate
        evaluations: List[CandidateMoveEvaluation] = []
        sound_candidates: List[CandidateMoveEvaluation] = []

        # Soundness margin adjusted by mode
        if mode == "competitive":
            sound_margin = 0.0  # Strictly take top move
        elif mode == "creative":
            sound_margin = 35.0
        else:  # "balanced"
            sound_margin = self.sound_threshold_cp

        for move, score, depth in evaluated_moves:
            gap = best_score - score
            # Sound if gap <= margin AND not walking into a forced mate
            is_sound = (gap <= sound_margin) and (score > -MATE_THRESHOLD)

            features = self._compute_move_features(board, move)
            inter_score = self._compute_interestingness(features)

            cand_eval = CandidateMoveEvaluation(
                move=move,
                score_cp=score,
                depth_reached=depth,
                is_sound=is_sound,
                soundness_gap_cp=round(gap, 1),
                interestingness_score=round(inter_score, 2),
                features=features,
            )
            evaluations.append(cand_eval)
            if is_sound:
                sound_candidates.append(cand_eval)

        if not sound_candidates or mode == "competitive":
            return SelectionResult(
                selected_move=best_move,
                score_cp=best_score,
                mode=mode,
                is_divergent=False,
                soundness_gap_cp=0.0,
                sound_candidates_count=len(sound_candidates),
                all_evaluated=evaluations,
            )

        # 2. If multiple sound moves exist, choose intelligently
        if len(sound_candidates) == 1:
            chosen = sound_candidates[0]
        elif mode == "creative":
            # In creative mode, pick the sound move with highest interestingness
            sound_candidates.sort(key=lambda x: x.interestingness_score, reverse=True)
            chosen = sound_candidates[0]
        else:
            # Balanced mode: weighted probability using temperature over combined utility
            # Utility = -gap/10.0 + interestingness/20.0
            weights = []
            for c in sound_candidates:
                utility = -(c.soundness_gap_cp / 15.0) + (c.interestingness_score / 30.0)
                weights.append(math.exp(utility / max(0.1, self.temperature)))
            total_w = sum(weights)
            probs = [w / total_w for w in weights]
            r = self.rng.random()
            cum = 0.0
            chosen = sound_candidates[0]
            for c, p in zip(sound_candidates, probs):
                cum += p
                if r <= cum:
                    chosen = c
                    break

        is_divergent = chosen.move != best_move

        return SelectionResult(
            selected_move=chosen.move,
            score_cp=chosen.score_cp,
            mode=mode,
            is_divergent=is_divergent,
            soundness_gap_cp=chosen.soundness_gap_cp,
            sound_candidates_count=len(sound_candidates),
            all_evaluated=evaluations,
        )

    def _compute_move_features(self, board: chess.Board, move: chess.Move) -> Dict[str, Any]:
        """Extracts dynamic and tactical signals from a proposed move."""
        piece = board.piece_at(move.from_square)
        pt = piece.piece_type if piece else chess.PAWN
        opp = not board.turn

        is_capture = board.is_capture(move)
        gives_check = board.gives_check(move)
        is_promo = move.promotion is not None

        # King zone attack: move targets squares adjacent to enemy king
        opp_king_sq = board.king(opp)
        near_opp_king = False
        if opp_king_sq is not None:
            near_opp_king = move.to_square in chess.SquareSet(chess.BB_KING_ATTACKS[opp_king_sq])

        # Pawn break / center control
        is_pawn_advance = pt == chess.PAWN and not is_capture
        is_center = move.to_square in {chess.D4, chess.E4, chess.D5, chess.E5}

        # Piece activation: moving minor/major piece forward
        is_forward = False
        if board.turn == chess.WHITE:
            is_forward = chess.square_rank(move.to_square) > chess.square_rank(move.from_square)
        else:
            is_forward = chess.square_rank(move.to_square) < chess.square_rank(move.from_square)

        return {
            "piece_type": pt,
            "is_capture": is_capture,
            "gives_check": gives_check,
            "is_promo": is_promo,
            "near_opp_king": near_opp_king,
            "is_pawn_advance": is_pawn_advance,
            "is_center": is_center,
            "is_forward": is_forward,
        }

    def _compute_interestingness(self, feat: Dict[str, Any]) -> float:
        """Scores dynamic interest [0.0, 100.0]."""
        score = 20.0
        if feat["gives_check"]:
            score += 25.0
        if feat["near_opp_king"]:
            score += 20.0
        if feat["is_center"]:
            score += 15.0
        if feat["is_capture"]:
            score += 10.0
        if feat["is_promo"]:
            score += 30.0
        if feat["is_forward"]:
            score += 10.0
        return score
