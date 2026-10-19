"""MOSAIC Prime History Tracker & Repetition Aversion Module.

Solves the 16-ply rook shuffling pathology and prevents premature draw repetition
in winning positions, while preserving fortress defense and draw recovery in losing positions.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import chess
import chess.polyglot

from mosaic.utils.logging import get_logger

logger = get_logger("mosaic.prime.history_tracker")


@dataclass
class MoveHistoryRecord:
    """Record of a past move and resulting board state."""

    move: chess.Move
    key: int
    piece_type: chess.PieceType
    from_square: chess.Square
    to_square: chess.Square
    is_capture: bool
    is_pawn_move: bool


class PrimeHistoryTracker:
    """Tracks position history to penalize cyclic oscillations and enforce strategic progress."""

    def __init__(
        self,
        winning_3fold_penalty: float = 1000.0,
        winning_2fold_penalty: float = 200.0,
        neutral_repetition_penalty: float = 150.0,
        oscillation_penalty: float = 250.0,
    ):
        self.winning_3fold_penalty = winning_3fold_penalty
        self.winning_2fold_penalty = winning_2fold_penalty
        self.neutral_repetition_penalty = neutral_repetition_penalty
        self.oscillation_penalty = oscillation_penalty

        self.history_keys: List[int] = []
        self.history_records: List[MoveHistoryRecord] = []
        self.key_counts: Counter[int] = Counter()

    def reset(self) -> None:
        """Resets history tracking (e.g. on ucinewgame)."""
        self.history_keys.clear()
        self.history_records.clear()
        self.key_counts.clear()

    def record_state(self, board: chess.Board) -> None:
        """Records initial or current board state key."""
        key = chess.polyglot.zobrist_hash(board)
        self.history_keys.append(key)
        self.key_counts[key] += 1

    def record_move(self, board_before: chess.Board, move: chess.Move) -> None:
        """Records a move played on the board and resulting state."""
        piece = board_before.piece_at(move.from_square)
        pt = piece.piece_type if piece else chess.PAWN
        is_cap = board_before.is_capture(move)
        is_pawn = pt == chess.PAWN

        board_after = board_before.copy(stack=False)
        board_after.push(move)
        key_after = chess.polyglot.zobrist_hash(board_after)

        self.history_keys.append(key_after)
        self.key_counts[key_after] += 1

        self.history_records.append(
            MoveHistoryRecord(
                move=move,
                key=key_after,
                piece_type=pt,
                from_square=move.from_square,
                to_square=move.to_square,
                is_capture=is_cap,
                is_pawn_move=is_pawn,
            )
        )

    def evaluate_repetition_penalty(
        self,
        board: chess.Board,
        move: chess.Move,
        base_eval_cp: float,
    ) -> float:
        """Evaluates penalty/contempt in centipawns for playing `move`.
        
        Returns a negative penalty (e.g. -250 cp) to discourage repetition,
        or 0.0 if repetition is strategically appropriate (e.g. lost position).
        """
        board_next = board.copy(stack=False)
        board_next.push(move)
        next_key = chess.polyglot.zobrist_hash(board_next)

        past_occurrences = self.key_counts.get(next_key, 0)

        penalty = 0.0

        # 1. Repetition evaluation
        if past_occurrences >= 2:
            # 3-fold repetition (draw claimable immediately)
            if base_eval_cp > 100.0:
                # Decisively winning: throws away win into draw!
                penalty -= self.winning_3fold_penalty
            elif base_eval_cp > 25.0:
                # Slightly winning: avoid drawing
                penalty -= (self.winning_3fold_penalty * 0.5)
            elif base_eval_cp < -200.0:
                # Severely losing: drawing is a GREAT result! No penalty!
                penalty += 0.0
            else:
                # Equal: avoid boring draws early in the game
                penalty -= self.neutral_repetition_penalty

        elif past_occurrences == 1:
            # 2-fold repetition (first step towards repetition)
            if base_eval_cp > 50.0:
                penalty -= self.winning_2fold_penalty
            elif base_eval_cp > -100.0:
                penalty -= (self.winning_2fold_penalty * 0.5)

        # 2. Piece oscillation detection
        # If moving a piece back to where it was 2 plies ago without pawns pushed or captures
        if self._is_oscillating_move(board, move):
            # Only penalize oscillation if we have an advantage or equal position
            if base_eval_cp >= -100.0:
                penalty -= self.oscillation_penalty

        return penalty

    def _is_oscillating_move(self, board: chess.Board, move: chess.Move) -> bool:
        """Checks if move merely undoes previous move without tactical justification."""
        if len(self.history_records) < 2:
            return False

        # Check the last move made by the same player (2 plies ago)
        last_my_move_rec = self.history_records[-2]
        if (
            last_my_move_rec.to_square == move.from_square
            and last_my_move_rec.from_square == move.to_square
            and not board.is_capture(move)
            and not last_my_move_rec.is_capture
            and not board.is_check()
        ):
            return True

        return False
