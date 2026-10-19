"""MOSAIC Prime Zobrist Transposition Table.

Provides depth-aware memoization of minimax search bounds and principal variations.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, Optional, Tuple

import chess
import chess.polyglot

from mosaic.prime.constants import MATE_SCORE, MATE_THRESHOLD
from mosaic.utils.logging import get_logger

logger = get_logger("mosaic.prime.transposition_table")


class PrimeBoundType(IntEnum):
    """Alpha-beta bound classification."""

    EXACT = 0       # Exact minimax score
    LOWERBOUND = 1  # Beta cutoff (score >= beta)
    UPPERBOUND = 2  # Alpha cutoff / fail-low (score <= alpha)


@dataclass
class PrimeTTEntry:
    """Entry stored in transposition table."""

    key: int
    depth: int
    score: float
    bound: PrimeBoundType
    best_move: Optional[chess.Move]
    age: int


class PrimeTranspositionTable:
    """In-memory 64-bit Zobrist Transposition Table with depth-preferred replacement."""

    def __init__(self, max_entries: int = 250_000):
        self.max_entries = max_entries
        self.table: Dict[int, PrimeTTEntry] = {}
        self.current_age = 0

        # Telemetry
        self.probes = 0
        self.hits = 0
        self.usable_hits = 0
        self.cutoffs = 0
        self.overwrites = 0
        self.insertions = 0

    def new_search(self) -> None:
        """Increments search generation age."""
        self.current_age += 1

    def clear(self) -> None:
        """Clears all entries and resets statistics."""
        self.table.clear()
        self.probes = 0
        self.hits = 0
        self.usable_hits = 0
        self.cutoffs = 0
        self.overwrites = 0
        self.insertions = 0

    @staticmethod
    def hash_board(board: chess.Board) -> int:
        """Returns 64-bit Zobrist key for board state."""
        return chess.polyglot.zobrist_hash(board)

    def probe(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
    ) -> Tuple[Optional[float], Optional[chess.Move], Optional[PrimeBoundType]]:
        """Probes TT for board state.

        Returns:
            (cutoff_score, best_move, bound_type)
            cutoff_score is non-None ONLY if entry depth >= depth and bounds satisfy alpha/beta.
        """
        self.probes += 1
        key = self.hash_board(board)
        entry = self.table.get(key)

        if entry is None:
            return None, None, None

        self.hits += 1
        best_move = entry.best_move

        # Adjust mate score for ply distance from root
        score = entry.score
        if score >= MATE_THRESHOLD or (9000.0 <= score <= 10500.0):
            score -= ply
        elif score <= -MATE_THRESHOLD or (-10500.0 <= score <= -9000.0):
            score += ply

        # Usable for cutoff only if searched to at least required depth
        if entry.depth >= depth:
            self.usable_hits += 1
            if entry.bound == PrimeBoundType.EXACT:
                self.cutoffs += 1
                return score, best_move, entry.bound
            elif entry.bound == PrimeBoundType.LOWERBOUND and score >= beta:
                self.cutoffs += 1
                return score, best_move, entry.bound
            elif entry.bound == PrimeBoundType.UPPERBOUND and score <= alpha:
                self.cutoffs += 1
                return score, best_move, entry.bound

        return None, best_move, entry.bound

    def store(
        self,
        board: chess.Board,
        depth: int,
        score: float,
        bound: PrimeBoundType,
        best_move: Optional[chess.Move],
        ply: int,
    ) -> None:
        """Stores or updates transposition table entry."""
        key = self.hash_board(board)

        # Normalize mate score relative to root
        stored_score = score
        if stored_score >= MATE_THRESHOLD or (9000.0 <= stored_score <= 10500.0):
            stored_score += ply
        elif stored_score <= -MATE_THRESHOLD or (-10500.0 <= stored_score <= -9000.0):
            stored_score -= ply

        existing = self.table.get(key)
        if existing is not None:
            # Replacement condition: new depth >= existing depth or older generation
            if depth >= existing.depth or existing.age < self.current_age:
                self.overwrites += 1
                # If new entry doesn't have best move, preserve existing best move
                move_to_store = best_move or existing.best_move
                self.table[key] = PrimeTTEntry(
                    key=key,
                    depth=depth,
                    score=stored_score,
                    bound=bound,
                    best_move=move_to_store,
                    age=self.current_age,
                )
        else:
            if len(self.table) >= self.max_entries:
                # Evict an entry from previous generation if full
                # In python dict, remove oldest key
                first_key = next(iter(self.table))
                del self.table[first_key]
            self.insertions += 1
            self.table[key] = PrimeTTEntry(
                key=key,
                depth=depth,
                score=stored_score,
                bound=bound,
                best_move=best_move,
                age=self.current_age,
            )

    def get_pv_move(self, board: chess.Board) -> Optional[chess.Move]:
        """Retrieves best move from transposition table without cutoff requirement."""
        key = self.hash_board(board)
        entry = self.table.get(key)
        return entry.best_move if entry is not None else None

    def get_stats(self) -> Dict[str, Any]:
        """Returns operational telemetry."""
        hit_rate = (self.hits / max(1, self.probes)) * 100.0
        cutoff_rate = (self.cutoffs / max(1, self.probes)) * 100.0
        return {
            "entries": len(self.table),
            "probes": self.probes,
            "hits": self.hits,
            "usable_hits": self.usable_hits,
            "cutoffs": self.cutoffs,
            "overwrites": self.overwrites,
            "insertions": self.insertions,
            "hit_rate_pct": round(hit_rate, 2),
            "cutoff_rate_pct": round(cutoff_rate, 2),
        }
