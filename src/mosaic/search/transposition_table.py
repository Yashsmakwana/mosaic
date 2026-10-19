"""In-memory Zobrist-keyed Transposition Table for MOSAIC search engines.

Provides safe, depth-aware memoization of search evaluations across tree search
and quiescence search.

Features & Invariants:
1. 64-bit Zobrist position hashing via chess.polyglot.zobrist_hash:
   - Includes piece placements, side to move, castling rights, and en passant state.
2. Bound types: EXACT, LOWERBOUND (alpha), UPPERBOUND (beta).
3. Search depth / semantic compatibility verification:
   - Only entries searched to equal or greater depth can cause cutoffs.
4. Draw & Path-dependency protection:
   - Repetition and 50-move claims are marked non-reusable or handled safely.
5. Capacity-capped storage with generation aging and depth-preferred replacement.
6. Detailed hit, miss, cutoff, replacement, and saved-evaluation telemetry.
"""

from dataclasses import dataclass
from enum import IntEnum
import math
import sys
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.polyglot

from mosaic.utils.logging import get_logger

logger = get_logger("search.transposition_table")


class BoundType(IntEnum):
    """Alpha-beta bound classification for stored scores."""

    EXACT = 0       # Exact minimax / leaf score
    LOWERBOUND = 1  # Beta cutoff (score >= beta, true score may be higher)
    UPPERBOUND = 2  # Alpha cutoff / fail-low (score <= alpha, true score may be lower)


@dataclass
class TTEntry:
    """Single transposition table entry."""

    key: int
    depth: int
    score: float
    bound: BoundType
    best_move_uci: Optional[str]
    generation: int
    is_quiescence: bool = False


@dataclass
class TranspositionTableStats:
    """Cumulative operational telemetry for transposition table."""

    probes: int = 0
    hits: int = 0
    misses: int = 0
    usable_hits: int = 0
    exact_hits: int = 0
    cutoff_hits: int = 0
    lowerbound_cutoffs: int = 0
    upperbound_cutoffs: int = 0
    overwrites: int = 0
    insertions: int = 0
    avoided_evaluations: int = 0

    @property
    def hit_rate(self) -> float:
        return (self.hits / max(1, self.probes)) * 100.0

    @property
    def cutoff_rate(self) -> float:
        return (self.cutoff_hits / max(1, self.probes)) * 100.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "probes": self.probes,
            "hits": self.hits,
            "misses": self.misses,
            "usable_hits": self.usable_hits,
            "exact_hits": self.exact_hits,
            "cutoff_hits": self.cutoff_hits,
            "lowerbound_cutoffs": self.lowerbound_cutoffs,
            "upperbound_cutoffs": self.upperbound_cutoffs,
            "overwrites": self.overwrites,
            "insertions": self.insertions,
            "avoided_evaluations": self.avoided_evaluations,
            "hit_rate_pct": round(self.hit_rate, 2),
            "cutoff_rate_pct": round(self.cutoff_rate, 2),
        }

    def reset(self) -> None:
        self.probes = 0
        self.hits = 0
        self.misses = 0
        self.usable_hits = 0
        self.exact_hits = 0
        self.cutoff_hits = 0
        self.lowerbound_cutoffs = 0
        self.upperbound_cutoffs = 0
        self.overwrites = 0
        self.insertions = 0
        self.avoided_evaluations = 0


class TranspositionTable:
    """In-memory Zobrist transposition table with replacement strategies."""

    def __init__(
        self,
        max_entries: int = 262144,  # 2^18 entries (~15-20 MB in Python)
        allow_quiescence_reuse: bool = True,
    ):
        """Initializes transposition table.

        Args:
            max_entries: Maximum number of entries allowed before eviction.
            allow_quiescence_reuse: Whether quiescence search shares or queries the table.
        """
        self.max_entries = max_entries
        self.allow_quiescence_reuse = allow_quiescence_reuse
        self._table: Dict[int, TTEntry] = {}
        self.stats = TranspositionTableStats()
        self.current_generation = 0

    def clear(self) -> None:
        """Clears all stored entries."""
        self._table.clear()
        self.stats.reset()

    def reset_stats(self) -> None:
        """Resets telemetry stats without wiping stored table entries."""
        self.stats.reset()

    def advance_generation(self) -> None:
        """Increments search generation counter."""
        self.current_generation += 1

    def __len__(self) -> int:
        return len(self._table)

    @staticmethod
    def compute_key(board: chess.Board) -> int:
        """Computes 64-bit Zobrist hash including side, castling, and en-passant."""
        return chess.polyglot.zobrist_hash(board)

    def probe(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        is_quiescence: bool = False,
    ) -> Tuple[Optional[float], Optional[str], bool]:
        """Probes transposition table for a stored evaluation.

        Args:
            board: Current chess position.
            depth: Required search depth (remaining depth).
            alpha: Current search alpha bound.
            beta: Current search beta bound.
            is_quiescence: True if probe is originating from quiescence search.

        Returns:
            Tuple of (score, best_move_uci, usable_for_cutoff):
            - If usable_for_cutoff is True, score can be returned immediately.
            - If False but score is not None, score is informational (e.g. for move ordering).
        """
        self.stats.probes += 1

        # Repetition and path-dependent draws must not be reused from unrelated paths
        if board.is_repetition(3) or board.is_fifty_moves():
            self.stats.misses += 1
            return None, None, False

        key = self.compute_key(board)
        entry = self._table.get(key)

        if entry is None:
            self.stats.misses += 1
            return None, None, False

        self.stats.hits += 1

        # Check search semantics compatibility
        if is_quiescence and not self.allow_quiescence_reuse and not entry.is_quiescence:
            return None, entry.best_move_uci, False

        # If stored depth is insufficient, cannot use for alpha-beta cutoff
        if entry.depth < depth:
            return None, entry.best_move_uci, False

        self.stats.usable_hits += 1

        # Check bound types
        if entry.bound == BoundType.EXACT:
            self.stats.exact_hits += 1
            self.stats.cutoff_hits += 1
            self.stats.avoided_evaluations += 1
            return entry.score, entry.best_move_uci, True

        elif entry.bound == BoundType.LOWERBOUND:
            # Score is at least entry.score
            if entry.score >= beta:
                self.stats.cutoff_hits += 1
                self.stats.lowerbound_cutoffs += 1
                self.stats.avoided_evaluations += 1
                return entry.score, entry.best_move_uci, True

        elif entry.bound == BoundType.UPPERBOUND:
            # Score is at most entry.score
            if entry.score <= alpha:
                self.stats.cutoff_hits += 1
                self.stats.upperbound_cutoffs += 1
                self.stats.avoided_evaluations += 1
                return entry.score, entry.best_move_uci, True

        # Stored value did not cause a cutoff, but can provide move ordering hints
        return entry.score, entry.best_move_uci, False

    def store(
        self,
        board: chess.Board,
        depth: int,
        score: float,
        bound: BoundType,
        best_move_uci: Optional[str] = None,
        is_quiescence: bool = False,
    ) -> None:
        """Stores or updates an entry in the transposition table.

        Replacement policy:
        - Replace if empty.
        - Replace if new entry has greater or equal depth.
        - Replace if existing entry is from an older generation.
        """
        # Do not store path-dependent draw positions into global table
        if board.is_repetition(3) or board.is_fifty_moves():
            return

        key = self.compute_key(board)
        existing = self._table.get(key)

        if existing is None:
            # Capacity check: evict oldest if full
            if len(self._table) >= self.max_entries:
                # Evict an entry from previous generation or random item
                self._evict_entry()

            self._table[key] = TTEntry(
                key=key,
                depth=depth,
                score=score,
                bound=bound,
                best_move_uci=best_move_uci,
                generation=self.current_generation,
                is_quiescence=is_quiescence,
            )
            self.stats.insertions += 1
        else:
            # Replacement criteria: depth preferred or older generation
            should_replace = (
                existing.generation < self.current_generation
                or depth >= existing.depth
                or (bound == BoundType.EXACT and existing.bound != BoundType.EXACT)
            )

            if should_replace:
                self._table[key] = TTEntry(
                    key=key,
                    depth=depth,
                    score=score,
                    bound=bound,
                    best_move_uci=best_move_uci or existing.best_move_uci,
                    generation=self.current_generation,
                    is_quiescence=is_quiescence,
                )
                self.stats.overwrites += 1

    def _evict_entry(self) -> None:
        """Evicts an entry when table hits max capacity."""
        # Fast eviction: pop first key (FIFO in Python 3.7+ dict)
        if self._table:
            oldest_key = next(iter(self._table))
            del self._table[oldest_key]
