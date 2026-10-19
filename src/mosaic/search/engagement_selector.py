"""Configuration D: Search + Engagement-Aware Selection.

Combines bounded search verification with chess-quality gating (CPL <= 25 cp / delta_v <= 0.083)
followed by strategic challenge proxy ranking.
"""

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import chess

from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.reranker import CandidateReranker, RerankResult
from mosaic.utils.logging import get_logger

logger = get_logger("search.engagement_selector")

# Value difference corresponding to 25 cp: tanh(25 / 300) ~= 0.083
DEFAULT_SOUNDNESS_DELTA_V = 0.083


@dataclass
class EngagementResult:
    """Result of quality-gated engagement move selection."""

    selected_move_uci: str
    selected_move_san: str
    selection_mode: str  # "gated_engagement" or "objective_fallback"
    selected_score: float
    selected_challenge: float
    sound_candidate_count: int
    total_candidates: int
    nodes_evaluated: int
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_move_uci": self.selected_move_uci,
            "selected_move_san": self.selected_move_san,
            "selection_mode": self.selection_mode,
            "selected_score": round(self.selected_score, 4),
            "selected_challenge": round(self.selected_challenge, 4),
            "sound_candidate_count": self.sound_candidate_count,
            "total_candidates": self.total_candidates,
            "nodes_evaluated": self.nodes_evaluated,
            "latency_ms": round(self.latency_ms, 3),
        }


class EngagementAwareSelector:
    """Selects moves balancing objective soundness with engagement/challenge proxy."""

    def __init__(
        self,
        reranker: CandidateReranker,
        soundness_delta_v: float = DEFAULT_SOUNDNESS_DELTA_V,
    ):
        """Initializes the selector.

        Args:
            reranker: 1-ply candidate reranker.
            soundness_delta_v: Maximum allowed value drop relative to top objective candidate.
        """
        self.reranker = reranker
        self.soundness_delta_v = soundness_delta_v

    def select_move(self, board: chess.Board) -> EngagementResult:
        """Selects move satisfying quality gating and maximizing challenge proxy."""
        t0 = time.perf_counter()

        # Step 1: Run bounded candidate verification
        rerank_res = self.reranker.select_move(board)

        if not rerank_res.candidates or board.is_game_over():
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return EngagementResult(
                selected_move_uci=rerank_res.selected_move_uci,
                selected_move_san=rerank_res.selected_move_san,
                selection_mode="objective_fallback",
                selected_score=rerank_res.selected_score,
                selected_challenge=rerank_res.root_challenge,
                sound_candidate_count=0,
                total_candidates=0,
                nodes_evaluated=rerank_res.nodes_evaluated,
                latency_ms=lat_ms,
            )

        # Step 2: Identify best objective score
        best_objective_val = max(c.player_value for c in rerank_res.candidates)

        # Step 3: Filter candidates within soundness threshold
        sound_candidates = [
            c for c in rerank_res.candidates if (best_objective_val - c.player_value) <= self.soundness_delta_v
        ]

        # Step 4: Evaluate challenge proxy for sound candidates
        if len(sound_candidates) <= 1:
            # Only 1 sound move or none -> pick top objective move
            top_obj = max(rerank_res.candidates, key=lambda c: c.player_value)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return EngagementResult(
                selected_move_uci=top_obj.move_uci,
                selected_move_san=top_obj.move_san,
                selection_mode="objective_fallback",
                selected_score=top_obj.player_value,
                selected_challenge=rerank_res.root_challenge,
                sound_candidate_count=len(sound_candidates),
                total_candidates=len(rerank_res.candidates),
                nodes_evaluated=rerank_res.nodes_evaluated,
                latency_ms=lat_ms,
            )

        # Inspect resulting board challenge proxies
        best_challenge = -float("inf")
        best_sound_cand = sound_candidates[0]

        for cand in sound_candidates:
            # Query leaf evaluation for child board challenge proxy
            child_b = chess.Board(cand.child_fen) if cand.child_fen else None
            if child_b:
                child_eval = self.reranker.evaluator.evaluate(child_b, top_k=1)
                chal = child_eval.challenge
            else:
                chal = rerank_res.root_challenge

            if chal > best_challenge:
                best_challenge = chal
                best_sound_cand = cand

        lat_ms = (time.perf_counter() - t0) * 1000.0

        return EngagementResult(
            selected_move_uci=best_sound_cand.move_uci,
            selected_move_san=best_sound_cand.move_san,
            selection_mode="gated_engagement",
            selected_score=best_sound_cand.player_value,
            selected_challenge=best_challenge if best_challenge > -float("inf") else rerank_res.root_challenge,
            sound_candidate_count=len(sound_candidates),
            total_candidates=len(rerank_res.candidates),
            nodes_evaluated=rerank_res.nodes_evaluated,
            latency_ms=lat_ms,
        )
