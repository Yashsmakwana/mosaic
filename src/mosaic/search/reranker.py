"""Configuration B: Candidate Reranking with 1-ply neural value verification.

Extracts top-k legal moves from the model's policy prior, computes the resulting
1-ply board states, and reranks candidates using the learned Value Head.
"""

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import chess

from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator, LeafEvaluation
from mosaic.utils.logging import get_logger

logger = get_logger("search.reranker")


@dataclass
class CandidateMoveRecord:
    """Evaluation record for a single candidate move."""

    move_uci: str
    move_san: str
    prior_prob: float
    child_fen: str
    child_eval_value: float  # Value from opponent perspective in s'
    player_value: float  # Value from current player perspective = -child_eval_value
    score: float
    is_terminal: bool


@dataclass
class RerankResult:
    """Result of candidate reranking search on a board state."""

    selected_move_uci: str
    selected_move_san: str
    selected_score: float
    root_value: float
    root_challenge: float
    candidates: List[CandidateMoveRecord]
    nodes_evaluated: int
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_move_uci": self.selected_move_uci,
            "selected_move_san": self.selected_move_san,
            "selected_score": round(self.selected_score, 4),
            "root_value": round(self.root_value, 4),
            "root_challenge": round(self.root_challenge, 4),
            "candidates": [asdict(c) for c in self.candidates],
            "nodes_evaluated": self.nodes_evaluated,
            "latency_ms": round(self.latency_ms, 3),
        }


class CandidateReranker:
    """Reranks top-k policy moves via 1-ply neural value head evaluation."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        top_k: int = 5,
        prior_weight: float = 0.0,
    ):
        """Initializes the reranker.

        Args:
            evaluator: Batched neural leaf evaluator.
            top_k: Number of policy candidates to verify (e.g. 3, 5, 10).
            prior_weight: Weight for log-policy prior in combined score.
                          0.0 means pure value reranking.
        """
        self.evaluator = evaluator
        self.top_k = top_k
        self.prior_weight = prior_weight

    def select_move(self, board: chess.Board) -> RerankResult:
        """Evaluates top-k policy candidates and selects highest-scoring move."""
        t0 = time.perf_counter()
        nodes_evaluated = 0

        if board.is_game_over():
            return RerankResult(
                selected_move_uci="",
                selected_move_san="",
                selected_score=0.0,
                root_value=0.0,
                root_challenge=0.0,
                candidates=[],
                nodes_evaluated=0,
                latency_ms=0.0,
            )

        # 1. Evaluate root position
        root_eval = self.evaluator.evaluate(board, top_k=self.top_k)
        nodes_evaluated += 1

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            # Forced move
            m = legal_moves[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return RerankResult(
                selected_move_uci=m.uci(),
                selected_move_san=board.san(m),
                selected_score=root_eval.value,
                root_value=root_eval.value,
                root_challenge=root_eval.challenge,
                candidates=[],
                nodes_evaluated=nodes_evaluated,
                latency_ms=lat_ms,
            )

        # 2. Select top-k candidate moves by policy prior
        candidate_moves_with_prior = root_eval.top_moves[: self.top_k]
        if not candidate_moves_with_prior:
            # Fallback to any legal move
            candidate_moves_with_prior = [(m, 1.0 / len(legal_moves)) for m in legal_moves[: self.top_k]]

        # 3. Construct 1-ply resulting boards
        child_boards: List[chess.Board] = []
        candidate_moves: List[Tuple[chess.Move, float]] = []

        for m, prior in candidate_moves_with_prior:
            if m in board.legal_moves:
                b_child = board.copy(stack=False)
                b_child.push(m)
                child_boards.append(b_child)
                candidate_moves.append((m, prior))

        # 4. Batch-evaluate all child boards
        child_evals = self.evaluator.evaluate_batch(child_boards, top_k=3)
        nodes_evaluated += len(child_boards)

        # 5. Score candidate moves with proper perspective flipping
        candidate_records: List[CandidateMoveRecord] = []
        best_score = -float("inf")
        best_candidate: Optional[CandidateMoveRecord] = None

        for (m, prior), child_eval in zip(candidate_moves, child_evals):
            m_uci = m.uci()
            m_san = board.san(m)

            # In child state s', child_eval.value is from the opponent's perspective.
            # The player making move m gains -child_eval.value.
            player_val = -child_eval.value

            # Combine value with prior if prior_weight > 0
            if self.prior_weight > 0.0:
                score = player_val + self.prior_weight * math.log(max(prior, 1e-6))
            else:
                score = player_val

            rec = CandidateMoveRecord(
                move_uci=m_uci,
                move_san=m_san,
                prior_prob=round(prior, 4),
                child_fen=child_eval.fen,
                child_eval_value=round(child_eval.value, 4),
                player_value=round(player_val, 4),
                score=round(score, 4),
                is_terminal=child_eval.is_terminal,
            )
            candidate_records.append(rec)

            if score > best_score:
                best_score = score
                best_candidate = rec

        if best_candidate is None:
            # Failsafe
            m0 = legal_moves[0]
            best_candidate = CandidateMoveRecord(
                move_uci=m0.uci(),
                move_san=board.san(m0),
                prior_prob=0.0,
                child_fen="",
                child_eval_value=0.0,
                player_value=0.0,
                score=0.0,
                is_terminal=False,
            )

        lat_ms = (time.perf_counter() - t0) * 1000.0

        return RerankResult(
            selected_move_uci=best_candidate.move_uci,
            selected_move_san=best_candidate.move_san,
            selected_score=best_candidate.score,
            root_value=root_eval.value,
            root_challenge=root_eval.challenge,
            candidates=candidate_records,
            nodes_evaluated=nodes_evaluated,
            latency_ms=lat_ms,
        )
