"""Configuration C: Bounded Tree Search (Neural Minimax / Alpha-Beta & Beam Search).

Features:
1. Alternating player modeling using Negamax with alpha-beta pruning.
2. Top-k neural policy priors for efficient branching factor pruning.
3. Strict node budget enforcement to guarantee bounded execution time.
4. Transposition caching and terminal state resolution.
5. Principal Variation (PV) tracking.
"""

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import chess

from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator, LeafEvaluation
from mosaic.utils.logging import get_logger

logger = get_logger("search.tree_search")


@dataclass
class BoundedTreeSearchResult:
    """Detailed summary of bounded tree search results."""

    selected_move_uci: str
    selected_move_san: str
    selected_score: float
    depth_reached: int
    nodes_evaluated: int
    alpha_beta_cutoffs: int
    transposition_hits: int
    principal_variation: List[str]
    root_value: float
    root_challenge: float
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_move_uci": self.selected_move_uci,
            "selected_move_san": self.selected_move_san,
            "selected_score": round(self.selected_score, 4),
            "depth_reached": self.depth_reached,
            "nodes_evaluated": self.nodes_evaluated,
            "alpha_beta_cutoffs": self.alpha_beta_cutoffs,
            "transposition_hits": self.transposition_hits,
            "principal_variation": self.principal_variation,
            "root_value": round(self.root_value, 4),
            "root_challenge": round(self.root_challenge, 4),
            "latency_ms": round(self.latency_ms, 3),
        }


class BoundedAlphaBetaSearch:
    """Neural-guided alpha-beta minimax search with strict node bounds."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        max_depth: int = 2,
        max_nodes: int = 20,
        branch_k: int = 3,
        root_k: int = 5,
    ):
        """Initializes bounded alpha-beta search.

        Args:
            evaluator: Neural leaf evaluator.
            max_depth: Maximum search ply depth (e.g. 2, 3, 4).
            max_nodes: Hard stop on total nodes/forward passes evaluated.
            branch_k: Number of policy-prior candidates to expand at interior nodes.
            root_k: Number of policy-prior candidates to expand at root node.
        """
        self.evaluator = evaluator
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.branch_k = branch_k
        self.root_k = root_k

        # Run counters
        self.nodes_evaluated = 0
        self.cutoffs = 0
        self.transposition_hits = 0
        self.tt: Dict[Tuple[str, int], Tuple[float, Optional[str]]] = {}

    def select_move(self, board: chess.Board) -> BoundedTreeSearchResult:
        """Executes bounded neural alpha-beta search and returns best move."""
        t0 = time.perf_counter()
        self.nodes_evaluated = 0
        self.cutoffs = 0
        self.transposition_hits = 0
        self.tt.clear()

        if board.is_game_over():
            return BoundedTreeSearchResult(
                selected_move_uci="",
                selected_move_san="",
                selected_score=0.0,
                depth_reached=0,
                nodes_evaluated=0,
                alpha_beta_cutoffs=0,
                transposition_hits=0,
                principal_variation=[],
                root_value=0.0,
                root_challenge=0.0,
                latency_ms=0.0,
            )

        root_eval = self.evaluator.evaluate(board, top_k=self.root_k)
        self.nodes_evaluated += 1

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            m = legal_moves[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return BoundedTreeSearchResult(
                selected_move_uci=m.uci(),
                selected_move_san=board.san(m),
                selected_score=root_eval.value,
                depth_reached=1,
                nodes_evaluated=self.nodes_evaluated,
                alpha_beta_cutoffs=0,
                transposition_hits=0,
                principal_variation=[m.uci()],
                root_value=root_eval.value,
                root_challenge=root_eval.challenge,
                latency_ms=lat_ms,
            )

        # Candidate moves from policy prior at root
        top_candidates = root_eval.top_moves[: self.root_k]
        if not top_candidates:
            top_candidates = [(m, 1.0) for m in legal_moves[: self.root_k]]

        best_move_uci = top_candidates[0][0].uci()
        best_score = -float("inf")
        pv: List[str] = [best_move_uci]

        alpha = -float("inf")
        beta = float("inf")

        # Iterative or fixed depth root search
        for move, prior in top_candidates:
            if move not in board.legal_moves:
                continue

            board.push(move)
            child_score, child_pv = self._negamax(
                board=board,
                depth=self.max_depth - 1,
                alpha=-beta,
                beta=-alpha,
            )
            board.pop()

            # Negamax flip
            eval_score = -child_score

            if eval_score > best_score:
                best_score = eval_score
                best_move_uci = move.uci()
                pv = [move.uci()] + child_pv

            alpha = max(alpha, best_score)
            if self.nodes_evaluated >= self.max_nodes:
                break

        sel_move = chess.Move.from_uci(best_move_uci)
        sel_san = board.san(sel_move)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        return BoundedTreeSearchResult(
            selected_move_uci=best_move_uci,
            selected_move_san=sel_san,
            selected_score=best_score,
            depth_reached=self.max_depth,
            nodes_evaluated=self.nodes_evaluated,
            alpha_beta_cutoffs=self.cutoffs,
            transposition_hits=self.transposition_hits,
            principal_variation=pv,
            root_value=root_eval.value,
            root_challenge=root_eval.challenge,
            latency_ms=lat_ms,
        )

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
    ) -> Tuple[float, List[str]]:
        """Recursive negamax alpha-beta search."""
        fen = board.fen()
        tt_key = (fen, depth)
        if tt_key in self.tt:
            self.transposition_hits += 1
            score, best_m = self.tt[tt_key]
            return score, [best_m] if best_m else []

        # Check terminal conditions
        if board.is_checkmate():
            # Current side to move is mated -> score is -1.0
            return -1.0, []

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves()
        ):
            return 0.0, []

        # Depth limit or node budget reached -> evaluate leaf
        if depth <= 0 or self.nodes_evaluated >= self.max_nodes:
            self.nodes_evaluated += 1
            leaf_eval = self.evaluator.evaluate(board, top_k=1)
            # leaf_eval.value is from perspective of side to move in this node
            return leaf_eval.value, []

        self.nodes_evaluated += 1
        leaf_eval = self.evaluator.evaluate(board, top_k=self.branch_k)

        # Policy-guided move ordering
        branch_moves = leaf_eval.top_moves[: self.branch_k]
        if not branch_moves:
            legal_m = list(board.legal_moves)
            if not legal_m:
                return 0.0, []
            branch_moves = [(m, 1.0) for m in legal_m[: self.branch_k]]

        best_score = -float("inf")
        best_move_uci: Optional[str] = None
        pv: List[str] = []

        for move, _ in branch_moves:
            if move not in board.legal_moves:
                continue

            board.push(move)
            child_score, child_pv = self._negamax(
                board=board,
                depth=depth - 1,
                alpha=-beta,
                beta=-alpha,
            )
            board.pop()

            score = -child_score

            if score > best_score:
                best_score = score
                best_move_uci = move.uci()
                pv = [move.uci()] + child_pv

            alpha = max(alpha, score)
            if alpha >= beta:
                self.cutoffs += 1
                break  # Beta cutoff

            if self.nodes_evaluated >= self.max_nodes:
                break

        self.tt[tt_key] = (best_score, best_move_uci)
        return best_score, pv


class BoundedBeamSearch:
    """Shallow neural beam search with batched layer expansions."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        beam_width: int = 3,
        max_depth: int = 2,
        branch_k: int = 3,
        max_nodes: int = 25,
    ):
        """Initializes shallow neural beam search.

        Args:
            evaluator: Neural leaf evaluator.
            beam_width: Number of beam candidate sequences maintained.
            max_depth: Ply depth.
            branch_k: Candidate branching factor per beam node.
            max_nodes: Maximum nodes evaluated.
        """
        self.evaluator = evaluator
        self.beam_width = beam_width
        self.max_depth = max_depth
        self.branch_k = branch_k
        self.max_nodes = max_nodes

    def select_move(self, board: chess.Board) -> BoundedTreeSearchResult:
        """Executes bounded neural beam search and returns top move."""
        t0 = time.perf_counter()
        nodes_evaluated = 0

        if board.is_game_over():
            return BoundedTreeSearchResult(
                selected_move_uci="",
                selected_move_san="",
                selected_score=0.0,
                depth_reached=0,
                nodes_evaluated=0,
                alpha_beta_cutoffs=0,
                transposition_hits=0,
                principal_variation=[],
                root_value=0.0,
                root_challenge=0.0,
                latency_ms=0.0,
            )

        root_eval = self.evaluator.evaluate(board, top_k=self.beam_width)
        nodes_evaluated += 1

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            m = legal_moves[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return BoundedTreeSearchResult(
                selected_move_uci=m.uci(),
                selected_move_san=board.san(m),
                selected_score=root_eval.value,
                depth_reached=1,
                nodes_evaluated=nodes_evaluated,
                alpha_beta_cutoffs=0,
                transposition_hits=0,
                principal_variation=[m.uci()],
                root_value=root_eval.value,
                root_challenge=root_eval.challenge,
                latency_ms=lat_ms,
            )

        # Beam elements: Tuple[board, List[str], float] -> (board, move_history, current_score)
        # Ply 1: Expand root moves
        root_candidates = root_eval.top_moves[: self.beam_width]
        if not root_candidates:
            root_candidates = [(m, 1.0) for m in legal_moves[: self.beam_width]]

        ply1_boards: List[chess.Board] = []
        ply1_moves: List[str] = []

        for m, _ in root_candidates:
            if m in board.legal_moves:
                b_child = board.copy(stack=False)
                b_child.push(m)
                ply1_boards.append(b_child)
                ply1_moves.append(m.uci())

        ply1_evals = self.evaluator.evaluate_batch(ply1_boards, top_k=self.branch_k)
        nodes_evaluated += len(ply1_boards)

        current_beam: List[Tuple[chess.Board, List[str], float]] = []
        for b_child, m_uci, e_child in zip(ply1_boards, ply1_moves, ply1_evals):
            # Move made by root player: player's gain is -e_child.value
            player_val = -e_child.value
            current_beam.append((b_child, [m_uci], player_val))

        # Sort beam descending by root player value
        current_beam.sort(key=lambda item: item[2], reverse=True)
        current_beam = current_beam[: self.beam_width]

        # Ply 2+ expansions (alternating plies)
        for ply in range(2, self.max_depth + 1):
            if nodes_evaluated >= self.max_nodes:
                break

            expanded_candidates: List[Tuple[chess.Board, List[str], float]] = []
            next_boards: List[chess.Board] = []
            next_histories: List[List[str]] = []

            for b_parent, history, _ in current_beam:
                if b_parent.is_game_over():
                    continue

                p_eval = self.evaluator.evaluate(b_parent, top_k=self.branch_k)
                nodes_evaluated += 1

                for child_m, _ in p_eval.top_moves[: self.branch_k]:
                    if child_m in b_parent.legal_moves:
                        b_next = b_parent.copy(stack=False)
                        b_next.push(child_m)
                        next_boards.append(b_next)
                        next_histories.append(history + [child_m.uci()])

                    if nodes_evaluated + len(next_boards) >= self.max_nodes:
                        break
                if nodes_evaluated + len(next_boards) >= self.max_nodes:
                    break

            if not next_boards:
                break

            batch_evals = self.evaluator.evaluate_batch(next_boards, top_k=2)
            nodes_evaluated += len(next_boards)

            # Score leaves
            for b_leaf, hist, leaf_eval in zip(next_boards, next_histories, batch_evals):
                # If ply is even (e.g. 2), opponent made the last move.
                # Leaf value is from Root player's perspective -> leaf_eval.value
                # If ply is odd (e.g. 3), root player made the last move -> -leaf_eval.value
                leaf_score = leaf_eval.value if (ply % 2 == 0) else -leaf_eval.value
                expanded_candidates.append((b_leaf, hist, leaf_score))

            if expanded_candidates:
                expanded_candidates.sort(key=lambda item: item[2], reverse=True)
                current_beam = expanded_candidates[: self.beam_width]

        best_beam = current_beam[0]
        best_move_uci = best_beam[1][0]
        sel_move = chess.Move.from_uci(best_move_uci)
        sel_san = board.san(sel_move)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        return BoundedTreeSearchResult(
            selected_move_uci=best_move_uci,
            selected_move_san=sel_san,
            selected_score=best_beam[2],
            depth_reached=self.max_depth,
            nodes_evaluated=nodes_evaluated,
            alpha_beta_cutoffs=0,
            transposition_hits=0,
            principal_variation=best_beam[1],
            root_value=root_eval.value,
            root_challenge=root_eval.challenge,
            latency_ms=lat_ms,
        )
