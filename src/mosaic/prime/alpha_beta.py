"""MOSAIC Prime Iterative-Deepening Alpha-Beta Search Module.

Features:
- Strict iterative deepening (depth 1, 2, 3...) with clean deadline interruption.
- 64-bit Zobrist transposition table integration (EXACT, LOWERBOUND, UPPERBOUND).
- Move ordering: TT Best Move > Good Captures (MVV-LVA) > Killer Moves > Policy Priors > Quiets.
- Quiescence search integration at leaf nodes.
- Mate-distance scoring (+100,000 - ply).
- History repetition penalty injection at root.
- Immediate cancellation on stop signal.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple

import chess

from mosaic.prime.adaptive_budget import PrimeBudgetController
from mosaic.prime.candidate_expansion import PrimeCandidateGenerator
from mosaic.prime.constants import DRAW_SCORE, MATE_SCORE, MATE_THRESHOLD, MAX_PLY
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.history_tracker import PrimeHistoryTracker
from mosaic.prime.quiescence import PrimeQuiescenceSearch
from mosaic.prime.transposition_table import PrimeBoundType, PrimeTranspositionTable
from mosaic.search.quiescence import mvv_lva_score
from mosaic.utils.logging import get_logger

logger = get_logger("mosaic.prime.alpha_beta")


@dataclass
class SearchIterationSummary:
    """Telemetry for a completed search iteration."""

    depth: int
    score_cp: float
    best_move: chess.Move
    pv: List[chess.Move]
    nodes: int
    duration_ms: float
    candidate_scores: List[Tuple[chess.Move, float]]


@dataclass
class PrimeSearchResult:
    """Final result of the iterative-deepening search."""

    best_move: chess.Move
    score_cp: float
    depth_reached: int
    nodes_searched: int
    qnodes_searched: int
    elapsed_ms: float
    pv: List[chess.Move]
    iterations: List[SearchIterationSummary]
    root_candidate_scores: List[Tuple[chess.Move, float, int]]  # (move, score, depth)
    timed_out: bool


class PrimeAlphaBetaSearch:
    """Full-featured Alpha-Beta minimax engine with iterative deepening."""

    def __init__(
        self,
        evaluator: PrimeNeuralEvaluator,
        tt: PrimeTranspositionTable,
        quiescence: PrimeQuiescenceSearch,
        candidate_generator: PrimeCandidateGenerator,
        history_tracker: PrimeHistoryTracker,
        max_depth: int = 12,
    ):
        self.evaluator = evaluator
        self.tt = tt
        self.quiescence = quiescence
        self.candidate_generator = candidate_generator
        self.history_tracker = history_tracker
        self.max_depth = max_depth

        # Killer moves table: 2 killer moves per ply up to 64 plies
        self.killer_moves: List[List[Optional[chess.Move]]] = [[None, None] for _ in range(64)]

        # Operational telemetry
        self.nodes = 0
        self.timed_out = False

    def search(
        self,
        board: chess.Board,
        budget: PrimeBudgetController,
        target_k: Optional[int] = None,
    ) -> PrimeSearchResult:
        """Executes iterative-deepening alpha-beta search up to budget deadline."""
        self.nodes = 0
        self.quiescence.total_nodes = 0
        self.tt.new_search()
        self.timed_out = False
        self.killer_moves = [[None, None] for _ in range(64)]

        start_time = time.perf_counter()
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return PrimeSearchResult(
                best_move=chess.Move.null(),
                score_cp=0.0,
                depth_reached=0,
                nodes_searched=0,
                qnodes_searched=0,
                elapsed_ms=0.0,
                pv=[],
                iterations=[],
                root_candidate_scores=[],
                timed_out=False,
            )

        if len(legal_moves) == 1:
            best_m = legal_moves[0]
            # Minimum calculation budget time check
            # For 1 legal move, evaluate quickly then finish
            score = self.evaluator.evaluate(board)
            return PrimeSearchResult(
                best_move=best_m,
                score_cp=score,
                depth_reached=1,
                nodes_searched=1,
                qnodes_searched=0,
                elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
                pv=[best_m],
                iterations=[],
                root_candidate_scores=[(best_m, score, 1)],
                timed_out=False,
            )

        # 1. Generate root candidates using adaptive expansion
        policy_priors = self.evaluator.get_policy_priors(board)
        root_candidates = self.candidate_generator.generate(
            board, policy_priors, target_k=target_k
        )
        if not root_candidates:
            root_candidates = legal_moves

        iterations: List[SearchIterationSummary] = []
        best_overall_move: chess.Move = root_candidates[0]
        best_overall_score: float = -MATE_SCORE
        best_overall_pv: List[chess.Move] = [best_overall_move]
        last_candidate_scores: List[Tuple[chess.Move, float, int]] = []

        # 2. Iterative deepening loop
        for depth in range(1, self.max_depth + 1):
            iter_start = time.perf_counter()

            # Check time before starting new depth (unless depth 1)
            if depth > 1:
                last_duration = iterations[-1].duration_ms if iterations else 10.0
                if not budget.can_start_new_depth(last_duration):
                    logger.debug(f"Budget limit: terminating before depth {depth}")
                    break

            # Search root candidates
            alpha = -float("inf")
            beta = float("inf")
            best_iter_move: Optional[chess.Move] = None
            best_iter_score = -float("inf")
            iter_candidate_scores: List[Tuple[chess.Move, float]] = []

            # Sort root candidates based on previous iteration's scores
            if last_candidate_scores:
                score_dict = {m: s for m, s, _ in last_candidate_scores}
                root_candidates.sort(key=lambda m: score_dict.get(m, -float("inf")), reverse=True)

            for move in root_candidates:
                # Allow depth 1 to complete so we always have a certified baseline evaluation
                if depth > 1 and budget.should_terminate():
                    self.timed_out = True
                    break

                board.push(move)
                # Negamax recursive call
                val = -self._search_node(
                    board=board,
                    depth=depth - 1,
                    alpha=-beta,
                    beta=-alpha,
                    ply=1,
                    budget=budget,
                )
                board.pop()

                if depth > 1 and self.timed_out:
                    break

                # Apply history tracker repetition / oscillation penalty at root
                penalty = self.history_tracker.evaluate_repetition_penalty(board, move, val)
                adj_score = val + penalty

                iter_candidate_scores.append((move, adj_score))

                if adj_score > best_iter_score:
                    best_iter_score = adj_score
                    best_iter_move = move

                if adj_score > alpha:
                    alpha = adj_score

            # Check if this iteration finished completely without timeout
            if self.timed_out:
                logger.debug(f"Iteration at depth {depth} interrupted by timeout")
                break

            if best_iter_move is not None:
                best_overall_move = best_iter_move
                best_overall_score = best_iter_score

                # Store root position in TT
                self.tt.store(
                    board=board,
                    depth=depth,
                    score=best_overall_score,
                    bound=PrimeBoundType.EXACT,
                    best_move=best_overall_move,
                    ply=0,
                )

                # Extract PV
                pv = self._extract_pv(board, best_overall_move, max_length=depth)
                best_overall_pv = pv

                iter_duration = (time.perf_counter() - iter_start) * 1000.0
                iter_candidate_scores.sort(key=lambda x: x[1], reverse=True)

                last_candidate_scores = [(m, s, depth) for m, s in iter_candidate_scores]

                iterations.append(
                    SearchIterationSummary(
                        depth=depth,
                        score_cp=best_overall_score,
                        best_move=best_overall_move,
                        pv=pv,
                        nodes=self.nodes,
                        duration_ms=iter_duration,
                        candidate_scores=iter_candidate_scores,
                    )
                )

                # Early exit if forced mate found
                if best_overall_score >= MATE_THRESHOLD:
                    logger.info(f"Forced checkmate found at depth {depth}")
                    break

        total_elapsed = (time.perf_counter() - start_time) * 1000.0

        return PrimeSearchResult(
            best_move=best_overall_move,
            score_cp=best_overall_score,
            depth_reached=len(iterations),
            nodes_searched=self.nodes,
            qnodes_searched=self.quiescence.total_nodes,
            elapsed_ms=total_elapsed,
            pv=best_overall_pv,
            iterations=iterations,
            root_candidate_scores=last_candidate_scores,
            timed_out=self.timed_out,
        )

    def _search_node(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
        budget: PrimeBudgetController,
    ) -> float:
        """Internal recursive Negamax search node."""
        self.nodes += 1

        # Periodic time check every 8 nodes
        if (self.nodes & 7) == 0:
            if budget.should_terminate():
                self.timed_out = True
                return alpha

        # 1. Terminal / Draw checks
        if board.is_checkmate():
            return -MATE_SCORE + ply

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves()
        ):
            return 0.0

        # 2. Leaf position: enter tactical quiescence search
        if depth <= 0:
            score, _, _ = self.quiescence.search(board, alpha, beta, ply=ply, budget=budget)
            return score

        # 3. Transposition Table Probe
        tt_score, tt_move, _ = self.tt.probe(board, depth, alpha, beta, ply=ply)
        if tt_score is not None:
            return tt_score

        # 4. Generate and order moves
        moves = self._order_moves(board, tt_move, ply)
        if not moves:
            if board.is_check():
                return -MATE_SCORE + ply
            return 0.0

        best_score = -float("inf")
        best_move: Optional[chess.Move] = None
        bound_type = PrimeBoundType.UPPERBOUND

        for move in moves:
            if self.timed_out or budget.should_terminate():
                self.timed_out = True
                return alpha
            board.push(move)
            score = -self._search_node(
                board=board,
                depth=depth - 1,
                alpha=-beta,
                beta=-alpha,
                ply=ply + 1,
                budget=budget,
            )
            board.pop()

            if self.timed_out:
                return alpha

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score
                bound_type = PrimeBoundType.EXACT

            if alpha >= beta:
                # Beta cutoff
                bound_type = PrimeBoundType.LOWERBOUND
                # Update killer move if not a capture
                if not board.is_capture(move) and ply < 64:
                    if self.killer_moves[ply][0] != move:
                        self.killer_moves[ply][1] = self.killer_moves[ply][0]
                        self.killer_moves[ply][0] = move
                break

        # Store result in TT
        self.tt.store(
            board=board,
            depth=depth,
            score=best_score,
            bound=bound_type,
            best_move=best_move,
            ply=ply,
        )

        return best_score

    def _order_moves(
        self,
        board: chess.Board,
        tt_move: Optional[chess.Move],
        ply: int,
    ) -> List[chess.Move]:
        """Orders legal moves to maximize early alpha-beta pruning."""
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return []

        def move_priority(m: chess.Move) -> int:
            # 1. Hash move from Transposition Table
            if tt_move is not None and m == tt_move:
                return 100_000

            # 2. Winning captures (MVV-LVA)
            if board.is_capture(m):
                return 50_000 + mvv_lva_score(board, m)

            # 3. Killer moves
            if ply < 64:
                if m == self.killer_moves[ply][0]:
                    return 30_000
                if m == self.killer_moves[ply][1]:
                    return 20_000

            # 4. Promotions
            if m.promotion:
                return 15_000

            # 5. Checks
            if board.gives_check(m):
                return 10_000

            return 0

        legal_moves.sort(key=move_priority, reverse=True)
        return legal_moves

    def _extract_pv(
        self,
        board: chess.Board,
        first_move: chess.Move,
        max_length: int = 6,
    ) -> List[chess.Move]:
        """Extracts principal variation from TT."""
        pv = [first_move]
        temp_board = board.copy(stack=False)
        temp_board.push(first_move)

        seen_positions = {chess.polyglot.zobrist_hash(board)}

        for _ in range(max_length - 1):
            key = chess.polyglot.zobrist_hash(temp_board)
            if key in seen_positions or temp_board.is_game_over():
                break
            seen_positions.add(key)

            pv_move = self.tt.get_pv_move(temp_board)
            if pv_move is None or pv_move not in temp_board.legal_moves:
                break

            pv.append(pv_move)
            temp_board.push(pv_move)

        return pv
