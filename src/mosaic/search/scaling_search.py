"""Budget-aware scaling search engine for MOSAIC Experiment 020-S: Compute-Quality Scaling.

Implements deterministic node-budget and wall-clock-budget search ladders:
1. Exact node accounting: total_nodes = tree_nodes + quiescence_nodes.
2. Strict budget bounds: search halts immediately when node or wall-clock budget is reached.
3. Incomplete search tracking: records completed depth and termination reason.
4. Frozen model, evaluator, candidate generation, and scoring integrity.
"""

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple

import chess

from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator, LeafEvaluation
from mosaic.search.quiescence import (
    QuiescenceSearch,
    compute_material_balance_normalized,
    mvv_lva_score,
)
from mosaic.utils.logging import get_logger

logger = get_logger("search.scaling_search")


class BudgetController:
    """Strict budget controller tracking node consumption and wall-clock elapsed time."""

    def __init__(
        self,
        node_budget: Optional[int] = None,
        wallclock_budget_ms: Optional[float] = None,
    ):
        self.node_budget = node_budget
        self.wallclock_budget_ms = wallclock_budget_ms
        self.total_nodes = 0
        self.tree_nodes = 0
        self.quiescence_nodes = 0
        self.t0 = time.perf_counter()
        self.termination_reason = "completed"

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0

    def can_evaluate(self) -> bool:
        if self.node_budget is not None and self.total_nodes >= self.node_budget:
            self.termination_reason = "budget_exhausted"
            return False
        if self.wallclock_budget_ms is not None:
            if self.elapsed_ms() >= self.wallclock_budget_ms:
                self.termination_reason = "timeout"
                return False
        return True

    def consume_node(self, is_quiescence: bool = False) -> bool:
        if not self.can_evaluate():
            return False
        self.total_nodes += 1
        if is_quiescence:
            self.quiescence_nodes += 1
        else:
            self.tree_nodes += 1
        return True

    def remaining_nodes(self) -> int:
        if self.node_budget is None:
            return 999999
        return max(0, self.node_budget - self.total_nodes)


@dataclass
class ScalingSearchResult:
    """Detailed result of a budget-scaled search evaluation."""

    selected_move_uci: str
    selected_move_san: str
    selected_score: float
    completed_depth: int
    nodes_evaluated: int  # Main tree neural evaluations
    quiescence_nodes: int
    total_nodes: int
    latency_ms: float
    termination_reason: str  # "completed", "budget_exhausted", "timeout", "zero_search"
    is_incomplete: bool
    tactical_candidate_added: bool = False
    principal_variation: List[str] = field(default_factory=list)
    root_value: float = 0.0
    root_challenge: float = 0.0
    profile_metrics: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "selected_move_uci": self.selected_move_uci,
            "selected_move_san": self.selected_move_san,
            "selected_score": round(self.selected_score, 4),
            "completed_depth": self.completed_depth,
            "nodes_evaluated": self.nodes_evaluated,
            "quiescence_nodes": self.quiescence_nodes,
            "total_nodes": self.total_nodes,
            "latency_ms": round(self.latency_ms, 3),
            "termination_reason": self.termination_reason,
            "is_incomplete": self.is_incomplete,
            "tactical_candidate_added": self.tactical_candidate_added,
            "principal_variation": self.principal_variation,
            "root_value": round(self.root_value, 4),
            "root_challenge": round(self.root_challenge, 4),
        }
        if self.profile_metrics is not None:
            d["profile_metrics"] = self.profile_metrics
        return d


class ScalingTacticalSearch:
    """Tactical bounded search with strict deterministic node and wall-clock budgets."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        node_budget: Optional[int] = None,
        wallclock_budget_ms: Optional[float] = None,
        max_depth: int = 2,
        beam_width: int = 3,
        branch_k: int = 2,
        enable_quiescence: bool = True,
        qsearch_include_checks: bool = True,
        max_q_depth: int = 4,
        max_q_nodes: int = 20,
        tactical_leaf_eval: bool = True,
        tactical_eval_weight: float = 0.5,
        expand_tactical_candidates: bool = True,
        max_tactical_candidates: int = 3,
        profiler: Optional[Any] = None,
    ):
        self.evaluator = evaluator
        self.node_budget = node_budget
        self.wallclock_budget_ms = wallclock_budget_ms
        self.max_depth = max_depth
        self.beam_width = beam_width
        self.branch_k = branch_k
        self.enable_quiescence = enable_quiescence
        self.qsearch_include_checks = qsearch_include_checks
        self.max_q_depth = max_q_depth
        self.max_q_nodes = max_q_nodes
        self.tactical_leaf_eval = tactical_leaf_eval
        self.tactical_eval_weight = tactical_eval_weight
        self.expand_tactical_candidates = expand_tactical_candidates
        self.max_tactical_candidates = max_tactical_candidates
        self.profiler = profiler

        self.qsearch = QuiescenceSearch(
            max_q_depth=max_q_depth,
            max_q_nodes=max_q_nodes,
            include_checks=qsearch_include_checks,
            transposition_table=None,
            enable_check_extensions=False,
        )

    def evaluate_leaf_tactical(self, board: chess.Board, neural_val: float) -> float:
        if not self.tactical_leaf_eval:
            return neural_val
        mat_norm = compute_material_balance_normalized(board)
        w = self.tactical_eval_weight
        return (1.0 - w) * neural_val + w * mat_norm

    def select_move(self, board: chess.Board) -> ScalingSearchResult:
        t0 = time.perf_counter()
        if self.profiler:
            self.profiler.reset()

        # Handle zero-search policy baseline
        if self.node_budget is not None and self.node_budget == 0:
            root_eval = self.evaluator.evaluate(board)
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                prof_dict = self.profiler.finish().to_dict() if self.profiler else None
                return ScalingSearchResult(
                    selected_move_uci="",
                    selected_move_san="",
                    selected_score=0.0,
                    completed_depth=0,
                    nodes_evaluated=0,
                    quiescence_nodes=0,
                    total_nodes=0,
                    latency_ms=lat_ms,
                    termination_reason="zero_search",
                    is_incomplete=False,
                    profile_metrics=prof_dict,
                )
            # Find best legal move in policy logits
            top_m = root_eval.top_moves[0][0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            prof_dict = self.profiler.finish().to_dict() if self.profiler else None
            return ScalingSearchResult(
                selected_move_uci=top_m.uci(),
                selected_move_san=board.san(top_m),
                selected_score=root_eval.value,
                completed_depth=0,
                nodes_evaluated=1,
                quiescence_nodes=0,
                total_nodes=1,
                latency_ms=lat_ms,
                termination_reason="zero_search",
                is_incomplete=False,
                principal_variation=[top_m.uci()],
                root_value=root_eval.value,
                root_challenge=root_eval.challenge,
                profile_metrics=prof_dict,
            )

        ctrl = BudgetController(
            node_budget=self.node_budget,
            wallclock_budget_ms=self.wallclock_budget_ms,
        )

        legal_moves = list(board.legal_moves)
        if not legal_moves or board.is_game_over():
            lat_ms = (time.perf_counter() - t0) * 1000.0
            prof_dict = self.profiler.finish().to_dict() if self.profiler else None
            return ScalingSearchResult(
                selected_move_uci="",
                selected_move_san="",
                selected_score=0.0,
                completed_depth=0,
                nodes_evaluated=0,
                quiescence_nodes=0,
                total_nodes=0,
                latency_ms=lat_ms,
                termination_reason="game_over",
                is_incomplete=False,
                profile_metrics=prof_dict,
            )

        if len(legal_moves) == 1:
            m = legal_moves[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            prof_dict = self.profiler.finish().to_dict() if self.profiler else None
            return ScalingSearchResult(
                selected_move_uci=m.uci(),
                selected_move_san=board.san(m),
                selected_score=0.0,
                completed_depth=1,
                nodes_evaluated=0,
                quiescence_nodes=0,
                total_nodes=0,
                latency_ms=lat_ms,
                termination_reason="forced_move",
                is_incomplete=False,
                principal_variation=[m.uci()],
                profile_metrics=prof_dict,
            )

        # 1. Root Evaluation (Node 1)
        if not ctrl.consume_node(is_quiescence=False):
            m = legal_moves[0]
            prof_dict = self.profiler.finish().to_dict() if self.profiler else None
            return ScalingSearchResult(
                selected_move_uci=m.uci(),
                selected_move_san=board.san(m),
                selected_score=0.0,
                completed_depth=0,
                nodes_evaluated=ctrl.tree_nodes,
                quiescence_nodes=0,
                total_nodes=ctrl.total_nodes,
                latency_ms=ctrl.elapsed_ms(),
                termination_reason=ctrl.termination_reason,
                is_incomplete=True,
                profile_metrics=prof_dict,
            )

        t_root = time.perf_counter()
        root_eval = self.evaluator.evaluate(board)
        if self.profiler:
            self.profiler.record_neural_eval(time.perf_counter() - t_root, count=1)
        fallback_move = root_eval.top_moves[0][0]
        completed_depth = 0
        tactical_candidate_added = False

        # If budget exhausted at root
        if not ctrl.can_evaluate():
            prof_dict = self.profiler.finish().to_dict() if self.profiler else None
            return ScalingSearchResult(
                selected_move_uci=fallback_move.uci(),
                selected_move_san=board.san(fallback_move),
                selected_score=root_eval.value,
                completed_depth=0,
                nodes_evaluated=ctrl.tree_nodes,
                quiescence_nodes=0,
                total_nodes=ctrl.total_nodes,
                latency_ms=ctrl.elapsed_ms(),
                termination_reason=ctrl.termination_reason,
                is_incomplete=True,
                principal_variation=[fallback_move.uci()],
                root_value=root_eval.value,
                root_challenge=root_eval.challenge,
                profile_metrics=prof_dict,
            )

        # 2. Candidate Generation at Root
        t_cand = time.perf_counter()
        root_candidates: List[chess.Move] = [m for m, _ in root_eval.top_moves[: self.beam_width]]
        if self.expand_tactical_candidates:
            forcing_moves = [
                m for m in legal_moves
                if (board.is_capture(m) or board.gives_check(m)) and m not in root_candidates
            ]
            forcing_moves.sort(
                key=lambda m: mvv_lva_score(board, m) if board.is_capture(m) else 1000,
                reverse=True,
            )
            added_tactical = forcing_moves[: self.max_tactical_candidates]
            if added_tactical:
                tactical_candidate_added = True
                root_candidates.extend(added_tactical)
        if self.profiler:
            self.profiler.record_candidate_sort(time.perf_counter() - t_cand)

        # 3. Ply 1 Expansions
        ply1_boards: List[chess.Board] = []
        ply1_moves: List[str] = []

        for m in root_candidates:
            if m in board.legal_moves:
                if not ctrl.can_evaluate():
                    break
                t_bop = time.perf_counter()
                b_child = board.copy(stack=False)
                b_child.push(m)
                if self.profiler:
                    self.profiler.record_board_copy(1, time.perf_counter() - t_bop)
                    self.profiler.record_board_push(1, 0.0)
                ply1_boards.append(b_child)
                ply1_moves.append(m.uci())

        if not ply1_boards:
            prof_dict = self.profiler.finish().to_dict() if self.profiler else None
            return ScalingSearchResult(
                selected_move_uci=fallback_move.uci(),
                selected_move_san=board.san(fallback_move),
                selected_score=root_eval.value,
                completed_depth=0,
                nodes_evaluated=ctrl.tree_nodes,
                quiescence_nodes=0,
                total_nodes=ctrl.total_nodes,
                latency_ms=ctrl.elapsed_ms(),
                termination_reason=ctrl.termination_reason,
                is_incomplete=True,
                principal_variation=[fallback_move.uci()],
                root_value=root_eval.value,
                root_challenge=root_eval.challenge,
                profile_metrics=prof_dict,
            )

        # Clamp batch to remaining node budget
        if self.node_budget is not None:
            max_can_eval = ctrl.remaining_nodes()
            ply1_boards = ply1_boards[:max_can_eval]
            ply1_moves = ply1_moves[:max_can_eval]

        for _ in ply1_boards:
            ctrl.consume_node(is_quiescence=False)

        t_p1_batch = time.perf_counter()
        ply1_evals = self.evaluator.evaluate_batch(ply1_boards)
        if self.profiler:
            self.profiler.record_neural_eval(time.perf_counter() - t_p1_batch, count=len(ply1_boards))

        current_beam: List[Tuple[chess.Board, List[str], float]] = []
        for b_child, m_uci, e_child in zip(ply1_boards, ply1_moves, ply1_evals):
            leaf_val = self.evaluate_leaf_tactical(b_child, e_child.value)
            root_score = -leaf_val
            current_beam.append((b_child, [m_uci], root_score))

        current_beam.sort(key=lambda item: item[2], reverse=True)
        completed_depth = 1
        best_beam = current_beam[0]

        # 4. Ply 2 Expansions (Minimax Layer)
        if self.max_depth >= 2 and ctrl.can_evaluate():
            current_beam_filtered = current_beam[: self.beam_width]
            next_boards: List[chess.Board] = []
            next_histories: List[List[str]] = []

            for b_parent, history, _ in current_beam_filtered:
                if b_parent.is_game_over() or not ctrl.can_evaluate():
                    continue

                if not ctrl.consume_node(is_quiescence=False):
                    break
                t_peval = time.perf_counter()
                p_eval = self.evaluator.evaluate(b_parent)
                if self.profiler:
                    self.profiler.record_neural_eval(time.perf_counter() - t_peval, count=1)

                for child_m, _ in p_eval.top_moves[: self.branch_k]:
                    if child_m in b_parent.legal_moves:
                        if not ctrl.can_evaluate():
                            break
                        t_bop = time.perf_counter()
                        b_next = b_parent.copy(stack=False)
                        b_next.push(child_m)
                        if self.profiler:
                            self.profiler.record_board_copy(1, time.perf_counter() - t_bop)
                            self.profiler.record_board_push(1, 0.0)
                        next_boards.append(b_next)
                        next_histories.append(history + [child_m.uci()])

            if next_boards:
                # Clamp next_boards to remaining node budget
                if self.node_budget is not None:
                    max_can_eval = ctrl.remaining_nodes()
                    next_boards = next_boards[:max_can_eval]
                    next_histories = next_histories[:max_can_eval]

                for _ in next_boards:
                    ctrl.consume_node(is_quiescence=False)

                t_p2_batch = time.perf_counter()
                batch_evals = self.evaluator.evaluate_batch(next_boards)
                if self.profiler:
                    self.profiler.record_neural_eval(time.perf_counter() - t_p2_batch, count=len(next_boards))
                expanded_candidates: List[Tuple[chess.Board, List[str], float]] = []

                for b_leaf, hist, leaf_eval in zip(next_boards, next_histories, batch_evals):
                    base_val = self.evaluate_leaf_tactical(b_leaf, leaf_eval.value)

                    if self.enable_quiescence and ctrl.can_evaluate() and (b_leaf.is_check() or any(b_leaf.generate_legal_captures())):
                        t_q = time.perf_counter()
                        q_res = self.qsearch.search(
                            b_leaf,
                            alpha=-1.0,
                            beta=1.0,
                            base_leaf_eval=base_val,
                            budget_controller=ctrl,
                        )
                        if self.profiler:
                            self.profiler.record_quiescence(time.perf_counter() - t_q, nodes=q_res.nodes_evaluated)
                        leaf_score = q_res.score
                    else:
                        leaf_score = base_val

                    expanded_candidates.append((b_leaf, hist, leaf_score))

                if expanded_candidates:
                    expanded_candidates.sort(key=lambda item: item[2], reverse=True)
                    best_beam = expanded_candidates[0]
                    completed_depth = 2

        best_move_uci = best_beam[1][0]
        sel_move = chess.Move.from_uci(best_move_uci)
        sel_san = board.san(sel_move)
        lat_ms = ctrl.elapsed_ms()

        is_incomplete = ctrl.termination_reason in ["budget_exhausted", "timeout"] and completed_depth < self.max_depth
        prof_dict = self.profiler.finish().to_dict() if self.profiler else None

        return ScalingSearchResult(
            selected_move_uci=best_move_uci,
            selected_move_san=sel_san,
            selected_score=best_beam[2],
            completed_depth=completed_depth,
            nodes_evaluated=ctrl.tree_nodes,
            quiescence_nodes=ctrl.quiescence_nodes,
            total_nodes=ctrl.total_nodes,
            latency_ms=lat_ms,
            termination_reason=ctrl.termination_reason,
            is_incomplete=is_incomplete,
            tactical_candidate_added=tactical_candidate_added,
            principal_variation=best_beam[1],
            root_value=root_eval.value,
            root_challenge=root_eval.challenge,
            profile_metrics=prof_dict,
        )
