"""Incremental and Single-Invocation Adaptive Search Engines for MOSAIC Experiment 022.

Architectural Innovations:
1. IncrementalSearchTree: Persistent search tree structure preserving root candidates,
   Ply 1 expansions, Ply 2 minimax leaves, and quiescence results across budget expansions.
2. Zero Repeated Traversal: When escalating from budget B1 to B2, completed leaves are
   never re-evaluated or re-searched; only unsearched or truncated leaves are evaluated.
3. StagedRestartAdaptiveSearch: Reference baseline restarting search at each tier from scratch,
   explicitly instrumented to quantify repeated nodes, pushes, and evaluation overhead.
4. IncrementalAdaptiveSearch (Config E): Staged controller execution using IncrementalSearchTree.
5. SingleInvocationAdaptiveSearch (Config F): Dynamic budget allocation based on root signals,
   executing in a single pass with zero restart overhead.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple

import chess

from mosaic.search.adaptive_search import (
    AdaptiveSearchResult,
    AdaptiveSignals,
    BaseAdaptiveController,
    CombinedAdaptiveController,
    ControllerDecision,
    extract_root_signals,
    BUDGET_TIERS,
)
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator, LeafEvaluation
from mosaic.search.profiler import SearchProfiler, SearchProfileMetrics
from mosaic.search.quiescence import (
    QuiescenceSearch,
    QuiescenceSearchResult,
    compute_material_balance_normalized,
    mvv_lva_score,
)
from mosaic.search.scaling_search import BudgetController, ScalingSearchResult
from mosaic.utils.logging import get_logger

logger = get_logger("search.incremental_search")


@dataclass
class Ply1Candidate:
    """Evaluated Ply 1 root move candidate."""

    move: chess.Move
    uci: str
    san: str
    child_board: chess.Board
    leaf_eval: LeafEvaluation
    tactical_score: float
    root_score: float


@dataclass
class Ply2LeafCandidate:
    """Evaluated Ply 2 minimax leaf candidate."""

    parent_candidate_idx: int
    parent_move_uci: str
    child_move: chess.Move
    child_move_uci: str
    history: List[str]
    leaf_board: chess.Board
    leaf_eval: LeafEvaluation
    base_tactical_val: float
    quiescence_status: str  # "unsearched", "completed", "truncated", "skipped"
    quiescence_result: Optional[QuiescenceSearchResult] = None
    final_leaf_score: float = 0.0


class IncrementalSearchTree:
    """Persistent search tree preserving state across budget expansions."""

    def __init__(
        self,
        board: chess.Board,
        evaluator: BatchedNeuralLeafEvaluator,
        beam_width: int = 3,
        branch_k: int = 2,
        tactical_eval_weight: float = 0.5,
        expand_tactical_candidates: bool = True,
        max_tactical_candidates: int = 3,
        max_q_depth_default: int = 4,
        max_q_depth_deep: int = 6,
        profiler: Optional[SearchProfiler] = None,
    ):
        self.root_board = board
        self.evaluator = evaluator
        self.beam_width = beam_width
        self.branch_k = branch_k
        self.tactical_eval_weight = tactical_eval_weight
        self.expand_tactical_candidates = expand_tactical_candidates
        self.max_tactical_candidates = max_tactical_candidates
        self.max_q_depth_default = max_q_depth_default
        self.max_q_depth_deep = max_q_depth_deep
        self.profiler = profiler

        # Quiescence engines
        self.qsearch_default = QuiescenceSearch(
            max_q_depth=max_q_depth_default,
            max_q_nodes=max_q_depth_default * 5,
            include_checks=True,
            transposition_table=None,
            enable_check_extensions=False,
        )
        self.qsearch_deep = QuiescenceSearch(
            max_q_depth=max_q_depth_deep,
            max_q_nodes=max_q_depth_deep * 5,
            include_checks=True,
            transposition_table=None,
            enable_check_extensions=False,
        )

        # Tree State
        self.root_eval: Optional[LeafEvaluation] = None
        self.legal_moves: List[chess.Move] = []
        self.root_candidates: List[chess.Move] = []
        self.tactical_candidate_added = False
        self.root_signals_dict: Dict[str, Any] = {}

        self.ply1_candidates: List[Ply1Candidate] = []
        self.ply2_leaves: List[Ply2LeafCandidate] = []

        # Budget & Progress Tracking
        self.total_nodes = 0
        self.tree_nodes = 0
        self.quiescence_nodes = 0
        self.current_budget = 0
        self.is_initialized = False
        self.completed_depth = 0
        self.termination_reason = "completed"

    def _evaluate_leaf_tactical(self, b: chess.Board, neural_val: float) -> float:
        mat_norm = compute_material_balance_normalized(b)
        w = self.tactical_eval_weight
        return (1.0 - w) * neural_val + w * mat_norm

    def initialize_root_and_ply1(self, initial_budget: int) -> bool:
        """Initializes root evaluation, candidate extraction, and Ply 1 beam once."""
        if self.is_initialized:
            return True

        self.current_budget = initial_budget
        t0 = time.perf_counter()

        # 1. Legal Moves
        self.legal_moves = list(self.root_board.legal_moves)
        if self.profiler:
            self.profiler.record_move_gen(time.perf_counter() - t0)

        if not self.legal_moves or self.root_board.is_game_over():
            self.termination_reason = "game_over"
            self.is_initialized = True
            return False

        if len(self.legal_moves) == 1:
            self.termination_reason = "forced_move"
            self.completed_depth = 1
            self.is_initialized = True
            return False

        # 2. Root Evaluation (Node 1)
        t_eval_start = time.perf_counter()
        self.root_eval = self.evaluator.evaluate(self.root_board)
        self.tree_nodes += 1
        self.total_nodes += 1
        if self.profiler:
            self.profiler.record_neural_eval(time.perf_counter() - t_eval_start, count=1)

        # 3. Candidate Generation at Root
        t_cand_start = time.perf_counter()
        self.root_candidates = [m for m, _ in self.root_eval.top_moves[: self.beam_width]]
        if self.expand_tactical_candidates:
            forcing_moves = [
                m for m in self.legal_moves
                if (self.root_board.is_capture(m) or self.root_board.gives_check(m)) and m not in self.root_candidates
            ]
            forcing_moves.sort(
                key=lambda m: mvv_lva_score(self.root_board, m) if self.root_board.is_capture(m) else 1000,
                reverse=True,
            )
            added_tactical = forcing_moves[: self.max_tactical_candidates]
            if added_tactical:
                self.tactical_candidate_added = True
                self.root_candidates.extend(added_tactical)

        self.root_signals_dict = extract_root_signals(
            self.root_board, self.root_eval, tactical_candidate_added=self.tactical_candidate_added
        )
        if self.profiler:
            self.profiler.record_candidate_sort(time.perf_counter() - t_cand_start)

        # 4. Ply 1 Expansions
        ply1_boards: List[chess.Board] = []
        ply1_valid_moves: List[chess.Move] = []

        for m in self.root_candidates:
            if m in self.root_board.legal_moves:
                t_bop = time.perf_counter()
                b_child = self.root_board.copy(stack=False)
                b_child.push(m)
                if self.profiler:
                    self.profiler.record_board_copy(1, time.perf_counter() - t_bop)
                    self.profiler.record_board_push(1, 0.0)
                ply1_boards.append(b_child)
                ply1_valid_moves.append(m)

        # Evaluate Ply 1 batch
        t_batch = time.perf_counter()
        ply1_evals = self.evaluator.evaluate_batch(ply1_boards)
        self.tree_nodes += len(ply1_boards)
        self.total_nodes += len(ply1_boards)
        if self.profiler:
            self.profiler.record_neural_eval(time.perf_counter() - t_batch, count=len(ply1_boards))

        for b_child, m, e_child in zip(ply1_boards, ply1_valid_moves, ply1_evals):
            leaf_val = self._evaluate_leaf_tactical(b_child, e_child.value)
            root_score = -leaf_val
            cand = Ply1Candidate(
                move=m,
                uci=m.uci(),
                san=self.root_board.san(m),
                child_board=b_child,
                leaf_eval=e_child,
                tactical_score=leaf_val,
                root_score=root_score,
            )
            self.ply1_candidates.append(cand)

        # Sort Ply 1 candidates descending
        self.ply1_candidates.sort(key=lambda c: c.root_score, reverse=True)
        self.completed_depth = 1

        # 5. Pre-build Ply 2 Leaves Structure (Minimax layer)
        active_ply1 = self.ply1_candidates[: self.beam_width]
        next_boards: List[chess.Board] = []
        next_meta: List[Tuple[int, str, chess.Move, List[str]]] = []

        for p_idx, p_cand in enumerate(active_ply1):
            b_parent = p_cand.child_board
            if b_parent.is_game_over():
                continue

            # Evaluate parent to get its top policy responses
            t_peval = time.perf_counter()
            p_eval = self.evaluator.evaluate(b_parent)
            self.tree_nodes += 1
            self.total_nodes += 1
            if self.profiler:
                self.profiler.record_neural_eval(time.perf_counter() - t_peval, count=1)

            t_p2_moves = time.perf_counter()
            p2_legal = list(b_parent.legal_moves)
            if self.profiler:
                self.profiler.record_move_gen(time.perf_counter() - t_p2_moves)

            for child_m, _ in p_eval.top_moves[: self.branch_k]:
                if child_m in p2_legal:
                    t_bop = time.perf_counter()
                    b_next = b_parent.copy(stack=False)
                    b_next.push(child_m)
                    if self.profiler:
                        self.profiler.record_board_copy(1, time.perf_counter() - t_bop)
                        self.profiler.record_board_push(1, 0.0)
                    next_boards.append(b_next)
                    next_meta.append((p_idx, p_cand.uci, child_m, [p_cand.uci, child_m.uci()]))

        if next_boards:
            t_leaf_batch = time.perf_counter()
            batch_evals = self.evaluator.evaluate_batch(next_boards)
            self.tree_nodes += len(next_boards)
            self.total_nodes += len(next_boards)
            if self.profiler:
                self.profiler.record_neural_eval(time.perf_counter() - t_leaf_batch, count=len(next_boards))

            for b_next, (p_idx, p_cand_uci, child_m, hist), leaf_eval in zip(next_boards, next_meta, batch_evals):
                base_val = self._evaluate_leaf_tactical(b_next, leaf_eval.value)
                leaf_cand = Ply2LeafCandidate(
                    parent_candidate_idx=p_idx,
                    parent_move_uci=p_cand_uci,
                    child_move=child_m,
                    child_move_uci=child_m.uci(),
                    history=hist,
                    leaf_board=b_next,
                    leaf_eval=leaf_eval,
                    base_tactical_val=base_val,
                    quiescence_status="unsearched",
                    quiescence_result=None,
                    final_leaf_score=base_val,
                )
                self.ply2_leaves.append(leaf_cand)

        self.is_initialized = True
        return True

    def expand_budget(self, new_budget: int) -> None:
        """Expands search budget to new_budget, resuming search only for incomplete leaves."""
        self.current_budget = new_budget
        if not self.ply2_leaves:
            return

        # Choose quiescence engine based on budget depth
        q_engine = self.qsearch_deep if new_budget >= 200 else self.qsearch_default

        for leaf in self.ply2_leaves:
            if self.total_nodes >= self.current_budget:
                self.termination_reason = "budget_exhausted"
                break

            # If leaf is already completed, NEVER re-search it! Zero repeated work.
            if leaf.quiescence_status == "completed":
                continue

            b_leaf = leaf.leaf_board
            # Check if position requires quiescence verification
            needs_qsearch = b_leaf.is_check() or any(b_leaf.generate_legal_captures())
            if not needs_qsearch:
                leaf.quiescence_status = "skipped"
                leaf.final_leaf_score = leaf.base_tactical_val
                continue

            # Create lightweight budget controller for remaining headroom
            remaining = self.current_budget - self.total_nodes
            budget_ctrl = BudgetController(node_budget=remaining)

            t_q_start = time.perf_counter()
            q_res = q_engine.search(
                board=b_leaf,
                alpha=-1.0,
                beta=1.0,
                base_leaf_eval=leaf.base_tactical_val,
                budget_controller=budget_ctrl,
            )
            q_duration = time.perf_counter() - t_q_start

            # Update nodes
            spent_nodes = budget_ctrl.total_nodes
            self.quiescence_nodes += spent_nodes
            self.total_nodes += spent_nodes

            if self.profiler:
                self.profiler.record_quiescence(q_duration, nodes=spent_nodes)

            leaf.quiescence_result = q_res
            leaf.final_leaf_score = q_res.score

            if budget_ctrl.termination_reason == "budget_exhausted":
                leaf.quiescence_status = "truncated"
                self.termination_reason = "budget_exhausted"
            else:
                leaf.quiescence_status = "completed"

        if self.total_nodes < self.current_budget:
            self.termination_reason = "completed"
        self.completed_depth = 2

    def resolve_best_move(self) -> ScalingSearchResult:
        """Resolves the best move, principal variation, and minimax scores from current tree state."""
        # Handle trivial / forced states
        if len(self.legal_moves) == 1:
            m = self.legal_moves[0]
            return ScalingSearchResult(
                selected_move_uci=m.uci(),
                selected_move_san=self.root_board.san(m),
                selected_score=0.0,
                completed_depth=1,
                nodes_evaluated=0,
                quiescence_nodes=0,
                total_nodes=0,
                latency_ms=0.0,
                termination_reason="forced_move",
                is_incomplete=False,
                principal_variation=[m.uci()],
            )

        if not self.ply1_candidates:
            fallback = self.legal_moves[0]
            return ScalingSearchResult(
                selected_move_uci=fallback.uci(),
                selected_move_san=self.root_board.san(fallback),
                selected_score=0.0,
                completed_depth=0,
                nodes_evaluated=self.tree_nodes,
                quiescence_nodes=self.quiescence_nodes,
                total_nodes=self.total_nodes,
                latency_ms=0.0,
                termination_reason=self.termination_reason,
                is_incomplete=True,
                principal_variation=[fallback.uci()],
            )

        if not self.ply2_leaves or self.completed_depth < 2:
            best_cand = self.ply1_candidates[0]
            return ScalingSearchResult(
                selected_move_uci=best_cand.uci,
                selected_move_san=best_cand.san,
                selected_score=best_cand.root_score,
                completed_depth=1,
                nodes_evaluated=self.tree_nodes,
                quiescence_nodes=self.quiescence_nodes,
                total_nodes=self.total_nodes,
                latency_ms=0.0,
                termination_reason=self.termination_reason,
                is_incomplete=True,
                principal_variation=[best_cand.uci],
                root_value=self.root_eval.value if self.root_eval else 0.0,
                root_challenge=self.root_eval.challenge if self.root_eval else 0.0,
            )

        # Minimax aggregation across Ply 2 leaves:
        # For each parent candidate at Ply 1, score = min(child responses) from opponent perspective,
        # or we take the leaf evaluation from current perspective.
        # In scaling_search.py:
        # leaf_score was negated from root perspective: expanded_candidates.sort(key=item[2], reverse=True)
        # where expanded_candidates score = leaf_score (quiescence score).
        # We find the candidate that achieved the best score:
        best_leaf = max(self.ply2_leaves, key=lambda leaf: leaf.final_leaf_score)
        best_p1_uci = best_leaf.parent_move_uci
        best_p1_cand = next((c for c in self.ply1_candidates if c.uci == best_p1_uci), self.ply1_candidates[0])

        is_incomplete = self.termination_reason == "budget_exhausted" and any(
            l.quiescence_status == "truncated" for l in self.ply2_leaves
        )

        return ScalingSearchResult(
            selected_move_uci=best_p1_cand.uci,
            selected_move_san=best_p1_cand.san,
            selected_score=best_leaf.final_leaf_score,
            completed_depth=self.completed_depth,
            nodes_evaluated=self.tree_nodes,
            quiescence_nodes=self.quiescence_nodes,
            total_nodes=self.total_nodes,
            latency_ms=0.0,
            termination_reason=self.termination_reason,
            is_incomplete=is_incomplete,
            tactical_candidate_added=self.tactical_candidate_added,
            principal_variation=best_leaf.history,
            root_value=self.root_eval.value if self.root_eval else 0.0,
            root_challenge=self.root_eval.challenge if self.root_eval else 0.0,
        )


class IncrementalAdaptiveSearch:
    """Config E: Incremental Adaptive Search reusing search tree across tier expansions."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        controller: BaseAdaptiveController,
        clear_cache_per_root: bool = True,
        profiler: Optional[SearchProfiler] = None,
    ):
        self.evaluator = evaluator
        self.controller = controller
        self.clear_cache_per_root = clear_cache_per_root
        self.profiler = profiler

    def select_move(self, board: chess.Board) -> AdaptiveSearchResult:
        t0 = time.perf_counter()
        if self.clear_cache_per_root:
            self.evaluator.clear_cache()
        if self.profiler:
            self.profiler.reset()

        tree = IncrementalSearchTree(
            board=board,
            evaluator=self.evaluator,
            profiler=self.profiler,
        )

        # Handle game over / single legal move
        legal_moves = list(board.legal_moves)
        if not legal_moves or board.is_game_over() or len(legal_moves) == 1:
            tree.initialize_root_and_ply1(initial_budget=0)
            res = tree.resolve_best_move()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            prof_metrics = self.profiler.finish() if self.profiler else SearchProfileMetrics(total_measured_latency_ms=lat_ms)
            return AdaptiveSearchResult(
                selected_move_uci=res.selected_move_uci,
                selected_move_san=res.selected_move_san,
                selected_score=res.selected_score,
                allocated_budget=0,
                total_nodes=res.total_nodes,
                nodes_evaluated=res.nodes_evaluated,
                quiescence_nodes=res.quiescence_nodes,
                latency_ms=lat_ms,
                stopping_reason=res.termination_reason,
                expansion_steps=0,
                completed_depth=res.completed_depth,
                is_incomplete=False,
                signals=AdaptiveSignals(
                    policy_top1_uci=res.selected_move_uci, policy_top1_prob=1.0, policy_top2_uci="", policy_top2_prob=0.0,
                    policy_margin_1_2=1.0, policy_entropy=0.0, root_value=0.0, root_challenge=0.0,
                    in_check=board.is_check(), num_legal_moves=len(legal_moves), num_captures=0, num_checks=0,
                    forcing_count=0, tactical_candidate_added=False, current_tier=0, best_search_uci=res.selected_move_uci,
                    runner_up_uci="", search_score_margin=1.0, rank_flip=False, quiescence_exhausted=False,
                    completed_depth=1,
                ),
                profile_metrics=prof_metrics.to_dict(),
            )

        # 1. Initialize root and Ply 1 with tier 25
        current_tier = BUDGET_TIERS[0]
        tree.initialize_root_and_ply1(initial_budget=current_tier)
        tree.expand_budget(new_budget=current_tier)

        expansion_steps = 0
        last_decision: Optional[ControllerDecision] = None
        last_search_res = tree.resolve_best_move()

        while True:
            # Consult controller
            t_ctrl = time.perf_counter()
            decision = self.controller.evaluate_tier(
                board=board,
                current_tier=current_tier,
                search_result=last_search_res,
                root_signals=tree.root_signals_dict,
            )
            if self.profiler:
                self.profiler.record_controller_decision(time.perf_counter() - t_ctrl)
            last_decision = decision

            if decision.should_stop or decision.next_tier is None or decision.next_tier > BUDGET_TIERS[-1]:
                break

            # Incremental Expansion: Expand existing tree to next tier without restarting!
            current_tier = decision.next_tier
            expansion_steps += 1
            tree.expand_budget(new_budget=current_tier)
            last_search_res = tree.resolve_best_move()

        total_lat_ms = (time.perf_counter() - t0) * 1000.0
        final_res = tree.resolve_best_move()
        prof_metrics = self.profiler.finish() if self.profiler else SearchProfileMetrics(total_measured_latency_ms=total_lat_ms)

        return AdaptiveSearchResult(
            selected_move_uci=final_res.selected_move_uci,
            selected_move_san=final_res.selected_move_san,
            selected_score=final_res.selected_score,
            allocated_budget=current_tier,
            total_nodes=final_res.total_nodes,
            nodes_evaluated=final_res.nodes_evaluated,
            quiescence_nodes=final_res.quiescence_nodes,
            latency_ms=total_lat_ms,
            stopping_reason=last_decision.stopping_reason,
            expansion_steps=expansion_steps,
            completed_depth=final_res.completed_depth,
            is_incomplete=final_res.is_incomplete,
            signals=last_decision.signals,
            profile_metrics=prof_metrics.to_dict(),
        )


class SingleInvocationAdaptiveSearch:
    """Config F: Single-Invocation Adaptive Search allocating budget dynamically from root signals."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        quiet_policy_margin: float = 0.10,
        quiet_forcing_limit: int = 2,
        clear_cache_per_root: bool = True,
        profiler: Optional[SearchProfiler] = None,
    ):
        self.evaluator = evaluator
        self.quiet_policy_margin = quiet_policy_margin
        self.quiet_forcing_limit = quiet_forcing_limit
        self.clear_cache_per_root = clear_cache_per_root
        self.profiler = profiler

    def allocate_budget(self, board: chess.Board, root_signals: Dict[str, Any]) -> Tuple[int, str]:
        """Dynamically decides target budget tier in a single pass based on root complexity."""
        in_chk = root_signals["in_check"]
        forcing = root_signals["forcing_count"]
        tac_cand = root_signals["tactical_candidate_added"]
        p_margin = root_signals["policy_margin_1_2"]
        p_entropy = root_signals["policy_entropy"]

        # 1. Zero forcing moves, no checks, no sacrifices: completely quiet position
        if not in_chk and forcing == 0 and not tac_cand:
            return 25, "single_invocation_quiet_zero_forcing_25"

        # 2. Low forcing with high policy margin: quiet consensus
        if not in_chk and forcing <= self.quiet_forcing_limit and not tac_cand and p_margin >= self.quiet_policy_margin:
            return 25, "single_invocation_quiet_consensus_25"

        # 3. Acute tactical or checkmate hunt
        if in_chk and forcing >= 4:
            return 400, "single_invocation_acute_king_hunt_400"

        # 4. Moderate position with controlled tension
        if not in_chk and forcing <= 4:
            return 100, "single_invocation_moderate_standard_100"

        # 5. Sharp tactics / captures / checks default to standard deep tier
        return 200, "single_invocation_sharp_tactics_200"

    def select_move(self, board: chess.Board) -> AdaptiveSearchResult:
        t0 = time.perf_counter()
        if self.clear_cache_per_root:
            self.evaluator.clear_cache()
        if self.profiler:
            self.profiler.reset()

        tree = IncrementalSearchTree(
            board=board,
            evaluator=self.evaluator,
            profiler=self.profiler,
        )

        legal_moves = list(board.legal_moves)
        if not legal_moves or board.is_game_over() or len(legal_moves) == 1:
            tree.initialize_root_and_ply1(initial_budget=0)
            res = tree.resolve_best_move()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            prof_metrics = self.profiler.finish() if self.profiler else SearchProfileMetrics(total_measured_latency_ms=lat_ms)
            return AdaptiveSearchResult(
                selected_move_uci=res.selected_move_uci,
                selected_move_san=res.selected_move_san,
                selected_score=res.selected_score,
                allocated_budget=0,
                total_nodes=res.total_nodes,
                nodes_evaluated=res.nodes_evaluated,
                quiescence_nodes=res.quiescence_nodes,
                latency_ms=lat_ms,
                stopping_reason=res.termination_reason,
                expansion_steps=0,
                completed_depth=res.completed_depth,
                is_incomplete=False,
                signals=AdaptiveSignals(
                    policy_top1_uci=res.selected_move_uci, policy_top1_prob=1.0, policy_top2_uci="", policy_top2_prob=0.0,
                    policy_margin_1_2=1.0, policy_entropy=0.0, root_value=0.0, root_challenge=0.0,
                    in_check=board.is_check(), num_legal_moves=len(legal_moves), num_captures=0, num_checks=0,
                    forcing_count=0, tactical_candidate_added=False, current_tier=0, best_search_uci=res.selected_move_uci,
                    runner_up_uci="", search_score_margin=1.0, rank_flip=False, quiescence_exhausted=False,
                    completed_depth=1,
                ),
                profile_metrics=prof_metrics.to_dict(),
            )

        # 1. Initialize root and extract signals
        tree.initialize_root_and_ply1(initial_budget=25)

        # 2. Allocate dynamic budget in single pass
        t_alloc = time.perf_counter()
        target_budget, alloc_reason = self.allocate_budget(board, tree.root_signals_dict)
        if self.profiler:
            self.profiler.record_controller_decision(time.perf_counter() - t_alloc)

        # 3. Execute search in single pass directly to target budget
        tree.expand_budget(new_budget=target_budget)

        total_lat_ms = (time.perf_counter() - t0) * 1000.0
        final_res = tree.resolve_best_move()
        prof_metrics = self.profiler.finish() if self.profiler else SearchProfileMetrics(total_measured_latency_ms=total_lat_ms)

        signals = AdaptiveSignals(
            **tree.root_signals_dict,
            current_tier=target_budget,
            best_search_uci=final_res.selected_move_uci,
            runner_up_uci="",
            search_score_margin=0.10,
            rank_flip=(final_res.selected_move_uci != tree.root_signals_dict.get("policy_top1_uci", "")),
            quiescence_exhausted=(final_res.termination_reason == "budget_exhausted"),
            completed_depth=final_res.completed_depth,
        )

        return AdaptiveSearchResult(
            selected_move_uci=final_res.selected_move_uci,
            selected_move_san=final_res.selected_move_san,
            selected_score=final_res.selected_score,
            allocated_budget=target_budget,
            total_nodes=final_res.total_nodes,
            nodes_evaluated=final_res.nodes_evaluated,
            quiescence_nodes=final_res.quiescence_nodes,
            latency_ms=total_lat_ms,
            stopping_reason=alloc_reason,
            expansion_steps=0,
            completed_depth=final_res.completed_depth,
            is_incomplete=final_res.is_incomplete,
            signals=signals,
            profile_metrics=prof_metrics.to_dict(),
        )


class StagedRestartAdaptiveSearch:
    """Config D: Reference Baseline with Staged Restarts, explicitly tracking repeated work."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        controller: BaseAdaptiveController,
        clear_cache_per_root: bool = True,
        profiler: Optional[SearchProfiler] = None,
    ):
        self.evaluator = evaluator
        self.controller = controller
        self.clear_cache_per_root = clear_cache_per_root
        self.profiler = profiler

    def select_move(self, board: chess.Board) -> AdaptiveSearchResult:
        t0 = time.perf_counter()
        if self.clear_cache_per_root:
            self.evaluator.clear_cache()
        if self.profiler:
            self.profiler.reset()

        legal_moves = list(board.legal_moves)
        if not legal_moves or board.is_game_over():
            return AdaptiveSearchResult(
                selected_move_uci="", selected_move_san="", selected_score=0.0, allocated_budget=0,
                total_nodes=0, nodes_evaluated=0, quiescence_nodes=0, latency_ms=(time.perf_counter() - t0) * 1000.0,
                stopping_reason="game_over", expansion_steps=0, completed_depth=0, is_incomplete=False,
                signals=AdaptiveSignals(
                    policy_top1_uci="", policy_top1_prob=0.0, policy_top2_uci="", policy_top2_prob=0.0,
                    policy_margin_1_2=0.0, policy_entropy=0.0, root_value=0.0, root_challenge=0.0,
                    in_check=board.is_check(), num_legal_moves=0, num_captures=0, num_checks=0,
                    forcing_count=0, tactical_candidate_added=False, current_tier=0, best_search_uci="",
                    runner_up_uci="", search_score_margin=0.0, rank_flip=False, quiescence_exhausted=False,
                    completed_depth=0,
                ),
            )

        if len(legal_moves) == 1:
            m = legal_moves[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return AdaptiveSearchResult(
                selected_move_uci=m.uci(), selected_move_san=board.san(m), selected_score=0.0, allocated_budget=0,
                total_nodes=0, nodes_evaluated=0, quiescence_nodes=0, latency_ms=lat_ms,
                stopping_reason="forced_move", expansion_steps=0, completed_depth=1, is_incomplete=False,
                signals=AdaptiveSignals(
                    policy_top1_uci=m.uci(), policy_top1_prob=1.0, policy_top2_uci="", policy_top2_prob=0.0,
                    policy_margin_1_2=1.0, policy_entropy=0.0, root_value=0.0, root_challenge=0.0,
                    in_check=board.is_check(), num_legal_moves=1, num_captures=1 if board.is_capture(m) else 0,
                    num_checks=1 if board.gives_check(m) else 0, forcing_count=1 if board.is_capture(m) or board.gives_check(m) else 0,
                    tactical_candidate_added=False, current_tier=0, best_search_uci=m.uci(),
                    runner_up_uci="", search_score_margin=1.0, rank_flip=False, quiescence_exhausted=False,
                    completed_depth=1,
                ),
            )

        root_eval = self.evaluator.evaluate(board)
        forcing_candidates = [m for m in legal_moves if board.is_capture(m) or board.gives_check(m)]
        top3_policy = [m for m, _ in root_eval.top_moves[:3]]
        tac_injected = any(m not in top3_policy for m in forcing_candidates)
        root_sig_dict = extract_root_signals(board, root_eval, tactical_candidate_added=tac_injected)

        current_tier = BUDGET_TIERS[0]
        expansion_steps = 0
        last_result: Optional[ScalingSearchResult] = None
        last_decision: Optional[ControllerDecision] = None
        cumulative_traversed_nodes = 0

        while True:
            # Staged Restart: build fresh ScalingTacticalSearch each time
            from mosaic.search.scaling_search import ScalingTacticalSearch
            q_depth = 6 if current_tier >= 200 else 4
            engine = ScalingTacticalSearch(
                evaluator=self.evaluator,
                node_budget=current_tier,
                max_q_nodes=current_tier,
                max_q_depth=q_depth,
            )
            last_result = engine.select_move(board)
            cumulative_traversed_nodes += last_result.total_nodes

            decision = self.controller.evaluate_tier(
                board=board,
                current_tier=current_tier,
                search_result=last_result,
                root_signals=root_sig_dict,
            )
            last_decision = decision

            if decision.should_stop or decision.next_tier is None or decision.next_tier > BUDGET_TIERS[-1]:
                break

            # Record repeated work
            if self.profiler:
                self.profiler.record_repeated_work(
                    tree_nodes=last_result.nodes_evaluated,
                    q_nodes=last_result.quiescence_nodes,
                    pushes=last_result.nodes_evaluated,
                )

            current_tier = decision.next_tier
            expansion_steps += 1

        total_lat_ms = (time.perf_counter() - t0) * 1000.0
        prof_metrics = self.profiler.finish() if self.profiler else SearchProfileMetrics(total_measured_latency_ms=total_lat_ms)

        return AdaptiveSearchResult(
            selected_move_uci=last_result.selected_move_uci,
            selected_move_san=last_result.selected_move_san,
            selected_score=last_result.selected_score,
            allocated_budget=current_tier,
            total_nodes=last_result.total_nodes,  # nominal final tier
            nodes_evaluated=last_result.nodes_evaluated,
            quiescence_nodes=last_result.quiescence_nodes,
            latency_ms=total_lat_ms,
            stopping_reason=last_decision.stopping_reason,
            expansion_steps=expansion_steps,
            completed_depth=last_result.completed_depth,
            is_incomplete=last_result.is_incomplete,
            signals=last_decision.signals,
            profile_metrics=prof_metrics.to_dict(),
        )
