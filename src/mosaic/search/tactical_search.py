"""Tactical bounded tree search combining neural guidance, tactical candidate expansion,
tactical leaf evaluation, quiescence search, transposition tables, and check extensions.

Implements all Phase 2 and Phase 3 search improvements for Experiment 018:
1. Baseline Bounded Search (no quiescence).
2. Bounded Search with Quiescence on Captures Only.
3. Bounded Search with Quiescence on Checks & Captures.
4. Bounded Search with Tactical-Aware Leaf Evaluation (no quiescence).
5. Bounded Search combining Tactical-Aware Evaluation + Quiescence.
6. [Experiment 018] In-memory Transposition Table (Zobrist memoization).
7. [Experiment 018] Selective Check Extensions (+2 plies on unresolved checking sequences).
"""

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import chess

from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator, LeafEvaluation
from mosaic.search.quiescence import (
    QuiescenceSearch,
    compute_material_balance_centipawns,
    compute_material_balance_normalized,
    mvv_lva_score,
)
from mosaic.search.transposition_table import BoundType, TranspositionTable
from mosaic.search.tree_search import BoundedTreeSearchResult
from mosaic.utils.logging import get_logger

logger = get_logger("search.tactical_search")


@dataclass
class TacticalSearchResult:
    """Detailed summary of tactical search evaluation."""

    selected_move_uci: str
    selected_move_san: str
    selected_score: float
    depth_reached: int
    nodes_evaluated: int
    quiescence_nodes: int
    total_nodes: int = 0
    neural_forward_passes: int = 0
    extensions_triggered: bool = False
    principal_variation: List[str] = field(default_factory=list)
    root_value: float = 0.0
    root_challenge: float = 0.0
    latency_ms: float = 0.0
    tactical_candidate_added: bool = False
    tt_probes: int = 0
    tt_hits: int = 0
    tt_usable_hits: int = 0
    tt_cutoffs: int = 0
    tt_exact_hits: int = 0
    tt_lowerbound_cutoffs: int = 0
    tt_upperbound_cutoffs: int = 0
    evaluations_avoided: int = 0
    check_extensions_used: int = 0
    root_candidates: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_move_uci": self.selected_move_uci,
            "selected_move_san": self.selected_move_san,
            "selected_score": round(self.selected_score, 4),
            "depth_reached": self.depth_reached,
            "nodes_evaluated": self.nodes_evaluated,
            "quiescence_nodes": self.quiescence_nodes,
            "total_nodes": self.total_nodes if self.total_nodes > 0 else (self.nodes_evaluated + self.quiescence_nodes),
            "neural_forward_passes": self.neural_forward_passes if self.neural_forward_passes > 0 else self.nodes_evaluated,
            "extensions_triggered": self.extensions_triggered,
            "principal_variation": self.principal_variation,
            "root_value": round(self.root_value, 4),
            "root_challenge": round(self.root_challenge, 4),
            "latency_ms": round(self.latency_ms, 3),
            "tactical_candidate_added": self.tactical_candidate_added,
            "root_candidates": self.root_candidates,
            "tt_probes": self.tt_probes,
            "tt_hits": self.tt_hits,
            "tt_usable_hits": self.tt_usable_hits,
            "tt_cutoffs": self.tt_cutoffs,
            "tt_exact_hits": self.tt_exact_hits,
            "tt_lowerbound_cutoffs": self.tt_lowerbound_cutoffs,
            "tt_upperbound_cutoffs": self.tt_upperbound_cutoffs,
            "evaluations_avoided": self.evaluations_avoided,
            "check_extensions_used": self.check_extensions_used,
        }


class TacticalBoundedSearch:
    """Tactical-aware bounded tree search engine with Transposition Table and Check Extensions."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        max_depth: int = 2,
        beam_width: int = 3,
        branch_k: int = 2,
        max_nodes: int = 30,
        enable_quiescence: bool = False,
        qsearch_include_checks: bool = False,
        max_q_depth: int = 4,
        max_q_nodes: int = 20,
        tactical_leaf_eval: bool = False,
        tactical_eval_weight: float = 0.5,
        expand_tactical_candidates: bool = False,
        max_tactical_candidates: int = 3,
        transposition_table: Optional[TranspositionTable] = None,
        clear_tt_per_root: bool = True,
        enable_check_extensions: bool = False,
        max_check_extension_plies: int = 2,
        candidate_generator: Optional[Any] = None,
    ):
        """Initializes tactical bounded search."""
        self.evaluator = evaluator
        self.max_depth = max_depth
        self.beam_width = beam_width
        self.branch_k = branch_k
        self.max_nodes = max_nodes
        self.enable_quiescence = enable_quiescence
        self.qsearch_include_checks = qsearch_include_checks
        self.tactical_leaf_eval = tactical_leaf_eval
        self.tactical_eval_weight = tactical_eval_weight
        self.expand_tactical_candidates = expand_tactical_candidates
        self.max_tactical_candidates = max_tactical_candidates
        self.tt = transposition_table
        self.clear_tt_per_root = clear_tt_per_root
        self.enable_check_extensions = enable_check_extensions
        self.max_check_extension_plies = max_check_extension_plies
        self.candidate_generator = candidate_generator

        if self.enable_quiescence:
            self.qsearch = QuiescenceSearch(
                max_q_depth=max_q_depth,
                max_q_nodes=max_q_nodes,
                include_checks=qsearch_include_checks,
                transposition_table=self.tt,
                enable_check_extensions=enable_check_extensions,
                max_check_extension_plies=max_check_extension_plies,
            )
        else:
            self.qsearch = None

    def evaluate_leaf_tactical(self, board: chess.Board, neural_val: float) -> float:
        """Evaluates a leaf node using neural value and/or tactical material estimation."""
        if board.is_checkmate():
            return -1.0
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves()
        ):
            return 0.0

        if not self.tactical_leaf_eval:
            return neural_val

        mat_norm = compute_material_balance_normalized(board)
        w = self.tactical_eval_weight
        return (1.0 - w) * neural_val + w * mat_norm

    def select_move(
        self,
        board: chess.Board,
        reference_best_uci: Optional[str] = None,
        fixed_candidates: Optional[List[str]] = None,
    ) -> TacticalSearchResult:
        """Executes bounded tactical search and selects best move."""
        t0 = time.perf_counter()
        nodes_evaluated = 0
        quiescence_nodes = 0
        extensions_triggered = False
        tactical_candidate_added = False
        check_ext_used = 0

        start_probes = 0
        start_hits = 0
        start_usable = 0
        start_cutoffs = 0
        start_exact = 0
        start_lb = 0
        start_ub = 0
        start_avoided = 0

        if self.tt is not None:
            if self.clear_tt_per_root:
                self.tt.clear()
            else:
                self.tt.advance_generation()
                start_probes = self.tt.stats.probes
                start_hits = self.tt.stats.hits
                start_usable = self.tt.stats.usable_hits
                start_cutoffs = self.tt.stats.cutoff_hits
                start_exact = self.tt.stats.exact_hits
                start_lb = self.tt.stats.lowerbound_cutoffs
                start_ub = self.tt.stats.upperbound_cutoffs
                start_avoided = self.tt.stats.avoided_evaluations

        if board.is_game_over():
            return TacticalSearchResult(
                selected_move_uci="",
                selected_move_san="",
                selected_score=0.0,
                depth_reached=0,
                nodes_evaluated=0,
                quiescence_nodes=0,
                total_nodes=0,
                neural_forward_passes=0,
                extensions_triggered=False,
                principal_variation=[],
                root_value=0.0,
                root_challenge=0.0,
                latency_ms=0.0,
            )

        root_eval = self.evaluator.evaluate(board)
        nodes_evaluated += 1

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            m = legal_moves[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return TacticalSearchResult(
                selected_move_uci=m.uci(),
                selected_move_san=board.san(m),
                selected_score=root_eval.value,
                depth_reached=1,
                nodes_evaluated=nodes_evaluated,
                quiescence_nodes=0,
                total_nodes=nodes_evaluated,
                neural_forward_passes=nodes_evaluated,
                extensions_triggered=False,
                principal_variation=[m.uci()],
                root_value=root_eval.value,
                root_challenge=root_eval.challenge,
                latency_ms=lat_ms,
                root_candidates=[m.uci()],
            )

        # 1. Candidate Generation at Root
        if fixed_candidates is not None:
            root_candidates: List[chess.Move] = [
                chess.Move.from_uci(m) for m in fixed_candidates if chess.Move.from_uci(m) in board.legal_moves
            ]
            tactical_candidate_added = False
        elif self.candidate_generator is not None:
            cands = self.candidate_generator.generate_detailed(
                board, root_eval.top_moves, reference_best_uci=reference_best_uci
            )
            root_candidates: List[chess.Move] = [c.move for c in cands]
            tactical_candidate_added = any(not c.is_policy for c in cands)
        else:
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

        # 2. Ply 1 Expansions
        ply1_boards: List[chess.Board] = []
        ply1_moves: List[str] = []

        for m in root_candidates:
            if m in board.legal_moves:
                b_child = board.copy(stack=False)
                b_child.push(m)
                ply1_boards.append(b_child)
                ply1_moves.append(m.uci())

        # Neural evaluation for Ply 1
        ply1_evals = self.evaluator.evaluate_batch(ply1_boards)
        nodes_evaluated += len(ply1_boards)

        # Current beam items: (child_board, history, score_from_root_perspective)
        current_beam: List[Tuple[chess.Board, List[str], float]] = []
        for b_child, m_uci, e_child in zip(ply1_boards, ply1_moves, ply1_evals):
            leaf_val = self.evaluate_leaf_tactical(b_child, e_child.value)
            root_score = -leaf_val
            current_beam.append((b_child, [m_uci], root_score))

        current_beam.sort(key=lambda item: item[2], reverse=True)
        current_beam = current_beam[: self.beam_width]

        # 3. Ply 2 Expansions (Minimax Layer)
        if self.max_depth >= 2:
            next_boards: List[chess.Board] = []
            next_histories: List[List[str]] = []

            for b_parent, history, _ in current_beam:
                if b_parent.is_game_over():
                    continue

                p_eval = self.evaluator.evaluate(b_parent)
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

            if next_boards:
                batch_evals = self.evaluator.evaluate_batch(next_boards)
                nodes_evaluated += len(next_boards)

                expanded_candidates: List[Tuple[chess.Board, List[str], float]] = []

                for b_leaf, hist, leaf_eval in zip(next_boards, next_histories, batch_evals):
                    base_val = self.evaluate_leaf_tactical(b_leaf, leaf_eval.value)

                    # 4. Quiescence Search at Leaf (if enabled)
                    if self.enable_quiescence and (b_leaf.is_check() or any(b_leaf.generate_legal_captures())):
                        extensions_triggered = True
                        q_res = self.qsearch.search(b_leaf, alpha=-1.0, beta=1.0, base_leaf_eval=base_val)
                        quiescence_nodes += q_res.nodes_evaluated
                        check_ext_used += q_res.check_extensions_used
                        leaf_score = q_res.score
                    else:
                        leaf_score = base_val

                    expanded_candidates.append((b_leaf, hist, leaf_score))

                if expanded_candidates:
                    expanded_candidates.sort(key=lambda item: item[2], reverse=True)
                    current_beam = expanded_candidates[: self.beam_width]

        best_beam = current_beam[0]
        best_move_uci = best_beam[1][0]
        sel_move = chess.Move.from_uci(best_move_uci)
        sel_san = board.san(sel_move)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        if self.tt is not None:
            tt_probes = self.tt.stats.probes - start_probes
            tt_hits = self.tt.stats.hits - start_hits
            tt_usable_hits = self.tt.stats.usable_hits - start_usable
            tt_cutoffs = self.tt.stats.cutoff_hits - start_cutoffs
            tt_exact_hits = self.tt.stats.exact_hits - start_exact
            tt_lowerbound_cutoffs = self.tt.stats.lowerbound_cutoffs - start_lb
            tt_upperbound_cutoffs = self.tt.stats.upperbound_cutoffs - start_ub
            evaluations_avoided = self.tt.stats.avoided_evaluations - start_avoided
        else:
            tt_probes = 0
            tt_hits = 0
            tt_usable_hits = 0
            tt_cutoffs = 0
            tt_exact_hits = 0
            tt_lowerbound_cutoffs = 0
            tt_upperbound_cutoffs = 0
            evaluations_avoided = 0

        total_nodes = nodes_evaluated + quiescence_nodes
        neural_forward_passes = nodes_evaluated

        return TacticalSearchResult(
            selected_move_uci=best_move_uci,
            selected_move_san=sel_san,
            selected_score=best_beam[2],
            depth_reached=self.max_depth,
            nodes_evaluated=nodes_evaluated,
            quiescence_nodes=quiescence_nodes,
            total_nodes=total_nodes,
            neural_forward_passes=neural_forward_passes,
            extensions_triggered=extensions_triggered,
            principal_variation=best_beam[1],
            root_value=root_eval.value,
            root_challenge=root_eval.challenge,
            latency_ms=lat_ms,
            tactical_candidate_added=tactical_candidate_added,
            tt_probes=tt_probes,
            tt_hits=tt_hits,
            tt_usable_hits=tt_usable_hits,
            tt_cutoffs=tt_cutoffs,
            tt_exact_hits=tt_exact_hits,
            tt_lowerbound_cutoffs=tt_lowerbound_cutoffs,
            tt_upperbound_cutoffs=tt_upperbound_cutoffs,
            evaluations_avoided=evaluations_avoided,
            check_extensions_used=check_ext_used,
            root_candidates=[m.uci() for m in root_candidates],
        )
