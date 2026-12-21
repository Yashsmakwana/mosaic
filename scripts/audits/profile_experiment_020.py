"""Comprehensive execution profiler for MOSAIC Experiment 020:
Measures exact nanosecond CPU breakdown of neural and search hot paths.

Instruments and quantifies:
1. Neural forward pass & board encoding (PyTorch CPU).
2. Board copy operations vs push/pop.
3. Legal move generation (python-chess legal_moves).
4. Move ordering and scoring (mvv_lva_score, gives_check).
5. Quiescence search recursion and stand-pat evaluation.
6. Transposition table (Zobrist hash calculation, dict probe, store).
7. Check extensions logic.
8. Material balance calculation (tanh, bitboard lookups).
"""

from collections import defaultdict
import cProfile
import json
from pathlib import Path
import pstats
import sys
import time
from typing import Any, Dict, List, Tuple

import chess
import chess.polyglot
import numpy as np
import torch

# Ensure root mosaic package is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.quiescence import (
    QuiescenceSearch,
    compute_material_balance_normalized,
    mvv_lva_score,
)
from mosaic.search.tactical_search import TacticalBoundedSearch
from mosaic.search.transposition_table import BoundType, TranspositionTable


class InstrumentedQuiescenceSearch(QuiescenceSearch):
    """Subclass of QuiescenceSearch with fine-grained performance counters."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_timers()

    def reset_timers(self):
        self.time_legal_moves_ns = 0
        self.time_gives_check_ns = 0
        self.time_move_ordering_ns = 0
        self.time_push_pop_ns = 0
        self.time_material_eval_ns = 0
        self.time_tt_ops_ns = 0
        self.calls_legal_moves = 0
        self.calls_gives_check = 0
        self.calls_push_pop = 0

    def _qsearch(
        self,
        board: chess.Board,
        alpha: float,
        beta: float,
        ply: int,
        check_ply: int,
        check_ext_count: int,
        base_leaf_eval: float = None,
        best_move_holder: list = None,
    ) -> float:
        self.nodes_evaluated += 1
        self.max_depth_reached = max(self.max_depth_reached, ply)
        original_alpha = alpha

        # 1. Termination: Game Over
        if board.is_checkmate():
            return -1.0
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves()
        ):
            return 0.0

        if self.nodes_evaluated >= self.max_q_nodes:
            t0 = time.perf_counter_ns()
            val = compute_material_balance_normalized(board)
            self.time_material_eval_ns += time.perf_counter_ns() - t0
            return val

        in_check = board.is_check()

        effective_max_depth = self.max_q_depth
        if in_check and self.enable_check_extensions and check_ext_count < self.max_check_extension_plies:
            effective_max_depth = self.max_q_depth + (self.max_check_extension_plies - check_ext_count)
            self.check_extensions_used += 1

        # 3. TT Probe
        tt_move = None
        remaining_depth = max(0, effective_max_depth - ply)
        if self.tt is not None:
            t0 = time.perf_counter_ns()
            self.tt_probes += 1
            score_cached, move_cached, can_cutoff = self.tt.probe(
                board,
                depth=remaining_depth,
                alpha=alpha,
                beta=beta,
                is_quiescence=True,
            )
            self.time_tt_ops_ns += time.perf_counter_ns() - t0
            if score_cached is not None:
                self.tt_hits += 1
                tt_move = move_cached
                if can_cutoff:
                    self.tt_usable_hits += 1
                    self.cutoffs += 1
                    self.tt_cutoffs += 1
                    self.evaluations_avoided += 1
                    if ply == 0 and best_move_holder is not None and tt_move:
                        best_move_holder[0] = chess.Move.from_uci(tt_move)
                    return score_cached

        # 4. Stand-pat
        if not in_check:
            if ply == 0 and base_leaf_eval is not None:
                stand_pat = base_leaf_eval
            else:
                t0 = time.perf_counter_ns()
                stand_pat = compute_material_balance_normalized(board)
                self.time_material_eval_ns += time.perf_counter_ns() - t0

            if stand_pat >= beta:
                self.cutoffs += 1
                if self.tt is not None:
                    t0 = time.perf_counter_ns()
                    self.tt.store(
                        board,
                        depth=remaining_depth,
                        score=beta,
                        bound=BoundType.LOWERBOUND,
                        best_move_uci=None,
                        is_quiescence=True,
                    )
                    self.time_tt_ops_ns += time.perf_counter_ns() - t0
                return beta

            if stand_pat > alpha:
                alpha = stand_pat

        # 6. Move generation
        t0 = time.perf_counter_ns()
        self.calls_legal_moves += 1
        if in_check:
            candidate_moves = list(board.legal_moves)
            self.time_legal_moves_ns += time.perf_counter_ns() - t0
        else:
            candidate_moves = [m for m in board.legal_moves if board.is_capture(m)]
            self.time_legal_moves_ns += time.perf_counter_ns() - t0
            if self.include_checks and check_ply < self.max_check_depth:
                t0_chk = time.perf_counter_ns()
                self.calls_legal_moves += 1
                checks = [m for m in board.legal_moves if not board.is_capture(m) and board.gives_check(m)]
                self.calls_gives_check += len(checks)
                candidate_moves.extend(checks)
                self.time_gives_check_ns += time.perf_counter_ns() - t0_chk

        if not candidate_moves:
            return alpha

        # 7. Move ordering
        t0_order = time.perf_counter_ns()
        def move_priority(m: chess.Move) -> int:
            if tt_move and m.uci() == tt_move:
                return 10000
            if board.is_capture(m) or m.promotion:
                return mvv_lva_score(board, m)
            if board.gives_check(m):
                return 1500
            return 0

        candidate_moves.sort(key=move_priority, reverse=True)
        self.time_move_ordering_ns += time.perf_counter_ns() - t0_order

        if len(candidate_moves) > self.branch_limit:
            candidate_moves = candidate_moves[: self.branch_limit]

        # 8. Loop
        best_score = alpha
        best_move_found = None

        for m in candidate_moves:
            t0_gc = time.perf_counter_ns()
            is_chk = board.gives_check(m)
            self.time_gives_check_ns += time.perf_counter_ns() - t0_gc

            t0_pp = time.perf_counter_ns()
            self.calls_push_pop += 1
            board.push(m)
            self.time_push_pop_ns += time.perf_counter_ns() - t0_pp

            child_score = -self._qsearch(
                board=board,
                alpha=-beta,
                beta=-alpha,
                ply=ply + 1,
                check_ply=check_ply + 1 if is_chk else check_ply,
                check_ext_count=check_ext_count + 1 if in_check else check_ext_count,
                base_leaf_eval=None,
                best_move_holder=None,
            )

            t0_pp = time.perf_counter_ns()
            board.pop()
            self.time_push_pop_ns += time.perf_counter_ns() - t0_pp

            if child_score > best_score:
                best_score = child_score
                best_move_found = m
                if ply == 0 and best_move_holder is not None:
                    best_move_holder[0] = m

            if child_score >= beta:
                self.cutoffs += 1
                if self.tt is not None:
                    t0 = time.perf_counter_ns()
                    self.tt.store(
                        board,
                        depth=remaining_depth,
                        score=beta,
                        bound=BoundType.LOWERBOUND,
                        best_move_uci=m.uci(),
                        is_quiescence=True,
                    )
                    self.time_tt_ops_ns += time.perf_counter_ns() - t0
                return beta

            if child_score > alpha:
                alpha = child_score

        if self.tt is not None:
            t0 = time.perf_counter_ns()
            bound = BoundType.EXACT if best_score > original_alpha else BoundType.UPPERBOUND
            self.tt.store(
                board,
                depth=remaining_depth,
                score=best_score,
                bound=bound,
                best_move_uci=best_move_found.uci() if best_move_found else None,
                is_quiescence=True,
            )
            self.time_tt_ops_ns += time.perf_counter_ns() - t0

        return best_score


class InstrumentedTacticalSearch(TacticalBoundedSearch):
    """Subclass of TacticalBoundedSearch measuring exact component breakdowns."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.enable_quiescence:
            self.qsearch = InstrumentedQuiescenceSearch(
                max_q_depth=kwargs.get("max_q_depth", 4),
                max_q_nodes=kwargs.get("max_q_nodes", 20),
                include_checks=kwargs.get("qsearch_include_checks", True),
                transposition_table=self.tt,
                enable_check_extensions=self.enable_check_extensions,
                max_check_extension_plies=self.max_check_extension_plies,
            )

    def profile_select_move(self, board: chess.Board) -> Dict[str, Any]:
        """Runs search and returns complete time profiling breakdown."""
        t_total_0 = time.perf_counter_ns()

        time_neural_root_ns = 0
        time_neural_ply1_ns = 0
        time_neural_ply2_ns = 0
        time_board_copy_ns = 0
        time_root_candidates_ns = 0

        if self.qsearch:
            self.qsearch.reset_timers()

        if self.tt is not None:
            if self.clear_tt_per_root:
                self.tt.clear()
            else:
                self.tt.advance_generation()

        # Root eval
        t0 = time.perf_counter_ns()
        root_eval = self.evaluator.evaluate(board)
        time_neural_root_ns = time.perf_counter_ns() - t0

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            return {"total_ms": (time.perf_counter_ns() - t_total_0) / 1e6}

        # Root candidates
        t0 = time.perf_counter_ns()
        root_candidates = [m for m, _ in root_eval.top_moves[: self.beam_width]]
        if self.expand_tactical_candidates:
            forcing_moves = [
                m for m in legal_moves
                if (board.is_capture(m) or board.gives_check(m)) and m not in root_candidates
            ]
            forcing_moves.sort(
                key=lambda m: mvv_lva_score(board, m) if board.is_capture(m) else 1000,
                reverse=True,
            )
            root_candidates.extend(forcing_moves[: self.max_tactical_candidates])
        time_root_candidates_ns = time.perf_counter_ns() - t0

        # Ply 1 expansions
        t0 = time.perf_counter_ns()
        ply1_boards = []
        ply1_moves = []
        for m in root_candidates:
            if m in board.legal_moves:
                b_child = board.copy(stack=False)
                b_child.push(m)
                ply1_boards.append(b_child)
                ply1_moves.append(m.uci())
        time_board_copy_ns += time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        ply1_evals = self.evaluator.evaluate_batch(ply1_boards)
        time_neural_ply1_ns = time.perf_counter_ns() - t0

        current_beam = []
        for b_child, m_uci, e_child in zip(ply1_boards, ply1_moves, ply1_evals):
            leaf_val = self.evaluate_leaf_tactical(b_child, e_child.value)
            root_score = -leaf_val
            current_beam.append((b_child, [m_uci], root_score))
        current_beam.sort(key=lambda item: item[2], reverse=True)
        current_beam = current_beam[: self.beam_width]

        # Ply 2 expansions
        next_boards = []
        next_histories = []
        if self.max_depth >= 2:
            for b_parent, history, _ in current_beam:
                if b_parent.is_game_over():
                    continue
                t0_p = time.perf_counter_ns()
                p_eval = self.evaluator.evaluate(b_parent)
                time_neural_ply2_ns += time.perf_counter_ns() - t0_p

                for child_m, _ in p_eval.top_moves[: self.branch_k]:
                    if child_m in b_parent.legal_moves:
                        t0_bc = time.perf_counter_ns()
                        b_next = b_parent.copy(stack=False)
                        b_next.push(child_m)
                        time_board_copy_ns += time.perf_counter_ns() - t0_bc
                        next_boards.append(b_next)
                        next_histories.append(history + [child_m.uci()])
                    if len(next_boards) >= self.max_nodes:
                        break

            if next_boards:
                t0_batch = time.perf_counter_ns()
                batch_evals = self.evaluator.evaluate_batch(next_boards)
                time_neural_ply2_ns += time.perf_counter_ns() - t0_batch

                expanded_candidates = []
                t_qsearch_total_ns = 0
                for b_leaf, hist, leaf_eval in zip(next_boards, next_histories, batch_evals):
                    base_val = self.evaluate_leaf_tactical(b_leaf, leaf_eval.value)
                    if self.enable_quiescence and (b_leaf.is_check() or any(b_leaf.is_capture(m) for m in b_leaf.legal_moves)):
                        t_q0 = time.perf_counter_ns()
                        q_res = self.qsearch.search(b_leaf, alpha=-1.0, beta=1.0, base_leaf_eval=base_val)
                        t_qsearch_total_ns += time.perf_counter_ns() - t_q0
                        leaf_score = q_res.score
                    else:
                        leaf_score = base_val
                    expanded_candidates.append((b_leaf, hist, leaf_score))

                if expanded_candidates:
                    expanded_candidates.sort(key=lambda item: item[2], reverse=True)
                    current_beam = expanded_candidates[: self.beam_width]

        total_time_ns = time.perf_counter_ns() - t_total_0
        time_neural_total_ns = time_neural_root_ns + time_neural_ply1_ns + time_neural_ply2_ns

        q_legal_moves_ns = self.qsearch.time_legal_moves_ns if self.qsearch else 0
        q_gives_check_ns = self.qsearch.time_gives_check_ns if self.qsearch else 0
        q_move_ordering_ns = self.qsearch.time_move_ordering_ns if self.qsearch else 0
        q_push_pop_ns = self.qsearch.time_push_pop_ns if self.qsearch else 0
        q_material_eval_ns = self.qsearch.time_material_eval_ns if self.qsearch else 0
        q_tt_ops_ns = self.qsearch.time_tt_ops_ns if self.qsearch else 0

        return {
            "total_ms": total_time_ns / 1e6,
            "neural_total_ms": time_neural_total_ns / 1e6,
            "neural_root_ms": time_neural_root_ns / 1e6,
            "neural_ply1_ms": time_neural_ply1_ns / 1e6,
            "neural_ply2_ms": time_neural_ply2_ns / 1e6,
            "board_copy_ms": time_board_copy_ns / 1e6,
            "root_candidates_ms": time_root_candidates_ns / 1e6,
            "qsearch_total_ms": t_qsearch_total_ns / 1e6 if self.enable_quiescence else 0.0,
            "q_legal_moves_ms": q_legal_moves_ns / 1e6,
            "q_gives_check_ms": q_gives_check_ns / 1e6,
            "q_move_ordering_ms": q_move_ordering_ns / 1e6,
            "q_push_pop_ms": q_push_pop_ns / 1e6,
            "q_material_eval_ms": q_material_eval_ns / 1e6,
            "q_tt_ops_ms": q_tt_ops_ns / 1e6,
            "quiescence_nodes": self.qsearch.nodes_evaluated if self.qsearch else 0,
            "q_calls_legal_moves": self.qsearch.calls_legal_moves if self.qsearch else 0,
            "q_calls_push_pop": self.qsearch.calls_push_pop if self.qsearch else 0,
        }


def run_profiling_benchmark():
    print("=" * 80)
    print("MOSAIC EXPERIMENT 020 HIGH-RESOLUTION SYSTEM PROFILING")
    print("=" * 80)

    val_ckpt = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    ind_bench_path = Path("data/processed/experiments/017_tactical_generalization/independent_benchmark_positions.jsonl")

    evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(
        checkpoint_path=val_ckpt,
        model_class=SoftMoEMosaicModel,
        device=torch.device("cpu"),
    )

    # 1. Profile Candidate Reference Configuration: cfg_distill_val_tt_off_ext_off
    search_ref = InstrumentedTacticalSearch(
        evaluator=evaluator,
        max_depth=2,
        beam_width=3,
        branch_k=2,
        max_nodes=30,
        enable_quiescence=True,
        qsearch_include_checks=True,
        max_q_depth=4,
        max_q_nodes=20,
        tactical_leaf_eval=True,
        tactical_eval_weight=0.5,
        expand_tactical_candidates=True,
        max_tactical_candidates=3,
        transposition_table=None,
        clear_tt_per_root=True,
        enable_check_extensions=False,
    )

    # 2. Profile TT-Enabled Configuration to isolate Zobrist overhead: cfg_distill_val_tt_on_ext_off
    tt = TranspositionTable(max_entries=262144)
    search_tt = InstrumentedTacticalSearch(
        evaluator=evaluator,
        max_depth=2,
        beam_width=3,
        branch_k=2,
        max_nodes=30,
        enable_quiescence=True,
        qsearch_include_checks=True,
        max_q_depth=4,
        max_q_nodes=20,
        tactical_leaf_eval=True,
        tactical_eval_weight=0.5,
        expand_tactical_candidates=True,
        max_tactical_candidates=3,
        transposition_table=tt,
        clear_tt_per_root=True,
        enable_check_extensions=False,
    )

    # Load 50 representative independent benchmark positions
    positions = []
    with open(ind_bench_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 50:
                break
            if line.strip():
                positions.append(json.loads(line)["fen"])

    print(f"Loaded {len(positions)} positions for detailed profiling.\n")

    # Warm-up (5 positions)
    print("Warming up JIT and cache...")
    for fen in positions[:5]:
        b = chess.Board(fen)
        search_ref.profile_select_move(b)
    print("Warm-up complete.\n")

    # Profile Reference Config
    print("Profiling Candidate Reference: Distilled Value Model (TT OFF, Ext OFF)...")
    ref_timings = defaultdict(list)
    for fen in positions:
        b = chess.Board(fen)
        t = search_ref.profile_select_move(b)
        for k, v in t.items():
            ref_timings[k].append(v)

    # Profile TT Config
    print("Profiling TT-Enabled Config: Distilled Value Model (TT ON, Ext OFF)...")
    tt_timings = defaultdict(list)
    for fen in positions:
        b = chess.Board(fen)
        t = search_tt.profile_select_move(b)
        for k, v in t.items():
            tt_timings[k].append(v)

    def print_breakdown_table(title: str, timings: Dict[str, List[float]]):
        tot_ms = np.mean(timings["total_ms"])
        print("\n" + "-" * 75)
        print(f"PROFILING BREAKDOWN: {title}")
        print(f"Mean Total Latency: {tot_ms:.2f} ms | Median: {np.median(timings['total_ms']):.2f} ms | P90: {np.percentile(timings['total_ms'], 90):.2f} ms")
        print("-" * 75)
        print(f"{'Component Subsystem':<32} | {'Mean (ms)':<10} | {'Pct of Total':<12} | {'Calls / Pos':<12}")
        print("-" * 75)

        components = [
            ("Neural Inference (All passes)", "neural_total_ms", None),
            ("  - Neural Root Leaf Eval", "neural_root_ms", 1),
            ("  - Neural Ply 1 Batch", "neural_ply1_ms", 1),
            ("  - Neural Ply 2 Expansions", "neural_ply2_ms", 3),
            ("Quiescence Search Total", "qsearch_total_ms", None),
            ("  - Legal Move Generation", "q_legal_moves_ms", "q_calls_legal_moves"),
            ("  - gives_check() Queries", "q_gives_check_ms", None),
            ("  - Move Ordering & MVV-LVA", "q_move_ordering_ms", None),
            ("  - Board push() / pop()", "q_push_pop_ms", "q_calls_push_pop"),
            ("  - Material Balance Eval", "q_material_eval_ms", "quiescence_nodes"),
            ("  - Transposition Table Ops", "q_tt_ops_ms", None),
            ("Board copy(stack=False) in Main", "board_copy_ms", None),
            ("Root Candidate Gen & Sort", "root_candidates_ms", None),
        ]

        for label, key, call_key in components:
            if key in timings and len(timings[key]) > 0:
                m_val = float(np.mean(timings[key]))
                pct = (m_val / max(0.001, tot_ms)) * 100.0
                if call_key is not None:
                    if isinstance(call_key, str) and call_key in timings:
                        calls_str = f"{np.mean(timings[call_key]):.1f}"
                    else:
                        calls_str = str(call_key)
                else:
                    calls_str = "—"
                print(f"{label:<32} | {m_val:>8.2f} ms | {pct:>10.1f}% | {calls_str:>12}")
        print("-" * 75)

    print_breakdown_table("Reference Config (TT OFF, Ext OFF)", ref_timings)
    print_breakdown_table("TT-Enabled Config (TT ON, Ext OFF)", tt_timings)

    # Compute exact profiling delta between TT and Reference
    delta_tt_ms = np.mean(tt_timings["total_ms"]) - np.mean(ref_timings["total_ms"])
    delta_tt_ops_ms = np.mean(tt_timings["q_tt_ops_ms"]) - np.mean(ref_timings["q_tt_ops_ms"])
    print(f"\nEXACT TRANSPOSITION TABLE OVERHEAD MEASURED:")
    print(f"  Total Latency Delta (TT ON - TT OFF): +{delta_tt_ms:.2f} ms")
    print(f"  Measured TT Operations Time (Zobrist + Dict): +{delta_tt_ops_ms:.2f} ms")
    print(f"  TT Operations account for {delta_tt_ops_ms / max(0.001, delta_tt_ms) * 100.0:.1f}% of the slowdown!")

    # Standard cProfile on 1 position
    print("\n" + "=" * 80)
    print("TOP 20 PYTHON CALLS VIA cProfile (Cumulative Time):")
    print("=" * 80)
    profiler = cProfile.Profile()
    profiler.enable()
    for fen in positions[:20]:
        b = chess.Board(fen)
        search_ref.select_move(b)
    profiler.disable()
    ps = pstats.Stats(profiler).sort_stats("cumulative")
    ps.print_stats(20)


if __name__ == "__main__":
    run_profiling_benchmark()
