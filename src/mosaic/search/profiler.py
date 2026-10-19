"""Profiling and telemetry instrumentation for MOSAIC Experiment 022.

Accurately breaks down search wall-clock time into distinct operational components:
1. Neural forward evaluation (tensor encode + model forward pass)
2. Evaluation cache lookup (hash table probe)
3. Legal move generation (chess.Board.legal_moves, generate_legal_captures)
4. Board operations (board.push, board.pop, board.copy)
5. Candidate generation & sorting (policy slice, MVV-LVA move ordering)
6. Quiescence search mechanics (stand-pat evaluation, beta cutoffs, delta pruning)
7. Controller & decision logic (signal extraction, threshold evaluation, tier selection)
8. Repeated / redundant work tracking (repeated node traversals across tier restarts)
"""

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Dict, List, Optional


@dataclass
class SearchProfileMetrics:
    """Microsecond breakdown and operational counters for a single search."""

    # Time in milliseconds
    time_neural_forward_ms: float = 0.0
    time_eval_cache_lookup_ms: float = 0.0
    time_move_generation_ms: float = 0.0
    time_board_operations_ms: float = 0.0
    time_candidate_sorting_ms: float = 0.0
    time_quiescence_logic_ms: float = 0.0
    time_controller_decision_ms: float = 0.0
    time_search_overhead_ms: float = 0.0
    total_measured_latency_ms: float = 0.0

    # Operational event counters
    neural_forward_passes: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    legal_move_generations: int = 0
    board_pushes: int = 0
    board_pops: int = 0
    board_copies: int = 0
    candidate_sorts: int = 0
    quiescence_nodes_visited: int = 0

    # Redundant / repeated work tracking
    repeated_tree_nodes: int = 0
    repeated_quiescence_nodes: int = 0
    repeated_board_pushes: int = 0
    tier_restarts_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time_neural_forward_ms": round(self.time_neural_forward_ms, 3),
            "time_eval_cache_lookup_ms": round(self.time_eval_cache_lookup_ms, 3),
            "time_move_generation_ms": round(self.time_move_generation_ms, 3),
            "time_board_operations_ms": round(self.time_board_operations_ms, 3),
            "time_candidate_sorting_ms": round(self.time_candidate_sorting_ms, 3),
            "time_quiescence_logic_ms": round(self.time_quiescence_logic_ms, 3),
            "time_controller_decision_ms": round(self.time_controller_decision_ms, 3),
            "time_search_overhead_ms": round(self.time_search_overhead_ms, 3),
            "total_measured_latency_ms": round(self.total_measured_latency_ms, 3),
            "neural_forward_passes": self.neural_forward_passes,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "legal_move_generations": self.legal_move_generations,
            "board_pushes": self.board_pushes,
            "board_pops": self.board_pops,
            "board_copies": self.board_copies,
            "candidate_sorts": self.candidate_sorts,
            "quiescence_nodes_visited": self.quiescence_nodes_visited,
            "repeated_tree_nodes": self.repeated_tree_nodes,
            "repeated_quiescence_nodes": self.repeated_quiescence_nodes,
            "repeated_board_pushes": self.repeated_board_pushes,
            "tier_restarts_count": self.tier_restarts_count,
        }


class SearchProfiler:
    """Thread-local / context-local profiler measuring component execution costs."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.metrics = SearchProfileMetrics()
        self._start_time = time.perf_counter()

    def reset(self) -> None:
        self.metrics = SearchProfileMetrics()
        self._start_time = time.perf_counter()

    def record_neural_eval(self, duration_s: float, count: int = 1) -> None:
        if self.enabled:
            self.metrics.time_neural_forward_ms += duration_s * 1000.0
            self.metrics.neural_forward_passes += count

    def record_cache_hit(self, duration_s: float = 0.0) -> None:
        if self.enabled:
            self.metrics.time_eval_cache_lookup_ms += duration_s * 1000.0
            self.metrics.cache_hits += 1

    def record_cache_miss(self, duration_s: float = 0.0) -> None:
        if self.enabled:
            self.metrics.time_eval_cache_lookup_ms += duration_s * 1000.0
            self.metrics.cache_misses += 1

    def record_move_gen(self, duration_s: float) -> None:
        if self.enabled:
            self.metrics.time_move_generation_ms += duration_s * 1000.0
            self.metrics.legal_move_generations += 1

    def record_board_push(self, count: int = 1, duration_s: float = 0.0) -> None:
        if self.enabled:
            self.metrics.time_board_operations_ms += duration_s * 1000.0
            self.metrics.board_pushes += count

    def record_board_pop(self, count: int = 1, duration_s: float = 0.0) -> None:
        if self.enabled:
            self.metrics.time_board_operations_ms += duration_s * 1000.0
            self.metrics.board_pops += count

    def record_board_copy(self, count: int = 1, duration_s: float = 0.0) -> None:
        if self.enabled:
            self.metrics.time_board_operations_ms += duration_s * 1000.0
            self.metrics.board_copies += count

    def record_candidate_sort(self, duration_s: float) -> None:
        if self.enabled:
            self.metrics.time_candidate_sorting_ms += duration_s * 1000.0
            self.metrics.candidate_sorts += 1

    def record_quiescence(self, duration_s: float, nodes: int) -> None:
        if self.enabled:
            self.metrics.time_quiescence_logic_ms += duration_s * 1000.0
            self.metrics.quiescence_nodes_visited += nodes

    def record_controller_decision(self, duration_s: float) -> None:
        if self.enabled:
            self.metrics.time_controller_decision_ms += duration_s * 1000.0

    def record_repeated_work(self, tree_nodes: int = 0, q_nodes: int = 0, pushes: int = 0) -> None:
        if self.enabled:
            self.metrics.repeated_tree_nodes += tree_nodes
            self.metrics.repeated_quiescence_nodes += q_nodes
            self.metrics.repeated_board_pushes += pushes
            self.metrics.tier_restarts_count += 1

    def finish(self) -> SearchProfileMetrics:
        if self.enabled:
            total_elapsed = (time.perf_counter() - self._start_time) * 1000.0
            self.metrics.total_measured_latency_ms = total_elapsed
            accounted = (
                self.metrics.time_neural_forward_ms
                + self.metrics.time_eval_cache_lookup_ms
                + self.metrics.time_move_generation_ms
                + self.metrics.time_board_operations_ms
                + self.metrics.time_candidate_sorting_ms
                + self.metrics.time_quiescence_logic_ms
                + self.metrics.time_controller_decision_ms
            )
            self.metrics.time_search_overhead_ms = max(0.0, total_elapsed - accounted)
        return self.metrics
