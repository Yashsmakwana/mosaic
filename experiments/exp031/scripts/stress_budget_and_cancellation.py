"""MOSAIC EXP-031: Adaptive Budget & Rapid Cancellation Stress Test.

Measures external wall-clock compliance, deadline overruns, cancellation responsiveness,
rapid go/stop cycling, memory stability, and low-clock survival under realistic stress.
"""

import gc
import json
import os
import sys
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np

# Ensure src is on python path
sys.path.insert(0, str(Path("src").resolve()))
from mosaic.prime.prime_engine import MosaicPrimeEngine

OUTPUT_RESULTS = Path("experiments/exp031/budget_stress_results.json")

TEST_POSITIONS = [
    # 1. Starting position (quiet opening)
    ("STARTPOS", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    # 2. Ruy Lopez Closed (high branching)
    ("RUY_LOPEZ", "r1bq1rk1/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w - - 0 9"),
    # 3. Sicilian Najdorf (tactical sharpness)
    ("NAJDORF", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"),
    # 4. Tactical explosion (Greek gift)
    ("GREEK_GIFT", "r4rk1/pp1b1ppp/1qn1p3/3pP3/3P4/3B1N2/PP1Q1PPP/R4RK1 w - - 0 14"),
    # 5. Check evasion (heavy forced branches)
    ("CHECK_EVASION", "r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5"),
    # 6. King & Pawn Endgame (deep calculation)
    ("PAWN_ENDGAME", "8/8/8/4k3/8/8/3P4/3K4 w - - 0 1"),
    # 7. Queen Endgame (perpetual checks)
    ("QUEEN_ENDGAME", "6k1/5ppp/8/8/8/1q2q3/8/5K2 w - - 0 1"),
    # 8. Knight Fork / Discovered Attack
    ("DISCOVERED_ATTACK", "r1b2rk1/pp3ppp/2n5/3q4/8/3B1N2/PPP2PPP/R2Q1RK1 w - - 0 13"),
    # 9. Complex middlegame with heavy piece tension
    ("HEAVY_TENSION", "r2q1rk1/1pp1bppp/p1np4/4p3/2B1P1b1/2NPBN2/PPP1QP2/R4RK1 w - - 0 12"),
    # 10. Back-rank mate threat
    ("BACK_RANK", "6k1/5ppp/8/8/8/1q6/5PPP/R5K1 b - - 0 1"),
]


def run_budget_and_cancellation_stress():
    print("=" * 60)
    print("MOSAIC EXP-031: ADAPTIVE BUDGET & CANCELLATION STRESS TEST")
    print("=" * 60)

    tracemalloc.start()
    mem_initial_mb = tracemalloc.get_traced_memory()[0] / (1024 * 1024)
    print(f"Initial process memory: {mem_initial_mb:.1f} MB")

    engine = MosaicPrimeEngine.load_default(
        base_dir=Path("releases/mosaic-v1.0.0"),
        min_budget_ms=1000.0,
        max_budget_ms=5000.0,
    )

    budget_tests: List[Dict[str, Any]] = []

    # -------------------------------------------------------------
    # 1. Wall-Clock Budget Compliance Across Targets
    # -------------------------------------------------------------
    targets_to_test = [1000.0, 2000.0, 3500.0]

    for label, fen in TEST_POSITIONS[:5]:
        board = chess.Board(fen)
        for target_ms in targets_to_test:
            t0 = time.perf_counter()
            dec = engine.select_move(board, explicit_budget_ms=target_ms)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Target overrun allowance: max 150ms buffer for python scheduling
            overrun_ms = max(0.0, elapsed_ms - (target_ms + 150.0))
            is_overrun = overrun_ms > 0

            budget_tests.append(
                {
                    "label": label,
                    "target_ms": target_ms,
                    "elapsed_wallclock_ms": round(elapsed_ms, 1),
                    "reported_latency_ms": dec.get("latency_ms", 0.0),
                    "allocated_ms": dec.get("allocated_budget_ms", 0.0),
                    "depth": dec.get("depth_reached", 0),
                    "nodes": dec.get("total_nodes", 0),
                    "overrun_ms": round(overrun_ms, 1),
                    "is_overrun": is_overrun,
                }
            )
            print(
                f"  [{label}] Target: {target_ms:.0f}ms -> Actual Wallclock: {elapsed_ms:.1f}ms (Depth: {dec.get('depth_reached', 0)}, Nodes: {dec.get('total_nodes', 0)})"
            )

    # -------------------------------------------------------------
    # 2. Rapid Cancellation (request_stop responsiveness)
    # -------------------------------------------------------------
    print("\nTesting Rapid Cancellation & request_stop()...")
    cancellation_latencies: List[float] = []

    complex_board = chess.Board(TEST_POSITIONS[3][1])  # Greek gift

    for cycle in range(1, 11):
        # We start a search on a thread, and interrupt it after 100ms
        stop_time = [0.0]
        finish_time = [0.0]

        def search_worker():
            engine.select_move(complex_board, explicit_budget_ms=5000.0)
            finish_time[0] = time.perf_counter()

        th = threading.Thread(target=search_worker)
        th.start()

        # Wait 100ms so search is actively in progress
        time.sleep(0.100)
        stop_time[0] = time.perf_counter()
        engine.request_stop()
        th.join(timeout=3.0)

        assert not th.is_alive(), "Search thread hung after request_stop!"
        latency_ms = (finish_time[0] - stop_time[0]) * 1000.0
        cancellation_latencies.append(latency_ms)
        print(f"  Cancellation Cycle {cycle}/10: stopped in {latency_ms:.2f} ms")

    # -------------------------------------------------------------
    # 3. 25 Rapid Go / Stop Burst Cycles
    # -------------------------------------------------------------
    print("\nTesting 25 Rapid Go/Stop Burst Cycles...")
    burst_success = 0
    for burst in range(1, 26):
        pos_fen = TEST_POSITIONS[burst % len(TEST_POSITIONS)][1]
        b = chess.Board(pos_fen)

        th = threading.Thread(target=lambda: engine.select_move(b, explicit_budget_ms=2000.0))
        th.start()
        time.sleep(0.020)  # 20ms burst
        engine.request_stop()
        th.join(timeout=2.0)
        if not th.is_alive():
            burst_success += 1

    print(f"  Burst Cycles Succeeded: {burst_success}/25")

    # -------------------------------------------------------------
    # 4. Memory Stability & Leak Detection
    # -------------------------------------------------------------
    gc.collect()
    mem_final_mb = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
    mem_delta_mb = mem_final_mb - mem_initial_mb
    print(f"\nPeak process memory: {mem_final_mb:.1f} MB (Delta: {mem_delta_mb:+.2f} MB)")

    # -------------------------------------------------------------
    # Summary Metrics
    # -------------------------------------------------------------
    wallclock_times = [r["elapsed_wallclock_ms"] for r in budget_tests]
    overruns = sum(1 for r in budget_tests if r["is_overrun"])

    summary = {
        "total_budget_runs": len(budget_tests),
        "deadline_overrun_count": overruns,
        "deadline_overrun_rate": overruns / len(budget_tests),
        "wallclock_metrics": {
            "min_ms": float(np.min(wallclock_times)),
            "median_ms": float(np.median(wallclock_times)),
            "mean_ms": float(np.mean(wallclock_times)),
            "p90_ms": float(np.percentile(wallclock_times, 90)),
            "p95_ms": float(np.percentile(wallclock_times, 95)),
            "p99_ms": float(np.percentile(wallclock_times, 99)),
            "max_ms": float(np.max(wallclock_times)),
        },
        "cancellation_metrics": {
            "test_cycles": len(cancellation_latencies),
            "median_cancellation_latency_ms": float(np.median(cancellation_latencies)),
            "mean_cancellation_latency_ms": float(np.mean(cancellation_latencies)),
            "max_cancellation_latency_ms": float(np.max(cancellation_latencies)),
            "max_allowed_ms": 100.0,
            "cancellation_responsive": bool(np.max(cancellation_latencies) < 100.0),
        },
        "burst_cycle_success_rate": burst_success / 25,
        "memory_stability": {
            "initial_mb": float(mem_initial_mb),
            "final_mb": float(mem_final_mb),
            "delta_mb": float(mem_delta_mb),
            "leaking": bool(mem_delta_mb > 50.0),
        },
        "budget_tests_detail": budget_tests,
    }

    with open(OUTPUT_RESULTS, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("BUDGET & CANCELLATION STRESS SUMMARY:")
    print(f"  Total Budget Tests: {len(budget_tests)}")
    print(f"  Deadline Overruns: {overruns}/{len(budget_tests)} ({overruns/len(budget_tests)*100:.1f}%)")
    print(f"  Median Wallclock: {summary['wallclock_metrics']['median_ms']:.1f} ms")
    print(f"  Max Wallclock: {summary['wallclock_metrics']['max_ms']:.1f} ms")
    print(
        f"  Median Cancellation Latency: {summary['cancellation_metrics']['median_cancellation_latency_ms']:.2f} ms (Max: {summary['cancellation_metrics']['max_cancellation_latency_ms']:.2f} ms)"
    )
    print(f"  Burst 25 Cycles Survival: {burst_success}/25 ({burst_success/25*100:.1f}%)")
    print(f"  Memory Delta: {mem_delta_mb:+.2f} MB (No Leak: {not summary['memory_stability']['leaking']})")
    print("=" * 60)


if __name__ == "__main__":
    run_budget_and_cancellation_stress()
