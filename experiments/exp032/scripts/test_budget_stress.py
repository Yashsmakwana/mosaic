"""MOSAIC EXP-032: Budget and Deadline Verification Suite.

Tests:
1. 15 standard queries across 5 canonical positions and 3 target budgets (1000ms, 2000ms, 3500ms).
2. Verifies hard deadline enforcement (elimination of artificial busy-wait loops and unbounded quiescence).
3. Cancellation latency test: measures response latency to request_stop().
4. Outputs experiments/exp032/budget_stress_results.json.
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List

import chess

from mosaic.prime.adaptive_budget import PrimeBudgetController
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.prime_engine import MosaicPrimeEngine


def run_budget_stress_tests():
    print("=" * 60)
    print("MOSAIC EXP-032: BUDGET & DEADLINE VERIFICATION SUITE")
    print("=" * 60)

    evaluator = PrimeNeuralEvaluator.from_checkpoint("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")

    positions = [
        ("STARTPOS", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("RUY_LOPEZ", "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 1 3"),
        ("NAJDORF", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"),
        ("GREEK_GIFT", "r1bq1rk1/ppp2ppp/2n1pn2/3p4/2PP4/2N2NP1/PP2PPBP/R1BQ1RK1 b - - 0 7"),
        ("CHECK_EVASION", "rnb1kbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),
    ]

    target_budgets = [1000.0, 2000.0, 3500.0]
    results: List[Dict[str, Any]] = []

    overrun_count = 0
    total_runs = 0
    overrun_tolerance_ms = 150.0  # Max acceptable scheduler/GIL jitter

    for label, fen in positions:
        board = chess.Board(fen)
        for target_ms in target_budgets:
            total_runs += 1
            engine = MosaicPrimeEngine(
                evaluator=evaluator,
                min_budget_ms=100.0,
                max_budget_ms=target_ms,
                creative_mode="balanced",
            )

            # Warm-up / cache clear
            engine.evaluator.clear_cache()
            engine.tt.clear()

            t0 = time.perf_counter()
            decision = engine.select_move(board, explicit_budget_ms=target_ms)
            t1 = time.perf_counter()

            wallclock_elapsed = (t1 - t0) * 1000.0
            reported_latency = decision["latency_ms"]

            # Did wallclock exceed target + tolerance?
            overrun_ms = max(0.0, wallclock_elapsed - target_ms)
            is_overrun = overrun_ms > overrun_tolerance_ms

            if is_overrun:
                overrun_count += 1

            status_str = "OVERRUN" if is_overrun else "OK"
            print(f"[{status_str}] {label:14} Target: {target_ms:4.0f}ms | Wallclock: {wallclock_elapsed:6.1f}ms | Rep: {reported_latency:6.1f}ms | Overrun: {overrun_ms:5.1f}ms | Depth: {decision['depth_reached']}")

            results.append({
                "label": label,
                "target_ms": target_ms,
                "elapsed_wallclock_ms": round(wallclock_elapsed, 1),
                "reported_latency_ms": round(reported_latency, 1),
                "allocated_ms": target_ms,
                "depth": decision["depth_reached"],
                "nodes": decision["total_nodes"],
                "overrun_ms": round(overrun_ms, 1),
                "is_overrun": is_overrun,
            })

    # Cancellation Latency Test
    print("\nRunning cancellation latency tests (10 cycles)...")
    cancellation_latencies = []
    test_board = chess.Board()

    for i in range(10):
        engine = MosaicPrimeEngine(
            evaluator=evaluator,
            min_budget_ms=100.0,
            max_budget_ms=10000.0,
        )
        controller = PrimeBudgetController(min_budget_ms=100.0, max_budget_ms=10000.0)

        # Trigger search in background or test immediate stop
        alloc = controller.allocate(test_board, 20, 0.5, explicit_budget_ms=10000.0)
        controller.start(alloc)
        # Request stop after 50ms
        time.sleep(0.05)
        stop_t0 = time.perf_counter()
        controller.request_stop()

        # Execute search which should see stop signal almost immediately
        search_res = engine.searcher.search(test_board, controller)
        stop_t1 = time.perf_counter()

        stop_latency_ms = (stop_t1 - stop_t0) * 1000.0
        cancellation_latencies.append(stop_latency_ms)

    median_cancel = sorted(cancellation_latencies)[len(cancellation_latencies) // 2]
    mean_cancel = sum(cancellation_latencies) / len(cancellation_latencies)
    max_cancel = max(cancellation_latencies)

    print(f"Cancellation latency: Median={median_cancel:.2f}ms, Mean={mean_cancel:.2f}ms, Max={max_cancel:.2f}ms")

    wallclock_times = [r["elapsed_wallclock_ms"] for r in results]
    wallclock_times.sort()

    out_file = Path("experiments/exp032/budget_stress_results.json")
    summary = {
        "status": "PASS" if overrun_count == 0 and median_cancel < 50.0 else "FAIL",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_budget_runs": total_runs,
        "deadline_overrun_count": overrun_count,
        "deadline_overrun_rate": round(overrun_count / total_runs, 4),
        "wallclock_metrics": {
            "min_ms": round(min(wallclock_times), 1),
            "median_ms": round(wallclock_times[len(wallclock_times) // 2], 1),
            "mean_ms": round(sum(wallclock_times) / len(wallclock_times), 1),
            "p90_ms": round(wallclock_times[int(0.9 * len(wallclock_times))], 1),
            "max_ms": round(max(wallclock_times), 1),
        },
        "cancellation_metrics": {
            "test_cycles": len(cancellation_latencies),
            "median_cancellation_latency_ms": round(median_cancel, 2),
            "mean_cancellation_latency_ms": round(mean_cancel, 2),
            "max_cancellation_latency_ms": round(max_cancel, 2),
            "max_allowed_ms": 50.0,
            "cancellation_responsive": median_cancel < 50.0,
        },
        "budget_tests_detail": results,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved results to {out_file}")
    print(f"Overall Budget Stress Status: {summary['status']} (Overruns: {overrun_count}/{total_runs})")


if __name__ == "__main__":
    run_budget_stress_tests()
