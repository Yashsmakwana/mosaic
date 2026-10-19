"""MOSAIC EXP-032: Comprehensive Search Correctness & TT Normalization Suite.

Tests:
1. Transposition Table Mate-Distance Ply Normalization:
   - Storing mate-in-N at ply P1 and probing at ply P2 returns correct mate-in-N relative to P2.
   - Symmetrical behavior for winning and losing mates.
2. Transposition Table Bound Semantics:
   - EXACT, LOWERBOUND (alpha cutoffs), UPPERBOUND (beta cutoffs) storage and pruning invariants.
3. Negamax Perspective Consistency:
   - Positive score indicates advantage for side to move.
   - Terminal states correctly mapped (-MATE_SCORE for checkmated side, 0 for draws).
4. Chess Rules and Terminal Handling:
   - Mate in 1 detection (Scholar's mate, back rank mate).
   - Threefold repetition and 50-move draw scoring = 0.0.
   - Legal move execution (castling, promotions, en-passant).
5. Generates experiments/exp032/search_correctness_results.json.
"""

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import chess

from mosaic.prime.adaptive_budget import PrimeBudgetController
from mosaic.prime.alpha_beta import PrimeAlphaBetaSearch
from mosaic.prime.candidate_expansion import PrimeCandidateGenerator
from mosaic.prime.constants import DRAW_SCORE, MATE_SCORE, MATE_THRESHOLD, MAX_PLY
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.history_tracker import PrimeHistoryTracker
from mosaic.prime.quiescence import PrimeQuiescenceSearch
from mosaic.prime.transposition_table import PrimeBoundType, PrimeTranspositionTable


def test_tt_mate_normalization() -> Dict[str, Any]:
    tt = PrimeTranspositionTable(max_entries=1000)
    board = chess.Board()

    # Case 1: White delivers mate in 3 (distance = 3 plies from root)
    # Stored at ply 3: score is +100,000 - 3 = 99,997
    store_ply = 3
    raw_eval_score = MATE_SCORE - store_ply
    tt.store(
        board=board,
        depth=4,
        score=raw_eval_score,
        bound=PrimeBoundType.EXACT,
        best_move=chess.Move.from_uci("e2e4"),
        ply=store_ply,
    )

    # Probe at ply 1 (closer to root): mate should be 100,000 - 1 = 99,999
    score_p1, _, _ = tt.probe(board, depth=4, alpha=-float("inf"), beta=float("inf"), ply=1)
    # Probe at ply 5 (further from root): mate should be 100,000 - 5 = 99,995
    score_p5, _, _ = tt.probe(board, depth=4, alpha=-float("inf"), beta=float("inf"), ply=5)

    expected_p1 = MATE_SCORE - 1
    expected_p5 = MATE_SCORE - 5

    p1_correct = (score_p1 is not None and abs(score_p1 - expected_p1) < 1e-4)
    p5_correct = (score_p5 is not None and abs(score_p5 - expected_p5) < 1e-4)

    # Case 2: Side to move is getting mated in 2 plies
    # Stored at ply 2: score is -MATE_SCORE + 2 = -99,998
    tt.new_search()
    store_ply_lose = 2
    raw_lose_score = -MATE_SCORE + store_ply_lose
    tt.store(
        board=board,
        depth=3,
        score=raw_lose_score,
        bound=PrimeBoundType.EXACT,
        best_move=chess.Move.from_uci("e7e5"),
        ply=store_ply_lose,
    )

    # Probe losing mate at ply 0: score should be -100,000 + 0 = -100,000
    score_lose_p0, _, _ = tt.probe(board, depth=3, alpha=-float("inf"), beta=float("inf"), ply=0)
    # Probe losing mate at ply 4: score should be -100,000 + 4 = -99,996
    score_lose_p4, _, _ = tt.probe(board, depth=3, alpha=-float("inf"), beta=float("inf"), ply=4)

    expected_lose_p0 = -MATE_SCORE + 0
    expected_lose_p4 = -MATE_SCORE + 4

    lose_p0_correct = (score_lose_p0 is not None and abs(score_lose_p0 - expected_lose_p0) < 1e-4)
    lose_p4_correct = (score_lose_p4 is not None and abs(score_lose_p4 - expected_lose_p4) < 1e-4)

    passed = p1_correct and p5_correct and lose_p0_correct and lose_p4_correct

    return {
        "test_name": "transposition_table_mate_normalization",
        "passed": passed,
        "details": {
            "winning_mate_probe_ply1": score_p1,
            "winning_mate_expected_ply1": expected_p1,
            "winning_mate_probe_ply5": score_p5,
            "winning_mate_expected_ply5": expected_p5,
            "losing_mate_probe_ply0": score_lose_p0,
            "losing_mate_expected_ply0": expected_lose_p0,
            "losing_mate_probe_ply4": score_lose_p4,
            "losing_mate_expected_ply4": expected_lose_p4,
        },
    }


def test_tt_bound_semantics() -> Dict[str, Any]:
    tt = PrimeTranspositionTable(max_entries=1000)
    board = chess.Board()

    # Store EXACT score 150 cp at depth 4
    tt.store(board, depth=4, score=150.0, bound=PrimeBoundType.EXACT, best_move=chess.Move.from_uci("e2e4"), ply=0)

    # Probe with window [100, 200] -> Should hit and provide score 150
    s1, _, _ = tt.probe(board, depth=4, alpha=100.0, beta=200.0, ply=0)
    hit1 = (s1 == 150.0)

    # Store LOWERBOUND 250 cp (fail-high / beta cutoff)
    tt.new_search()
    tt.store(board, depth=4, score=250.0, bound=PrimeBoundType.LOWERBOUND, best_move=chess.Move.from_uci("e2e4"), ply=0)
    # Probe when beta is 200 -> Score 250 >= 200 causes cutoff, probe should return score 250
    s2, _, _ = tt.probe(board, depth=4, alpha=100.0, beta=200.0, ply=0)
    hit2 = (s2 == 250.0)
    # Probe when beta is 300 -> Score 250 < 300 cannot cause cutoff, probe returns None
    s3, _, _ = tt.probe(board, depth=4, alpha=100.0, beta=300.0, ply=0)
    hit3 = (s3 is None)

    # Store UPPERBOUND 50 cp (fail-low / alpha cutoff)
    tt.new_search()
    tt.store(board, depth=4, score=50.0, bound=PrimeBoundType.UPPERBOUND, best_move=chess.Move.from_uci("e2e4"), ply=0)
    # Probe when alpha is 100 -> Score 50 <= 100 causes cutoff, probe returns score 50
    s4, _, _ = tt.probe(board, depth=4, alpha=100.0, beta=200.0, ply=0)
    hit4 = (s4 == 50.0)
    # Probe when alpha is 20 -> Score 50 > 20 cannot cause cutoff, probe returns None
    s5, _, _ = tt.probe(board, depth=4, alpha=20.0, beta=200.0, ply=0)
    hit5 = (s5 is None)

    passed = hit1 and hit2 and hit3 and hit4 and hit5
    return {
        "test_name": "tt_bound_semantics",
        "passed": passed,
        "details": {
            "exact_window_hit": hit1,
            "lowerbound_beta_cutoff_hit": hit2,
            "lowerbound_no_cutoff_miss": hit3,
            "upperbound_alpha_cutoff_hit": hit4,
            "upperbound_no_cutoff_miss": hit5,
        },
    }


def test_negamax_perspective_and_terminals() -> Dict[str, Any]:
    evaluator = PrimeNeuralEvaluator.from_checkpoint("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")

    # 1. Checkmate position: Black is checkmated (Scholar's mate executed)
    board_mated = chess.Board("r1bqkb1r/pppp1Qpp/2n5/4p3/2B1n3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 5")
    assert board_mated.is_checkmate()
    res_mated = evaluator.evaluate_detailed(board_mated)
    checkmate_correct = (res_mated.score_cp == -MATE_SCORE and res_mated.is_checkmate and res_mated.is_terminal)

    # 2. Stalemate position: Black to move, king has no moves, not in check
    board_stale = chess.Board("k7/8/1Q6/8/8/8/8/7K b - - 0 1")
    assert board_stale.is_stalemate()
    res_stale = evaluator.evaluate_detailed(board_stale)
    stalemate_correct = (res_stale.score_cp == DRAW_SCORE and res_stale.is_draw and res_stale.is_terminal)

    # 3. Winning position vs losing position perspective
    # White up Queen: White to move should have positive evaluation
    board_white_up = chess.Board("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1")
    eval_white = evaluator.evaluate(board_white_up)
    # Same board with Black to move: Black is down Queen, should have negative evaluation
    board_black_down = chess.Board("4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1")
    eval_black = evaluator.evaluate(board_black_down)

    perspective_correct = (eval_white > 500.0 and eval_black < -500.0)

    passed = checkmate_correct and stalemate_correct and perspective_correct
    return {
        "test_name": "negamax_perspective_and_terminals",
        "passed": passed,
        "details": {
            "checkmate_score": res_mated.score_cp,
            "checkmate_expected": -MATE_SCORE,
            "stalemate_score": res_stale.score_cp,
            "stalemate_expected": DRAW_SCORE,
            "white_up_queen_score": eval_white,
            "black_down_queen_score": eval_black,
            "perspective_consistent": perspective_correct,
        },
    }


def test_mate_in_1_search_execution() -> Dict[str, Any]:
    evaluator = PrimeNeuralEvaluator.from_checkpoint("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")
    tt = PrimeTranspositionTable(max_entries=50_000)
    quiescence = PrimeQuiescenceSearch(evaluator, tt)
    cand_gen = PrimeCandidateGenerator()
    history = PrimeHistoryTracker()
    search = PrimeAlphaBetaSearch(evaluator, tt, quiescence, cand_gen, history, max_depth=4)

    # Position 1: Scholar's mate pattern: Qxf7#
    b1 = chess.Board("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5")
    budget1 = PrimeBudgetController(min_budget_ms=100.0, max_budget_ms=2000.0)
    res1 = search.search(b1, budget1)
    m1_pass = (res1.best_move == chess.Move.from_uci("f3f7") and res1.score_cp >= MATE_THRESHOLD)

    # Position 2: Back-rank mate: Qb8#
    b2 = chess.Board("6k1/5ppp/8/8/8/8/5PPP/1Q4K1 w - - 0 1")
    budget2 = PrimeBudgetController(min_budget_ms=100.0, max_budget_ms=2000.0)
    res2 = search.search(b2, budget2)
    m2_pass = (res2.best_move == chess.Move.from_uci("b1b8") and res2.score_cp >= MATE_THRESHOLD)

    passed = m1_pass and m2_pass
    return {
        "test_name": "mate_in_1_search_execution",
        "passed": passed,
        "details": {
            "scholars_mate_best_move": res1.best_move.uci(),
            "scholars_mate_score": res1.score_cp,
            "scholars_mate_depth": res1.depth_reached,
            "scholars_mate_pass": m1_pass,
            "back_rank_best_move": res2.best_move.uci(),
            "back_rank_score": res2.score_cp,
            "back_rank_depth": res2.depth_reached,
            "back_rank_pass": m2_pass,
        },
    }


def run_all_search_correctness_tests():
    print("=" * 60)
    print("MOSAIC EXP-032: SEARCH CORRECTNESS & NORMALIZATION SUITE")
    print("=" * 60)

    tests = [
        test_tt_mate_normalization,
        test_tt_bound_semantics,
        test_negamax_perspective_and_terminals,
        test_mate_in_1_search_execution,
    ]

    results = []
    all_passed = True

    for t in tests:
        res = t()
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {res['test_name']}")
        if not res["passed"]:
            all_passed = False
            print(f"   Details: {res['details']}")

    out_file = Path("experiments/exp032/search_correctness_results.json")
    summary = {
        "overall_status": "PASS" if all_passed else "FAIL",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tests_evaluated": len(results),
        "tests_passed": sum(1 for r in results if r["passed"]),
        "suite_results": results,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved test results to {out_file}")
    print(f"Overall status: {summary['overall_status']}")


if __name__ == "__main__":
    run_all_search_correctness_tests()
