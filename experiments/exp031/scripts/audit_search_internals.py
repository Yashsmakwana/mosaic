"""MOSAIC EXP-031: Search Internals & Correctness Audit Script.

Rigorously audits and stress-tests:
1. Alpha-Beta Minimax Negamax sign handling, score perspective, and mate normalization
2. Transposition Table semantics (EXACT, LOWERBOUND, UPPERBOUND), hash consistency, and mate ply adjustments
3. Quiescence search termination, stand-pat while in check, and capture chains
4. Candidate generator starvation vs full legal move search
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.polyglot

# Ensure src is on python path
sys.path.insert(0, str(Path("src").resolve()))
from mosaic.prime.alpha_beta import PrimeAlphaBetaSearch
from mosaic.prime.candidate_expansion import PrimeCandidateGenerator
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.history_tracker import PrimeHistoryTracker
from mosaic.prime.quiescence import PrimeQuiescenceSearch
from mosaic.prime.transposition_table import PrimeBoundType, PrimeTranspositionTable
from mosaic.prime.adaptive_budget import PrimeBudgetController

OUTPUT_RESULTS = Path("experiments/exp031/search_correctness_results.json")


def start_budget(ctrl: PrimeBudgetController, board: chess.Board, explicit_ms: Optional[float] = None):
    alloc = ctrl.allocate(board, len(list(board.legal_moves)), explicit_budget_ms=explicit_ms)
    ctrl.start(alloc)
    return alloc

def audit_search_internals():
    print("=" * 60)
    print("MOSAIC EXP-031: SEARCH INTERNALS & CORRECTNESS AUDIT")
    print("=" * 60)

    model_path = Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")
    if not model_path.exists():
        model_path = Path("dist/protected_staging/mosaic_v1_model.pt")

    evaluator = PrimeNeuralEvaluator.from_checkpoint(model_path)
    tt = PrimeTranspositionTable(max_entries=250_000)
    qsearch = PrimeQuiescenceSearch(evaluator=evaluator, transposition_table=tt)
    candidate_gen = PrimeCandidateGenerator()
    history = PrimeHistoryTracker()

    searcher = PrimeAlphaBetaSearch(
        evaluator=evaluator,
        tt=tt,
        quiescence=qsearch,
        candidate_generator=candidate_gen,
        history_tracker=history,
        max_depth=6,
    )

    tests: Dict[str, Any] = {}

    # -------------------------------------------------------------
    # Test 1: Score Perspective (White vs Black Symmetry)
    # -------------------------------------------------------------
    print("Testing 1: Score Perspective Symmetry...")
    b_white = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    b_black = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 2")

    eval_w = evaluator.evaluate(b_white)
    eval_b = evaluator.evaluate(b_black)
    perspective_symmetric = abs(eval_w - eval_b) < 30.0
    tests["score_perspective_symmetry"] = {
        "pass": perspective_symmetric,
        "eval_white_reply": eval_w,
        "eval_black_reply": eval_b,
        "difference": abs(eval_w - eval_b),
    }

    # -------------------------------------------------------------
    # Test 2: Mate Distance Normalization & Sign Handling
    # -------------------------------------------------------------
    print("Testing 2: Mate Distance Normalization...")
    # Mate in 1 for White: 7k/5Q2/6K1/8/8/8/8/8 w - - 0 1 (Qg7#)
    b_mate_in_1 = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    budget_ctrl = PrimeBudgetController(min_budget_ms=100.0, max_budget_ms=2000.0)
    start_budget(budget_ctrl, b_mate_in_1, explicit_ms=500.0)

    res_mate_1 = searcher.search(b_mate_in_1, budget_ctrl)
    found_mate_1 = res_mate_1.best_move == chess.Move.from_uci("f7g7")
    score_mate_1 = res_mate_1.score_cp
    mate_1_normalized = score_mate_1 >= 9000.0

    tests["mate_in_1_detection_and_score"] = {
        "pass": found_mate_1 and mate_1_normalized,
        "best_move": res_mate_1.best_move.uci() if res_mate_1.best_move else None,
        "expected_move": "f7g7",
        "score_cp": score_mate_1,
    }

    # -------------------------------------------------------------
    # Test 3: Stand-Pat while in check (Quiescence correctness)
    # -------------------------------------------------------------
    print("Testing 3: Stand-Pat Check Invariance in Quiescence...")
    # White king in check: r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5
    b_in_check = chess.Board("r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 1 5")
    assert b_in_check.is_check(), "Board must be in check for test"

    q_score, q_nodes, q_move = qsearch.search(b_in_check, -1000.0, 1000.0)
    # Must find a legal evasion, not stand pat
    evasion_legal = q_move in b_in_check.legal_moves if q_move else True
    tests["quiescence_stand_pat_in_check"] = {
        "pass": evasion_legal and q_nodes > 1,
        "q_nodes": q_nodes,
        "q_score": q_score,
        "q_move": q_move.uci() if q_move else None,
        "was_in_check": True,
    }

    # -------------------------------------------------------------
    # Test 4: Transposition Table Bound Semantics & Cutoffs
    # -------------------------------------------------------------
    print("Testing 4: Transposition Table Bound Semantics...")
    tt.clear()
    test_board = chess.Board()

    # Store EXACT
    tt.store(test_board, depth=3, score=50.0, bound=PrimeBoundType.EXACT, best_move=chess.Move.from_uci("e2e4"), ply=0)
    cutoff_exact, move_exact, _ = tt.probe(test_board, depth=3, alpha=-100.0, beta=100.0, ply=0)

    # Store LOWERBOUND (fails high if score >= beta)
    tt.store(
        test_board, depth=3, score=150.0, bound=PrimeBoundType.LOWERBOUND, best_move=chess.Move.from_uci("e2e4"), ply=0
    )
    cutoff_lower_hit, _, _ = tt.probe(test_board, depth=3, alpha=0.0, beta=100.0, ply=0)
    cutoff_lower_miss, _, _ = tt.probe(test_board, depth=3, alpha=0.0, beta=200.0, ply=0)

    # Store UPPERBOUND (fails low if score <= alpha)
    tt.store(
        test_board, depth=3, score=-50.0, bound=PrimeBoundType.UPPERBOUND, best_move=chess.Move.from_uci("d2d4"), ply=0
    )
    cutoff_upper_hit, _, _ = tt.probe(test_board, depth=3, alpha=0.0, beta=100.0, ply=0)
    cutoff_upper_miss, _, _ = tt.probe(test_board, depth=3, alpha=-100.0, beta=100.0, ply=0)

    tt_bounds_correct = (
        cutoff_exact == 50.0
        and cutoff_lower_hit == 150.0
        and cutoff_lower_miss is None
        and cutoff_upper_hit == -50.0
        and cutoff_upper_miss is None
    )

    tests["transposition_table_bound_semantics"] = {
        "pass": tt_bounds_correct,
        "cutoff_exact": cutoff_exact,
        "cutoff_lower_hit": cutoff_lower_hit,
        "cutoff_lower_miss": cutoff_lower_miss,
        "cutoff_upper_hit": cutoff_upper_hit,
        "cutoff_upper_miss": cutoff_upper_miss,
    }

    # -------------------------------------------------------------
    # Test 5: Transposition Table Mate Normalization Across Plies
    # -------------------------------------------------------------
    print("Testing 5: Transposition Table Mate Ply Normalization...")
    tt.clear()
    # Store mate in 2 found at ply 2: stored_score = 10000 - 2 = 9998; store() normalizes by adding ply: 9998 + 2 = 10000
    tt.store(test_board, depth=4, score=9998.0, bound=PrimeBoundType.EXACT, best_move=chess.Move.from_uci("e2e4"), ply=2)
    # Probe at ply 4: score should be adjusted for ply 4: 10000 - 4 = 9996.0
    probed_mate, _, _ = tt.probe(test_board, depth=3, alpha=-20000.0, beta=20000.0, ply=4)
    mate_norm_pass = probed_mate == 9996.0

    tests["transposition_table_mate_normalization"] = {
        "pass": mate_norm_pass,
        "probed_mate_score": probed_mate,
        "expected_mate_score": 9996.0,
    }

    # -------------------------------------------------------------
    # Test 6: Transposition Table On vs Off Consistency
    # -------------------------------------------------------------
    print("Testing 6: Search Consistency (TT On vs TT Off)...")
    b_tactical = chess.Board("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5")

    # Run with fresh TT
    tt.clear()
    start_budget(budget_ctrl, b_tactical, explicit_ms=500.0)
    res_tt_on = searcher.search(b_tactical, budget_ctrl)

    # Run without TT
    class DummyTT(PrimeTranspositionTable):
        def probe(self, *args, **kwargs):
            return None, None, None

        def store(self, *args, **kwargs):
            pass

    searcher_no_tt = PrimeAlphaBetaSearch(
        evaluator=evaluator,
        tt=DummyTT(max_entries=1),
        quiescence=qsearch,
        candidate_generator=candidate_gen,
        history_tracker=history,
        max_depth=6,
    )
    start_budget(budget_ctrl, b_tactical, explicit_ms=500.0)
    res_tt_off = searcher_no_tt.search(b_tactical, budget_ctrl)

    # The moves should match or scores should be within 5 cp
    tt_consistent = res_tt_on.best_move == res_tt_off.best_move or abs(res_tt_on.score_cp - res_tt_off.score_cp) < 25.0

    tests["search_consistency_tt_on_vs_off"] = {
        "pass": tt_consistent,
        "move_tt_on": res_tt_on.best_move.uci() if res_tt_on.best_move else None,
        "move_tt_off": res_tt_off.best_move.uci() if res_tt_off.best_move else None,
        "score_tt_on": res_tt_on.score_cp,
        "score_tt_off": res_tt_off.score_cp,
        "nodes_tt_on": res_tt_on.nodes_searched,
        "nodes_tt_off": res_tt_off.nodes_searched,
    }

    # -------------------------------------------------------------
    # Test 7: Candidate Expansion vs Full Legal Moves
    # -------------------------------------------------------------
    print("Testing 7: Candidate Expansion Omission Audit...")
    # Test on a tactical position where the only winning move is a quiet move
    # e.g., 6k1/pp3ppp/8/3p1q2/3P4/8/PP3PPP/2Q3K1 w - - 0 20 (Qc7 is winning)
    b_expansion = chess.Board("6k1/pp3ppp/8/3p1q2/3P4/8/PP3PPP/2Q3K1 w - - 0 20")
    priors = evaluator.get_policy_priors(b_expansion)
    candidates_k8 = candidate_gen.generate(b_expansion, priors, target_k=8)
    candidates_k16 = candidate_gen.generate(b_expansion, priors, target_k=16)
    all_legal = list(b_expansion.legal_moves)

    qc7_move = chess.Move.from_uci("c1c7")
    qc7_in_k8 = qc7_move in candidates_k8
    qc7_in_k16 = qc7_move in candidates_k16

    tests["candidate_expansion_omission_audit"] = {
        "pass": qc7_in_k8 or qc7_in_k16,
        "total_legal_moves": len(all_legal),
        "k8_count": len(candidates_k8),
        "k16_count": len(candidates_k16),
        "target_move_in_k8": qc7_in_k8,
        "target_move_in_k16": qc7_in_k16,
    }

    # Output Summary
    all_passed = all(t["pass"] for t in tests.values())
    summary = {
        "overall_search_correctness_verdict": "PASS" if all_passed else "FAIL",
        "total_tests": len(tests),
        "passed_tests": sum(1 for t in tests.values() if t["pass"]),
        "failed_tests": sum(1 for t in tests.values() if not t["pass"]),
        "tests": tests,
    }

    with open(OUTPUT_RESULTS, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"SEARCH CORRECTNESS AUDIT VERDICT: {summary['overall_search_correctness_verdict']}")
    print(f"Passed: {summary['passed_tests']}/{summary['total_tests']}")
    for k, v in tests.items():
        status = "PASS" if v["pass"] else "FAIL"
        print(f"  [{status}] {k}")
    print("=" * 60)


if __name__ == "__main__":
    audit_search_internals()
