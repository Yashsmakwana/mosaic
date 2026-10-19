"""Unit tests for MOSAIC Prime search components."""

import time
import chess
import pytest

from mosaic.prime.transposition_table import PrimeTranspositionTable, PrimeBoundType
from mosaic.prime.history_tracker import PrimeHistoryTracker
from mosaic.prime.adaptive_budget import PrimeBudgetController
from mosaic.prime.creative_selector import PrimeCreativeSelector
from mosaic.prime.candidate_expansion import PrimeCandidateGenerator


def test_transposition_table_store_and_probe():
    tt = PrimeTranspositionTable(max_entries=1000)
    board = chess.Board()

    # Initial probe should miss
    score, best_move, bound = tt.probe(board, depth=3, alpha=-100.0, beta=100.0, ply=0)
    assert score is None
    assert best_move is None

    # Store exact score
    m = chess.Move.from_uci("e2e4")
    tt.store(board, depth=3, score=25.0, bound=PrimeBoundType.EXACT, best_move=m, ply=0)

    # Probe at depth 3 should hit with cutoff
    score, best_move, bound = tt.probe(board, depth=3, alpha=-100.0, beta=100.0, ply=0)
    assert score == 25.0
    assert best_move == m
    assert bound == PrimeBoundType.EXACT

    # Probe at depth 4 should not give cutoff score, but returns best_move hint
    score, best_move, bound = tt.probe(board, depth=4, alpha=-100.0, beta=100.0, ply=0)
    assert score is None
    assert best_move == m


def test_transposition_table_mate_normalization():
    tt = PrimeTranspositionTable(max_entries=1000)
    board = chess.Board()

    # Mate in 3 plies from current node (score = 100000 - 3 = 99997)
    m = chess.Move.from_uci("e2e4")
    tt.store(board, depth=5, score=99997.0, bound=PrimeBoundType.EXACT, best_move=m, ply=2)

    # Stored score is normalized relative to root (99997 + 2 = 99999)
    # Probe at ply 4: score should be adjusted to 99999 - 4 = 99995
    score, best_move, bound = tt.probe(board, depth=5, alpha=0.0, beta=100000.0, ply=4)
    assert score == 99995.0


def test_history_tracker_repetition_penalties():
    tracker = PrimeHistoryTracker()
    board = chess.Board()
    tracker.record_state(board)

    # Play moves: 1. e4 e5 2. Nf3 Nc6 3. Ng1 Nb8 (cyclic knight shuffle)
    m1 = chess.Move.from_uci("e2e4")
    tracker.record_move(board, m1)
    board.push(m1)

    m2 = chess.Move.from_uci("e7e5")
    tracker.record_move(board, m2)
    board.push(m2)

    m3 = chess.Move.from_uci("g1f3")
    tracker.record_move(board, m3)
    board.push(m3)

    m4 = chess.Move.from_uci("b8c6")
    tracker.record_move(board, m4)
    board.push(m4)

    # 3. Ng1 retreats knight to g1
    m5 = chess.Move.from_uci("f3g1")
    # Should detect oscillation
    assert tracker._is_oscillating_move(board, m5) is True

    # Check repetition penalty when winning (> 50 cp)
    pen = tracker.evaluate_repetition_penalty(board, m5, base_eval_cp=150.0)
    assert pen < 0.0  # Should be penalized to avoid oscillation


def test_adaptive_budget_bounds_and_pci():
    budget = PrimeBudgetController(min_budget_ms=1000.0, max_budget_ms=10000.0)
    board = chess.Board()

    # Standard starting position: quiet opening
    alloc = budget.allocate(board, legal_moves_count=20, policy_top_prob=0.4)
    assert 1000.0 <= alloc.target_time_ms <= 10000.0
    assert 0.0 <= alloc.pci <= 1.0

    # Explicit override within range
    alloc_explicit = budget.allocate(board, legal_moves_count=20, explicit_budget_ms=3500.0)
    assert alloc_explicit.target_time_ms == 3500.0

    # Stop signal
    budget.request_stop()
    assert budget.should_terminate() is True
    budget.reset_stop()
    assert budget.should_terminate() is False


def test_creative_selector_soundness():
    selector = PrimeCreativeSelector(sound_threshold_cp=25.0, seed=42)
    board = chess.Board()

    m1 = chess.Move.from_uci("e2e4")  # +50 cp
    m2 = chess.Move.from_uci("d2d4")  # +45 cp (gap = 5 cp, sound)
    m3 = chess.Move.from_uci("a2a3")  # -100 cp (gap = 150 cp, unsound)

    evaluated_moves = [
        (m1, 50.0, 4),
        (m2, 45.0, 4),
        (m3, -100.0, 4),
    ]

    # Competitive mode must pick m1
    res_comp = selector.select(board, evaluated_moves, mode="competitive")
    assert res_comp.selected_move == m1
    assert res_comp.is_divergent is False

    # Balanced mode can pick sound alternative m2, but never unsound m3
    res_bal = selector.select(board, evaluated_moves, mode="balanced")
    assert res_bal.selected_move in [m1, m2]
    assert res_bal.selected_move != m3
    assert res_bal.sound_candidates_count == 2


def test_candidate_expansion_all_moves_when_low():
    gen = PrimeCandidateGenerator(all_moves_threshold=10)

    # Position with only a few legal moves
    # White King on h1, Pawn on h2 vs Black King on h8
    fen = "7k/8/8/8/8/8/7P/7K w - - 0 1"
    board = chess.Board(fen)
    legal_moves = list(board.legal_moves)
    assert len(legal_moves) <= 10

    candidates = gen.generate(board, policy_top_moves=[])
    # Must generate ALL legal moves
    assert set(candidates) == set(legal_moves)
