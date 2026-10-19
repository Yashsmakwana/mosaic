"""Unit and integration tests for MOSAIC Experiment 018:
Transposition-Aware Tactical Search and Neural Distillation.
"""

from pathlib import Path
import chess
import numpy as np
import pytest
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.quiescence import QuiescenceSearch, QuiescenceSearchResult
from mosaic.search.tactical_search import TacticalBoundedSearch
from mosaic.search.transposition_table import BoundType, TTEntry, TranspositionTable


def test_transposition_table_basic():
    """Tests basic store, probe, hit, and stats for TranspositionTable."""
    tt = TranspositionTable(max_entries=1024)
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")

    # Initial probe should miss
    score, best_move, cutoff = tt.probe(board, depth=2, alpha=-1.0, beta=1.0)
    assert score is None
    assert best_move is None
    assert cutoff is False
    assert tt.stats.probes == 1
    assert tt.stats.misses == 1

    # Store EXACT score
    best_move_uci = "f1b5"
    tt.store(
        board=board,
        depth=2,
        score=0.45,
        bound=BoundType.EXACT,
        best_move_uci=best_move_uci,
    )
    assert len(tt) == 1
    assert tt.stats.insertions == 1

    # Probe again at equal depth
    score, best_move, cutoff = tt.probe(board, depth=2, alpha=-1.0, beta=1.0)
    assert score == 0.45
    assert best_move == best_move_uci
    assert cutoff is True
    assert tt.stats.hits == 1
    assert tt.stats.cutoff_hits == 1


def test_transposition_table_bound_types():
    """Tests bound type cutoff rules in alpha-beta window."""
    tt = TranspositionTable(max_entries=1024)
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")

    # Store UPPERBOUND (score <= -0.2)
    tt.store(board, depth=3, score=-0.2, bound=BoundType.UPPERBOUND)

    # If alpha >= score (-0.1 >= -0.2), upperbound fails low and produces cutoff
    score, move, cutoff = tt.probe(board, depth=3, alpha=-0.1, beta=0.5)
    assert score == -0.2
    assert cutoff is True

    # If alpha < score (-0.5 < -0.2), upperbound does not produce cutoff
    score, move, cutoff = tt.probe(board, depth=3, alpha=-0.5, beta=0.5)
    assert score == -0.2
    assert cutoff is False

    # Store LOWERBOUND on a different board (score >= 0.8)
    board2 = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    tt.store(board2, depth=3, score=0.8, bound=BoundType.LOWERBOUND)

    # If beta <= score (0.7 <= 0.8), lowerbound fails high and produces cutoff
    score, move, cutoff = tt.probe(board2, depth=3, alpha=0.0, beta=0.7)
    assert score == 0.8
    assert cutoff is True

    # If beta > score (0.9 > 0.8), lowerbound does not produce cutoff
    score, move, cutoff = tt.probe(board2, depth=3, alpha=0.0, beta=0.9)
    assert score == 0.8
    assert cutoff is False


def test_transposition_table_draw_safety():
    """Tests that positions with threefold repetition or 50-move rule are treated safely."""
    tt = TranspositionTable(max_entries=1024)
    board = chess.Board()

    # Move sequence creating repetition: Nf3 Nf6 Ng1 Ng8 Nf3 Nf6 Ng1 Ng8
    moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]
    for m in moves:
        board.push(chess.Move.from_uci(m))

    assert board.can_claim_threefold_repetition()

    # Probe on repetitive board should refuse to reuse and return None
    tt.store(board, depth=2, score=0.9, bound=BoundType.EXACT)
    score, move, cutoff = tt.probe(board, depth=2, alpha=-1.0, beta=1.0)
    assert score is None
    assert cutoff is False


def test_distilled_checkpoints_load():
    """Verifies that all three distilled MoE checkpoints load properly into BatchedNeuralLeafEvaluator."""
    ckpt_dir = Path("data/processed/experiments/018_transposition_tactical/checkpoints")
    assert ckpt_dir.exists(), "Checkpoints directory must exist"

    policy_path = ckpt_dir / "moe_tactical_policy_only.pt"
    value_path = ckpt_dir / "moe_tactical_value_only.pt"
    joint_path = ckpt_dir / "moe_tactical_joint.pt"

    assert policy_path.exists(), "Policy checkpoint must exist"
    assert value_path.exists(), "Value checkpoint must exist"
    assert joint_path.exists(), "Joint checkpoint must exist"

    eval_policy = BatchedNeuralLeafEvaluator.from_checkpoint(str(policy_path), device="cpu")
    eval_value = BatchedNeuralLeafEvaluator.from_checkpoint(str(value_path), device="cpu")
    eval_joint = BatchedNeuralLeafEvaluator.from_checkpoint(str(joint_path), device="cpu")

    board = chess.Board()
    leaf_p = eval_policy.evaluate(board)
    leaf_v = eval_value.evaluate(board)
    leaf_j = eval_joint.evaluate(board)

    assert len(leaf_p.top_moves) > 0
    assert len(leaf_v.top_moves) > 0
    assert len(leaf_j.top_moves) > 0
    assert isinstance(leaf_j.value, float)


def test_quiescence_with_tt_and_check_extensions():
    """Tests that QuiescenceSearch works with TranspositionTable and check extensions."""
    tt = TranspositionTable(max_entries=1024)

    qs = QuiescenceSearch(
        max_q_depth=4,
        max_q_nodes=25,
        include_checks=True,
        transposition_table=tt,
        enable_check_extensions=True,
        max_check_extension_plies=2,
    )

    board = chess.Board("r1bqkb1r/pppp1ppp/2n5/4p2Q/2B1n3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 4")
    res = qs.search(board, alpha=-1.0, beta=1.0)

    assert isinstance(res, QuiescenceSearchResult)
    assert isinstance(res.score, float)
    assert res.nodes_evaluated > 0
    assert res.check_extensions_used >= 0
    assert len(tt) > 0  # TT must have stored quiescence states
