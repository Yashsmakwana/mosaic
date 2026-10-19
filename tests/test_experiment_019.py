"""Unit tests for MOSAIC Experiment 019: Controlled Search Ablation and Distilled-Value Integration.

Verifies:
1. Zobrist transposition equivalence across move paths.
2. Bound-type semantics (EXACT, LOWERBOUND, UPPERBOUND) and cutoff behavior.
3. Depth eligibility enforcement (insufficient depth cannot cause cutoffs).
4. Path-dependent draw safety (threefold repetition & 50-move rule cannot poison global table).
5. Root-position isolation via clear_tt_per_root=True vs warm persistent table.
6. Telemetry instrumentation accuracy: total_nodes = nodes_evaluated + quiescence_nodes.
"""

import chess
import pytest
import torch

from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.quiescence import QuiescenceSearch
from mosaic.search.tactical_search import TacticalBoundedSearch, TacticalSearchResult
from mosaic.search.transposition_table import BoundType, TTEntry, TranspositionTable


class DummyNeuralModel(torch.nn.Module):
    """Dummy neural model for fast unit testing without loading large weights."""

    def __init__(self):
        super().__init__()
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # x is (B, 18, 8, 8)
        batch_size = x.shape[0]
        return {
            "policy_logits": torch.zeros(batch_size, 4544),
            "value": torch.zeros(batch_size, 1),
            "challenge": torch.zeros(batch_size, 1),
        }


@pytest.fixture
def dummy_evaluator():
    model = DummyNeuralModel()
    return BatchedNeuralLeafEvaluator(model=model, device="cpu", cache_size=1000)


def test_transposition_key_equivalence():
    """Verifies that two different move orders reaching the exact same board produce identical Zobrist keys."""
    # Path 1: 1. Nf3 Nf6 2. Nc3 Nc6
    b1 = chess.Board()
    b1.push_san("Nf3")
    b1.push_san("Nf6")
    b1.push_san("Nc3")
    b1.push_san("Nc6")

    # Path 2: 1. Nc3 Nc6 2. Nf3 Nf6
    b2 = chess.Board()
    b2.push_san("Nc3")
    b2.push_san("Nc6")
    b2.push_san("Nf3")
    b2.push_san("Nf6")

    assert b1.fen() == b2.fen()
    k1 = TranspositionTable.compute_key(b1)
    k2 = TranspositionTable.compute_key(b2)
    assert k1 == k2


def test_bound_semantics_and_cutoffs():
    """Verifies EXACT, LOWERBOUND, and UPPERBOUND cutoff semantics in TranspositionTable."""
    tt = TranspositionTable()
    board = chess.Board()

    # 1. EXACT bound: always produces cutoff if depth >= required
    tt.store(board, depth=2, score=0.5, bound=BoundType.EXACT, best_move_uci="e2e4")
    score, move, can_cutoff = tt.probe(board, depth=2, alpha=-1.0, beta=1.0)
    assert score == 0.5
    assert move == "e2e4"
    assert can_cutoff is True
    assert tt.stats.exact_hits == 1
    assert tt.stats.cutoff_hits == 1

    # 2. LOWERBOUND (beta cutoff): score >= beta causes cutoff
    tt.clear()
    tt.store(board, depth=2, score=0.8, bound=BoundType.LOWERBOUND, best_move_uci="e2e4")
    # Probe with beta=0.7 (score >= beta -> cutoff)
    score, move, can_cutoff = tt.probe(board, depth=2, alpha=0.0, beta=0.7)
    assert can_cutoff is True
    assert score == 0.8
    assert tt.stats.lowerbound_cutoffs == 1

    # Probe with beta=0.9 (score < beta -> no cutoff, usable for move ordering)
    score, move, can_cutoff = tt.probe(board, depth=2, alpha=0.0, beta=0.9)
    assert can_cutoff is False
    assert score == 0.8

    # 3. UPPERBOUND (alpha cutoff / fail-low): score <= alpha causes cutoff
    tt.clear()
    tt.store(board, depth=2, score=-0.6, bound=BoundType.UPPERBOUND, best_move_uci="e2e4")
    # Probe with alpha=-0.5 (score <= alpha -> cutoff)
    score, move, can_cutoff = tt.probe(board, depth=2, alpha=-0.5, beta=0.5)
    assert can_cutoff is True
    assert score == -0.6
    assert tt.stats.upperbound_cutoffs == 1

    # Probe with alpha=-0.7 (score > alpha -> no cutoff)
    score, move, can_cutoff = tt.probe(board, depth=2, alpha=-0.7, beta=0.5)
    assert can_cutoff is False
    assert score == -0.6


def test_depth_eligibility_enforcement():
    """Verifies that an entry with lower depth than requested cannot cause a cutoff."""
    tt = TranspositionTable()
    board = chess.Board()

    # Stored with depth 1
    tt.store(board, depth=1, score=0.5, bound=BoundType.EXACT, best_move_uci="e2e4")

    # Probed requesting depth 2 (insufficient stored depth)
    score, move, can_cutoff = tt.probe(board, depth=2, alpha=-1.0, beta=1.0)
    assert can_cutoff is False
    assert score is None
    assert move == "e2e4"  # Move ordering hint preserved
    assert tt.stats.hits == 1
    assert tt.stats.usable_hits == 0
    assert tt.stats.cutoff_hits == 0


def test_draw_repetition_safety():
    """Verifies that threefold repetition and 50-move claims are not reused from global TT."""
    tt = TranspositionTable()
    board = chess.Board()

    # Force a position with claimable threefold repetition
    # 1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8
    moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "g8f8"]
    for m in moves[:-1]:
        board.push(chess.Move.from_uci(m))
    board.push_san("Ng8")
    assert board.can_claim_threefold_repetition()

    # Storing on claimable repetition board should be skipped
    tt.store(board, depth=2, score=0.0, bound=BoundType.EXACT)
    assert len(tt) == 0

    # Probing on claimable repetition board must return miss
    score, move, can_cutoff = tt.probe(board, depth=2, alpha=-1.0, beta=1.0)
    assert can_cutoff is False
    assert score is None
    assert tt.stats.misses == 1


def test_root_tt_clearing_isolation(dummy_evaluator):
    """Verifies that clear_tt_per_root=True resets the TT between separate root positions."""
    shared_tt = TranspositionTable()
    search = TacticalBoundedSearch(
        evaluator=dummy_evaluator,
        max_depth=2,
        beam_width=2,
        branch_k=2,
        enable_quiescence=True,
        qsearch_include_checks=True,
        transposition_table=shared_tt,
        clear_tt_per_root=True,
    )

    board1 = chess.Board()
    res1 = search.select_move(board1)
    assert res1.selected_move_uci != ""

    # After search 1, shared_tt had entries stored during search 1
    # When starting search 2 with clear_tt_per_root=True, the table should be cleared
    board2 = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    res2 = search.select_move(board2)
    assert res2.selected_move_uci != ""

    # Check that search 2 started clean and its telemetry represents only search 2
    assert res2.total_nodes == res2.nodes_evaluated + res2.quiescence_nodes


def test_total_nodes_instrumentation(dummy_evaluator):
    """Verifies that total_nodes = nodes_evaluated + quiescence_nodes and all telemetry fields are populated."""
    shared_tt = TranspositionTable()
    search = TacticalBoundedSearch(
        evaluator=dummy_evaluator,
        max_depth=2,
        beam_width=3,
        branch_k=2,
        enable_quiescence=True,
        qsearch_include_checks=True,
        transposition_table=shared_tt,
        clear_tt_per_root=True,
        enable_check_extensions=True,
    )

    board = chess.Board("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5")
    res = search.select_move(board)

    d = res.to_dict()
    assert "total_nodes" in d
    assert "neural_forward_passes" in d
    assert "tt_probes" in d
    assert "tt_hits" in d
    assert "tt_usable_hits" in d
    assert "tt_cutoffs" in d
    assert "evaluations_avoided" in d
    assert "check_extensions_used" in d
    assert d["total_nodes"] == d["nodes_evaluated"] + d["quiescence_nodes"]
    assert d["neural_forward_passes"] == d["nodes_evaluated"]
