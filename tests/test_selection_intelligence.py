"""Unit tests for MOSAIC EXP-026 Selection Intelligence Engine."""

import chess
import pytest
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.selection_intelligence import (
    BoundedSearchSelector,
    ConfidenceAwareRanker,
    ImprovedLearnedRanker,
    StaticHeuristicRanker,
    fast_see_proxy,
)
from mosaic.search.tactical_search import TacticalBoundedSearch


@pytest.fixture
def dummy_evaluator():
    # Load real baseline model if available, else skip or mock
    ckpt = "data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt"
    device = torch.device("cpu")
    return BatchedNeuralLeafEvaluator.from_checkpoint(ckpt, SoftMoEMosaicModel, device=device)


def test_fast_see_proxy_simple_capture():
    # White pawn on e4 captures black pawn on d5
    b = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    m = chess.Move.from_uci("e4d5")
    # Capturing black pawn on d5, undefended yet by black pieces (queen on d8 is far)
    val = fast_see_proxy(b, m)
    assert val >= 0.0


def test_fast_see_proxy_blunder():
    # Queen sacrifices itself into defended pawn
    b = chess.Board("r1bqkbnr/pppppppp/2n5/8/4Q3/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1")
    # Queen plays e4xd7 (d7 defended by c8, e8, d8)
    m = chess.Move.from_uci("e4d7")
    val = fast_see_proxy(b, m)
    assert val < -500.0  # Queen lost for a pawn


def test_static_heuristic_ranker():
    ranker = StaticHeuristicRanker()
    b = chess.Board()
    cands = ["e2e4", "d2d4", "g1f3", "b1c3"]
    res = ranker.select(b, cands)

    assert res.selected_move_uci in cands
    assert chess.Move.from_uci(res.selected_move_uci) in b.legal_moves
    assert len(res.ranking_order) == len(cands)
    assert res.latency_ms >= 0.0


def test_improved_learned_ranker(dummy_evaluator):
    ranker = ImprovedLearnedRanker(evaluator=dummy_evaluator)
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    cands = ["f1c4", "f1b5", "d2d4", "f3e5"]
    res = ranker.select(b, cands)

    assert res.selected_move_uci in cands
    assert chess.Move.from_uci(res.selected_move_uci) in b.legal_moves
    assert len(res.candidate_scores) == 4
    assert res.total_nodes > 0


def test_confidence_aware_ranker(dummy_evaluator):
    learned = ImprovedLearnedRanker(evaluator=dummy_evaluator)
    heuristic = StaticHeuristicRanker()
    conf_ranker = ConfidenceAwareRanker(learned_ranker=learned, heuristic_ranker=heuristic)

    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    cands = ["f1c4", "f1b5", "d2d4", "f3e5"]
    res = conf_ranker.select(b, cands)

    assert res.selected_move_uci in cands
    assert chess.Move.from_uci(res.selected_move_uci) in b.legal_moves
    assert res.uncertainty_score >= 0.0


def test_bounded_search_with_fixed_candidates(dummy_evaluator):
    search_eng = TacticalBoundedSearch(
        evaluator=dummy_evaluator,
        max_depth=2,
        beam_width=3,
        branch_k=2,
        max_nodes=30,
        enable_quiescence=True,
    )
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    cands = ["f1c4", "f1b5", "d2d4"]
    res = search_eng.select_move(b, fixed_candidates=cands)

    assert res.selected_move_uci in cands
    assert res.root_candidates == cands
    assert res.total_nodes > 0
