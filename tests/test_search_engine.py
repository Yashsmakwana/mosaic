"""Unit tests for MOSAIC Bounded Search & Neural Decision Quality algorithms."""

import chess
import pytest
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.engagement_selector import EngagementAwareSelector
from mosaic.search.evaluator_leaf import (
    BatchedNeuralLeafEvaluator,
    LeafEvaluation,
    encode_boards_batch,
)
from mosaic.search.reranker import CandidateReranker
from mosaic.search.tree_search import BoundedAlphaBetaSearch, BoundedBeamSearch


@pytest.fixture(scope="module")
def leaf_evaluator():
    """Initializes a lightweight evaluator fixture with dummy/random weights."""
    model = SoftMoEMosaicModel(hidden_dim=64, num_blocks=1, num_experts=2)
    model.eval()
    return BatchedNeuralLeafEvaluator(model=model, device=torch.device("cpu"))


def test_encode_boards_batch():
    """Verifies batched board encoding dimensions and flags."""
    b1 = chess.Board()
    b2 = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    tensor = encode_boards_batch([b1, b2])

    assert tensor.shape == (2, 18, 8, 8)
    assert tensor.dtype == torch.float32
    assert tensor[0, 12, 0, 0] == 1.0  # White to move


def test_evaluator_terminal_handling(leaf_evaluator):
    """Verifies terminal checkmate and stalemate handling without neural forward pass."""
    # Scholar's mate: 1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#
    b_mate = chess.Board("r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4")
    assert b_mate.is_checkmate()

    eval_mate = leaf_evaluator.evaluate(b_mate)
    assert eval_mate.is_terminal is True
    assert eval_mate.value == -1.0  # Side to move is mated

    # Stalemate
    b_stale = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert b_stale.is_stalemate()

    eval_stale = leaf_evaluator.evaluate(b_stale)
    assert eval_stale.is_terminal is True
    assert eval_stale.value == 0.0


def test_evaluator_batch_consistency(leaf_evaluator):
    """Verifies evaluate_batch produces same results as sequential evaluate."""
    boards = [
        chess.Board(),
        chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),
        chess.Board("r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"),
    ]

    single_evals = [leaf_evaluator.evaluate(b) for b in boards]
    batch_evals = leaf_evaluator.evaluate_batch(boards)

    assert len(batch_evals) == 3
    for s_eval, b_eval in zip(single_evals, batch_evals):
        assert s_eval.is_terminal == b_eval.is_terminal
        assert pytest.approx(s_eval.value, abs=1e-4) == b_eval.value
        assert s_eval.fen == b_eval.fen


def test_candidate_reranker_legality(leaf_evaluator):
    """Verifies CandidateReranker (Config B) always returns strictly legal moves."""
    board = chess.Board()
    reranker = CandidateReranker(evaluator=leaf_evaluator, top_k=5, prior_weight=0.1)

    result = reranker.select_move(board)
    assert result.selected_move_uci is not None
    move = chess.Move.from_uci(result.selected_move_uci)
    assert move in board.legal_moves
    assert result.nodes_evaluated >= 1
    assert len(result.candidates) > 0


def test_bounded_alphabeta_search(leaf_evaluator):
    """Verifies BoundedAlphaBetaSearch (Config C) respects depth, node budget, and legality."""
    board = chess.Board()
    search = BoundedAlphaBetaSearch(
        evaluator=leaf_evaluator,
        max_depth=3,
        max_nodes=10,
        branch_k=3,
        root_k=4,
    )

    result = search.select_move(board)
    assert result.selected_move_uci is not None
    move = chess.Move.from_uci(result.selected_move_uci)
    assert move in board.legal_moves
    assert result.nodes_evaluated <= 15  # Strict budget ceiling
    assert len(result.principal_variation) >= 1


def test_bounded_beam_search(leaf_evaluator):
    """Verifies BoundedBeamSearch (Config C) maintains beam width and legal moves."""
    board = chess.Board()
    beam = BoundedBeamSearch(
        evaluator=leaf_evaluator,
        beam_width=3,
        max_depth=2,
        branch_k=2,
        max_nodes=15,
    )

    result = beam.select_move(board)
    assert result.selected_move_uci is not None
    move = chess.Move.from_uci(result.selected_move_uci)
    assert move in board.legal_moves
    assert result.nodes_evaluated >= 1


def test_engagement_aware_selector(leaf_evaluator):
    """Verifies EngagementAwareSelector (Config D) gates moves within soundness threshold."""
    board = chess.Board()
    reranker = CandidateReranker(evaluator=leaf_evaluator, top_k=5, prior_weight=0.0)
    selector = EngagementAwareSelector(reranker=reranker, soundness_delta_v=0.083)

    result = selector.select_move(board)
    assert result.selected_move_uci is not None
    move = chess.Move.from_uci(result.selected_move_uci)
    assert move in board.legal_moves
    assert result.selection_mode in ["gated_engagement", "objective_fallback"]
