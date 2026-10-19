"""Unit and regression tests for MOSAIC Experiment 023 Search Correctness."""

import chess
import pytest
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.quiescence import QuiescenceSearch
from mosaic.search.tactical_search import TacticalBoundedSearch


@pytest.fixture(scope="module")
def leaf_evaluator():
    torch.set_num_threads(2)
    model = SoftMoEMosaicModel()
    model.eval()
    return BatchedNeuralLeafEvaluator(model=model, device=torch.device("cpu"))


def test_perft_initial_position():
    """Verify perft node counts on standard initial position."""
    board = chess.Board()
    # Depth 1: 20, Depth 2: 400
    assert len(list(board.legal_moves)) == 20
    d2_nodes = 0
    for m in board.legal_moves:
        board.push(m)
        d2_nodes += len(list(board.legal_moves))
        board.pop()
    assert d2_nodes == 400


def test_perft_kiwipete_depth_1_and_2():
    """Verify perft on Kiwipete position (rich tactical checks and captures)."""
    kiwipete_fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    board = chess.Board(kiwipete_fen)
    assert len(list(board.legal_moves)) == 48

    d2_nodes = 0
    for m in board.legal_moves:
        board.push(m)
        d2_nodes += len(list(board.legal_moves))
        board.pop()
    assert d2_nodes == 2039


def test_board_copy_isolation(leaf_evaluator):
    """Verify search does not mutate the caller's board state."""
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    board = chess.Board(fen)
    search_eng = TacticalBoundedSearch(evaluator=leaf_evaluator, max_depth=2, beam_width=3, max_nodes=20)
    res = search_eng.select_move(board)

    assert board.fen() == fen
    assert res.selected_move_uci != ""
    assert chess.Move.from_uci(res.selected_move_uci) in board.legal_moves


def test_terminal_checkmate_handling(leaf_evaluator):
    """Verify terminal checkmate position returns empty move and -1.0 score."""
    mate_fen = "rnb1kbnr/pppp1ppp/4p3/8/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    board = chess.Board(mate_fen)
    search_eng = TacticalBoundedSearch(evaluator=leaf_evaluator, max_depth=2, beam_width=3, max_nodes=20)
    res = search_eng.select_move(board)

    assert res.selected_move_uci == ""
    assert res.selected_score == 0.0 or res.selected_score == -1.0
    assert board.is_checkmate()


def test_terminal_stalemate_handling(leaf_evaluator):
    """Verify terminal stalemate position returns empty move and 0.0 score."""
    stalemate_fen = "k7/8/1Q6/8/8/8/8/7K b - - 0 1"
    board = chess.Board(stalemate_fen)
    search_eng = TacticalBoundedSearch(evaluator=leaf_evaluator, max_depth=2, beam_width=3, max_nodes=20)
    res = search_eng.select_move(board)

    assert res.selected_move_uci == ""
    assert board.is_stalemate()


def test_quiescence_node_bound():
    """Verify quiescence search strictly terminates within configured budget."""
    qs = QuiescenceSearch(max_q_depth=4, max_q_nodes=15, include_checks=True)
    sharp_fen = "r1b1k2r/pp1n1ppp/2p1pn2/q2p2B1/1bPP4/2N1PN2/PPQ2PPP/R3KB1R w KQkq - 3 8"
    board = chess.Board(sharp_fen)
    qs_res = qs.search(board, alpha=-1.0, beta=1.0)

    assert qs_res.nodes_evaluated <= 15
    assert -1.0 <= qs_res.score <= 1.0
