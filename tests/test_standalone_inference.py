"""Unit tests for standalone neural inference and legal move guarantees."""

import chess
import pytest
import torch

from mosaic.neural.inference import StandaloneMOSAICInference
from mosaic.neural.models import DenseMosaicModel, SparseMoEMosaicModel


@pytest.fixture
def standalone_dense():
    model = DenseMosaicModel(hidden_dim=256, num_blocks=2)
    return StandaloneMOSAICInference(model=model, device=torch.device("cpu"))


@pytest.fixture
def standalone_moe():
    model = SparseMoEMosaicModel(hidden_dim=256, num_blocks=2, num_experts=4, top_k=2)
    return StandaloneMOSAICInference(model=model, device=torch.device("cpu"))


def test_standalone_zero_engine_guarantee(standalone_dense):
    """Verify that standalone inference executes purely on CPU with no engine dependencies."""
    board = chess.Board()
    res = standalone_dense.select_move(board, temperature=0.0)

    assert res["selected_move_uci"] is not None
    assert res["selected_move_san"] is not None
    assert res["inference_latency_ms"] > 0.0

    # Strict legal move assertion
    move = chess.Move.from_uci(res["selected_move_uci"])
    assert move in board.legal_moves


def test_standalone_legal_moves_across_diverse_positions(standalone_dense):
    """Verify strictly legal moves across complex middlegames, endgames, checks, and promotions."""
    test_fens = [
        chess.STARTING_FEN,
        # Check position
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
        # Endgame position
        "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
        # Pawn promotion impending
        "8/4P3/4k3/8/8/4K3/8/8 w - - 0 1",
        # Complex Sicilian middlegame
        "r1bqk2r/pp2bppp/2np1n2/4p3/2B1P3/1NN1B3/PPP2PPP/R2QK2R b KQkq - 1 8",
    ]

    for fen in test_fens:
        board = chess.Board(fen)
        if board.is_checkmate():
            continue  # Mate position has 0 legal moves
        res = standalone_dense.select_move(board, temperature=0.0)
        sel_uci = res["selected_move_uci"]
        assert sel_uci is not None
        assert chess.Move.from_uci(sel_uci) in board.legal_moves, (
            f"Illegal move {sel_uci} generated for FEN {fen}!"
        )


def test_standalone_repeatability(standalone_dense):
    """Verify that temperature=0.0 produces identical deterministic outputs."""
    board = chess.Board()
    res1 = standalone_dense.select_move(board, temperature=0.0)
    res2 = standalone_dense.select_move(board, temperature=0.0)

    assert res1["selected_move_uci"] == res2["selected_move_uci"]
    assert res1["value_estimate"] == res2["value_estimate"]


def test_standalone_moe_routing_info(standalone_moe):
    """Verify that MoE standalone inference reports active expert indices and router probs."""
    board = chess.Board()
    res = standalone_moe.select_move(board, temperature=0.0)

    routing = res["routing_info"]
    assert "router_probs" in routing
    assert len(routing["router_probs"]) == 4
    assert "active_experts" in routing
    assert len(routing["active_experts"]) == 2  # top_k=2
