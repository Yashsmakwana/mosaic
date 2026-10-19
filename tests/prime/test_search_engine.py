"""Integration and correctness tests for MosaicPrimeEngine."""

from pathlib import Path
import time
import chess
import pytest

from mosaic.prime.prime_engine import MosaicPrimeEngine


@pytest.fixture(scope="module")
def engine():
    """Loads default MosaicPrimeEngine with certified model."""
    eng = MosaicPrimeEngine.load_default(
        base_dir=Path("releases/mosaic-v1.0.0"),
        min_budget_ms=1000.0,
        max_budget_ms=2500.0,  # Fast for unit tests
    )
    return eng


def test_engine_initialization_and_evaluation(engine):
    board = chess.Board()
    res = engine.select_move(board, explicit_budget_ms=1000.0)

    assert res["move_uci"] is not None
    assert chess.Move.from_uci(res["move_uci"]) in board.legal_moves
    assert res["depth_reached"] >= 1
    assert res["nodes_searched"] > 0
    assert res["total_nodes"] > 0
    # Budget compliance check (<= explicit_budget_ms + tolerance)
    assert res["latency_ms"] <= 1100.0
    assert res["latency_ms"] > 0.0


def test_terminal_state_handling(engine):
    # Checkmate: Scholar's mate
    board = chess.Board("r1bqkb1r/pppp1Qpp/2n5/4p3/2B1n3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4")
    assert board.is_checkmate()
    res = engine.select_move(board)
    assert res["is_game_over"] is True
    assert res["move_uci"] is None

    # Stalemate: King trapped with no legal moves
    board_sm = chess.Board("k7/8/1Q6/8/8/8/8/7K b - - 0 1")
    assert board_sm.is_stalemate()
    res_sm = engine.select_move(board_sm)
    assert res_sm["is_game_over"] is True
    assert res_sm["move_uci"] is None


def test_tactical_quiescence_avoid_scholar_mate(engine):
    # Position before Qxf7# if Black plays careless move
    # White: Bc4, Qf3 threatening Qxf7#
    # Black to move: must defend f7 or check White
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    res = engine.select_move(board, explicit_budget_ms=1000.0, mode="competitive")

    chosen_move = chess.Move.from_uci(res["move_uci"])
    # After chosen move, White playing Qxf7 should NOT be checkmate!
    board.push(chosen_move)
    qxf7 = chess.Move.from_uci("f3f7")
    if qxf7 in board.legal_moves:
        board.push(qxf7)
        assert not board.is_checkmate(), f"Engine chose move {res['move_uci']} which allows immediate Qxf7#"
        board.pop()
    board.pop()


def test_immediate_stop_interruption(engine):
    board = chess.Board()
    engine.budget_controller.request_stop()
    res = engine.select_move(board, explicit_budget_ms=5000.0)
    # Stop requested, so it should exit quickly
    assert res["move_uci"] is not None
    engine.budget_controller.reset_stop()
