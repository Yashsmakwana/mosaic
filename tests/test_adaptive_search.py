"""Unit and integration tests for MOSAIC Experiment 021 Adaptive Search Controllers."""

from pathlib import Path
import chess
import pytest
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.adaptive_search import (
    AdaptiveSignals,
    AdaptiveTacticalSearch,
    CombinedAdaptiveController,
    DisagreementController,
    TacticalComplexityController,
    extract_root_signals,
)
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator


@pytest.fixture
def evaluator():
    ckpt_path = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    if not ckpt_path.exists():
        pytest.skip(f"Checkpoint not found at {ckpt_path}")
    torch.set_num_threads(4)
    return BatchedNeuralLeafEvaluator.from_checkpoint(
        checkpoint_path=ckpt_path,
        model_class=SoftMoEMosaicModel,
        device=torch.device("cpu"),
    )


def test_extract_root_signals(evaluator):
    # Sharp tactical position with checks and captures
    fen = "r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 5"
    board = chess.Board(fen)
    root_eval = evaluator.evaluate(board)
    signals = extract_root_signals(board, root_eval, tactical_candidate_added=True)

    assert "policy_top1_uci" in signals
    assert "policy_margin_1_2" in signals
    assert "forcing_count" in signals
    assert signals["num_captures"] >= 0
    assert signals["num_checks"] >= 0
    assert signals["tactical_candidate_added"] is True
    assert 0.0 <= signals["policy_top1_prob"] <= 1.0


def test_controller_a_disagreement_decisions(evaluator):
    ctrl = DisagreementController()
    fen = chess.STARTING_FEN
    board = chess.Board(fen)
    search = AdaptiveTacticalSearch(evaluator=evaluator, controller=ctrl)
    res = search.select_move(board)

    assert res.selected_move_uci != ""
    assert res.selected_move_uci in [m.uci() for m in board.legal_moves]
    assert 25 <= res.allocated_budget <= 400
    assert res.total_nodes <= res.allocated_budget
    assert len(res.stopping_reason) > 0


def test_controller_b_tactical_complexity_decisions(evaluator):
    ctrl = TacticalComplexityController()
    # Quiet position
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    board = chess.Board(fen)
    search = AdaptiveTacticalSearch(evaluator=evaluator, controller=ctrl)
    res = search.select_move(board)

    assert res.selected_move_uci != ""
    assert res.selected_move_uci in [m.uci() for m in board.legal_moves]
    assert 25 <= res.allocated_budget <= 400
    assert res.total_nodes <= res.allocated_budget
    # Quiet positions should halt at lower tiers
    assert res.allocated_budget in [25, 50, 100]


def test_controller_c_combined_decisions(evaluator):
    ctrl = CombinedAdaptiveController()
    fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
    board = chess.Board(fen)
    search = AdaptiveTacticalSearch(evaluator=evaluator, controller=ctrl)
    res = search.select_move(board)

    assert res.selected_move_uci != ""
    assert res.selected_move_uci in [m.uci() for m in board.legal_moves]
    assert 25 <= res.allocated_budget <= 400
    assert res.total_nodes <= res.allocated_budget
    assert res.latency_ms > 0.0


def test_in_check_triggers_expansion(evaluator):
    # Position where white is in check (Bb4+)
    fen = "rnbqk1nr/pppp1ppp/8/4p3/1b1PP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 1 4"
    board = chess.Board(fen)
    assert board.is_check()

    ctrl = TacticalComplexityController()
    search = AdaptiveTacticalSearch(evaluator=evaluator, controller=ctrl)
    res = search.select_move(board)

    # In-check positions must expand beyond minimum 25 nodes
    assert res.allocated_budget >= 50
    assert res.total_nodes <= res.allocated_budget
    assert res.signals.in_check is True
