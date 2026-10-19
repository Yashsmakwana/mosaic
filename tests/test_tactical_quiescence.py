"""Unit tests for Experiment 016 Quiescence Search, Tactical Search, and Controller safeguards."""

from pathlib import Path
import chess
import pytest
import torch

from mosaic.adaptive.signals import PositionSignals, extract_level0_signals
from mosaic.adaptive.tactical_controller import SelectiveTacticalController
from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.quiescence import (
    QuiescenceSearch,
    compute_material_balance_centipawns,
    compute_material_balance_normalized,
    mvv_lva_score,
)
from mosaic.search.tactical_search import TacticalBoundedSearch


@pytest.fixture(scope="module")
def evaluator():
    ckpt_path = Path("data/processed/experiments/011_dense_vs_moe/checkpoints/moe_soft.pt")
    assert ckpt_path.exists(), "MoE checkpoint missing"
    device = torch.device("cpu")
    return BatchedNeuralLeafEvaluator.from_checkpoint(ckpt_path, SoftMoEMosaicModel, device)


def test_material_balance_and_mvv_lva():
    # Standard initial board: equal material (0.0)
    b = chess.Board()
    assert compute_material_balance_centipawns(b) == 0.0
    assert compute_material_balance_normalized(b) == 0.0

    # White is up a queen
    b_up_queen = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert compute_material_balance_centipawns(b_up_queen) > 0.0

    # MVV-LVA: Pawn takes Queen has higher score than Pawn takes Pawn
    b_mvv = chess.Board("r1b1kbnr/pppp1ppp/8/4q3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
    move_p_takes_q = chess.Move.from_uci("e4e5")  # pawn takes queen
    move_quiet = chess.Move.from_uci("d2d3")
    assert mvv_lva_score(b_mvv, move_p_takes_q) > mvv_lva_score(b_mvv, move_quiet)


def test_quiescence_terminal_states():
    qs = QuiescenceSearch(max_q_depth=4, max_q_nodes=20)

    # Fool's mate: 1. f3 e5 2. g4 Qh4# (White is checkmated)
    b_mate = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert b_mate.is_checkmate()
    res = qs.search(b_mate)
    assert res.score == -1.0

    # Stalemate
    b_stale = chess.Board("k7/8/1Q6/8/8/8/8/7K b - - 0 1")
    assert b_stale.is_stalemate()
    res_stale = qs.search(b_stale)
    assert res_stale.score == 0.0


def test_quiescence_check_evasions():
    qs = QuiescenceSearch(max_q_depth=4, max_q_nodes=20, include_checks=True)

    # White in check by Black Queen
    b_check = chess.Board("rnb1kbnr/pppp1ppp/8/8/4q3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
    assert b_check.is_check()
    res = qs.search(b_check)
    assert res.nodes_evaluated > 0


def test_quiescence_depth_and_node_safeguards():
    # Test strict budget enforcement
    qs = QuiescenceSearch(max_q_depth=2, max_q_nodes=5, include_checks=True, max_check_depth=1)
    b = chess.Board("2r2rk1/pbq1bppp/8/8/2p1N3/P1Bn2P1/2Q2PBP/1R3RK1 w - - 4 24")
    res = qs.search(b)
    assert res.nodes_evaluated <= 6
    assert res.depth_reached <= 2


def test_tactical_bounded_search_modes(evaluator):
    b = chess.Board("2r2rk1/pbq1bppp/8/8/2p1N3/P1Bn2P1/2Q2PBP/1R3RK1 w - - 4 24")

    # Mode 1: Baseline search (no quiescence, no candidate expansion)
    ts_base = TacticalBoundedSearch(evaluator=evaluator, enable_quiescence=False, expand_tactical_candidates=False)
    res_base = ts_base.select_move(b)
    assert res_base.selected_move_uci in [m.uci() for m in b.legal_moves]
    assert res_base.quiescence_nodes == 0

    # Mode 2: Tactical search with Quiescence on Checks & Captures + Candidate Expansion
    ts_tactical = TacticalBoundedSearch(
        evaluator=evaluator,
        enable_quiescence=True,
        qsearch_include_checks=True,
        expand_tactical_candidates=True,
        tactical_leaf_eval=True,
    )
    res_tactical = ts_tactical.select_move(b)
    assert res_tactical.selected_move_uci == "b1b7"  # Finds winning sacrifice Rxb7!
    assert res_tactical.selected_move_uci in [m.uci() for m in b.legal_moves]


def test_selective_tactical_controller():
    ctrl = SelectiveTacticalController(
        tension_threshold=0.15,
        margin_threshold_l0=0.08,
        quiet_tension_l1=0.12,
        force_tactical_on_checks=True,
    )

    # 1. Quiet position -> halts at Level 1
    sig_l0_quiet = PositionSignals(
        policy_entropy=3.10,
        policy_margin=0.04,
        policy_top1_prob=0.30,
        challenge_proxy=0.45,
        root_value=0.10,
        abs_root_value=0.10,
        is_check=0.0,
        legal_moves_count=30,
        capture_count=2,
        tactical_tension=0.06,
        checks_given_count=0,
        has_forcing_checks=0.0,
    )
    sig_l1_quiet = PositionSignals(
        policy_entropy=3.10,
        policy_margin=0.09,
        policy_top1_prob=0.30,
        challenge_proxy=0.45,
        root_value=0.10,
        abs_root_value=0.10,
        is_check=0.0,
        legal_moves_count=30,
        capture_count=2,
        tactical_tension=0.08,
        checks_given_count=0,
        has_forcing_checks=0.0,
        value_margin_1_2=0.045,
        pv_disagreement=0.0,
    )
    dec_quiet = ctrl.evaluate_escalation(sig_l0_quiet, sig_l1_quiet)
    assert dec_quiet.selected_level == 1
    assert not dec_quiet.tactical_trigger_active

    # 2. Position with forcing checks -> escalates to Level 2 tactical
    sig_tactical = PositionSignals(
        policy_entropy=3.40,
        policy_margin=0.02,
        policy_top1_prob=0.20,
        challenge_proxy=0.65,
        root_value=0.05,
        abs_root_value=0.05,
        is_check=0.0,
        legal_moves_count=30,
        capture_count=8,
        tactical_tension=0.26,
        checks_given_count=2,
        has_forcing_checks=1.0,
        value_margin_1_2=0.010,
        pv_disagreement=1.0,
    )
    dec_tactical = ctrl.evaluate_escalation(sig_tactical, sig_tactical)
    assert dec_tactical.selected_level == 2
    assert dec_tactical.tactical_trigger_active
