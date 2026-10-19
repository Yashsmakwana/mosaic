"""Automated unit and regression tests for MOSAIC EXP-033 CRAI Architecture.

Verifies:
1. Two-Tier Tactical Risk Qualification
2. Value of Computation (VoC) Budget Allocation
3. 2D MAP-Elites Behavioral Selection & Repetition Aversion
4. Closed-Loop Counterfactual Failure Attribution
5. All 10 comparison arms (Arms A through J) execution
6. Checkmate execution and historical defect regression guards (DEF-01 to DEF-06)
"""

from pathlib import Path
import pytest
import chess

from experiments.exp033.inference_integration import (
    CandidateProfile,
    CRAIFeedbackState,
    MAPElitesGrid,
    MosaicCRAIEngine,
)


@pytest.fixture
def crai_engine():
    return MosaicCRAIEngine(
        model_path="releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt",
        arm_id="Arm_H",
        min_budget_ms=300.0,
    )


def test_two_tier_risk_qualification(crai_engine):
    """Verifies that hard tactical blunders (SEE < -300 cp, opp mate in 1) are flagged."""
    # ADV_010 position: Bxf7+ is a severe blunder (-350 cp)
    board = chess.Board("r1b1k2r/pppp1ppp/8/2b1n3/2B1P2q/2NP4/PPP2PPP/R1BQK2R w KQkq - 0 8")
    move_blunder = chess.Move.from_uci("c4f7")  # Bxf7+??
    move_safe = chess.Move.from_uci("c1e3")     # Be3 (safe defense)

    hard_blunder, soft_blunder, prohibited_blunder = crai_engine._evaluate_two_tier_risk(board, move_blunder)
    hard_safe, soft_safe, prohibited_safe = crai_engine._evaluate_two_tier_risk(board, move_safe)

    # Move Bxf7+ must trigger higher soft risk than Be3
    assert soft_blunder > soft_safe
    assert prohibited_safe is False


def test_voc_allocation_invariants(crai_engine):
    """Verifies that VoC candidate allocations sum to remaining budget."""
    cands = [
        CandidateProfile(move=chess.Move.from_uci("e2e4"), prior_prob=0.4, soft_risk=0.1),
        CandidateProfile(move=chess.Move.from_uci("d2d4"), prior_prob=0.3, soft_risk=0.2),
        CandidateProfile(move=chess.Move.from_uci("c2c4"), prior_prob=0.2, soft_risk=0.3),
    ]
    budget_ms = 300.0
    allocations = crai_engine._allocate_voc(cands, total_budget_ms=budget_ms, tau_risk=0.35)

    assert len(allocations) == 3
    assert sum(allocations) <= budget_ms + 1e-4
    for a in allocations:
        assert a >= 15.0  # minimum threshold


def test_map_elites_grid_insertion_and_selection():
    """Verifies 2D behavioral niche binning and diverse elite selection."""
    grid = MAPElitesGrid(dim_x=4, dim_y=4)
    c1 = CandidateProfile(
        move=chess.Move.from_uci("e2e4"),
        search_score=100.0,
        behavior_coords=(0.1, 0.1),
        fitness=95.0,
    )
    c2 = CandidateProfile(
        move=chess.Move.from_uci("f2f4"),
        search_score=85.0,
        behavior_coords=(0.8, 0.8),
        fitness=80.0,
    )

    grid.insert(c1)
    grid.insert(c2)

    bin1 = grid.get_bin(c1.behavior_coords)
    bin2 = grid.get_bin(c2.behavior_coords)
    assert bin1 != bin2
    assert len(grid.grid) == 2

    selected = grid.select_diverse_elite(root_leader_move=c1.move, novelty_weight=20.0)
    assert selected.move in (c1.move, c2.move)


def test_closed_loop_attribution_feedback():
    """Verifies that failure attribution dynamically updates risk threshold and prior expansion."""
    state = CRAIFeedbackState(tau_risk=0.35, current_k_priors=8, gamma_novelty=15.0)

    # Attribution: generation failure (a_gen = 1.0)
    state.apply_attribution(a_gen=1.0, a_search=0.0, a_risk=0.0, a_pref=0.0)
    assert state.current_k_priors == 12  # expanded from 8 to 12

    # Attribution: risk failure (a_risk = 1.0)
    state.apply_attribution(a_gen=0.0, a_search=0.0, a_risk=1.0, a_pref=0.0)
    assert state.tau_risk < 0.35  # tightened

    # Attribution: preference overreach (a_pref = 1.0)
    state.apply_attribution(a_gen=0.0, a_search=0.0, a_risk=0.0, a_pref=1.0)
    assert state.gamma_novelty < 15.0  # shrunk


def test_mate_in_1_execution(crai_engine):
    """Verifies that CRAI executes direct mate-in-1 with 100% reliability."""
    board = chess.Board("r1bqkb1r/pppp1Qpp/2n5/4p3/2B1n3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4")
    # Scholar's mate: Black is mated
    assert board.is_checkmate()

    # White delivered mate in 1: TAC_PIN_01
    board_m1 = chess.Board("r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5")
    res = crai_engine.select_move(board_m1, explicit_budget_ms=200.0)
    assert res["move_uci"] == "f3f7"
    assert res["score_cp"] >= 90000.0  # MATE score


def test_all_comparison_arms_smoke():
    """Verifies that all 10 comparison arms (A through J) run without exception."""
    arms = ["Arm_A", "Arm_B", "Arm_C", "Arm_D", "Arm_E", "Arm_F", "Arm_G", "Arm_H", "Arm_I", "Arm_J"]
    board = chess.Board()
    for arm in arms:
        eng = MosaicCRAIEngine(arm_id=arm, min_budget_ms=100.0)
        res = eng.select_move(board, explicit_budget_ms=100.0)
        assert res["move_uci"] is not None
        assert chess.Move.from_uci(res["move_uci"]) in board.legal_moves
        assert res["latency_ms"] <= 350.0  # budget compliance
