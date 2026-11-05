"""Unit and regression tests for EXP-036: Tactical Volatility Gating, Quiescence Deadline Integrity & Positional Coordination."""

import hashlib
import json
from pathlib import Path
import pytest
import chess

from experiments.exp036.mosaic_volatility_gating_engine import (
    MosaicVolatilityGatingEngine,
    TacticalVolatilityEstimator,
    ClosedStructureCoordinator,
    UniversalDeadlineManager,
    MAPElitesGrid,
    CandidateProfile,
)


def test_checkpoint_sha256():
    """Verify that the certified MOSAIC v1.0.0 model checkpoint remains byte-exact."""
    ckpt_path = Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")
    assert ckpt_path.exists(), f"Checkpoint missing at {ckpt_path}"
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    expected_sha = "77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a"
    assert sha == expected_sha, f"Checkpoint hash mismatch: {sha} vs {expected_sha}"


def test_game24_ply6_recapture_resolution():
    """Verify that Game 24 Ply 6 blunder (pruning exd5/Nxd5) is completely resolved by corrected Tier-2 drop."""
    # FEN at Game 24 Ply 6: White knight on d5 attacking f6 knight
    fen = "r1bqkb1r/pp1n1ppp/4pn2/3N4/Q1PP4/8/PP2PPPP/R1B1KBNR b KQkq - 0 6"
    board = chess.Board(fen)

    # 1. Under Arm A (buggy Tier 2): exd5 computes an artificial drop and is pruned
    eng_a = MosaicVolatilityGatingEngine(arm_id="Arm_A")
    m_recapture = chess.Move.from_uci("e6d5")
    _, sr_a, ip_a, _, _ = eng_a._evaluate_two_tier_risk(board, m_recapture)
    assert sr_a > 0.80, f"Expected buggy Arm A to compute high soft risk for exd5, got {sr_a}"

    # 2. Under Arm I (corrected Tier 2): exd5 computes zero drop and is qualified
    eng_i = MosaicVolatilityGatingEngine(arm_id="Arm_I")
    _, sr_i, ip_i, _, ts_i = eng_i._evaluate_two_tier_risk(board, m_recapture)
    assert sr_i < 0.35, f"Expected corrected Arm I to qualify exd5 with low risk, got {sr_i}"
    assert ip_i is False, "Expected exd5 not to be prohibited in Arm I"

    # Select move under Arm I: must choose a sound recapture, NOT c7c5??
    res = eng_i.select_move(board, explicit_budget_ms=300.0)
    assert res["move_uci"] in ["e6d5", "f6d5"], f"Expected recapture exd5 or Nxd5, got {res['move_uci']}"
    assert res["move_uci"] != "c7c5", "Arm I must never play the catastrophic blunder c5??"


def test_sound_sacrifice_opera():
    """Verify that Morphy Opera Queen sacrifice (b3b8) is verified and selected in Arm I."""
    fen = "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 17"
    board = chess.Board(fen)
    eng = MosaicVolatilityGatingEngine(arm_id="Arm_I", min_budget_ms=300.0)
    res = eng.select_move(board, explicit_budget_ms=300.0)
    assert res["move_uci"] == "b3b8", f"Expected b3b8, got {res['move_uci']}"
    assert res["is_sound_sacrifice"] is True, "Expected is_sound_sacrifice to be True"
    assert res["tactical_state"] == "SOUND_SACRIFICE", f"Expected SOUND_SACRIFICE, got {res['tactical_state']}"


def test_unsound_sacrifice_refutation():
    """Verify that unsound sacrifice traps (Bxf7+ and f7f5) are rejected as VERIFIED_REFUTATION."""
    eng = MosaicVolatilityGatingEngine(arm_id="Arm_I", min_budget_ms=300.0)

    # 1. Pseudo-sacrifice trap c4f7 (Bxf7+)
    b1 = chess.Board("r1bqk2r/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4")
    m1 = chess.Move.from_uci("c4f7")
    hr1, sr1, ip1, iss1, ts1 = eng._evaluate_two_tier_risk(b1, m1)
    assert ts1 == "VERIFIED_REFUTATION", f"Expected VERIFIED_REFUTATION for c4f7, got {ts1}"
    assert iss1 is False, "Expected c4f7 to be unsound"

    # 2. Damiano blunder f7f5
    b2 = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2")
    m2 = chess.Move.from_uci("f7f5")
    hr2, sr2, ip2, iss2, ts2 = eng._evaluate_two_tier_risk(b2, m2)
    assert ts2 == "VERIFIED_REFUTATION", f"Expected VERIFIED_REFUTATION for f7f5, got {ts2}"
    assert iss2 is False, "Expected f7f5 to be unsound"


def test_tactical_volatility_estimator():
    """Verify Tactical Volatility Index correctly discriminates quiet vs volatile positions."""
    # Quiet opening position
    b_quiet = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    v_quiet = TacticalVolatilityEstimator.compute(b_quiet)
    assert 0.0 <= v_quiet <= 0.40, f"Expected quiet position to have V <= 0.40, got {v_quiet}"

    # Highly volatile tactical position with check and multiple hanging pieces
    b_volatile = chess.Board("r1bqkb1r/pppp1Bpp/2n5/4p3/4n3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 0 5")
    v_volatile = TacticalVolatilityEstimator.compute(b_volatile)
    assert v_volatile > 0.40, f"Expected volatile position to have V > 0.40, got {v_volatile}"


def test_closed_structure_coordinator():
    """Verify closed pawn center detection and bounded adjustment."""
    # Classical QGD position with locked central pawns
    b_qgd = chess.Board("rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N1P3/PP3PPP/R1BQKBNR b KQkq - 0 4")
    assert ClosedStructureCoordinator.is_closed_center(b_qgd) is True

    adj = ClosedStructureCoordinator.compute_positional_adjustment(b_qgd)
    assert -45.0 <= adj <= 45.0, f"Positional adjustment {adj} must be bounded in [-45, +45]"

    # Open Sicilian position: not closed center
    b_open = chess.Board("rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    assert ClosedStructureCoordinator.is_closed_center(b_open) is False
    assert ClosedStructureCoordinator.compute_positional_adjustment(b_open) == 0.0


def test_deadline_enforcement():
    """Verify that UniversalDeadlineManager enforces strict termination within budget."""
    fen = "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5"
    board = chess.Board(fen)
    eng = MosaicVolatilityGatingEngine(arm_id="Arm_I", min_budget_ms=200.0)
    res = eng.select_move(board, explicit_budget_ms=200.0)
    assert res["latency_ms"] <= 300.0, f"Expected latency <= 300ms on 200ms budget, got {res['latency_ms']}"
    assert res["move_uci"] is not None


def test_all_arms_initialization():
    """Verify that all 10 preregistered arms initialize cleanly and execute a move."""
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    board = chess.Board(fen)
    arms = ["Arm_A", "Arm_B", "Arm_C", "Arm_D", "Arm_E", "Arm_F", "Arm_G", "Arm_H", "Arm_I", "Arm_J"]
    for arm in arms:
        eng = MosaicVolatilityGatingEngine(arm_id=arm, min_budget_ms=100.0)
        res = eng.select_move(board, explicit_budget_ms=100.0)
        assert res["move_uci"] is not None, f"Arm {arm} failed to return a move"
        assert res["arm_id"] == arm
