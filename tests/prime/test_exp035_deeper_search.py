"""Unit and regression tests for EXP-035: Deeper Search, Selective Pruning & Sacrifice Verification."""

import hashlib
from pathlib import Path
import pytest
import chess

from experiments.exp035.mosaic_deeper_search_engine import (
    MosaicDeeperSearchEngine,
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


def test_sound_sacrifice_opera():
    """Verify that Morphy Opera Queen sacrifice (b3b8) is rescued as SOUND_SACRIFICE in Arm I."""
    fen = "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 17"
    board = chess.Board(fen)
    eng = MosaicDeeperSearchEngine(arm_id="Arm_I", min_budget_ms=300.0)
    res = eng.select_move(board, explicit_budget_ms=300.0)
    assert res["move_uci"] == "b3b8", f"Expected b3b8, got {res['move_uci']}"
    assert res["is_sound_sacrifice"] is True, "Expected is_sound_sacrifice to be True"
    assert res["tactical_state"] == "SOUND_SACRIFICE", f"Expected SOUND_SACRIFICE, got {res['tactical_state']}"


def test_unsound_sacrifice_refutation():
    """Verify that unsound sacrifice traps (Bxf7+ and f7f5) are rejected as VERIFIED_REFUTATION."""
    eng = MosaicDeeperSearchEngine(arm_id="Arm_I", min_budget_ms=300.0)

    # 1. Pseudo-sacrifice trap c4f7 (Bxf7+)
    b1 = chess.Board("r1bqk2r/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4")
    m1 = chess.Move.from_uci("c4f7")
    hr, sr, ip, iss, ts = eng._evaluate_two_tier_risk(b1, m1)
    assert ts == "VERIFIED_REFUTATION", f"Expected VERIFIED_REFUTATION for c4f7, got {ts}"
    assert iss is False, "Expected c4f7 to be unsound"

    # 2. Damiano blunder f7f5
    b2 = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2")
    m2 = chess.Move.from_uci("f7f5")
    hr2, sr2, ip2, iss2, ts2 = eng._evaluate_two_tier_risk(b2, m2)
    assert ts2 == "VERIFIED_REFUTATION", f"Expected VERIFIED_REFUTATION for f7f5, got {ts2}"
    assert iss2 is False, "Expected f7f5 to be unsound"


def test_immediate_mate_in_1():
    """Verify 100% conversion of immediate mate in 1."""
    fen = "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5"
    board = chess.Board(fen)
    eng = MosaicDeeperSearchEngine(arm_id="Arm_I", min_budget_ms=100.0)
    res = eng.select_move(board, explicit_budget_ms=100.0)
    assert res["move_uci"] == "f3f7", f"Expected f3f7, got {res['move_uci']}"
    assert res["score_cp"] >= 99990.0, f"Expected mate score, got {res['score_cp']}"


def test_zugzwang_safety_guard():
    """Verify that is_zugzwang_danger activates when side to move has only King and Pawns."""
    eng = MosaicDeeperSearchEngine(arm_id="Arm_I")
    # Pure King and Pawn endgame
    b_pawn = chess.Board("8/8/4k3/4p3/4P3/4K3/8/8 w - - 0 1")
    assert eng._is_zugzwang_danger(b_pawn) is True

    # Position with minor piece
    b_piece = chess.Board("8/8/4k3/4p3/4P3/4K3/5N2/8 w - - 0 1")
    assert eng._is_zugzwang_danger(b_piece) is False


def test_map_elites_grid_coverage():
    """Verify MAP-Elites grid insertion and diversity selection."""
    grid = MAPElitesGrid(dim_x=4, dim_y=4)
    c1 = CandidateProfile(
        move=chess.Move.from_uci("e2e4"),
        fitness=100.0,
        behavior_coords=(0.2, 0.2),
    )
    c2 = CandidateProfile(
        move=chess.Move.from_uci("d2d4"),
        fitness=90.0,
        behavior_coords=(0.8, 0.8),
    )
    grid.insert(c1)
    grid.insert(c2)
    assert grid.get_coverage() == 2 / 16
    selected = grid.select_diverse_elite(root_leader_move=chess.Move.from_uci("e2e4"), novelty_weight=25.0)
    assert selected.move == chess.Move.from_uci("d2d4"), "Expected diverse elite to be selected"


def test_deadline_enforcement():
    """Verify that engine respects explicit wall-clock budget without hanging."""
    fen = "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5"
    board = chess.Board(fen)
    eng = MosaicDeeperSearchEngine(arm_id="Arm_I")
    res = eng.select_move(board, explicit_budget_ms=100.0)
    assert res["latency_ms"] <= 200.0, f"Expected latency <= 200ms, got {res['latency_ms']}ms"
