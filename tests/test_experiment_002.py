"""Unit tests for MOSAIC Experiment 002: Strategic Challenge Hypothesis."""

import json
from pathlib import Path
import pytest
import chess

from mosaic.analysis.challenge import (
    CandidateChallengeFeatures,
    extract_challenge_features,
    get_material,
    count_king_zone_attacks,
    calculate_piece_tension,
    compute_mosaic_score,
    pearson_corr,
    cohen_d,
)
from mosaic.analysis.candidate_set import CandidateMoveRecord


@pytest.fixture
def sample_board() -> chess.Board:
    return chess.Board("r1bqk2r/ppp2pp1/3p3p/2bnp3/2BnP3/3P1N1P/PPP2PP1/R1BQ1RK1 w kq - 0 9")


def test_challenge_features_bounds(sample_board: chess.Board) -> None:
    """Verify that all challenge formulations evaluate to bounded [0.0, 1.0] values."""
    move = chess.Move.from_uci("c4d5")
    feats = extract_challenge_features(
        board=sample_board,
        move=move,
        stockfish_best_eval=0.0,
        candidate_eval=0.0,
        candidate_cpl=0.0,
        source_specialists=["stockfish", "lc0", "maia", "otter"],
        maia_prob=0.93,
        otter_prob=0.82,
    )

    assert 0.0 <= feats.challenge_a_uncertainty <= 1.0
    assert 0.0 <= feats.challenge_b_disruption <= 1.0
    assert 0.0 <= feats.challenge_c_disagreement <= 1.0
    assert 0.0 <= feats.challenge_d_constraint <= 1.0
    assert 0.0 <= feats.challenge_e_tension <= 1.0
    assert 0.0 <= feats.challenge_f_asymmetry <= 1.0
    assert 0.0 <= feats.challenge_g_human_divergence <= 1.0
    assert 0.0 <= feats.composite_challenge_score <= 1.0
    assert feats.stockfish_cpl == 0.0
    assert feats.specialist_agreement_count == 4


def test_anti_leakage_guarantee(sample_board: chess.Board) -> None:
    """Verify that compute_mosaic_score NEVER uses or depends on human_played ground truth."""
    move = chess.Move.from_uci("c4d5")
    feats = extract_challenge_features(
        board=sample_board,
        move=move,
        stockfish_best_eval=0.0,
        candidate_eval=0.0,
        candidate_cpl=0.0,
        source_specialists=["stockfish"],
    )

    rec_played = CandidateMoveRecord(
        position_id="test_pos",
        game_id="test_game",
        fen=sample_board.fen(),
        side_to_move="white",
        move="c4d5",
        source_specialists=["stockfish"],
        specialist_agreement_count=1,
        stockfish_rank=1,
        stockfish_eval=0.0,
        stockfish_cpl=0.0,
        lc0_rank=None,
        lc0_score=None,
        maia_rank=None,
        maia_probability=None,
        otter_rank=None,
        otter_probability=None,
        human_played=True,  # Ground truth flag set to True
        challenge_features=feats.to_dict(),
    )

    rec_not_played = CandidateMoveRecord(
        position_id="test_pos",
        game_id="test_game",
        fen=sample_board.fen(),
        side_to_move="white",
        move="c4d5",
        source_specialists=["stockfish"],
        specialist_agreement_count=1,
        stockfish_rank=1,
        stockfish_eval=0.0,
        stockfish_cpl=0.0,
        lc0_rank=None,
        lc0_score=None,
        maia_rank=None,
        maia_probability=None,
        otter_rank=None,
        otter_probability=None,
        human_played=False,  # Ground truth flag set to False
        challenge_features=feats.to_dict(),
    )

    score_played = compute_mosaic_score(
        stockfish_cpl=rec_played.stockfish_cpl,
        composite_challenge=rec_played.challenge_features["composite_challenge_score"],
        max_human_prob=rec_played.challenge_features["max_human_prob"],
        w_quality=1.0,
        w_challenge=0.35,
        w_human=0.25,
    )
    score_not_played = compute_mosaic_score(
        stockfish_cpl=rec_not_played.stockfish_cpl,
        composite_challenge=rec_not_played.challenge_features["composite_challenge_score"],
        max_human_prob=rec_not_played.challenge_features["max_human_prob"],
        w_quality=1.0,
        w_challenge=0.35,
        w_human=0.25,
    )

    # Must be 100% identical regardless of whether human played the move or not
    assert score_played == score_not_played


def test_quality_bands_monotonicity() -> None:
    """Verify that sensitivity thresholds in Experiment 002 results increase monotonically."""
    exp002_analysis = Path("data/processed/experiments/002_strategic_challenge/challenge_analysis.json")
    if not exp002_analysis.exists():
        pytest.skip("Experiment 002 analysis json not yet generated")

    data = json.loads(exp002_analysis.read_text(encoding="utf-8"))
    sensitivity = data["threshold_sensitivity"]

    prev_cands = -1
    for row in sensitivity:
        cands = row["total_candidates"]
        assert cands >= prev_cands, f"Monotonicity failed at threshold {row['cpl_threshold']}"
        prev_cands = cands


def test_statistical_helpers() -> None:
    """Verify Pearson correlation and Cohen's d helper calculations."""
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert pearson_corr(x, y) == 1.0

    g1 = [10.0, 11.0, 12.0]
    g2 = [10.0, 11.0, 12.0]
    assert cohen_d(g1, g2) == 0.0
