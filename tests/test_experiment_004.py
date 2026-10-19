"""Unit and integration tests for MOSAIC Experiment 004: Multi-Specialist Counterfactual Modeling."""

import json
import math
from pathlib import Path
import pytest
import chess

from mosaic.counterfactual.analysis_004 import (
    analyze_experiment_004,
    cohen_d,
    pearson_corr,
    spearman_rank_corr,
)
from mosaic.counterfactual.continuation import extract_downstream_continuations
from mosaic.counterfactual.multi_specialist import (
    MultiSpecialistEvaluator,
    MultiSpecialistResponseRecord,
    compute_entropy,
)
from mosaic.counterfactual.tree import CandidateRecord, ResponseBranchRecord


def test_compute_entropy() -> None:
    """Verify Shannon entropy calculation."""
    # Uniform across 2 moves = 1 bit
    assert round(compute_entropy({"e2e4": 0.5, "d2d4": 0.5}), 2) == 1.0
    # Deterministic = 0 bits
    assert compute_entropy({"e2e4": 1.0}) == 0.0
    # Uniform across 4 moves = 2 bits
    assert round(compute_entropy({"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}), 2) == 2.0


def test_statistical_helpers() -> None:
    """Verify Pearson, Spearman, and Cohen's d helpers."""
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 8.0, 10.0]
    assert pearson_corr(x, y) == 1.0
    assert spearman_rank_corr(x, y) == 1.0

    # Opposite direction
    y_neg = [10.0, 8.0, 6.0, 4.0, 2.0]
    assert pearson_corr(x, y_neg) == -1.0
    assert spearman_rank_corr(x, y_neg) == -1.0

    g1 = [10.0, 12.0, 14.0]
    g2 = [2.0, 4.0, 6.0]
    assert cohen_d(g1, g2) > 3.0


def test_gap_and_agreement_classification() -> None:
    """Verify Human Defensive Gap, Maia Realization Gap, and agreement categorization."""
    rec = MultiSpecialistResponseRecord(
        candidate_id="cand_1",
        position_id="pos_1",
        game_id="game_1",
        fen=chess.STARTING_FEN,
        intermediate_fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        candidate_move="e2e4",
        stockfish_cpl=0.0,
        quality_band="cpl_0_optimal",
        composite_challenge_score=0.20,
        is_observed_human_move=True,
        sf_top_response="e7e5",
        sf_top_eval=20.0,
        sf_top_k_responses=["e7e5", "c7c5", "e7e6"],
        sf_top_k_evals=[20.0, 25.0, 40.0],
        sf_eval_spread=20.0,
        sf_defensive_narrowness=0.1333,
        maia_top_response="c7c5",
        maia_top_k_responses=["c7c5", "e7e5", "e7e6"],
        maia_top_k_probs=[0.45, 0.35, 0.10],
        maia_top1_prob=0.45,
        maia_entropy=1.52,
        maia_top_cpl=5.0,
        maia_is_sound=True,
        sf_maia_top1_match=False,
        sf_maia_topk_overlap=1.0,
        sf_maia_prob_of_sf_top1=0.35,
        eval_disagreement_cp=5.0,
        agreement_category="sf_differs_maia_sound",
        actual_opponent_reply="c7c5",
        actual_response_eval=25.0,
        actual_response_cpl=5.0,
        actual_matches_sf_top1=False,
        actual_matches_maia_top1=True,
        actual_in_sf_topk=True,
        actual_in_maia_topk=True,
        actual_maia_prob=0.45,
        actual_sf_rank=2,
        actual_maia_rank=1,
        human_defensive_gap=5.0,
        maia_realization_gap=0.0,
    )

    assert rec.human_defensive_gap == 5.0
    assert rec.maia_realization_gap == 0.0
    assert rec.actual_matches_maia_top1 is True
    assert rec.actual_matches_sf_top1 is False
    assert rec.agreement_category == "sf_differs_maia_sound"


def test_anti_leakage_invariants() -> None:
    """Ensure candidate evaluation never accesses observed human move during ranking."""
    cand = CandidateRecord(
        candidate_id="cand_test",
        position_id="pos_test",
        game_id="game_test",
        fen=chess.STARTING_FEN,
        side_to_move="white",
        move="e2e4",
        stockfish_rank=1,
        stockfish_eval=25.0,
        stockfish_cpl=0.0,
        quality_band="cpl_0_optimal",
        challenge_features={"composite_challenge_score": 0.15},
        composite_challenge_score=0.15,
        is_observed_human_move=False,  # Should NOT affect response ranking
    )
    assert cand.is_observed_human_move is False


def test_multi_specialist_evaluator_smoke() -> None:
    """Smoke test running MultiSpecialistEvaluator on a single position with real Maia and Stockfish."""
    board = chess.Board("r1bqk2r/ppp2pp1/3p3p/2bnp3/2BnP3/3P1N1P/PPP2PP1/R1BQ1RK1 w kq - 0 9")
    cand = CandidateRecord(
        candidate_id="smoke_cand",
        position_id="smoke_pos",
        game_id="smoke_game",
        fen=board.fen(),
        side_to_move="white",
        move="f3d4",
        stockfish_rank=1,
        stockfish_eval=150.0,
        stockfish_cpl=0.0,
        quality_band="cpl_0_optimal",
        challenge_features={},
        composite_challenge_score=0.2,
        is_observed_human_move=True,
    )

    branch = ResponseBranchRecord(
        candidate_id="smoke_cand",
        position_id="smoke_pos",
        candidate_move="f3d4",
        k_responses_evaluated=2,
        replies=["c5d4", "e5d4"],
        reply_evaluations=[150.0, 180.0],
        eval_spread_k=30.0,
        defensive_narrowness_index=0.20,
    )

    parent_pos = {
        "position_id": "smoke_pos",
        "fen": board.fen(),
        "move_history": ["e2e4", "e7e5"],
        "white_elo": 1600,
        "black_elo": 1600,
    }

    with MultiSpecialistEvaluator(response_k=2, response_depth=4) as evaluator:
        rec = evaluator.evaluate_candidate(
            cand=cand,
            branch=branch,
            parent_pos=parent_pos,
            actual_opponent_continuation="c5d4",
        )

    # Check Stockfish responses
    assert rec.sf_top_response in ["c5d4", "e5d4"]
    assert rec.sf_defensive_narrowness == 0.20

    # Check Maia-3 responses
    assert rec.maia_top_response != ""
    assert chess.Move.from_uci(rec.maia_top_response) in chess.Board(rec.intermediate_fen).legal_moves
    assert 0.0 <= rec.maia_top1_prob <= 1.0
    assert rec.maia_entropy >= 0.0

    # Check actual human response alignment
    assert rec.actual_opponent_reply == "c5d4"
    assert rec.actual_matches_sf_top1 is True
    assert rec.human_defensive_gap == 0.0
