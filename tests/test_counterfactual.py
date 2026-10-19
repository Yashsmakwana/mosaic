"""Unit tests for MOSAIC Counterfactual Dataset infrastructure."""

import json
from pathlib import Path
import pytest
import chess

from mosaic.counterfactual.sampling import (
    is_human_player,
    is_valid_time_control,
    select_game_plies,
)
from mosaic.counterfactual.tree import (
    CandidateRecord,
    CounterfactualTreeBuilder,
    classify_quality_band,
)
from mosaic.counterfactual.clustering import (
    LatentClusterer,
    simple_kmeans,
    standard_scale,
)
from mosaic.counterfactual.graph import CounterfactualGraph
from mosaic.counterfactual.validator import CounterfactualDatasetValidator


def test_sampling_filters() -> None:
    """Verify player bot filtering and time control validation."""
    assert is_human_player("MagnusCarlsen") is True
    assert is_human_player("Hikaru") is True
    assert is_human_player("Stockfish_Bot") is False
    assert is_human_player("Maia9_engine") is False
    assert is_human_player("leela_test") is False

    assert is_valid_time_control("300+0") is True
    assert is_valid_time_control("180+2") is True
    assert is_valid_time_control("60+0") is True
    assert is_valid_time_control("-") is False
    assert is_valid_time_control("") is False

    plies = select_game_plies(total_plies=60, positions_per_game=5)
    assert len(plies) == 5
    assert all(10 <= p <= 58 for p in plies)
    assert sorted(plies) == plies


def test_classify_quality_band() -> None:
    """Verify CPL quality band boundaries."""
    assert classify_quality_band(0.0) == "cpl_0_optimal"
    assert classify_quality_band(5.0) == "cpl_le_10"
    assert classify_quality_band(10.0) == "cpl_le_10"
    assert classify_quality_band(15.0) == "cpl_le_25"
    assert classify_quality_band(25.0) == "cpl_le_25"
    assert classify_quality_band(40.0) == "cpl_le_50"
    assert classify_quality_band(75.0) == "cpl_le_100"
    assert classify_quality_band(150.0) == "cpl_gt_100_blunder"


def test_latent_clustering() -> None:
    """Verify standard scale and k-means clustering."""
    data = [
        [10.0, 0.0],
        [11.0, 1.0],
        [100.0, 50.0],
        [102.0, 52.0],
    ]
    scaled, means, stds = standard_scale(data)
    assert len(scaled) == 4
    assert len(scaled[0]) == 2

    labels, centroids = simple_kmeans(scaled, k=2, seed=42)
    assert len(labels) == 4
    # Points 0 & 1 should cluster together; points 2 & 3 should cluster together
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]


def test_counterfactual_tree_smoke() -> None:
    """Smoke test for CounterfactualTreeBuilder on a single FEN."""
    test_pos = {
        "position_id": "smoke_test_pos",
        "game_id": "smoke_game",
        "ply": 16,
        "fen": "r1bqk2r/ppp2pp1/3p3p/2bnp3/2BnP3/3P1N1P/PPP2PP1/R1BQ1RK1 w kq - 0 9",
        "observed_human_move": "e4d5",
    }

    with CounterfactualTreeBuilder(root_depth=6, response_depth=4, response_k=2, max_candidates_per_pos=2) as builder:
        cands, trans, branches = builder.process_position(test_pos)

    assert len(cands) >= 2
    assert len(trans) >= 2
    assert len(branches) >= 1

    # Check candidate properties
    sf1 = next((c for c in cands if c.stockfish_rank == 1), None)
    assert sf1 is not None
    assert sf1.stockfish_cpl == 0.0

    # Check transitions
    for t in trans:
        assert t.position_id == "smoke_test_pos"
        assert t.opponent_reply_rank in [1, 2]
        assert chess.Board(t.intermediate_fen).is_valid()
        assert chess.Board(t.resulting_fen).is_valid()


def test_dataset_validator_pass() -> None:
    """Verify validator passes on consistent synthetic records."""
    pos = {
        "position_id": "test_pos_1",
        "fen": chess.STARTING_FEN,
    }
    cand = CandidateRecord(
        candidate_id="test_pos_1_e2e4",
        position_id="test_pos_1",
        game_id="g1",
        fen=chess.STARTING_FEN,
        side_to_move="white",
        move="e2e4",
        stockfish_rank=1,
        stockfish_eval=20.0,
        stockfish_cpl=0.0,
        quality_band="cpl_0_optimal",
        challenge_features={"composite_challenge_score": 0.25},
        composite_challenge_score=0.25,
        is_observed_human_move=True,
    )

    b = chess.Board()
    b.push_san("e4")
    inter_fen = b.fen()
    b.push_san("e5")
    res_fen = b.fen()

    from mosaic.counterfactual.tree import TransitionRecord, ResponseBranchRecord
    trans = TransitionRecord(
        transition_id="trans_1",
        position_id="test_pos_1",
        candidate_id="test_pos_1_e2e4",
        candidate_move="e2e4",
        intermediate_fen=inter_fen,
        opponent_reply="e7e5",
        opponent_reply_rank=1,
        opponent_reply_eval=-20.0,
        resulting_fen=res_fen,
        eval_before=20.0,
        eval_after_candidate=20.0,
        eval_after_reply=20.0,
        eval_delta_transition=0.0,
        material_delta_transition=0,
        opponent_mobility_before=20,
        opponent_mobility_after=29,
        mobility_delta_transition=9,
        gives_check=False,
        is_capture=False,
    )

    branch = ResponseBranchRecord(
        candidate_id="test_pos_1_e2e4",
        position_id="test_pos_1",
        candidate_move="e2e4",
        k_responses_evaluated=1,
        replies=["e7e5"],
        reply_evaluations=[20.0],
        eval_spread_k=0.0,
        defensive_narrowness_index=0.0,
    )

    validator = CounterfactualDatasetValidator()
    passed, errors, stats = validator.validate_dataset([pos], [cand], [trans], [branch])

    assert passed is True
    assert len(errors) == 0
    assert stats["total_positions"] == 1
    assert stats["total_transitions"] == 1
