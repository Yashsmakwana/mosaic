"""Unit and integration tests for MOSAIC Experiment 006: Time-Pressure Modeling."""

from pathlib import Path
import pytest
import chess

from mosaic.counterfactual.analysis_006 import analyze_experiment_006
from mosaic.counterfactual.policy_features import FORBIDDEN_LEAKAGE_FIELDS
from mosaic.counterfactual.time_specialist import (
    TimeAwareEvaluator,
    classify_time_pressure_tier,
    extract_effective_time,
)


def test_time_pressure_tier_classification():
    """Verify standard PGN TimeControl parsing into time-pressure regimes."""
    # Bullet / UltraBullet (< 180s effective)
    assert classify_time_pressure_tier("60+0") == "severe"
    assert classify_time_pressure_tier("0+1") == "severe"  # 0 + 40*1 = 40s
    assert classify_time_pressure_tier("60+1") == "severe"  # 60 + 40 = 100s
    assert classify_time_pressure_tier("120+0") == "severe"

    # Blitz (180s <= effective < 480s)
    assert classify_time_pressure_tier("180+0") == "moderate"
    assert classify_time_pressure_tier("240+0") == "moderate"
    assert classify_time_pressure_tier("300+0") == "moderate"
    assert classify_time_pressure_tier("300+3") == "moderate"  # 300 + 120 = 420s

    # Rapid / Classical (>= 480s effective)
    assert classify_time_pressure_tier("480+0") == "normal"
    assert classify_time_pressure_tier("540+0") == "normal"
    assert classify_time_pressure_tier("600+8") == "normal"
    assert classify_time_pressure_tier("420+17") == "normal"

    # Fallbacks
    assert classify_time_pressure_tier(None) == "normal"
    assert classify_time_pressure_tier("") == "normal"
    assert classify_time_pressure_tier("invalid") == "normal"


def test_extract_effective_time():
    """Verify effective time calculation."""
    assert extract_effective_time("60+0") == (60, 0, 60)
    assert extract_effective_time("0+1") == (0, 1, 40)
    assert extract_effective_time("300+5") == (300, 5, 500)
    assert extract_effective_time("600+8") == (600, 8, 920)
    assert extract_effective_time(None) == (600, 0, 600)


def test_anti_leakage_fields_integrity():
    """Verify that downstream ground truth fields remain strictly forbidden during candidate selection."""
    otter_leakage_fields = {
        "actual_matches_otter_top1",
        "actual_in_otter_topk",
        "actual_otter_prob",
        "actual_otter_rank",
        "human_defensive_gap_otter",
        "otter_realization_gap",
    }
    # All base forbidden fields must still be present
    assert "actual_opponent_reply" in FORBIDDEN_LEAKAGE_FIELDS
    assert "actual_response_cpl" in FORBIDDEN_LEAKAGE_FIELDS
    assert "is_observed_human_move" in FORBIDDEN_LEAKAGE_FIELDS


def test_time_aware_evaluator_smoke(tmp_path):
    """Smoke test running Otter inference via TimeAwareEvaluator."""
    evaluator = TimeAwareEvaluator(cache_dir=tmp_path)
    if not evaluator.otter.is_available():
        pytest.skip("Otter checkpoint not available")

    intermediate_fen = "rn1qkb1r/pbpp1p1p/1p2p2p/8/3PP3/P1N5/1PPQ1PPP/R3KBNR b KQkq - 1 6"
    game_ctx = {
        "move_history": ["e2e4", "e7e6", "d2d4", "b7b6", "a2a3", "c8b7", "b1c3", "g8h6", "c1h6", "g7h6"],
        "white_elo": 1639,
        "black_elo": 1403,
        "time_control": "60+0",
    }

    res = evaluator.evaluate_candidate_otter(
        intermediate_fen=intermediate_fen,
        game_context=game_ctx,
        candidate_move="d1d2",
        sf_top_resp="d7d6",
        sf_top_eval=115.0,
        sf_replies=["d7d6", "f8g7", "b8c6"],
        sf_evals=[115.0, 118.0, 143.0],
    )

    assert "otter_top_response" in res
    assert isinstance(res["otter_top_response"], str)
    assert len(res["otter_top_response"]) in (4, 5)
    assert len(res["otter_top_k_responses"]) >= 1
    assert 0.0 <= res["otter_top1_prob"] <= 1.0
    assert res["otter_entropy"] >= 0.0
    assert res["otter_top_cpl"] >= 0.0
    assert isinstance(res["otter_is_sound"], bool)


def test_analysis_006_hypothesis_verdicts():
    """Verify that statistical analysis produces valid formal verdicts for H1-H4."""
    dummy_records = [
        {
            "candidate_id": "c1",
            "position_id": "p1",
            "game_id": "g1",
            "time_pressure_tier": "severe",
            "stockfish_cpl": 0.0,
            "sf_defensive_narrowness": 0.8,
            "sf_top_response": "e7e5",
            "maia_top_response": "e7e5",
            "otter_top_response": "c7c5",
            "sf_otter_top1_match": False,
            "sf_maia_top1_match": True,
            "maia_otter_top1_match": False,
            "sf_otter_topk_overlap": 0.33,
            "is_observed_human_move": True,
            "actual_opponent_reply": "c7c5",
            "actual_response_cpl": 150.0,
            "actual_matches_sf_top1": False,
            "actual_matches_maia_top1": False,
            "actual_matches_otter_top1": True,
            "actual_in_otter_topk": True,
            "actual_otter_prob": 0.45,
            "actual_maia_prob": 0.10,
        },
        {
            "candidate_id": "c2",
            "position_id": "p2",
            "game_id": "g2",
            "time_pressure_tier": "normal",
            "stockfish_cpl": 5.0,
            "sf_defensive_narrowness": 0.2,
            "sf_top_response": "d7d5",
            "maia_top_response": "d7d5",
            "otter_top_response": "d7d5",
            "sf_otter_top1_match": True,
            "sf_maia_top1_match": True,
            "maia_otter_top1_match": True,
            "sf_otter_topk_overlap": 1.0,
            "is_observed_human_move": True,
            "actual_opponent_reply": "d7d5",
            "actual_response_cpl": 0.0,
            "actual_matches_sf_top1": True,
            "actual_matches_maia_top1": True,
            "actual_matches_otter_top1": True,
            "actual_in_otter_topk": True,
            "actual_otter_prob": 0.60,
            "actual_maia_prob": 0.55,
        },
    ]

    summary = analyze_experiment_006(dummy_records, test_game_ids=["g1", "g2"])
    verdicts = summary.get("hypothesis_verdicts", {})

    allowed = {"SUPPORTED", "PARTIALLY SUPPORTED", "NOT SUPPORTED", "INCONCLUSIVE"}
    assert verdicts["H1_otter_blunder_prediction_under_time_pressure"] in allowed
    assert verdicts["H2_defensive_narrowness_magnification"] in allowed
    assert verdicts["H3_disagreement_resolution_under_time_pressure"] in allowed
    assert verdicts["H4_time_aware_policy_selector_conditioning"] in allowed
