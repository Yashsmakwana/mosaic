"""Unit tests for MOSAIC MoE evaluator."""

import pytest
from mosaic.routing.dataset_preparer import PositionRoutingRecord
from mosaic.routing.evaluator import MoEEvaluator
from mosaic.routing.routers import FixedCoreRouter, StockfishOnlyRouter


def make_sample_record(pos_id: str, game_id: str) -> PositionRoutingRecord:
    return PositionRoutingRecord(
        position_id=pos_id,
        game_id=game_id,
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        source_type="human_standard",
        game_phase="early_middlegame",
        rating_tier="intermediate",
        pawn_structure_archetype="complex_flexible",
        played_move_uci="e2e4",
        white_player="p1",
        black_player="p2",
        white_elo=1600,
        black_elo=1620,
        clock_remaining_seconds=120.0,
        speed_tier="blitz",
        feature_vector=[0.2] * 24,
        raw_metadata={"ply": 20, "tactical_tension_score": 15, "legal_moves_count": 35, "material_balance": 0, "material_asymmetry": 0, "is_check": False},
        specialist_moves={
            "stockfish": ["e2e4", "d2d4"],
            "lc0": ["e2e4", "c2c4"],
            "maia": ["e2e4", "g1f3"],
            "otter": ["e2e4", "b1c3"],
            "dragon": ["d2d4", "c2c4"],
        },
        move_cpl={"e2e4": 0.0, "d2d4": 5.0, "c2c4": 12.0, "g1f3": 18.0, "b1c3": 22.0},
        expert_usefulness={"stockfish": 1.0, "lc0": 1.0, "maia": 1.0, "otter": 1.0, "dragon": 0.0},
    )


def test_moe_evaluator_metrics():
    evaluator = MoEEvaluator(quality_threshold=25.0)
    records = [make_sample_record(f"p_{i}", f"g_{i}") for i in range(10)]

    sf_router = StockfishOnlyRouter()
    sf_summary, sf_preds = evaluator.evaluate(sf_router, records)

    assert sf_summary["mean_cpl"] == 0.0
    assert sf_summary["pct_sound"] == 100.0
    assert sf_summary["mean_specialists_active"] == 1.0
    assert len(sf_preds) == 10

    core_router = FixedCoreRouter()
    core_summary, core_preds = evaluator.evaluate(core_router, records)

    assert core_summary["mean_specialists_active"] == 4.0
    assert core_summary["pct_sound"] == 100.0
    assert "human_top1_match_pct" in core_summary
    assert "human_top3_match_pct" in core_summary
    assert "sound_alternative_discovery_pct" in core_summary
    assert "routing_misses" in core_summary
