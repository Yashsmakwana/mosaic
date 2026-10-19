"""Unit tests for MOSAIC routing baselines and policies."""

import pytest
import numpy as np
from mosaic.routing.dataset_preparer import PositionRoutingRecord
from mosaic.routing.features import RoutingFeatureExtractor
from mosaic.routing.routers import (
    StockfishOnlyRouter,
    FixedCoreRouter,
    FixedConditionalDragonRouter,
    RuleBasedRouter,
    LearnedMoERouter,
    SparseLearnedMoERouter,
)


def make_dummy_record(
    phase: str = "early_middlegame",
    tension: float = 18.0,
    clock: float = 120.0,
    speed: str = "blitz",
) -> PositionRoutingRecord:
    return PositionRoutingRecord(
        position_id="pos_test",
        game_id="game_test",
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        source_type="human_standard",
        game_phase=phase,
        rating_tier="intermediate",
        pawn_structure_archetype="complex_flexible",
        played_move_uci="e2e4",
        white_player="p1",
        black_player="p2",
        white_elo=1600,
        black_elo=1620,
        clock_remaining_seconds=clock,
        speed_tier=speed,
        feature_vector=[0.2] * 24,
        raw_metadata={
            "ply": 20,
            "tactical_tension_score": tension,
            "legal_moves_count": 35,
            "material_balance": 0,
            "material_asymmetry": 2,
            "is_check": False,
        },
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


def test_stockfish_only_router():
    router = StockfishOnlyRouter()
    rec = make_dummy_record()
    routed = router.route(rec)
    assert routed == ["stockfish"]


def test_fixed_core_router():
    router = FixedCoreRouter()
    rec = make_dummy_record()
    routed = router.route(rec)
    assert set(routed) == {"stockfish", "lc0", "maia", "otter"}


def test_fixed_conditional_dragon_router():
    router = FixedConditionalDragonRouter()
    
    # Non-endgame, low tension -> Dragon excluded
    quiet_rec = make_dummy_record(phase="opening", tension=5.0)
    assert "dragon" not in router.route(quiet_rec)

    # Endgame -> Dragon included
    endgame_rec = make_dummy_record(phase="endgame", tension=10.0)
    assert "dragon" in router.route(endgame_rec)


def test_rule_based_router():
    router = RuleBasedRouter()
    rec = make_dummy_record(phase="early_middlegame", tension=18.0, speed="blitz")
    routed = router.route(rec)
    assert "stockfish" in routed
    assert "maia" in routed
    assert "otter" in routed


def test_learned_moe_router():
    extractor = RoutingFeatureExtractor()
    router = LearnedMoERouter(feature_extractor=extractor)
    
    train_recs = [make_dummy_record() for _ in range(30)]
    router.fit(train_recs)
    
    test_rec = make_dummy_record()
    routed = router.route(test_rec)
    assert "stockfish" in routed
    assert isinstance(routed, list)
    assert len(routed) >= 1


def test_sparse_learned_moe_router():
    extractor = RoutingFeatureExtractor()
    router = SparseLearnedMoERouter(feature_extractor=extractor, max_non_anchor_specialists=2)
    
    train_recs = [make_dummy_record() for _ in range(30)]
    router.fit(train_recs)
    
    test_rec = make_dummy_record()
    routed = router.route(test_rec)
    assert "stockfish" in routed
    # Stockfish + at most 2 additional specialists = at most 3 specialists total
    assert len(routed) <= 3
