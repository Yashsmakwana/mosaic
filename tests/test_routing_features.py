"""Unit tests for MOSAIC routing features and anti-leakage invariants."""

import pytest
from mosaic.routing.dataset_preparer import PositionRoutingRecord
from mosaic.routing.features import (
    RoutingFeatureExtractor,
    FORBIDDEN_ROUTING_FIELDS,
    split_routing_dataset,
)


def make_dummy_record(pos_id: str, game_id: str, played_move: str = "e2e4") -> PositionRoutingRecord:
    return PositionRoutingRecord(
        position_id=pos_id,
        game_id=game_id,
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        source_type="human_standard",
        game_phase="opening",
        rating_tier="intermediate",
        pawn_structure_archetype="symmetrical_center",
        played_move_uci=played_move,
        white_player="player1",
        black_player="player2",
        white_elo=1500,
        black_elo=1520,
        clock_remaining_seconds=180.0,
        speed_tier="blitz",
        feature_vector=[0.1] * 24,
        raw_metadata={"ply": 1, "tactical_tension_score": 2, "legal_moves_count": 20, "material_balance": 0, "material_asymmetry": 0, "is_check": False},
        specialist_moves={"stockfish": ["e2e4"], "lc0": ["e2e4"], "maia": ["e2e4"], "otter": ["e2e4"], "dragon": ["e2e4"]},
        move_cpl={"e2e4": 0.0},
        expert_usefulness={"stockfish": 1.0, "lc0": 0.0, "maia": 0.0, "otter": 0.0, "dragon": 0.0},
    )


def test_anti_leakage_assertion():
    extractor = RoutingFeatureExtractor()
    bad_dict = {"played_move_uci": "e2e4", "ply": 10, "is_check": False}
    with pytest.raises(AssertionError, match="CRITICAL LEAKAGE"):
        extractor.extract_features_dict(bad_dict, validate_anti_leakage=True)


def test_feature_vector_extraction():
    rec = make_dummy_record("p1", "g1")
    extractor = RoutingFeatureExtractor()
    vec = extractor.extract_from_record(rec)
    assert len(vec) >= 24
    assert all(isinstance(v, float) for v in vec)


def test_split_routing_dataset_disjoint_games():
    records = [
        make_dummy_record(f"p_{i}", f"game_{i // 2}")
        for i in range(20)
    ]
    train_recs, val_recs, test_recs = split_routing_dataset(
        records, seed=42, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2
    )

    train_games = set(r.game_id for r in train_recs)
    val_games = set(r.game_id for r in val_recs)
    test_games = set(r.game_id for r in test_recs)

    # Disjointness check
    assert len(train_games.intersection(val_games)) == 0
    assert len(train_games.intersection(test_games)) == 0
    assert len(val_games.intersection(test_games)) == 0
    assert len(train_recs) + len(val_recs) + len(test_recs) == 20
