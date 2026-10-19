"""Unit tests for MOSAIC routing dataset preparer."""

import pytest
from pathlib import Path
from mosaic.routing.dataset_preparer import prepare_routing_dataset, PositionRoutingRecord


def test_prepare_routing_dataset_smoke():
    evals_path = Path("data/processed/experiments/009a_dragon_dry_run/specialist_evaluations.jsonl")
    positions_path = Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl")
    cache_dir = Path("data/cache/specialists")

    records = prepare_routing_dataset(
        evaluations_path=evals_path,
        sampled_positions_path=positions_path,
        cache_dir=cache_dir,
        max_positions=10,
    )

    assert len(records) == 10
    rec = records[0]
    assert isinstance(rec, PositionRoutingRecord)
    assert rec.position_id.startswith("pos_")
    assert rec.fen != ""
    assert rec.game_id != ""
    assert len(rec.feature_vector) >= 24

    # Verify specialists are present
    assert "stockfish" in rec.specialist_moves
    assert "lc0" in rec.specialist_moves
    assert "maia" in rec.specialist_moves
    assert "otter" in rec.specialist_moves
    assert "dragon" in rec.specialist_moves

    # Verify CPL dictionary covers candidate moves
    for eng, moves in rec.specialist_moves.items():
        for m in moves:
            assert m in rec.move_cpl
            assert isinstance(rec.move_cpl[m], float)
            assert rec.move_cpl[m] >= 0.0

    # Verify ground-truth utility labels
    assert "stockfish" in rec.expert_usefulness
    assert rec.expert_usefulness["stockfish"] == 1.0  # SF is always anchor
    for eng in ["lc0", "maia", "otter", "dragon"]:
        assert eng in rec.expert_usefulness
        assert rec.expert_usefulness[eng] in (0.0, 1.0)
