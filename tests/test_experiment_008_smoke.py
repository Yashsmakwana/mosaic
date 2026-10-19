"""Smoke and validation test suite for MOSAIC Experiment 008 multi-source integration."""

import json
from pathlib import Path
import pytest

from mosaic.curation.elite_curator import EliteCurator
from mosaic.curation.opening_reference_curator import OpeningReferenceCurator
from mosaic.curation.puzzle_curator import PuzzleCurator
from mosaic.curation.schema import UnifiedCuratedState


def test_opening_reference_curator_smoke() -> None:
    """Validate opening reference curation on a small sample."""
    curator = OpeningReferenceCurator()
    records = curator.curate_all(max_records=25)

    assert len(records) == 25
    for r in records:
        assert r.source_type == "opening_reference"
        assert r.rating_tier == "reference"
        assert r.fen is not None and len(r.fen) > 10
        assert len(r.feature_vector_24d) == 24
        assert r.opening_metadata is not None
        assert "eco" in r.opening_metadata
        assert r.white_player is None
        assert r.black_player is None


def test_puzzle_curator_smoke() -> None:
    """Validate puzzle curation and tactical decision state advancement."""
    curator = PuzzleCurator(min_popularity=75)
    records, stats = curator.stream_and_curate(
        target_positions=25,
        max_puzzles_scan=500,
        batch_id="TEST_PUZZLE_SMOKE",
    )

    assert len(records) == 25
    assert stats["retained"] == 25
    assert stats["scanned"] > 0

    for r in records:
        assert r.source_type == "puzzle"
        assert r.rating_tier.startswith("puzzle_")
        assert r.fen is not None and len(r.fen) > 10
        assert len(r.feature_vector_24d) == 24
        assert r.puzzle_metadata is not None
        assert "puzzle_id" in r.puzzle_metadata
        assert "themes" in r.puzzle_metadata
        assert len(r.puzzle_metadata["solution_moves"]) >= 1
        assert r.played_move_uci is not None
        assert r.played_move_san is not None
        assert r.white_player is None
        assert r.black_player is None
        assert r.source_value_score > 0.0


def test_elite_curator_smoke() -> None:
    """Validate elite database streaming through 7z stdout."""
    curator = EliteCurator()
    records, stats = curator.stream_and_curate(
        target_positions=25,
        max_games_scan=100,
        month_filename="Lichess Elite Database/lichess_elite_2018-01.pgn",
        batch_id="TEST_ELITE_SMOKE",
    )

    assert len(records) == 25
    assert stats["retained"] == 25
    assert stats["valid_games"] > 0

    for r in records:
        assert r.source_type == "elite"
        assert r.rating_tier == "master"
        assert r.fen is not None and len(r.fen) > 10
        assert len(r.feature_vector_24d) == 24
        assert r.elite_metadata is not None
        assert r.white_player is not None
        assert r.black_player is not None
        assert r.played_move_uci is not None
        assert r.played_move_san is not None


def test_exp007_schema_conversion_smoke() -> None:
    """Validate lossless transformation from Experiment 007 CuratedPositionRecord."""
    exp007_file = Path("data/processed/experiments/007_data_curation/experiment_007_curated_positions.jsonl")
    if not exp007_file.exists():
        pytest.skip("Exp 007 positions file not found")

    with open(exp007_file, "r", encoding="utf-8") as f:
        line = f.readline()
        raw_rec = json.loads(line)

    unified = UnifiedCuratedState.from_exp007_record(raw_rec)
    assert unified.source_type == "human_standard"
    assert unified.position_id == raw_rec["position_id"]
    assert unified.fen == raw_rec["fen"]
    assert unified.game_id == raw_rec["game_id"]
    assert unified.white_player == raw_rec["white_player"]
    assert unified.black_player == raw_rec["black_player"]
    assert len(unified.feature_vector_24d) == 24
    assert unified.puzzle_metadata is None
    assert unified.elite_metadata is None
    assert unified.opening_metadata is None

    # Test JSON round-trip
    d = unified.to_dict()
    roundtrip = UnifiedCuratedState.from_dict(d)
    assert roundtrip.position_id == unified.position_id
    assert roundtrip.fen == unified.fen
