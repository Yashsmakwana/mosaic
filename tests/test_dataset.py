"""Tests for dataset extraction, validation, and atomic exports."""

import json
from pathlib import Path
import pytest

from mosaic.board.parser import PGNParser
from mosaic.dataset.export import DatasetExporter
from mosaic.dataset.extraction import PositionExtractor
from mosaic.dataset.validation import DatasetValidator
from mosaic.meta.evaluator import MetaEvaluator
from mosaic.utils.config import get_project_root


@pytest.fixture
def sample_game():
    root = get_project_root()
    pgn_path = root / "data/raw/pgn/sample_game.pgn"
    parser = PGNParser()
    games = list(parser.parse_file(pgn_path))
    return games[0]


def test_position_extraction(sample_game):
    extractor = PositionExtractor(
        config={"sampling": {"strategy": "ply_interval", "ply_interval": 5, "min_ply": 5, "max_ply": 25}}
    )
    positions = extractor.extract_from_game(sample_game)

    assert len(positions) > 0
    for p in positions:
        assert "game_id" in p
        assert "position_id" in p
        assert "fen" in p
        assert "game_context" in p
        assert "board_features" in p


def test_dataset_validator_success(tmp_path):
    root = get_project_root()
    validator = DatasetValidator(root / "data/schemas/annotation_schema.json")

    valid_example = {
        "schema_version": "1.0.0",
        "game_id": "game_test123",
        "position_id": "pos_abc123456789",
        "ply": 10,
        "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "played_move": "c7c5",
        "game_context": {
            "move_history": ["e2e4"],
            "white_clock": 300.0,
            "black_clock": 298.0,
        },
        "engine_analyses": {
            "stockfish": {
                "engine": "stockfish",
                "engine_version": "stockfish-synthetic-v1.0",
                "position_fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "candidate_move": "c7c5",
                "evaluation": {"type": "cp", "value": 20.0},
                "depth": 18,
                "nodes": 1000,
                "time_ms": 15.0,
                "principal_variation": ["c7c5"],
                "top_moves": [{"move": "c7c5", "score": 20.0}],
                "engine_specific": {},
                "raw_output": {},
            }
        },
        "derived_features": {
            "turn": "black",
            "halfmove_clock": 0,
            "fullmove_number": 1,
            "legal_move_count": 20,
            "is_check": False,
            "material_balance": 0,
            "disagreement": {
                "models_evaluated": ["stockfish"],
                "unanimous_move": True,
                "unique_moves_count": 1,
            },
        },
        "meta_evaluation": {
            "model": "gemini-3.8-flash",
            "model_version": "2026-experimental",
            "prompt_version": "v1.0.0",
            "input_hash": "hash123456",
            "timestamp": "2026-10-02T12:00:00Z",
            "dimensions": {
                "objective_quality": 0.95,
                "human_plausibility": 0.90,
                "strategic_interest": 0.85,
                "tactical_tension": 0.40,
                "novelty": 0.10,
                "decision_richness": 0.70,
                "opponent_difficulty": 0.60,
                "computational_pressure": 0.50,
                "game_engagement": 0.75,
                "coherence": 0.95,
            },
            "qualitative_assessment": "Standard Sicilian defense response.",
            "raw_response": {},
            "parsed_response": {},
        },
        "provenance": {
            "dataset_version": "1.0.0",
            "engine_versions": {"stockfish": "stockfish-synthetic-v1.0"},
            "engine_settings": {"stockfish": {"depth": 18}},
            "prompt_version": "v1.0.0",
            "source_game": {"game_id": "game_test123", "source_file": "test.pgn"},
            "created_at": "2026-10-02T12:00:00Z",
        },
    }

    is_valid, errors = validator.validate_example(valid_example)
    assert is_valid is True, f"Errors: {errors}"
    assert len(errors) == 0


def test_dataset_validator_rejection_on_invalid_data():
    root = get_project_root()
    validator = DatasetValidator(root / "data/schemas/annotation_schema.json")

    invalid_example = {
        "schema_version": "1.0.0",
        "game_id": "game_test",
        # Missing position_id, ply, fen, etc.
    }

    is_valid, errors = validator.validate_example(invalid_example)
    assert is_valid is False
    assert any("Missing required field" in err for err in errors)


def test_atomic_export(tmp_path):
    out_file = tmp_path / "test_export.jsonl"
    data = [{"id": 1, "test": "data"}, {"id": 2, "test": "data2"}]

    DatasetExporter.export_jsonl(data, out_file)
    assert out_file.exists()

    with open(out_file, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    assert len(lines) == 2
    assert lines[0]["id"] == 1
