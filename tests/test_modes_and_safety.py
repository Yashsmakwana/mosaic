"""Tests verifying FAST vs FULL configuration separation, anti-leakage, and stage decoupling."""

import json
from pathlib import Path
import tempfile
import chess
import pytest

from mosaic.cache.specialist_cache import SpecialistCache, compute_cache_key
from mosaic.meta.evaluator import MetaEvaluator
from mosaic.meta.prompt_builder import PromptBuilder
from mosaic.pipeline.runner import PipelineRunner


def test_fast_vs_full_configuration_separation():
    runner_fast = PipelineRunner(mode="fast")
    runner_full = PipelineRunner(mode="full")

    fast_budgets = runner_fast.exp_config["budgets"]
    full_budgets = runner_full.exp_config["budgets"]

    # Stockfish search budget separation
    assert fast_budgets["stockfish"]["depth"] < full_budgets["stockfish"]["depth"]
    assert fast_budgets["stockfish"]["depth"] == 8
    assert full_budgets["stockfish"]["depth"] == 15

    # Lc0 search budget separation
    assert fast_budgets["lc0"]["nodes"] < full_budgets["lc0"]["nodes"]
    assert fast_budgets["lc0"]["nodes"] == 15
    assert full_budgets["lc0"]["nodes"] == 150

    # Ensure cache keys generated under FAST vs FULL do NOT collide
    fen = chess.STARTING_FEN
    fast_key = compute_cache_key(
        fen=fen,
        engine_name="stockfish",
        engine_version="Stockfish 19",
        model_identity="stockfish:test",
        search_config=fast_budgets["stockfish"],
    )
    full_key = compute_cache_key(
        fen=fen,
        engine_name="stockfish",
        engine_version="Stockfish 19",
        model_identity="stockfish:test",
        search_config=full_budgets["stockfish"],
    )

    assert fast_key != full_key, "FAST and FULL modes must produce completely disjoint cache keys!"


def test_anti_leakage_guarantee():
    builder = PromptBuilder()
    fen = chess.STARTING_FEN
    played_human_move = "e2e4"

    dummy_analyses = {
        "stockfish": {"candidate_move": "d2d4", "evaluation": {"type": "cp", "value": 20.0}},
        "lc0": {"candidate_move": "e2e4", "evaluation": {"type": "win_rate", "value": 0.05}},
        "maia": {"candidate_move": "e2e4", "evaluation": {"type": "probability", "value": 0.65}},
        "otter": {"candidate_move": "e2e4", "evaluation": {"type": "win_rate", "value": 0.10}},
    }

    # Generate prompt with anti-leakage enforced
    prompt_dict = builder.build_evaluation_prompt(
        fen=fen,
        played_move=played_human_move,
        game_context={"event": "Test Game"},
        engine_analyses=dummy_analyses,
        derived_features={"board_features": {}},
        include_played_move=False,
    )

    # Verify that the target played move indicator is NOT in the payload or user prompt
    assert "played_move" not in prompt_dict["input_payload"]
    assert "Human Played Move" not in prompt_dict["user_prompt"]
    assert f"Played Move: {played_human_move}" not in prompt_dict["user_prompt"]


def test_decoupled_stages_rerun():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        runner = PipelineRunner(experiment_id="test_decoupled", mode="fast", exp_dir=tmp_path)

        # Inject 1 dummy position & 1 dummy independent analysis
        pos = {
            "position_id": "test_pos_001",
            "game_id": "test_game_001",
            "ply": 10,
            "fen": chess.STARTING_FEN,
            "next_human_move": "e2e4",
        }
        runner.positions = [pos]

        ind_rec = {
            "position_id": "test_pos_001",
            "fen": chess.STARTING_FEN,
            "next_human_move": "e2e4",
            "engine_analyses": {
                "stockfish": {
                    "engine": "stockfish",
                    "engine_version": "Stockfish 19",
                    "position_fen": chess.STARTING_FEN,
                    "candidate_move": "e2e4",
                    "evaluation": {"type": "cp", "value": 20.0},
                    "depth": 8,
                    "top_moves": [],
                    "raw_output": {},
                },
                "lc0": {
                    "engine": "lc0",
                    "engine_version": "Lc0 v0.32.1",
                    "position_fen": chess.STARTING_FEN,
                    "candidate_move": "e2e4",
                    "evaluation": {"type": "win_rate", "value": 0.05},
                    "nodes": 15,
                    "top_moves": [],
                    "raw_output": {},
                },
                "maia": {
                    "engine": "maia",
                    "engine_version": "maia3-79m",
                    "position_fen": chess.STARTING_FEN,
                    "candidate_move": "e2e4",
                    "evaluation": {"type": "probability", "value": 0.5},
                    "top_moves": [],
                    "raw_output": {},
                },
                "otter": {
                    "engine": "otter",
                    "engine_version": "otter-15.3m",
                    "position_fen": chess.STARTING_FEN,
                    "candidate_move": "e2e4",
                    "evaluation": {"type": "win_rate", "value": 0.1},
                    "top_moves": [],
                    "raw_output": {},
                },
            },
            "disagreement": {
                "pairwise_agreements": {"stockfish_vs_lc0": True, "maia_vs_otter": True},
                "four_way_agreement": True,
                "human_metrics": {"sf_cpl": 0.0},
            },
        }
        runner.independent_results = [ind_rec]

        # Stage D should run without invoking any chess engines
        perms = runner.stage_d_permutations(permutation_mode="canonical_only")
        assert len(perms) == 1

        # Stage E should run meta-evaluation
        meta = runner.stage_e_meta()
        assert len(meta) == 1
        assert "meta_evaluation" in meta[0]

        # Stage F should assemble and validate report
        manifest = runner.stage_f_report()
        assert manifest["quality_control"]["schema_validation_passed"] is True
