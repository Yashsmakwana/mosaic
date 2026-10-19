"""Unit tests for MOSAIC Experiment 017 components."""

import json
from pathlib import Path
import chess
import pytest
import torch

from mosaic.compositional.counterfactual_generator_017 import get_counterfactual_pairs_017
from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.quiescence import QuiescenceSearch
from mosaic.search.tactical_search import TacticalBoundedSearch
from mosaic.adaptive.tactical_controller import SelectiveTacticalController
from mosaic.search.experiment_017_runner import compute_robust_metrics, audit_counterfactuals


def test_counterfactual_pairs_validity():
    pairs = get_counterfactual_pairs_017()
    assert len(pairs) == 20
    for p in pairs:
        b = chess.Board(p.base_fen)
        c = chess.Board(p.counter_fen)
        assert b.is_valid()
        assert c.is_valid()
        assert not b.is_game_over()
        assert not c.is_game_over()


def test_independent_benchmark_file_exists():
    path = Path("data/processed/experiments/017_tactical_generalization/independent_benchmark_positions.jsonl")
    assert path.exists()
    lines = [json.loads(line) for line in open(path, "r", encoding="utf-8") if line.strip()]
    assert len(lines) == 300
    fens = set(p["fen"] for p in lines)
    assert len(fens) == 300  # Zero duplicates


def test_tactical_search_smoke():
    model = SoftMoEMosaicModel()
    evaluator = BatchedNeuralLeafEvaluator(model, device="cpu")
    search = TacticalBoundedSearch(
        evaluator,
        max_depth=2,
        beam_width=2,
        branch_k=2,
        max_nodes=10,
        enable_quiescence=True,
        qsearch_include_checks=True,
        tactical_leaf_eval=True,
        expand_tactical_candidates=True,
    )
    b = chess.Board()
    res = search.select_move(b)
    assert res.selected_move_uci in [m.uci() for m in b.legal_moves]
    assert res.depth_reached >= 1


def test_compute_robust_metrics():
    recs = [
        {"cpl": 0.0, "is_sound": True, "is_sound_alt": False, "is_ref_top1": True, "latency_ms": 10.0, "level_selected": 1},
        {"cpl": 50.0, "is_sound": False, "is_sound_alt": False, "is_ref_top1": False, "latency_ms": 20.0, "level_selected": 2},
    ]
    m = compute_robust_metrics(recs)
    assert m.num_positions == 2
    assert m.median_cpl == 25.0
    assert m.sound_moves_pct == 50.0
    assert m.mean_latency_ms == 15.0
