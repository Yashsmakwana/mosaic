"""Unit tests for Experiment 012 multi-track evaluator and ablation audits."""

import chess
import pytest
import torch

from mosaic.compositional.evaluator import (
    audit_counterfactual_pairs,
    compute_bootstrap_ci,
    evaluate_positions_on_engine,
)
from mosaic.compositional.tracks import CounterfactualPairRecord, TrackPosition
from mosaic.neural.inference import StandaloneMOSAICInference
from mosaic.neural.models import DenseMosaicModel, SparseMoEMosaicModel


def test_bootstrap_ci():
    data = [10.0, 12.0, 14.0, 16.0, 18.0]
    ci_low, ci_high = compute_bootstrap_ci(data, n_resamples=500, seed=42)
    assert 10.0 <= ci_low <= ci_high <= 18.0


def test_standalone_evaluation_on_track():
    model = DenseMosaicModel(hidden_dim=64, num_blocks=1)
    engine = StandaloneMOSAICInference(model=model, device=torch.device("cpu"))

    positions = [
        TrackPosition(
            position_id="p1",
            track_id="track_a",
            fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            turn="black",
            source_type="human_standard",
            reference_best_uci="c7c5",
            candidate_cpls={"c7c5": 0.0, "e7e5": 10.0},
            sound_moves=["c7c5", "e7e5"],
        ),
        TrackPosition(
            position_id="p2",
            track_id="track_a",
            fen="rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            turn="white",
            source_type="human_standard",
            reference_best_uci="g1f3",
            candidate_cpls={"g1f3": 0.0, "f1c4": 5.0},
            sound_moves=["g1f3", "f1c4"],
        ),
    ]

    metrics, preds = evaluate_positions_on_engine(engine, positions)
    assert metrics.num_positions == 2
    assert metrics.legal_moves_pct == 100.0
    assert len(preds) == 2


def test_counterfactual_audit():
    pair = CounterfactualPairRecord(
        pair_id="pair_01",
        motif="backrank",
        base_position_id="base_1",
        counter_position_id="counter_1",
        base_fen="3r2k1/5ppp/8/8/8/8/4QPPP/3R2K1 w - - 0 1",
        counter_fen="3r2k1/5pp1/7p/8/8/8/4QPPP/3R2K1 w - - 0 1",
        base_best_move="d1d8",
        counter_best_move="d1d8",
        base_eval_cp=9999.0,
        counter_eval_cp=100.0,
        base_move_cpl_in_counter=500.0,
        perturbation_type="luft",
        description="test pair",
    )

    preds = [
        {"position_id": "base_1", "selected_move_uci": "d1d8", "is_sound": True},
        {"position_id": "counter_1", "selected_move_uci": "e2e8", "is_sound": True},
    ]

    report = audit_counterfactual_pairs([pair], preds)
    assert report.total_pairs == 1
    assert report.correctly_discriminated_pairs == 1
    assert report.pair_discrimination_accuracy_pct == 100.0
