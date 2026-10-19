"""Unit tests for Experiment 020-S ScalingTacticalSearch and BudgetController."""

from pathlib import Path
import chess
import pytest
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.scaling_search import BudgetController, ScalingTacticalSearch


@pytest.fixture(scope="module")
def evaluator():
    val_ckpt = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    assert val_ckpt.exists(), "Value model checkpoint missing"
    return BatchedNeuralLeafEvaluator.from_checkpoint(val_ckpt, SoftMoEMosaicModel, device=torch.device("cpu"))


def test_budget_controller_node_limits():
    ctrl = BudgetController(node_budget=15)
    for _ in range(30):
        if not ctrl.consume_node(is_quiescence=False):
            break
    assert ctrl.total_nodes == 15
    assert ctrl.tree_nodes == 15
    assert ctrl.termination_reason == "budget_exhausted"


def test_budget_controller_mixed_accounting():
    ctrl = BudgetController(node_budget=20)
    ctrl.consume_node(is_quiescence=False)  # tree
    ctrl.consume_node(is_quiescence=False)  # tree
    for _ in range(30):
        if not ctrl.consume_node(is_quiescence=True):  # quiescence
            break
    assert ctrl.total_nodes == 20
    assert ctrl.tree_nodes == 2
    assert ctrl.quiescence_nodes == 18
    assert ctrl.termination_reason == "budget_exhausted"


def test_zero_search_policy(evaluator):
    search = ScalingTacticalSearch(evaluator=evaluator, node_budget=0)
    b = chess.Board("2r2rk1/pbq1bppp/8/8/2p1N3/P1Bn2P1/2Q2PBP/1R3RK1 w - - 4 24")
    res = search.select_move(b)

    assert res.termination_reason == "zero_search"
    assert res.completed_depth == 0
    assert res.total_nodes == 1
    assert res.quiescence_nodes == 0
    assert res.selected_move_uci in [m.uci() for m in b.legal_moves]


@pytest.mark.parametrize("target_budget", [25, 50, 100])
def test_deterministic_node_budgets(evaluator, target_budget):
    search = ScalingTacticalSearch(
        evaluator=evaluator,
        node_budget=target_budget,
        max_q_nodes=target_budget,
    )
    b = chess.Board("2r2rk1/pbq1bppp/8/8/2p1N3/P1Bn2P1/2Q2PBP/1R3RK1 w - - 4 24")
    res = search.select_move(b)

    assert res.total_nodes <= target_budget, f"Exceeded budget: {res.total_nodes} > {target_budget}"
    assert res.total_nodes == res.nodes_evaluated + res.quiescence_nodes
    assert res.selected_move_uci in [m.uci() for m in b.legal_moves]


def test_wallclock_budget(evaluator):
    search = ScalingTacticalSearch(
        evaluator=evaluator,
        wallclock_budget_ms=30.0,
        max_q_nodes=200,
    )
    b = chess.Board("2r2rk1/pbq1bppp/8/8/2p1N3/P1Bn2P1/2Q2PBP/1R3RK1 w - - 4 24")
    res = search.select_move(b)

    assert res.selected_move_uci in [m.uci() for m in b.legal_moves]
    assert res.termination_reason in ["completed", "timeout"]
