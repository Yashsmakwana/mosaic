"""Unit tests for MOSAIC Adaptive Computation and Decision Policy."""

import chess
import pytest
import torch

from mosaic.adaptive.controllers import (
    EntropyOnlyAdaptiveController,
    LearnedAdaptiveController,
    RuleBasedAdaptiveController,
)
from mosaic.adaptive.policy import AdaptiveDecisionPolicy, AdaptiveDecisionResult
from mosaic.adaptive.signals import (
    augment_with_level1_signals,
    extract_level0_signals,
)
from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.reranker import CandidateReranker
from mosaic.search.tree_search import BoundedBeamSearch


@pytest.fixture(scope="module")
def leaf_evaluator():
    """Initializes a lightweight evaluator fixture with dummy weights."""
    model = SoftMoEMosaicModel(hidden_dim=64, num_blocks=1, num_experts=2)
    model.eval()
    return BatchedNeuralLeafEvaluator(model=model, device=torch.device("cpu"))


def test_signal_extraction(leaf_evaluator):
    """Verifies Level 0 signal extraction from board and root leaf."""
    board = chess.Board()
    leaf = leaf_evaluator.evaluate(board)
    signals = extract_level0_signals(board, leaf)

    assert signals.policy_entropy >= 0.0
    assert 0.0 <= signals.policy_margin <= 1.0
    assert 0.0 <= signals.policy_top1_prob <= 1.0
    assert signals.is_check == 0.0
    assert signals.legal_moves_count == 20
    assert signals.capture_count == 0
    assert signals.tactical_tension == 0.0


def test_level1_signal_augmentation(leaf_evaluator):
    """Verifies Level 1 signal augmentation with reranker result."""
    board = chess.Board()
    leaf = leaf_evaluator.evaluate(board)
    signals = extract_level0_signals(board, leaf)

    reranker = CandidateReranker(evaluator=leaf_evaluator, top_k=3)
    res = reranker.select_move(board)

    aug_signals = augment_with_level1_signals(signals, res)
    assert aug_signals.pv_disagreement in [0.0, 1.0]
    assert aug_signals.pv_value_gap >= 0.0
    assert aug_signals.value_margin_1_2 >= 0.0
    assert aug_signals.sound_candidate_count >= 1


def test_rule_based_controller():
    """Verifies rule-based controller escalation decisions."""
    controller = RuleBasedAdaptiveController(
        margin_threshold=0.10,
        entropy_threshold=3.0,
        tension_threshold=0.20,
    )

    from mosaic.adaptive.signals import PositionSignals

    # Case 1: Confident policy -> no escalation
    s_confident = PositionSignals(
        policy_entropy=2.0,
        policy_margin=0.25,
        policy_top1_prob=0.40,
        challenge_proxy=0.20,
        root_value=0.10,
        abs_root_value=0.10,
        is_check=0.0,
        legal_moves_count=20,
        capture_count=1,
        tactical_tension=0.05,
    )
    esc_l1, r_l1 = controller.should_escalate_to_level_1(s_confident)
    assert esc_l1 is False
    assert r_l1 == "confident_policy_direct"

    # Case 2: High entropy -> escalate to Level 1
    s_uncertain = PositionSignals(
        policy_entropy=3.5,
        policy_margin=0.02,
        policy_top1_prob=0.08,
        challenge_proxy=0.40,
        root_value=0.05,
        abs_root_value=0.05,
        is_check=0.0,
        legal_moves_count=35,
        capture_count=2,
        tactical_tension=0.05,
    )
    esc_l1, r_l1 = controller.should_escalate_to_level_1(s_uncertain)
    assert esc_l1 is True

    # Case 3: Policy-value conflict -> escalate to Level 2
    s_conflict = PositionSignals(
        policy_entropy=3.5,
        policy_margin=0.02,
        policy_top1_prob=0.08,
        challenge_proxy=0.60,
        root_value=0.05,
        abs_root_value=0.05,
        is_check=0.0,
        legal_moves_count=35,
        capture_count=2,
        tactical_tension=0.05,
        pv_disagreement=1.0,
        pv_value_gap=0.05,
        value_margin_1_2=0.005,
        sound_candidate_count=2,
    )
    esc_l2, r_l2 = controller.should_escalate_to_level_2(s_conflict)
    assert esc_l2 is True


def test_adaptive_policy_execution(leaf_evaluator):
    """Verifies end-to-end execution of AdaptiveDecisionPolicy."""
    board = chess.Board()
    controller = RuleBasedAdaptiveController()
    reranker = CandidateReranker(evaluator=leaf_evaluator, top_k=3)
    beam = BoundedBeamSearch(evaluator=leaf_evaluator, beam_width=2, max_depth=2, max_nodes=10)

    policy = AdaptiveDecisionPolicy(
        evaluator=leaf_evaluator,
        controller=controller,
        level1_engine=reranker,
        level2_engine=beam,
    )

    result = policy.select_move(board)
    assert result.selected_move_uci is not None
    move = chess.Move.from_uci(result.selected_move_uci)
    assert move in board.legal_moves
    assert result.level_selected in [0, 1, 2]
    assert len(result.escalation_path) >= 1
    assert result.nodes_evaluated >= 1
    assert result.latency_ms > 0.0


def test_selective_controllers_unit():
    """Verifies unit behavior of Experiment 015 selective controllers."""
    from mosaic.adaptive.controllers import (
        CompositionalRiskAdaptiveController,
        ComputeSavingAdaptiveController,
        JointSelectiveController,
        SearchBenefitAdaptiveController,
    )
    from mosaic.adaptive.signals import PositionSignals

    # 1. Quiet position with decisive rerank
    s_quiet_decisive = PositionSignals(
        policy_entropy=2.2,
        policy_margin=0.20,
        policy_top1_prob=0.35,
        challenge_proxy=0.15,
        root_value=0.10,
        abs_root_value=0.10,
        is_check=0.0,
        legal_moves_count=25,
        capture_count=1,
        tactical_tension=0.04,
        pv_disagreement=0.0,
        pv_value_gap=0.0,
        value_margin_1_2=0.065,  # decisive
        value_spread=0.10,
        sound_candidate_count=1,
        checks_given_count=0,
        has_forcing_checks=0.0,
        search_instability_proxy=0.01,
        compositional_risk_score=0.0,
    )

    ctrl_saving = ComputeSavingAdaptiveController()
    esc_l1, _ = ctrl_saving.should_escalate_to_level_1(s_quiet_decisive)
    assert esc_l1 is False  # Confident Level 0 direct

    esc_l2, reason_l2 = ctrl_saving.should_escalate_to_level_2(s_quiet_decisive)
    assert esc_l2 is False
    assert "decisive" in reason_l2 or "single_sound" in reason_l2

    # 2. Quiet position with subtle disagreement (Counterfactual Pathology case)
    s_subtle_trap = PositionSignals(
        policy_entropy=3.1,
        policy_margin=0.05,
        policy_top1_prob=0.15,
        challenge_proxy=0.45,
        root_value=0.05,
        abs_root_value=0.05,
        is_check=0.0,
        legal_moves_count=30,
        capture_count=2,
        tactical_tension=0.06,  # low tension
        pv_disagreement=1.0,    # subtle trap
        pv_value_gap=0.015,
        value_margin_1_2=0.010,
        value_spread=0.08,
        sound_candidate_count=2,
        checks_given_count=0,
        has_forcing_checks=0.0,
        search_instability_proxy=0.02,
        compositional_risk_score=0.35,
    )

    ctrl_risk = CompositionalRiskAdaptiveController()
    esc_l2_risk, reason_risk = ctrl_risk.should_escalate_to_level_2(s_subtle_trap)
    assert esc_l2_risk is False  # Pathology guard prevents shallow minimax blunder!
    assert "pathology_guard_halt" in reason_risk

    # 3. Active tactical crisis with check and forcing checks
    s_tactical_crisis = PositionSignals(
        policy_entropy=3.6,
        policy_margin=0.02,
        policy_top1_prob=0.08,
        challenge_proxy=0.70,
        root_value=-0.15,
        abs_root_value=0.15,
        is_check=1.0,
        legal_moves_count=18,
        capture_count=5,
        tactical_tension=0.28,
        pv_disagreement=1.0,
        pv_value_gap=0.08,
        value_margin_1_2=0.005,
        value_spread=0.30,
        sound_candidate_count=3,
        checks_given_count=2,
        has_forcing_checks=1.0,
        search_instability_proxy=0.45,
        compositional_risk_score=0.65,
    )

    ctrl_benefit = SearchBenefitAdaptiveController()
    esc_l1_ben, _ = ctrl_benefit.should_escalate_to_level_1(s_tactical_crisis)
    esc_l2_ben, _ = ctrl_benefit.should_escalate_to_level_2(s_tactical_crisis)
    assert esc_l1_ben is True
    assert esc_l2_ben is True

    ctrl_joint = JointSelectiveController(benefit_controller=ctrl_benefit)
    esc_l1_j, _ = ctrl_joint.should_escalate_to_level_1(s_tactical_crisis)
    esc_l2_j, _ = ctrl_joint.should_escalate_to_level_2(s_tactical_crisis)
    assert esc_l1_j is True
    assert esc_l2_j is True

