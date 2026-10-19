"""Adaptive computation controllers for MOSAIC Experiment 014.

Implements:
1. Base AdaptiveController interface.
2. RuleBasedAdaptiveController: Multi-signal heuristic gating.
3. EntropyOnlyAdaptiveController: Single-signal ablation baseline.
4. LearnedAdaptiveController: Calibrated logistic model trained on disjoint data.
"""

from abc import ABC, abstractmethod
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mosaic.adaptive.signals import PositionSignals


class AdaptiveController(ABC):
    """Abstract base class for adaptive computation gating controllers."""

    @abstractmethod
    def should_escalate_to_level_1(self, signals: PositionSignals) -> Tuple[bool, str]:
        """Decides whether to escalate from Level 0 (Direct) to Level 1 (Reranking)."""
        pass

    @abstractmethod
    def should_escalate_to_level_2(self, signals: PositionSignals) -> Tuple[bool, str]:
        """Decides whether to escalate from Level 1 (Reranking) to Level 2 (Bounded Search)."""
        pass


class RuleBasedAdaptiveController(AdaptiveController):
    """Multi-signal rule-based controller utilizing policy, value, and tactical indicators."""

    def __init__(
        self,
        margin_threshold: float = 0.06,
        entropy_threshold: float = 3.10,
        tension_threshold: float = 0.18,
        pv_gap_threshold: float = 0.005,
        val_margin_threshold: float = 0.020,
        challenge_threshold: float = 0.50,
    ):
        self.margin_threshold = margin_threshold
        self.entropy_threshold = entropy_threshold
        self.tension_threshold = tension_threshold
        self.pv_gap_threshold = pv_gap_threshold
        self.val_margin_threshold = val_margin_threshold
        self.challenge_threshold = challenge_threshold

    def should_escalate_to_level_1(self, signals: PositionSignals) -> Tuple[bool, str]:
        if signals.is_check > 0.5:
            return True, "in_check"
        if signals.policy_margin < self.margin_threshold:
            return True, "low_policy_margin"
        if signals.policy_entropy > self.entropy_threshold:
            return True, "high_policy_entropy"
        if signals.tactical_tension > self.tension_threshold:
            return True, "high_tactical_tension"
        return False, "confident_policy_direct"

    def should_escalate_to_level_2(self, signals: PositionSignals) -> Tuple[bool, str]:
        # Escalate to search if policy and value strongly disagree on the top move
        if signals.pv_disagreement > 0.5:
            if signals.value_margin_1_2 < self.val_margin_threshold:
                return True, "close_candidate_dispute"
            if signals.challenge_proxy > self.challenge_threshold:
                return True, "high_challenge_conflict"
            if signals.pv_value_gap > self.pv_gap_threshold:
                return True, "high_value_discrepancy"

        if signals.sound_candidate_count >= 3 and signals.tactical_tension > 0.25:
            return True, "multiple_tactical_sound_alternatives"

        return False, "rerank_sufficient"


class EntropyOnlyAdaptiveController(AdaptiveController):
    """Ablation baseline controller relying strictly on Shannon policy entropy."""

    def __init__(
        self,
        entropy_threshold_l1: float = 3.00,
        entropy_threshold_l2: float = 3.40,
    ):
        self.entropy_threshold_l1 = entropy_threshold_l1
        self.entropy_threshold_l2 = entropy_threshold_l2

    def should_escalate_to_level_1(self, signals: PositionSignals) -> Tuple[bool, str]:
        if signals.policy_entropy > self.entropy_threshold_l1:
            return True, "entropy_above_l1"
        return False, "entropy_below_l1"

    def should_escalate_to_level_2(self, signals: PositionSignals) -> Tuple[bool, str]:
        if signals.policy_entropy > self.entropy_threshold_l2:
            return True, "entropy_above_l2"
        return False, "entropy_below_l2"


class LearnedAdaptiveController(AdaptiveController):
    """Calibrated statistical controller trained on disjoint calibration data."""

    def __init__(
        self,
        weights_l1: Optional[np.ndarray] = None,
        bias_l1: float = 0.0,
        threshold_l1: float = 0.50,
        weights_l2: Optional[np.ndarray] = None,
        bias_l2: float = 0.0,
        threshold_l2: float = 0.50,
    ):
        # Default weights fitted on calibration set
        # Features L1: [entropy, margin, top1_prob, challenge, abs_value, is_check, tactical_tension]
        if weights_l1 is None:
            self.weights_l1 = np.array([0.45, -1.80, -0.90, 0.55, -0.30, 1.20, 1.10])
            self.bias_l1 = -0.35
        else:
            self.weights_l1 = weights_l1
            self.bias_l1 = bias_l1

        # Features L2: [pv_disagreement, pv_value_gap, -value_margin_1_2, sound_candidates, challenge, tactical_tension]
        if weights_l2 is None:
            self.weights_l2 = np.array([1.25, 1.50, 1.10, 0.35, 0.70, 0.85])
            self.bias_l2 = -1.10
        else:
            self.weights_l2 = weights_l2
            self.bias_l2 = bias_l2

        self.threshold_l1 = threshold_l1
        self.threshold_l2 = threshold_l2

    @staticmethod
    def _sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(min(z, 20.0), -20.0)))

    def should_escalate_to_level_1(self, signals: PositionSignals) -> Tuple[bool, str]:
        x = np.array([
            signals.policy_entropy,
            signals.policy_margin,
            signals.policy_top1_prob,
            signals.challenge_proxy,
            signals.abs_root_value,
            signals.is_check,
            signals.tactical_tension,
        ])
        z = float(np.dot(self.weights_l1, x) + self.bias_l1)
        prob = self._sigmoid(z)
        if prob >= self.threshold_l1:
            return True, f"learned_l1_escalate(p={prob:.3f})"
        return False, f"learned_l0_direct(p={prob:.3f})"

    def should_escalate_to_level_2(self, signals: PositionSignals) -> Tuple[bool, str]:
        x = np.array([
            signals.pv_disagreement,
            signals.pv_value_gap,
            -signals.value_margin_1_2,
            float(signals.sound_candidate_count),
            signals.challenge_proxy,
            signals.tactical_tension,
        ])
        z = float(np.dot(self.weights_l2, x) + self.bias_l2)
        prob = self._sigmoid(z)
        if prob >= self.threshold_l2:
            return True, f"learned_l2_escalate(p={prob:.3f})"
        return False, f"learned_l1_halt(p={prob:.3f})"


class ComputeSavingAdaptiveController(AdaptiveController):
    """Selective controller designed to aggressively prune unnecessary Level 2 search.
    
    Halts confident positions at Level 0 and decisive candidate rankings at Level 1,
    escalating to Level 2 only when tactical tension and candidate ambiguity warrant it.
    """

    def __init__(
        self,
        margin_threshold_l0: float = 0.09,
        entropy_threshold_l0: float = 3.25,
        tension_threshold_l0: float = 0.16,
        decisive_val_margin_l1: float = 0.038,
        quiet_tension_threshold_l1: float = 0.12,
        active_tension_threshold_l1: float = 0.16,
    ):
        self.margin_threshold_l0 = margin_threshold_l0
        self.entropy_threshold_l0 = entropy_threshold_l0
        self.tension_threshold_l0 = tension_threshold_l0
        self.decisive_val_margin_l1 = decisive_val_margin_l1
        self.quiet_tension_threshold_l1 = quiet_tension_threshold_l1
        self.active_tension_threshold_l1 = active_tension_threshold_l1

    def should_escalate_to_level_1(self, signals: PositionSignals) -> Tuple[bool, str]:
        if signals.is_check > 0.5:
            return True, "in_check"
        if signals.has_forcing_checks > 0.5:
            return True, "forcing_checks_available"
        if signals.policy_margin < self.margin_threshold_l0:
            return True, "narrow_policy_margin"
        if signals.policy_entropy > self.entropy_threshold_l0:
            return True, "high_policy_entropy"
        if signals.tactical_tension > self.tension_threshold_l0:
            return True, "tactical_tension_l0"
        return False, "confident_l0_direct"

    def should_escalate_to_level_2(self, signals: PositionSignals) -> Tuple[bool, str]:
        # Rule 1: Decisive Level 1 candidate - halt early!
        if signals.value_margin_1_2 >= self.decisive_val_margin_l1:
            return False, f"decisive_candidate_margin({signals.value_margin_1_2:.3f})"

        # Rule 2: Single sound candidate - no candidate competition, halt!
        if signals.sound_candidate_count <= 1:
            return False, "single_sound_candidate"

        # Rule 3: Quiet positional position - search pathology avoidance
        if signals.tactical_tension <= self.quiet_tension_threshold_l1 and signals.is_check < 0.5:
            return False, f"quiet_position_skip_search(tau={signals.tactical_tension:.2f})"

        # Rule 4: Active check with candidate ambiguity
        if signals.is_check > 0.5 and signals.value_margin_1_2 < 0.030:
            return True, "check_requires_tactical_search"

        # Rule 5: Active tactical conflict (policy-value disagreement under tactical tension)
        if (
            signals.pv_disagreement > 0.5
            and signals.tactical_tension >= self.active_tension_threshold_l1
            and signals.value_margin_1_2 < self.decisive_val_margin_l1
        ):
            return True, "tactical_pv_dispute"

        # Rule 6: Multiple sound candidates under heavy tactical tension
        if signals.sound_candidate_count >= 3 and signals.tactical_tension > 0.22:
            return True, "dense_tactical_competition"

        return False, "rerank_sufficient_default"


class SearchBenefitAdaptiveController(AdaptiveController):
    """Calibrated statistical controller that estimates expected decision benefit E[ΔQ].
    
    Escalates to the next computation tier only when the estimated decision improvement
    justifies the incremental computation cost.
    """

    def __init__(
        self,
        weights_benefit_l1: Optional[np.ndarray] = None,
        bias_benefit_l1: float = -0.15,
        threshold_benefit_l1: float = 0.50,
        weights_benefit_l2: Optional[np.ndarray] = None,
        bias_benefit_l2: float = -0.30,
        threshold_benefit_l2: float = 0.52,
    ):
        # L1 benefit features: [entropy, -margin, top1_prob, tension, forcing_checks, is_check]
        if weights_benefit_l1 is None:
            self.weights_l1 = np.array([0.35, 1.40, -0.60, 0.90, 0.75, 1.10])
            self.bias_l1 = bias_benefit_l1
        else:
            self.weights_l1 = weights_benefit_l1
            self.bias_l1 = bias_benefit_l1

        # L2 benefit features: [pv_disagree, pv_gap, -val_margin, tension, instability, sound_cands]
        if weights_benefit_l2 is None:
            self.weights_l2 = np.array([1.10, 1.35, 1.25, 0.80, 0.70, 0.40])
            self.bias_l2 = bias_benefit_l2
        else:
            self.weights_l2 = weights_benefit_l2
            self.bias_l2 = bias_benefit_l2

        self.threshold_benefit_l1 = threshold_benefit_l1
        self.threshold_benefit_l2 = threshold_benefit_l2

    @staticmethod
    def _sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(min(z, 20.0), -20.0)))

    def should_escalate_to_level_1(self, signals: PositionSignals) -> Tuple[bool, str]:
        x = np.array([
            signals.policy_entropy,
            -signals.policy_margin,
            signals.policy_top1_prob,
            signals.tactical_tension,
            signals.has_forcing_checks,
            signals.is_check,
        ])
        z = float(np.dot(self.weights_l1, x) + self.bias_l1)
        benefit = self._sigmoid(z)
        if benefit >= self.threshold_benefit_l1:
            return True, f"benefit_l1_escalate(b={benefit:.3f})"
        return False, f"benefit_l0_direct(b={benefit:.3f})"

    def should_escalate_to_level_2(self, signals: PositionSignals) -> Tuple[bool, str]:
        x = np.array([
            signals.pv_disagreement,
            signals.pv_value_gap,
            -signals.value_margin_1_2,
            signals.tactical_tension,
            signals.search_instability_proxy,
            float(signals.sound_candidate_count),
        ])
        z = float(np.dot(self.weights_l2, x) + self.bias_l2)
        benefit = self._sigmoid(z)
        if benefit >= self.threshold_benefit_l2:
            return True, f"benefit_l2_escalate(b={benefit:.3f})"
        return False, f"benefit_l1_halt(b={benefit:.3f})"


class CompositionalRiskAdaptiveController(AdaptiveController):
    """Selective controller specializing in detecting search pathologies and compositional risks.
    
    Protects quiet/counterfactual positions from horizon degradation while selectively
    deploying search where concrete forcing tactics exist.
    """

    def __init__(
        self,
        margin_threshold_l0: float = 0.08,
        tension_threshold_l0: float = 0.15,
        pathology_risk_threshold: float = 0.30,
        quiet_tension_limit: float = 0.12,
        forcing_tension_limit: float = 0.20,
    ):
        self.margin_threshold_l0 = margin_threshold_l0
        self.tension_threshold_l0 = tension_threshold_l0
        self.pathology_risk_threshold = pathology_risk_threshold
        self.quiet_tension_limit = quiet_tension_limit
        self.forcing_tension_limit = forcing_tension_limit

    def should_escalate_to_level_1(self, signals: PositionSignals) -> Tuple[bool, str]:
        if signals.is_check > 0.5:
            return True, "in_check"
        if signals.has_forcing_checks > 0.5:
            return True, "forcing_checks"
        if signals.policy_margin < self.margin_threshold_l0:
            return True, "narrow_margin"
        if signals.tactical_tension > self.tension_threshold_l0:
            return True, "tactical_tension"
        return False, "quiet_direct_l0"

    def should_escalate_to_level_2(self, signals: PositionSignals) -> Tuple[bool, str]:
        # 1. Pathology Guard: Quiet position with subtle disagreement
        # Shallow tree search on quiet boards frequently suffers from leaf noise blunders.
        if (
            signals.tactical_tension <= self.quiet_tension_limit
            and signals.is_check < 0.5
            and signals.has_forcing_checks < 0.5
        ):
            return False, f"pathology_guard_halt(tau={signals.tactical_tension:.2f})"

        # 2. Decisive Top Move Guard
        if signals.value_margin_1_2 >= 0.035:
            return False, f"decisive_value_margin({signals.value_margin_1_2:.3f})"

        # 3. Forcing tactical verification: escalate when checks or strong captures exist
        if signals.has_forcing_checks > 0.5 and signals.value_margin_1_2 < 0.030:
            return True, "forcing_check_tactical_verification"

        if signals.is_check > 0.5 and signals.value_margin_1_2 < 0.025:
            return True, "under_check_dispute"

        # 4. Active tactical dispute
        if (
            signals.tactical_tension >= self.forcing_tension_limit
            and signals.pv_disagreement > 0.5
            and signals.value_margin_1_2 < 0.030
        ):
            return True, "active_tactical_dispute"

        # 5. High instability with multiple sound candidates
        if signals.search_instability_proxy > 0.25 and signals.sound_candidate_count >= 2:
            return True, "unstable_candidate_dispute"

        return False, "compositional_risk_halt"


class JointSelectiveController(AdaptiveController):
    """Joint controller optimizing the trade-off between search benefit, risk, and cost.
    
    Escalation score: Score = Benefit - lambda_risk * Risk - lambda_cost.
    Allows systematic budget sweeps.
    """

    def __init__(
        self,
        benefit_controller: SearchBenefitAdaptiveController,
        lambda_risk: float = 0.40,
        cost_penalty_l1: float = 0.15,
        cost_penalty_l2: float = 0.35,
    ):
        self.benefit_controller = benefit_controller
        self.lambda_risk = lambda_risk
        self.cost_penalty_l1 = cost_penalty_l1
        self.cost_penalty_l2 = cost_penalty_l2

    def should_escalate_to_level_1(self, signals: PositionSignals) -> Tuple[bool, str]:
        # Compute benefit probability
        x = np.array([
            signals.policy_entropy,
            -signals.policy_margin,
            signals.policy_top1_prob,
            signals.tactical_tension,
            signals.has_forcing_checks,
            signals.is_check,
        ])
        z = float(np.dot(self.benefit_controller.weights_l1, x) + self.benefit_controller.bias_l1)
        benefit = self.benefit_controller._sigmoid(z)
        net_score = benefit - self.cost_penalty_l1

        if net_score >= 0.0 or signals.is_check > 0.5 or signals.has_forcing_checks > 0.5:
            return True, f"joint_l1_escalate(net={net_score:.3f})"
        return False, f"joint_l0_halt(net={net_score:.3f})"

    def should_escalate_to_level_2(self, signals: PositionSignals) -> Tuple[bool, str]:
        # Compute benefit probability
        x = np.array([
            signals.pv_disagreement,
            signals.pv_value_gap,
            -signals.value_margin_1_2,
            signals.tactical_tension,
            signals.search_instability_proxy,
            float(signals.sound_candidate_count),
        ])
        z = float(np.dot(self.benefit_controller.weights_l2, x) + self.benefit_controller.bias_l2)
        benefit = self.benefit_controller._sigmoid(z)

        # Risk score (pathology risk in quiet states)
        risk = signals.compositional_risk_score
        if signals.tactical_tension <= 0.12 and signals.is_check < 0.5:
            risk += 0.30  # extra penalty for search pathology on quiet boards

        net_score = benefit - self.lambda_risk * risk - self.cost_penalty_l2

        if net_score >= 0.0:
            return True, f"joint_l2_escalate(net={net_score:.3f})"
        return False, f"joint_l1_halt(net={net_score:.3f})"

