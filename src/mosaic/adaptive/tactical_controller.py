"""Selective Tactical Controller for MOSAIC Experiment 016 (Hypothesis H4).

Implements selective compute allocation:
1. Dynamically detects positions with forcing tactical potential:
   - Presence of forcing checks (has_forcing_checks)
   - High tactical tension (tension_score >= tension_threshold)
   - Narrow candidate margins (margin_l0 <= margin_threshold)
   - Low confidence / high entropy
2. When forcing indicators are active:
   - Escalates to Level 2 Tactical Bounded Search with Quiescence extensions.
3. When position is calm and positional:
   - Halts at Level 1 (Candidate Reranking) or Level 0 (Direct Policy).
   - Protects against shallow minimax noise on quiet/counterfactual positions (Track D).
   - Preserves low average latency and compute budget.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import chess

from mosaic.adaptive.signals import PositionSignals
from mosaic.utils.logging import get_logger

logger = get_logger("adaptive.tactical_controller")


@dataclass
class TacticalControllerDecision:
    """Decision output of selective tactical controller."""

    selected_level: int  # 0, 1, or 2
    escalation_path: List[str]  # e.g. ["L0", "L1", "L2_tactical"]
    reasons: List[str]
    tactical_trigger_active: bool
    trigger_type: Optional[str] = None  # "forcing_check", "high_tension", "candidate_conflict", "none"


class SelectiveTacticalController:
    """Adaptive controller governing selective tactical search allocation."""

    def __init__(
        self,
        tension_threshold: float = 0.15,
        margin_threshold_l0: float = 0.08,
        entropy_threshold_l0: float = 3.20,
        decisive_margin_l1: float = 0.035,
        quiet_tension_l1: float = 0.12,
        force_tactical_on_checks: bool = True,
    ):
        """Initializes selective tactical controller.

        Args:
            tension_threshold: Minimum tension to trigger tactical verification.
            margin_threshold_l0: Policy margin below which position escalates from L0 to L1.
            entropy_threshold_l0: Policy entropy above which position escalates to L1.
            decisive_margin_l1: Value margin above which candidate reranker halts at L1.
            quiet_tension_l1: Tension below which position halts at L1 to avoid search pathology.
            force_tactical_on_checks: Whether forcing checks unconditionally trigger tactical verification.
        """
        self.tension_threshold = tension_threshold
        self.margin_threshold_l0 = margin_threshold_l0
        self.entropy_threshold_l0 = entropy_threshold_l0
        self.decisive_margin_l1 = decisive_margin_l1
        self.quiet_tension_l1 = quiet_tension_l1
        self.force_tactical_on_checks = force_tactical_on_checks

    def evaluate_escalation(
        self,
        signals_l0: PositionSignals,
        signals_l1: Optional[PositionSignals] = None,
    ) -> TacticalControllerDecision:
        """Determines whether to halt at L0, L1, or escalate to Level 2 Tactical Search."""
        reasons: List[str] = []
        path: List[str] = ["L0"]

        # Check for forced moves
        if signals_l0.legal_moves_count <= 1:
            return TacticalControllerDecision(
                selected_level=0,
                escalation_path=path,
                reasons=["forced_move"],
                tactical_trigger_active=False,
                trigger_type="none",
            )

        # Level 0 -> Level 1 Check
        is_confident_l0 = (
            signals_l0.policy_margin >= self.margin_threshold_l0
            and signals_l0.policy_entropy <= self.entropy_threshold_l0
            and signals_l0.tactical_tension <= self.tension_threshold
            and not (self.force_tactical_on_checks and signals_l0.has_forcing_checks)
        )

        if is_confident_l0:
            reasons.append("high_confidence_l0")
            return TacticalControllerDecision(
                selected_level=0,
                escalation_path=path,
                reasons=reasons,
                tactical_trigger_active=False,
                trigger_type="none",
            )

        # Escalate to Level 1
        path.append("L1")
        if signals_l0.policy_margin < self.margin_threshold_l0:
            reasons.append("narrow_l0_margin")
        if signals_l0.tactical_tension > self.tension_threshold:
            reasons.append("high_l0_tension")
        if self.force_tactical_on_checks and signals_l0.has_forcing_checks:
            reasons.append("forcing_checks_present")

        # If L1 signals not yet extracted, return recommendation to evaluate L1
        if signals_l1 is None:
            return TacticalControllerDecision(
                selected_level=1,
                escalation_path=path,
                reasons=reasons,
                tactical_trigger_active=False,
                trigger_type="eval_l1",
            )

        # Level 1 -> Level 2 Tactical Search Check
        # 1. Forcing checks trigger tactical verification
        if self.force_tactical_on_checks and (signals_l1.has_forcing_checks or signals_l0.has_forcing_checks):
            path.append("L2_tactical")
            reasons.append("tactical_trigger_forcing_checks")
            return TacticalControllerDecision(
                selected_level=2,
                escalation_path=path,
                reasons=reasons,
                tactical_trigger_active=True,
                trigger_type="forcing_check",
            )

        # 2. Quiet positional state -> Halt at Level 1 to prevent search pathology
        if signals_l1.tactical_tension <= self.quiet_tension_l1:
            reasons.append("quiet_position_halt")
            return TacticalControllerDecision(
                selected_level=1,
                escalation_path=path,
                reasons=reasons,
                tactical_trigger_active=False,
                trigger_type="none",
            )

        # 3. Decisive reranking margin -> Halt at Level 1
        if signals_l1.value_margin_1_2 is not None and signals_l1.value_margin_1_2 >= self.decisive_margin_l1:
            reasons.append("decisive_l1_value_margin")
            return TacticalControllerDecision(
                selected_level=1,
                escalation_path=path,
                reasons=reasons,
                tactical_trigger_active=False,
                trigger_type="none",
            )

        # 4. Tactical tension or candidate conflict -> Escalate to L2 Tactical Search
        if signals_l1.tactical_tension > self.tension_threshold or (signals_l1.pv_disagreement > 0.5):
            path.append("L2_tactical")
            reasons.append("tactical_tension_escalation")
            return TacticalControllerDecision(
                selected_level=2,
                escalation_path=path,
                reasons=reasons,
                tactical_trigger_active=True,
                trigger_type="high_tension",
            )

        # Default fallback: halt at L1
        reasons.append("l1_default_halt")
        return TacticalControllerDecision(
            selected_level=1,
            escalation_path=path,
            reasons=reasons,
            tactical_trigger_active=False,
            trigger_type="none",
        )
