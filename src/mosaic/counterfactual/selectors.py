"""Candidate move selection policies for MOSAIC Experiment 005.

Implements interpretable non-learned candidate move selectors:
- Baseline A: Stockfish #1 (objective optimal move, CPL = 0)
- Baseline B: Lowest-CPL Alternative (minimal concession alternative, CPL > 0)
- Baseline C: Max Defensive Narrowness (single-reply bottleneck maximizer)
- Baseline D: Max Estimated Gap (expected human drop based on Maia's top response)
- Baseline E: Behavioral Divergence (maximal SF/Maia divergence & entropy)
- Baseline F: Heuristic MOSAIC (parameterized multi-component composite score)
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from mosaic.counterfactual.policy_features import extract_candidate_features


class CandidateSelector(ABC):
    """Abstract base class for candidate move selectors."""

    def __init__(self, name: str):
        self.name = name

    def gate_candidates(
        self, candidates: List[Dict[str, Any]], quality_threshold: float = 25.0
    ) -> List[Dict[str, Any]]:
        """Filter candidate moves to those respecting the objective quality bound.

        If no candidates pass the quality threshold, gracefully falls back to the
        lowest CPL candidate available to ensure an objectively valid move is always returned.
        """
        gated = [
            c
            for c in candidates
            if float(c.get("stockfish_cpl", 0.0) or 0.0) <= quality_threshold
        ]
        if not gated and candidates:
            min_cpl_cand = min(
                candidates,
                key=lambda c: float(c.get("stockfish_cpl", 9999.0) or 9999.0),
            )
            gated = [min_cpl_cand]
        return gated

    @abstractmethod
    def score_candidate(
        self, candidate: Dict[str, Any], features: Dict[str, float]
    ) -> float:
        """Compute candidate preference score."""
        pass

    def select(
        self, candidates: List[Dict[str, Any]], quality_threshold: float = 25.0
    ) -> Dict[str, Any]:
        """Select the preferred candidate move under the quality threshold.

        Resolves ties deterministically by preferring the lower Stockfish CPL.
        """
        if not candidates:
            raise ValueError("Candidate list cannot be empty.")
        gated = self.gate_candidates(candidates, quality_threshold=quality_threshold)

        best_cand = None
        best_score = -float("inf")
        best_cpl = float("inf")

        for cand in gated:
            feats = extract_candidate_features(cand)
            score = self.score_candidate(cand, feats)
            cpl = feats["stockfish_cpl"]

            # Maximize score, break ties with lowest CPL
            if score > best_score or (abs(score - best_score) < 1e-6 and cpl < best_cpl):
                best_score = score
                best_cpl = cpl
                best_cand = cand

        return best_cand if best_cand is not None else gated[0]


class BaselineA_StockfishTop1(CandidateSelector):
    """Baseline A: Conventional chess engine choice (Stockfish #1, CPL = 0)."""

    def __init__(self):
        super().__init__("Baseline A: Stockfish #1")

    def score_candidate(
        self, candidate: Dict[str, Any], features: Dict[str, float]
    ) -> float:
        return -features["stockfish_cpl"]


class BaselineB_LowestCPLAlternative(CandidateSelector):
    """Baseline B: Minimal-deviation alternative (lowest CPL > 0)."""

    def __init__(self):
        super().__init__("Baseline B: Lowest-CPL Alternative")

    def select(
        self, candidates: List[Dict[str, Any]], quality_threshold: float = 25.0
    ) -> Dict[str, Any]:
        gated = self.gate_candidates(candidates, quality_threshold=quality_threshold)
        alternatives = [
            c for c in gated if float(c.get("stockfish_cpl", 0.0) or 0.0) > 0.0
        ]
        if alternatives:
            return min(
                alternatives,
                key=lambda c: float(c.get("stockfish_cpl", 9999.0) or 9999.0),
            )
        # Fallback to overall lowest CPL
        return min(
            gated, key=lambda c: float(c.get("stockfish_cpl", 9999.0) or 9999.0)
        )

    def score_candidate(
        self, candidate: Dict[str, Any], features: Dict[str, float]
    ) -> float:
        return -features["stockfish_cpl"]


class BaselineC_MaxDefensiveNarrowness(CandidateSelector):
    """Baseline C: Bottleneck maximizer (highest Defensive Narrowness under quality gate)."""

    def __init__(self):
        super().__init__("Baseline C: Max Defensive Narrowness")

    def score_candidate(
        self, candidate: Dict[str, Any], features: Dict[str, float]
    ) -> float:
        return features["sf_defensive_narrowness"]


class BaselineD_MaxEstimatedGap(CandidateSelector):
    """Baseline D: Highest expected human degradation (based on Maia's top response CPL)."""

    def __init__(self):
        super().__init__("Baseline D: Max Estimated Gap")

    def score_candidate(
        self, candidate: Dict[str, Any], features: Dict[str, float]
    ) -> float:
        return features["estimated_human_defensive_gap"]


class BaselineE_BehavioralDivergence(CandidateSelector):
    """Baseline E: Behavioral divergence maximizer (SF/Maia disagreement + Maia entropy)."""

    def __init__(self):
        super().__init__("Baseline E: Behavioral Divergence")

    def score_candidate(
        self, candidate: Dict[str, Any], features: Dict[str, float]
    ) -> float:
        return features["behavioral_divergence_score"]


class BaselineF_HeuristicMosaic(CandidateSelector):
    """Baseline F: Multi-component parameterized heuristic combining quality, narrowness, gap, and divergence."""

    def __init__(
        self,
        w_narrowness: float = 0.35,
        w_estimated_gap: float = 0.35,
        w_divergence: float = 0.20,
        w_cpl_penalty: float = 0.10,
    ):
        super().__init__("Baseline F: Heuristic MOSAIC")
        self.w_narrowness = w_narrowness
        self.w_estimated_gap = w_estimated_gap
        self.w_divergence = w_divergence
        self.w_cpl_penalty = w_cpl_penalty

    def score_candidate(
        self, candidate: Dict[str, Any], features: Dict[str, float]
    ) -> float:
        norm_narrowness = features["sf_defensive_narrowness"]
        norm_est_gap = min(1.0, features["estimated_human_defensive_gap"] / 100.0)
        norm_divergence = features["behavioral_divergence_score"]
        norm_cpl = min(1.0, features["stockfish_cpl"] / 25.0)

        score = (
            self.w_narrowness * norm_narrowness
            + self.w_estimated_gap * norm_est_gap
            + self.w_divergence * norm_divergence
            - self.w_cpl_penalty * norm_cpl
        )
        return score
