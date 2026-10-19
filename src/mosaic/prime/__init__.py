"""MOSAIC Prime v1 Engine Architecture Package.

Provides high-performance, bounded iterative-deepening search, tactical quiescence,
adaptive candidate expansion, history awareness, and controlled creative diversity
built on top of the certified MOSAIC v1.0.0 SoftMoE neural model.
"""

from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.transposition_table import PrimeTranspositionTable, PrimeBoundType
from mosaic.prime.quiescence import PrimeQuiescenceSearch
from mosaic.prime.candidate_expansion import PrimeCandidateGenerator
from mosaic.prime.history_tracker import PrimeHistoryTracker
from mosaic.prime.adaptive_budget import PrimeBudgetController
from mosaic.prime.alpha_beta import PrimeAlphaBetaSearch
from mosaic.prime.creative_selector import PrimeCreativeSelector
from mosaic.prime.prime_engine import MosaicPrimeEngine

__all__ = [
    "PrimeNeuralEvaluator",
    "PrimeTranspositionTable",
    "PrimeBoundType",
    "PrimeQuiescenceSearch",
    "PrimeCandidateGenerator",
    "PrimeHistoryTracker",
    "PrimeBudgetController",
    "PrimeAlphaBetaSearch",
    "PrimeCreativeSelector",
    "MosaicPrimeEngine",
]
