"""Multi-engine position analysis orchestrator supporting independent and 4! sequential runs."""

import itertools
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from mosaic.cache.specialist_cache import SpecialistCache, compute_cache_key
from mosaic.engines.base import ChessEngine, EngineAnalysisResult
from mosaic.engines.stockfish import StockfishEngine
from mosaic.engines.lc0 import Lc0Engine
from mosaic.engines.maia import MaiaEngine
from mosaic.engines.otter import OtterEngine
from mosaic.engines.dragon import DragonEngine
from mosaic.utils.logging import get_logger

logger = get_logger("analysis.position_analyzer")


class MultiEngineAnalysis(BaseModel):
    """Independent multi-engine analysis result preserving model divergence."""

    position: str = Field(description="FEN of analyzed position")
    move: Optional[str] = Field(default=None, description="Move played in game if available")
    analyses: Dict[str, EngineAnalysisResult] = Field(
        description="Analyses keyed by engine name: stockfish, lc0, maia, otter, dragon"
    )


class SequentialStep(BaseModel):
    """Single step in a sequential permutation chain."""

    step: int
    engine: str
    input_summary: Dict[str, Any]
    output: EngineAnalysisResult


class SequentialPermutationAnalysis(BaseModel):
    """Result of a sequential analysis experiment along a specific permutation."""

    position: str
    move: Optional[str] = None
    mode: str = "sequential"
    permutation: List[str]
    sequential_chain: List[SequentialStep]
    final_analyses: Dict[str, EngineAnalysisResult]


class PositionAnalyzer:
    """Orchestrates independent multi-engine analysis and 24-permutation sequential experiments."""

    def __init__(
        self,
        engines_config: Optional[Dict[str, Any]] = None,
        cache: Optional[SpecialistCache] = None,
    ) -> None:
        cfg = engines_config or {}
        analysis_cfg = cfg.get("analysis", {})
        global_fallback = analysis_cfg.get("allow_synthetic_fallback", False)

        def _merge_cfg(eng_name: str) -> Dict[str, Any]:
            ecfg = dict(analysis_cfg.get(eng_name) or {})
            if "allow_synthetic_fallback" not in ecfg:
                ecfg["allow_synthetic_fallback"] = global_fallback
            return ecfg

        self.engines: Dict[str, ChessEngine] = {
            "stockfish": StockfishEngine(_merge_cfg("stockfish")),
            "lc0": Lc0Engine(_merge_cfg("lc0")),
            "maia": MaiaEngine(_merge_cfg("maia")),
            "otter": OtterEngine(_merge_cfg("otter")),
            "dragon": DragonEngine(_merge_cfg("dragon")),
        }
        self.specialist_names = ["stockfish", "lc0", "maia", "otter", "dragon"]
        self.cache = cache

    def close(self) -> None:
        """Closes all underlying persistent engine processes."""
        for eng in self.engines.values():
            if hasattr(eng, "close"):
                eng.close()

    def __enter__(self) -> "PositionAnalyzer":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def analyze_independent(
        self,
        fen: str,
        context: Optional[Dict[str, Any]] = None,
        selected_engines: Optional[List[str]] = None,
        cache: Optional[SpecialistCache] = None,
        **kwargs: Any,
    ) -> MultiEngineAnalysis:
        """Sends position to each engine independently without cross-model conditioning.

        Leverages SpecialistCache when provided to skip redundant engine inference.
        """
        target_engines = selected_engines or self.specialist_names
        results: Dict[str, EngineAnalysisResult] = {}
        active_cache = cache if cache is not None else self.cache

        played_move = context.get("played_move") if context else None

        for engine_name in target_engines:
            if engine_name in self.engines:
                eng = self.engines[engine_name]
                cached_res = None
                cache_key = None

                if active_cache is not None and active_cache.enabled:
                    search_cfg = eng.get_search_config(**kwargs)
                    cond = eng.get_conditioning(context=context, **kwargs)
                    model_id = eng.get_model_identity()
                    eng_version = eng.get_engine_version()
                    cache_key = compute_cache_key(
                        fen=fen,
                        engine_name=engine_name,
                        engine_version=eng_version,
                        model_identity=model_id,
                        search_config=search_cfg,
                        conditioning=cond,
                    )
                    cached_res = active_cache.get(cache_key, engine_name)

                if cached_res is not None:
                    results[engine_name] = cached_res
                else:
                    try:
                        t0 = time.perf_counter()
                        res = eng.analyze_position(fen, context=context, previous_analyses=None, **kwargs)
                        dt_ms = (time.perf_counter() - t0) * 1000.0

                        if active_cache is not None and active_cache.enabled and cache_key is not None:
                            active_cache.put(
                                cache_key=cache_key,
                                engine_name=engine_name,
                                result=res,
                                inference_time_ms=dt_ms,
                                metadata={
                                    "fen": fen,
                                    "search_config": eng.get_search_config(**kwargs),
                                },
                            )

                        results[engine_name] = res
                    except Exception as e:
                        logger.error(f"Error analyzing with engine {engine_name}: {e}")

        return MultiEngineAnalysis(
            position=fen,
            move=played_move,
            analyses=results,
        )

    def get_all_permutations(self) -> List[List[str]]:
        """Generates all 24 permutations (4!) of the four specialists."""
        return [list(p) for p in itertools.permutations(self.specialist_names)]

    def analyze_sequential(
        self,
        fen: str,
        permutation: List[str],
        context: Optional[Dict[str, Any]] = None,
    ) -> SequentialPermutationAnalysis:
        """Executes sequential analysis along a permutation.

        Each subsequent engine receives the original position PLUS structured
        outputs from all prior specialists in the chain.
        """
        chain: List[SequentialStep] = []
        accumulated_analyses: Dict[str, Any] = {}
        played_move = context.get("played_move") if context else None

        for step_idx, engine_name in enumerate(permutation, start=1):
            if engine_name not in self.engines:
                continue

            eng = self.engines[engine_name]
            # Prior models' structured analyses
            prior_context = {
                eng_name: acc_res.model_dump()
                for eng_name, acc_res in accumulated_analyses.items()
            }

            input_summary = {
                "step": step_idx,
                "engine": engine_name,
                "prior_models_in_chain": list(accumulated_analyses.keys()),
            }

            output = eng.analyze_position(
                fen,
                context=context,
                previous_analyses=prior_context,
            )

            accumulated_analyses[engine_name] = output
            chain.append(
                SequentialStep(
                    step=step_idx,
                    engine=engine_name,
                    input_summary=input_summary,
                    output=output,
                )
            )

        return SequentialPermutationAnalysis(
            position=fen,
            move=played_move,
            mode="sequential",
            permutation=permutation,
            sequential_chain=chain,
            final_analyses=accumulated_analyses,
        )
