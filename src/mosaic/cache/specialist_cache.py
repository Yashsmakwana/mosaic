"""Specialist Analysis Cache with L1 (memory) and L2 (disk) storage.

Preserves engine analysis results across pipeline runs, decoupling expensive
neural/UCI inference from downstream permutations, meta-evaluations, and hypothesis testing.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
from mosaic.engines.base import EngineAnalysisResult
from mosaic.utils.logging import get_logger

logger = get_logger("cache.specialist_cache")


def normalize_fen(fen: str) -> str:
    """Normalizes FEN into canonical chess.Board format to ensure identical cache keys."""
    try:
        return chess.Board(fen.strip()).fen()
    except Exception:
        return fen.strip()


def compute_cache_key(
    fen: str,
    engine_name: str,
    engine_version: str,
    model_identity: str,
    search_config: Dict[str, Any],
    conditioning: Optional[Dict[str, Any]] = None,
    schema_version: str = "1.0.0",
) -> str:
    """Computes a deterministic SHA-256 cache key for an engine analysis configuration.

    Guarantees that:
    1. Identical board positions with identical search budgets produce identical keys.
    2. Any change to depth, nodes, multipv, weights, conditioning, or schema changes the key.
    3. Cross-experiment contamination and stale configurations are mathematically prevented.
    """
    canonical_fen = normalize_fen(fen)

    payload = {
        "schema_version": str(schema_version),
        "fen": canonical_fen,
        "engine_name": str(engine_name).lower(),
        "engine_version": str(engine_version),
        "model_identity": str(model_identity),
        "search_config": {str(k): v for k, v in sorted((search_config or {}).items())},
        "conditioning": {str(k): v for k, v in sorted((conditioning or {}).items())},
    }

    raw_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw_json.encode("utf-8")).hexdigest()


class SpecialistCache:
    """Two-tier (Memory + Disk) cache for chess engine specialist analyses."""

    def __init__(self, cache_dir: Optional[Path] = None, enabled: bool = True) -> None:
        if cache_dir is None:
            root = Path(__file__).resolve().parents[3]
            cache_dir = root / "data" / "cache" / "specialists"
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled

        # L1 Memory Cache: {cache_key: (EngineAnalysisResult, original_time_ms)}
        self._memory_cache: Dict[str, Tuple[EngineAnalysisResult, float]] = {}

        # Telemetry
        self._stats = {
            "queries": 0,
            "hits": 0,
            "misses": 0,
            "time_saved_ms": 0.0,
            "by_engine": {},
        }

        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_engine_dir(self, engine_name: str) -> Path:
        edir = self.cache_dir / engine_name.lower()
        edir.mkdir(parents=True, exist_ok=True)
        return edir

    def _get_cache_file(self, engine_name: str, cache_key: str) -> Path:
        return self._get_engine_dir(engine_name) / f"{cache_key}.json"

    def get(
        self,
        cache_key: str,
        engine_name: str,
    ) -> Optional[EngineAnalysisResult]:
        """Retrieves a cached analysis result by key.

        Returns None on cache miss or when caching is disabled.
        """
        if not self.enabled:
            return None

        self._stats["queries"] += 1
        eng_stats = self._stats["by_engine"].setdefault(
            engine_name, {"queries": 0, "hits": 0, "misses": 0, "time_saved_ms": 0.0}
        )
        eng_stats["queries"] += 1

        # 1. Check L1 Memory Cache
        if cache_key in self._memory_cache:
            result, original_ms = self._memory_cache[cache_key]
            self._stats["hits"] += 1
            self._stats["time_saved_ms"] += original_ms
            eng_stats["hits"] += 1
            eng_stats["time_saved_ms"] += original_ms
            logger.debug(f"L1 Cache hit for {engine_name} [{cache_key[:8]}] (saved {original_ms:.1f}ms)")
            return result

        # 2. Check L2 Disk Cache
        cache_file = self._get_cache_file(engine_name, cache_key)
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                analysis_dict = data.get("analysis_result", {})
                original_ms = float(data.get("inference_time_ms", 0.0))

                # Inject cache provenance into raw_output
                raw_out = analysis_dict.get("raw_output", {})
                raw_out["cached"] = True
                raw_out["cache_key"] = cache_key
                raw_out["original_search_time_ms"] = original_ms
                analysis_dict["raw_output"] = raw_out

                result = EngineAnalysisResult.model_validate(analysis_dict)

                # Store in L1 for subsequent calls in same process
                self._memory_cache[cache_key] = (result, original_ms)

                self._stats["hits"] += 1
                self._stats["time_saved_ms"] += original_ms
                eng_stats["hits"] += 1
                eng_stats["time_saved_ms"] += original_ms
                logger.debug(f"L2 Disk Cache hit for {engine_name} [{cache_key[:8]}] (saved {original_ms:.1f}ms)")
                return result
            except Exception as e:
                logger.warning(f"Failed to read cache file {cache_file}: {e}")

        # Cache miss
        self._stats["misses"] += 1
        eng_stats["misses"] += 1
        return None

    def put(
        self,
        cache_key: str,
        engine_name: str,
        result: EngineAnalysisResult,
        metadata: Optional[Dict[str, Any]] = None,
        inference_time_ms: float = 0.0,
    ) -> None:
        """Stores an engine analysis result into L1 memory and L2 disk cache."""
        if not self.enabled:
            return

        # Ensure original time is preserved
        if inference_time_ms <= 0.0:
            inference_time_ms = float(result.raw_output.get("search_time_ms", 0.0) or result.raw_output.get("inference_time_ms", 0.0))

        # Inject cache provenance
        if isinstance(result.raw_output, dict):
            result.raw_output["cached"] = True
            result.raw_output["cache_key"] = cache_key
            result.raw_output["original_search_time_ms"] = inference_time_ms

        # Store in L1
        self._memory_cache[cache_key] = (result, inference_time_ms)

        # Store in L2
        cache_file = self._get_cache_file(engine_name, cache_key)
        cache_record = {
            "cache_key": cache_key,
            "engine_name": engine_name,
            "cached_at_utc": datetime.now(timezone.utc).isoformat(),
            "inference_time_ms": round(inference_time_ms, 2),
            "metadata": metadata or {},
            "analysis_result": result.model_dump(),
        }

        try:
            # Atomic write via temp file
            temp_file = cache_file.with_suffix(".tmp")
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(cache_record, f, indent=2)
            os.replace(temp_file, cache_file)
            logger.debug(f"Cached {engine_name} analysis to {cache_file.name}")
        except Exception as e:
            logger.warning(f"Failed to write cache file {cache_file}: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Returns cache telemetry summary including hit rates and estimated time saved."""
        queries = self._stats["queries"]
        hits = self._stats["hits"]
        hit_rate = (hits / queries * 100.0) if queries > 0 else 0.0

        by_eng = {}
        for eng, s in self._stats["by_engine"].items():
            q = s["queries"]
            h = s["hits"]
            by_eng[eng] = {
                "queries": q,
                "hits": h,
                "misses": s["misses"],
                "hit_rate_pct": round((h / q * 100.0) if q > 0 else 0.0, 2),
                "time_saved_seconds": round(s["time_saved_ms"] / 1000.0, 2),
            }

        return {
            "enabled": self.enabled,
            "total_queries": queries,
            "hits": hits,
            "misses": self._stats["misses"],
            "hit_rate_pct": round(hit_rate, 2),
            "estimated_time_saved_seconds": round(self._stats["time_saved_ms"] / 1000.0, 2),
            "by_engine": by_eng,
            "l1_entries": len(self._memory_cache),
        }

    def reset_stats(self) -> None:
        """Resets query and hit counters without clearing stored data."""
        self._stats = {
            "queries": 0,
            "hits": 0,
            "misses": 0,
            "time_saved_ms": 0.0,
            "by_engine": {},
        }

    def clear(self) -> None:
        """Clears both L1 memory cache and all L2 disk cache files."""
        self._memory_cache.clear()
        self.reset_stats()
        if self.cache_dir.exists():
            for p in self.cache_dir.glob("**/*.json"):
                try:
                    p.unlink()
                except Exception:
                    pass
