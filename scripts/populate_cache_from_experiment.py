"""Populates the SpecialistCache from verified Experiment 001 results.

Allows subsequent experiments to instantly reuse the ~33 minutes of specialist
inference already computed on the 100 human-vs-human positions.
"""

import json
from pathlib import Path
import time
from typing import Any, Dict

from mosaic.cache.specialist_cache import SpecialistCache, compute_cache_key
from mosaic.engines.base import EngineAnalysisResult

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "data" / "processed" / "experiments" / "001_human_sample"
INDEPENDENT_FILE = EXP_DIR / "independent" / "independent_analyses.jsonl"
POSITIONS_FILE = EXP_DIR / "positions.jsonl"


def populate() -> None:
    print(f"[*] Ingesting verified specialist analyses from {INDEPENDENT_FILE} into SpecialistCache...")
    cache = SpecialistCache()

    # Load positions for context
    positions_by_id: Dict[str, Dict[str, Any]] = {}
    with open(POSITIONS_FILE, "r", encoding="utf-8") as pf:
        for line in pf:
            if line.strip():
                p = json.loads(line)
                positions_by_id[p["position_id"]] = p

    # Load analyzer to get exact model identities and configs
    from mosaic.analysis.position_analyzer import PositionAnalyzer
    from mosaic.utils.config import load_config
    engines_cfg = load_config("engines")
    analyzer = PositionAnalyzer(engines_cfg)

    ingested = 0
    with open(INDEPENDENT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            pos_id = rec["position_id"]
            fen = rec["fen"]
            pos_data = positions_by_id.get(pos_id, {})
            ctx = {
                "move_history": pos_data.get("move_history", []),
                "white_elo": pos_data.get("white_elo", 1500),
                "black_elo": pos_data.get("black_elo", 1500),
                "time_control": pos_data.get("time_control", "600+0"),
            }

            analyses = rec["engine_analyses"]

            for eng_name in ["stockfish", "lc0", "maia", "otter"]:
                if eng_name in analyses:
                    eng = analyzer.engines[eng_name]
                    eng_res = EngineAnalysisResult.model_validate(analyses[eng_name])
                    key = compute_cache_key(
                        fen=fen,
                        engine_name=eng_name,
                        engine_version=eng.get_engine_version(),
                        model_identity=eng.get_model_identity(),
                        search_config=eng.get_search_config(),
                        conditioning=eng.get_conditioning(context=ctx),
                    )
                    t_ms = eng_res.time_ms or 100.0
                    cache.put(key, eng_name, eng_res, inference_time_ms=t_ms, metadata={"position_id": pos_id})
                    ingested += 1

    analyzer.close()

    print(f"[+] Successfully ingested {ingested} specialist analyses into cache at {cache.cache_dir}.")


if __name__ == "__main__":
    populate()
