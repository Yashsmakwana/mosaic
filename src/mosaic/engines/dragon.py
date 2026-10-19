"""Dragon 3.3 engine adapter by Komodo Chess.

Provides deep tactical/positional analysis and counterfactual candidate generation
using Komodo Dragon 3.3 NNUE architecture via UCI protocol.
"""

from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional
import chess
import chess.engine

from mosaic.engines.base import ChessEngine, EngineAnalysisResult, EngineEvaluation, TopMoveInfo
from mosaic.utils.logging import get_logger

logger = get_logger("engines.dragon")


class DragonEngine(ChessEngine):
    """Komodo Dragon 3.3 engine adapter with MultiPV candidate generation."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__("dragon", config)
        self.binary_path = self._locate_binary()
        self.depth = self.config.get("depth", 12)
        self.threads = self.config.get("threads", 2)
        self.hash_mb = self.config.get("hash_mb", 128)
        self.multipv = self.config.get("multipv", 5)
        self.timeout = self.config.get("timeout_seconds", 15.0)
        self._engine: Optional[chess.engine.SimpleEngine] = None

    def _get_engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            if not self.binary_path or not Path(self.binary_path).exists():
                raise FileNotFoundError(f"Dragon 3.3 binary not found at: {self.binary_path}")
            self._engine = chess.engine.SimpleEngine.popen_uci(self.binary_path, timeout=self.timeout)
            options: Dict[str, Any] = {
                "Threads": self.threads,
                "Hash": self.hash_mb,
                "UCI_AnalyseMode": True,
                "OwnBook": False,
            }
            # Only set options supported by engine
            for opt_k, opt_v in options.items():
                if opt_k in self._engine.options:
                    try:
                        self._engine.configure({opt_k: opt_v})
                    except Exception as e:
                        logger.warning(f"Failed to set Dragon option {opt_k}={opt_v}: {e}")
        return self._engine

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def __del__(self) -> None:
        self.close()

    def get_pid(self) -> Optional[int]:
        if self._engine is not None:
            try:
                transport = getattr(self._engine, "transport", None)
                if transport is not None:
                    proc = transport.get_extra_info("subprocess")
                    if proc is not None:
                        return proc.pid
            except Exception:
                pass
        return None

    def get_engine_version(self) -> str:
        return "Dragon 3.3 by Komodo Chess 64-bit"

    def get_model_identity(self) -> str:
        if self.binary_path:
            p = Path(self.binary_path)
            if p.exists():
                stat = p.stat()
                return f"dragon:{p.name}:size_{stat.st_size}"
        return "dragon:3.3:unknown"

    def get_search_config(self, **kwargs: Any) -> Dict[str, Any]:
        return {
            "depth": kwargs.get("depth", self.depth),
            "multipv": kwargs.get("multipv", self.multipv),
            "threads": self.threads,
            "hash_mb": self.hash_mb,
        }

    def get_conditioning(self, context: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        return {}

    def _locate_binary(self) -> Optional[str]:
        cfg_path = self.config.get("binary_path")
        if cfg_path and Path(cfg_path).exists():
            return str(Path(cfg_path).resolve())

        candidates = [
            "runtime/engines/dragon/dragon-3.3-64bit-avx2.exe",
            "runtime/engines/dragon/dragon-3.3-64bit.exe",
            "engines/dragon/dragon-3.3-64bit-avx2.exe",
            "engines/dragon/dragon-3.3-64bit.exe",
        ]
        for c in candidates:
            p = Path(c)
            if p.exists():
                return str(p.resolve())

        # Check standard PATH
        found = shutil.which("dragon") or shutil.which("dragon.exe")
        if found:
            return found

        return None

    def is_available(self) -> bool:
        return self.binary_path is not None and Path(self.binary_path).exists()

    def analyze_position(
        self,
        fen: str,
        context: Optional[Dict[str, Any]] = None,
        previous_analyses: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> EngineAnalysisResult:
        if not self.is_available():
            raise RuntimeError(f"Dragon 3.3 binary not available at: {self.binary_path}")

        depth = kwargs.get("depth", self.depth)
        multipv = kwargs.get("multipv", self.multipv)
        return self._run_uci_analysis(fen, depth=depth, multipv=multipv)

    def analyze_move(
        self,
        fen: str,
        move: str,
        context: Optional[Dict[str, Any]] = None,
        previous_analyses: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> EngineAnalysisResult:
        board = chess.Board(fen)
        board.push(chess.Move.from_uci(move))
        return self.analyze_position(board.fen(), context=context, previous_analyses=previous_analyses, **kwargs)

    def _run_uci_analysis(self, fen: str, depth: int, multipv: int) -> EngineAnalysisResult:
        start_time = time.perf_counter()
        board = chess.Board(fen)

        engine = self._get_engine()
        try:
            results = engine.analyse(board, chess.engine.Limit(depth=depth, time=self.timeout), multipv=multipv)
        except Exception as uci_err:
            logger.warning(f"Dragon UCI error ({uci_err}), restarting session...")
            self.close()
            engine = self._get_engine()
            results = engine.analyse(board, chess.engine.Limit(depth=depth, time=self.timeout), multipv=multipv)

        engine_id_name = engine.id.get("name", "Dragon 3.3")
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        top_moves: List[TopMoveInfo] = []
        primary_move = None
        primary_eval = EngineEvaluation(type="cp", value=0.0)
        pv_list: List[str] = []

        res_list = results if isinstance(results, list) else [results]
        raw_info = []

        for idx, entry in enumerate(res_list):
            raw_info.append({k: str(v) for k, v in entry.items()})
            pv = [m.uci() for m in entry.get("pv", [])]
            score_obj = entry.get("score")
            score_val = 0.0
            eval_type = "cp"

            if score_obj:
                score_pov = score_obj.pov(board.turn)
                if score_pov.is_mate():
                    eval_type = "mate"
                    score_val = float(score_pov.mate())
                else:
                    score_val = float(score_pov.score() or 0)

            candidate = pv[0] if pv else None
            if idx == 0:
                primary_move = candidate
                primary_eval = EngineEvaluation(type=eval_type, value=score_val)
                pv_list = pv

            if candidate:
                top_moves.append(
                    TopMoveInfo(
                        move=candidate,
                        score={"type": eval_type, "value": score_val},
                        pv=pv,
                        nodes=entry.get("nodes"),
                    )
                )

        return EngineAnalysisResult(
            engine="dragon",
            engine_version=engine_id_name,
            position_fen=fen,
            candidate_move=primary_move,
            evaluation=primary_eval,
            depth=res_list[0].get("depth") if res_list else depth,
            nodes=res_list[0].get("nodes") if res_list else None,
            time_ms=round(elapsed_ms, 2),
            principal_variation=pv_list,
            top_moves=top_moves,
            engine_specific={
                "nps": res_list[0].get("nps") if res_list else None,
                "seldepth": res_list[0].get("seldepth") if res_list else None,
                "tbhits": res_list[0].get("tbhits") if res_list else 0,
            },
            raw_output={"uci_entries": raw_info},
        )
