"""Stockfish engine adapter with deep tactical analysis and synthetic fallback."""

import glob
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import chess
import chess.engine

from mosaic.engines.base import ChessEngine, EngineAnalysisResult, EngineEvaluation, TopMoveInfo
from mosaic.utils.logging import get_logger

logger = get_logger("engines.stockfish")


class StockfishEngine(ChessEngine):
    """Stockfish UCI engine adapter with fallback to deterministic heuristic specialist."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__("stockfish", config)
        self.binary_path = self._locate_binary()
        self.depth = self.config.get("depth", 18)
        self.threads = self.config.get("threads", 2)
        self.hash_mb = self.config.get("hash_mb", 128)
        self.multipv = self.config.get("multipv", 5)
        self.timeout = self.config.get("timeout_seconds", 15.0)
        self.allow_synthetic_fallback = self.config.get("allow_synthetic_fallback", True)
        self._engine: Optional[chess.engine.SimpleEngine] = None

    def _get_engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.binary_path, timeout=self.timeout)
            self._engine.configure({"Threads": self.threads, "Hash": self.hash_mb})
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
        return "Stockfish 19"

    def get_model_identity(self) -> str:
        if self.binary_path:
            p = Path(self.binary_path)
            if p.exists():
                stat = p.stat()
                return f"stockfish:{p.name}:size_{stat.st_size}"
        return "stockfish:unknown"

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

        # Check runtime/engines/stockfish
        candidates = [
            "runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe",
            "runtime/engines/stockfish/stockfish-windows-x86-64-universal.exe",
        ]
        for c in candidates:
            p = Path(c)
            if p.exists():
                return str(p.resolve())

        # Check any .exe inside runtime/engines/stockfish/
        runtime_matches = list(Path("runtime/engines/stockfish").glob("**/*.exe"))
        if runtime_matches:
            return str(runtime_matches[0].resolve())

        # Check standard PATH
        found = shutil.which("stockfish") or shutil.which("stockfish.exe")
        if found:
            return found

        # Check local engines/stockfish directory
        for ext in ["", ".exe"]:
            local_bin = Path("engines/stockfish") / f"stockfish{ext}"
            if local_bin.exists():
                return str(local_bin.resolve())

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
        backend = kwargs.get("backend", self.config.get("backend"))
        if backend == "synthetic":
            return self._run_synthetic_analysis(
                fen,
                depth=kwargs.get("depth", self.depth),
                multipv=kwargs.get("multipv", self.multipv),
                previous_analyses=previous_analyses,
            )

        depth = kwargs.get("depth", self.depth)
        multipv = kwargs.get("multipv", self.multipv)

        if self.is_available():
            try:
                return self._run_uci_analysis(fen, depth=depth, multipv=multipv)
            except Exception as e:
                if not self.allow_synthetic_fallback:
                    logger.error(f"Stockfish UCI execution failed: {e}")
                    raise RuntimeError(f"Stockfish UCI failed and fallback is disabled: {e}") from e
                logger.warning(f"Stockfish UCI failed ({e}), falling back to synthetic specialist.")

        if not self.allow_synthetic_fallback:
            raise RuntimeError(
                f"Stockfish binary not available (path: {self.binary_path}) and synthetic fallback is disabled."
            )

        return self._run_synthetic_analysis(fen, depth=depth, multipv=multipv, previous_analyses=previous_analyses)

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
            logger.warning(f"Stockfish UCI session error ({uci_err}), recreating engine session...")
            self.close()
            engine = self._get_engine()
            results = engine.analyse(board, chess.engine.Limit(depth=depth, time=self.timeout), multipv=multipv)

        engine_id_name = engine.id.get("name", "Stockfish")
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        top_moves: List[TopMoveInfo] = []
        primary_move = None
        primary_eval = EngineEvaluation(type="cp", value=0.0)
        pv_list: List[str] = []

        res_list = results if isinstance(results, list) else [results]
        raw_info = []
        nps_val = None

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
                nps_val = entry.get("nps")

            if candidate:
                top_moves.append(
                    TopMoveInfo(
                        move=candidate,
                        score={"type": eval_type, "value": score_val},
                        pv=pv,
                        nodes=entry.get("nodes"),
                    )
                )

        engine_specific: Dict[str, Any] = {
            "threads": self.threads,
            "hash_mb": self.hash_mb,
            "binary_path": self.binary_path,
        }
        if nps_val is not None:
            engine_specific["nps"] = nps_val

        return EngineAnalysisResult(
            engine="stockfish",
            engine_version=engine_id_name,
            position_fen=fen,
            candidate_move=primary_move,
            evaluation=primary_eval,
            depth=depth,
            nodes=res_list[0].get("nodes") if res_list else None,
            time_ms=round(elapsed_ms, 2),
            principal_variation=pv_list,
            top_moves=top_moves,
            engine_specific=engine_specific,
            raw_output={"uci_entries": raw_info},
        )

    def _run_synthetic_analysis(
        self,
        fen: str,
        depth: int,
        multipv: int,
        previous_analyses: Optional[Dict[str, Any]] = None,
    ) -> EngineAnalysisResult:
        """Deterministic tactical heuristic fallback when binary is absent or requested."""
        start_time = time.perf_counter()
        board = chess.Board(fen)
        legal_moves = list(board.legal_moves)

        scored_moves = []
        for m in legal_moves:
            score = 0
            if board.is_capture(m):
                captured = board.piece_at(m.to_square)
                score += (captured.piece_type if captured else 1) * 100
            if m.promotion:
                score += 800
            board.push(m)
            if board.is_check():
                score += 50
            board.pop()
            scored_moves.append((m.uci(), score))

        scored_moves.sort(key=lambda x: (x[1], x[0]), reverse=True)

        top_moves: List[TopMoveInfo] = []
        limit = min(multipv, len(scored_moves))
        for m_uci, sc in scored_moves[:limit]:
            top_moves.append(
                TopMoveInfo(
                    move=m_uci,
                    score={"type": "cp", "value": float(sc)},
                    pv=[m_uci],
                    nodes=150,
                )
            )

        best_move = top_moves[0].move if top_moves else None
        best_score = top_moves[0].score["value"] if top_moves else 0.0

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return EngineAnalysisResult(
            engine="stockfish",
            engine_version="stockfish-synthetic-v1.0",
            position_fen=fen,
            candidate_move=best_move,
            evaluation=EngineEvaluation(type="cp", value=best_score),
            depth=depth,
            nodes=len(legal_moves) * 150,
            time_ms=round(elapsed_ms, 2),
            principal_variation=[best_move] if best_move else [],
            top_moves=top_moves,
            engine_specific={"mode": "deterministic_synthetic_tactical_heuristic"},
            raw_output={
                "status": "synthetic_fallback",
                "reason": "Stockfish binary not present or synthetic mode requested",
                "scored_moves_count": len(scored_moves),
            },
        )
