"""Lc0 (Leela Chess Zero) engine adapter with MCTS/WDL analysis and synthetic fallback."""

import hashlib
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import chess
import chess.engine

from mosaic.engines.base import ChessEngine, EngineAnalysisResult, EngineEvaluation, TopMoveInfo
from mosaic.utils.logging import get_logger

logger = get_logger("engines.lc0")


class Lc0Engine(ChessEngine):
    """Lc0 engine adapter capturing neural MCTS policy, Q-values, and WDL distributions."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__("lc0", config)
        self.binary_path = self._locate_binary()
        self.weights_path = self._locate_weights()
        self.nodes = self.config.get("nodes", 50)
        self.multipv = self.config.get("multipv", 5)
        is_cpu_bin = self.binary_path and "lc0_cpu" in self.binary_path
        default_backend = "blas" if is_cpu_bin else "cuda-fp16"
        self.backend = self.config.get("backend", default_backend)
        self.timeout = self.config.get("timeout_seconds", 25.0)
        self.allow_synthetic_fallback = self.config.get("allow_synthetic_fallback", True)
        self._network_hash: Optional[str] = None
        self._engine: Optional[chess.engine.SimpleEngine] = None

    def _get_engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.binary_path, timeout=self.timeout)
            config_options: Dict[str, Any] = {
                "Backend": self.backend,
                "UCI_ShowWDL": True,
            }
            if self.weights_path:
                config_options["WeightsFile"] = self.weights_path
            self._engine.configure(config_options)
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
        return "Lc0 v0.32.1"

    def get_model_identity(self) -> str:
        return f"lc0:{self.backend}:{self.get_network_hash()}"

    def get_search_config(self, **kwargs: Any) -> Dict[str, Any]:
        return {
            "nodes": kwargs.get("nodes", self.nodes),
            "multipv": kwargs.get("multipv", self.multipv),
            "backend": self.backend,
        }

    def get_conditioning(self, context: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        return {}

    def _locate_binary(self) -> Optional[str]:
        cfg_path = self.config.get("binary_path")
        if cfg_path and Path(cfg_path).exists():
            return str(Path(cfg_path).resolve())

        # Check CUDA availability
        has_cuda = False
        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except Exception:
            pass

        candidates = []
        if not has_cuda:
            candidates.extend([
                "runtime/engines/lc0_cpu/lc0.exe",
                "runtime/engines/lc0/lc0.exe",
            ])
        else:
            candidates.extend([
                "runtime/engines/lc0/lc0.exe",
                "runtime/engines/lc0_cpu/lc0.exe",
            ])
        candidates.append("runtime/engines/lc0/lc0")

        for c in candidates:
            p = Path(c)
            if p.exists():
                return str(p.resolve())

        found = shutil.which("lc0") or shutil.which("lc0.exe")
        if found:
            return found

        for ext in ["", ".exe"]:
            local_bin = Path("engines/lc0") / f"lc0{ext}"
            if local_bin.exists():
                return str(local_bin.resolve())

        return None

    def _locate_weights(self) -> Optional[str]:
        cfg_weights = self.config.get("weights_path")
        if cfg_weights and Path(cfg_weights).exists():
            return str(Path(cfg_weights).resolve())

        candidates = [
            "runtime/engines/lc0/791556.pb.gz",
            "runtime/engines/lc0/networks/BT4-1024x15x32h-swa-6147500.pb.gz",
            "Assets/BT4-1024x15x32h-swa-6147500.pb.gz",
        ]
        for c in candidates:
            p = Path(c)
            if p.exists():
                return str(p.resolve())

        # Check any .pb.gz or .pb in runtime/engines/lc0
        runtime_nets = list(Path("runtime/engines/lc0").glob("**/*.pb.gz"))
        if runtime_nets:
            return str(runtime_nets[0].resolve())

        return None

    def is_available(self) -> bool:
        return (
            self.binary_path is not None
            and Path(self.binary_path).exists()
            and self.weights_path is not None
            and Path(self.weights_path).exists()
        )

    def get_network_hash(self) -> str:
        if self._network_hash:
            return self._network_hash
        if not self.weights_path or not Path(self.weights_path).exists():
            return "unknown"
        # Fast partial/size hash for large 335MB file
        p = Path(self.weights_path)
        stat = p.stat()
        self._network_hash = f"size_{stat.st_size}_mtime_{int(stat.st_mtime)}"
        return self._network_hash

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
                nodes=kwargs.get("nodes", self.nodes),
                multipv=kwargs.get("multipv", self.multipv),
                previous_analyses=previous_analyses,
            )

        nodes = kwargs.get("nodes", self.nodes)
        multipv = kwargs.get("multipv", self.multipv)

        if self.is_available():
            try:
                return self._run_uci_analysis(fen, nodes=nodes, multipv=multipv)
            except Exception as e:
                if not self.allow_synthetic_fallback:
                    logger.error(f"Lc0 UCI execution failed: {e}")
                    raise RuntimeError(f"Lc0 UCI failed on backend '{self.backend}' and fallback is disabled: {e}") from e
                logger.warning(f"Lc0 UCI failed ({e}), falling back to synthetic specialist.")

        if not self.allow_synthetic_fallback:
            raise RuntimeError(
                f"Lc0 binary/network not available (binary: {self.binary_path}, weights: {self.weights_path}) and fallback is disabled."
            )

        return self._run_synthetic_analysis(fen, nodes=nodes, multipv=multipv, previous_analyses=previous_analyses)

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

    def _run_uci_analysis(self, fen: str, nodes: int, multipv: int) -> EngineAnalysisResult:
        start_time = time.perf_counter()
        board = chess.Board(fen)

        engine = self._get_engine()
        try:
            results = engine.analyse(
                board,
                chess.engine.Limit(nodes=nodes, time=self.timeout),
                multipv=multipv,
            )
        except Exception as uci_err:
            logger.warning(f"Lc0 UCI session error ({uci_err}), recreating engine session...")
            self.close()
            engine = self._get_engine()
            results = engine.analyse(
                board,
                chess.engine.Limit(nodes=nodes, time=self.timeout),
                multipv=multipv,
            )

        engine_id_name = engine.id.get("name", "Lc0")
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        top_moves: List[TopMoveInfo] = []
        primary_move = None
        wdl = [0.333, 0.334, 0.333]
        pv_list: List[str] = []

        res_list = results if isinstance(results, list) else [results]
        raw_info = []
        nps_val = None

        for idx, entry in enumerate(res_list):
            raw_info.append({k: str(v) for k, v in entry.items()})
            pv = [m.uci() for m in entry.get("pv", [])]
            score_obj = entry.get("score")
            score_val = 0.0

            if score_obj:
                score_pov = score_obj.pov(board.turn)
                # Centipawn or win-rate conversion
                if score_pov.is_mate():
                    score_val = float(score_pov.mate())
                else:
                    score_val = float(score_pov.score() or 0) / 100.0

            candidate = pv[0] if pv else None
            entry_wdl = None
            if "wdl" in entry:
                # python-chess parses wdl as PovWdl or list
                w_obj = entry["wdl"]
                if hasattr(w_obj, "pov"):
                    w_pov = w_obj.pov(board.turn)
                    entry_wdl = [w_pov.wins / 1000.0, w_pov.draws / 1000.0, w_pov.losses / 1000.0]
                elif isinstance(w_obj, (list, tuple)):
                    entry_wdl = [float(w) / 1000.0 for w in w_obj]

            if idx == 0:
                primary_move = candidate
                pv_list = pv
                if entry_wdl:
                    wdl = entry_wdl
                nps_val = entry.get("nps")

            if candidate:
                top_moves.append(
                    TopMoveInfo(
                        move=candidate,
                        score={"type": "win_rate", "value": round(score_val, 4)},
                        pv=pv,
                        nodes=entry.get("nodes"),
                        extra={"wdl": entry_wdl} if entry_wdl else {},
                    )
                )

        eval_val = top_moves[0].score["value"] if top_moves else (wdl[0] - wdl[2])
        engine_specific: Dict[str, Any] = {
            "backend": self.backend,
            "weights_file": Path(self.weights_path).name if self.weights_path else "unknown",
            "weights_hash": self.get_network_hash(),
            "wdl": wdl,
        }
        if nps_val is not None:
            engine_specific["nps"] = nps_val

        return EngineAnalysisResult(
            engine="lc0",
            engine_version=engine_id_name,
            position_fen=fen,
            candidate_move=primary_move,
            evaluation=EngineEvaluation(
                type="win_rate",
                value=eval_val,
                wdl=wdl,
            ),
            depth=res_list[0].get("depth") if res_list else None,
            nodes=res_list[0].get("nodes") if res_list else nodes,
            time_ms=round(elapsed_ms, 2),
            principal_variation=pv_list,
            top_moves=top_moves,
            engine_specific=engine_specific,
            raw_output={"uci_entries": raw_info},
        )

    def _run_synthetic_analysis(
        self,
        fen: str,
        nodes: int,
        multipv: int,
        previous_analyses: Optional[Dict[str, Any]] = None,
    ) -> EngineAnalysisResult:
        """Deterministic positional/MCTS heuristic fallback when binary is absent or requested."""
        start_time = time.perf_counter()
        board = chess.Board(fen)
        legal_moves = list(board.legal_moves)

        center_squares = {chess.D4, chess.D5, chess.E4, chess.E5}
        scored_moves = []
        for m in legal_moves:
            score = 0
            if m.to_square in center_squares:
                score += 35
            piece = board.piece_at(m.from_square)
            if piece and piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                score += 20
            board.push(m)
            score += len(list(board.legal_moves))
            board.pop()
            scored_moves.append((m.uci(), score))

        scored_moves.sort(key=lambda x: (x[1], x[0]), reverse=True)

        top_moves: List[TopMoveInfo] = []
        limit = min(multipv, len(scored_moves))
        total_score = sum(s for _, s in scored_moves[:limit]) or 1

        for m_uci, sc in scored_moves[:limit]:
            prob = round(sc / total_score, 4)
            top_moves.append(
                TopMoveInfo(
                    move=m_uci,
                    score={"type": "win_rate", "value": round(0.5 + (sc - 50) / 200.0, 3)},
                    pv=[m_uci],
                    nodes=nodes // limit,
                    probability=prob,
                )
            )

        best_move = top_moves[0].move if top_moves else None
        wdl = [0.45, 0.40, 0.15]
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return EngineAnalysisResult(
            engine="lc0",
            engine_version="lc0-synthetic-v1.0",
            position_fen=fen,
            candidate_move=best_move,
            evaluation=EngineEvaluation(type="win_rate", value=0.55, wdl=wdl),
            nodes=nodes,
            time_ms=round(elapsed_ms, 2),
            principal_variation=[best_move] if best_move else [],
            top_moves=top_moves,
            engine_specific={
                "mode": "deterministic_synthetic_positional_mcts",
                "wdl": wdl,
                "q_value": 0.10,
            },
            raw_output={
                "status": "synthetic_fallback",
                "reason": "Lc0 binary/weights not present or synthetic mode requested",
                "simulated_nodes": nodes,
            },
        )
