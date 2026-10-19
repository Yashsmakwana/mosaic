"""Maia chess engine adapter for human move prediction using Maia-3 79M Chessformer."""

import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional
import chess
import torch

from mosaic.engines.base import ChessEngine, EngineAnalysisResult, EngineEvaluation, TopMoveInfo
from mosaic.utils.logging import get_logger

logger = get_logger("engines.maia")

# Ensure Maia-3 repo is discoverable
_MAIA3_REPO_DIR = Path(__file__).resolve().parents[3] / "runtime" / "repos" / "maia3"
if _MAIA3_REPO_DIR.exists() and str(_MAIA3_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_MAIA3_REPO_DIR))


class MaiaEngine(ChessEngine):
    """Maia-3 Chessformer adapter predicting human-like move distributions across skill tiers."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__("maia", config)
        self.model_tier = self.config.get("model", "maia3-79m")
        self.engine_version = self.get_engine_version()
        self.weights_path = self._locate_weights()
        self.device = self.config.get("device", "cpu")
        self.self_elo = self.config.get("self_elo", 1500)
        self.oppo_elo = self.config.get("oppo_elo", 1500)
        self.multipv = self.config.get("multipv", 5)
        self.allow_synthetic_fallback = self.config.get("allow_synthetic_fallback", True)
        self._model: Optional[torch.nn.Module] = None
        self._model_args: Optional[Any] = None
        self._all_moves: Optional[List[str]] = None
        self._all_moves_dict: Optional[Dict[str, int]] = None

    def _locate_weights(self) -> Optional[str]:
        cfg_path = self.config.get("weights_path")
        if cfg_path and Path(cfg_path).exists():
            return str(Path(cfg_path).resolve())

        # If model is maia3-79m or default, use Assets/maia3-79m.pt
        if self.model_tier in ("maia3-79m", "79m", "maia-3", "default"):
            candidates = [
                "Assets/maia3-79m.pt",
                "Assets/archive/maia3-79m.pt",
                "runtime/models/maia3-79m.pt",
                "engines/maia/maia3-79m.pt",
            ]
            for c in candidates:
                p = Path(c)
                if p.exists():
                    return str(p.resolve())

        for ext in [".pt", ".pb.gz", ".onnx"]:
            local_weights = Path("engines/maia") / f"{self.model_tier}{ext}"
            if local_weights.exists():
                return str(local_weights.resolve())

        return None

    def is_available(self) -> bool:
        return self.weights_path is not None and Path(self.weights_path).exists()

    def get_engine_version(self) -> str:
        return getattr(self, "model_tier", self.config.get("model", "maia3-79m"))

    def get_model_identity(self) -> str:
        w_name = Path(self.weights_path).name if self.weights_path else "unknown"
        return f"maia:{self.model_tier}:{w_name}"

    def get_search_config(self, **kwargs: Any) -> Dict[str, Any]:
        return {
            "model_tier": self.model_tier,
            "multipv": kwargs.get("multipv", self.multipv),
            "device": self.device,
        }

    def get_conditioning(self, context: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        ctx = context or {}
        return {
            "self_elo": ctx.get("white_elo", self.self_elo),
            "oppo_elo": ctx.get("black_elo", self.oppo_elo),
        }

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        from maia3.models import MAIA3Model
        from maia3.model_registry import resolve_model_spec, apply_model_config
        from maia3.utils import get_all_possible_moves

        class ModelConfig:
            device = self.device
            checkpoint_path = self.weights_path
            trust_checkpoint = False
            use_amp = False

        cfg = ModelConfig()
        try:
            spec = resolve_model_spec(self.model_tier)
        except Exception:
            spec = resolve_model_spec("maia3-79m")

        apply_model_config(cfg, spec)

        logger.info(f"Loading Maia-3 checkpoint: {self.weights_path} ({spec.name}) onto {self.device}...")
        model = MAIA3Model(cfg).to(self.device)
        ckpt = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        renamed = {k.replace("smolgen", "gab"): v for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(renamed, strict=False)
        if missing:
            logger.warning(f"Maia-3 checkpoint missing keys: {missing[:3]}...")
        if unexpected:
            logger.warning(f"Maia-3 checkpoint unexpected keys: {unexpected[:3]}...")

        model.eval()
        self._model = model
        self._model_args = cfg
        self._all_moves = get_all_possible_moves()
        self._all_moves_dict = {m: i for i, m in enumerate(self._all_moves)}
        logger.info("Maia-3 model loaded successfully.")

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
                multipv=kwargs.get("multipv", self.multipv),
                previous_analyses=previous_analyses,
            )

        multipv = kwargs.get("multipv", self.multipv)

        if self.is_available():
            try:
                return self._run_model_analysis(fen, context=context, multipv=multipv)
            except Exception as e:
                if not self.allow_synthetic_fallback:
                    logger.error(f"Maia-3 execution failed: {e}")
                    raise RuntimeError(f"Maia-3 inference failed and fallback is disabled: {e}") from e
                logger.warning(f"Maia-3 execution failed ({e}), falling back to synthetic specialist.")

        if not self.allow_synthetic_fallback:
            raise RuntimeError(
                f"Maia-3 weights not found at {self.weights_path} and fallback is disabled."
            )

        return self._run_synthetic_analysis(fen, multipv=multipv, previous_analyses=previous_analyses)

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

    def _run_model_analysis(
        self,
        fen: str,
        context: Optional[Dict[str, Any]],
        multipv: int,
    ) -> EngineAnalysisResult:
        start_time = time.perf_counter()
        self._ensure_loaded()

        from maia3.dataset import tokenize_board, get_historical_tokens, get_legal_moves_mask
        from maia3.utils import mirror_move

        board = chess.Board(fen)
        legal_moves_list = list(board.legal_moves)
        if not legal_moves_list:
            return self._run_terminal_result(fen)

        # Build position history from context if available
        ctx = context or {}
        history_moves = ctx.get("move_history", [])
        hist = deque(maxlen=self._model_args.history)

        if history_moves:
            temp_board = chess.Board()
            # Push moves to build history
            for mv_str in history_moves:
                try:
                    temp_board.push(chess.Move.from_uci(mv_str))
                    hist.append(tokenize_board(temp_board))
                except Exception:
                    pass

        if not hist:
            hist.append(tokenize_board(board))

        tokens = get_historical_tokens(
            hist,
            self._model_args,
            base=0.0,
            inc=0.0,
            clk_left_before=0.0,
            clk_ponder=0.0,
        ).unsqueeze(0).to(self.device)

        self_elo = torch.tensor([self.self_elo], dtype=torch.long, device=self.device)
        oppo_elo = torch.tensor([self.oppo_elo], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits_move, logits_value, _ = self._model(tokens, self_elo, oppo_elo)

        # Legal move mask
        legal_mask = get_legal_moves_mask(board, self._all_moves_dict).to(self.device)
        logits = logits_move[0].float().masked_fill(~legal_mask, float("-inf"))
        probs = torch.softmax(logits, dim=-1)

        k = min(multipv, len(legal_moves_list))
        top_probs, top_idxs = torch.topk(probs, k=k)

        top_moves: List[TopMoveInfo] = []
        all_prob_dict: Dict[str, float] = {}

        for prob_val, idx_val in zip(top_probs.tolist(), top_idxs.tolist()):
            move_uci = self._all_moves[idx_val]
            if board.turn == chess.BLACK:
                move_uci = mirror_move(move_uci)

            p_float = round(float(prob_val), 4)
            all_prob_dict[move_uci] = p_float
            top_moves.append(
                TopMoveInfo(
                    move=move_uci,
                    score={"type": "probability", "value": p_float},
                    pv=[move_uci],
                    probability=p_float,
                )
            )

        best_candidate = top_moves[0].move if top_moves else None
        best_prob = top_moves[0].probability if top_moves else 0.5
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Value prediction (logits: [loss, draw, win])
        val_probs = torch.softmax(logits_value[0].float(), dim=-1).tolist()
        # UCI format: [win, draw, loss]
        wdl = [round(val_probs[2], 4), round(val_probs[1], 4), round(val_probs[0], 4)]

        return EngineAnalysisResult(
            engine="maia",
            engine_version=f"maia3-79m",
            position_fen=fen,
            candidate_move=best_candidate,
            evaluation=EngineEvaluation(
                type="probability",
                value=best_prob,
                wdl=wdl,
            ),
            nodes=1,
            time_ms=round(elapsed_ms, 2),
            principal_variation=[best_candidate] if best_candidate else [],
            top_moves=top_moves,
            engine_specific={
                "model": "maia3-79m",
                "self_elo": self.self_elo,
                "oppo_elo": self.oppo_elo,
                "device": self.device,
                "wdl": wdl,
                "move_probabilities": all_prob_dict,
            },
            raw_output={
                "model": "maia3-79m",
                "checkpoint": Path(self.weights_path).name,
                "self_elo": self.self_elo,
                "oppo_elo": self.oppo_elo,
                "top_k_probabilities": all_prob_dict,
                "wdl_raw": wdl,
            },
        )

    def _run_terminal_result(self, fen: str) -> EngineAnalysisResult:
        return EngineAnalysisResult(
            engine="maia",
            engine_version="maia3-79m",
            position_fen=fen,
            candidate_move=None,
            evaluation=EngineEvaluation(type="probability", value=0.0),
            nodes=1,
            time_ms=0.1,
            principal_variation=[],
            top_moves=[],
            engine_specific={"terminal": True},
            raw_output={"status": "terminal_position"},
        )

    def _run_synthetic_analysis(
        self,
        fen: str,
        multipv: int,
        previous_analyses: Optional[Dict[str, Any]] = None,
    ) -> EngineAnalysisResult:
        """Deterministic human-prediction heuristic fallback when weights are absent or requested."""
        start_time = time.perf_counter()
        board = chess.Board(fen)
        legal_moves = list(board.legal_moves)

        scored_moves = []
        for m in legal_moves:
            human_score = 10.0
            piece = board.piece_at(m.from_square)
            if piece:
                if piece.piece_type == chess.PAWN:
                    human_score += 15.0
                elif piece.piece_type == chess.KNIGHT:
                    human_score += 12.0
            if board.is_capture(m):
                human_score += 25.0
            board.push(m)
            if board.is_check():
                human_score += 20.0
            board.pop()
            scored_moves.append((m.uci(), human_score))

        scored_moves.sort(key=lambda x: (x[1], x[0]), reverse=True)

        limit = min(multipv, len(scored_moves))
        total_score = sum(s for _, s in scored_moves[:limit]) or 1.0

        top_moves: List[TopMoveInfo] = []
        for m_uci, sc in scored_moves[:limit]:
            prob = round(sc / total_score, 4)
            top_moves.append(
                TopMoveInfo(
                    move=m_uci,
                    score={"type": "probability", "value": prob},
                    pv=[m_uci],
                    probability=prob,
                )
            )

        best_move = top_moves[0].move if top_moves else None
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return EngineAnalysisResult(
            engine="maia",
            engine_version="maia-synthetic-v1.0",
            position_fen=fen,
            candidate_move=best_move,
            evaluation=EngineEvaluation(
                type="probability",
                value=top_moves[0].probability if top_moves else 0.5,
            ),
            nodes=1,
            time_ms=round(elapsed_ms, 2),
            principal_variation=[best_move] if best_move else [],
            top_moves=top_moves,
            engine_specific={
                "model_tier": self.model_tier,
                "mode": "deterministic_synthetic_human_prediction",
                "human_policy_distribution": {tm.move: tm.probability for tm in top_moves},
            },
            raw_output={
                "status": "synthetic_fallback",
                "reason": "Synthetic mode active",
                "model_tier": self.model_tier,
            },
        )
