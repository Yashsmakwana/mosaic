"""Otter engine adapter: Time-aware, history-conditioned human chess AI using Otter 15.3M checkpoint."""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import chess
import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors

from mosaic.engines.base import ChessEngine, EngineAnalysisResult, EngineEvaluation, TopMoveInfo
from mosaic.utils.logging import get_logger

logger = get_logger("engines.otter")

# Locate Otter repository package
_OTTER_PKG_DIR = Path(__file__).resolve().parents[3] / "runtime" / "repos" / "otter-chess" / "package"


def _elo_to_bucket(elo: int) -> int:
    if elo < 1100:
        return 0
    if elo >= 2000:
        return 10
    return 1 + (elo - 1100) // 100


def _time_control_to_bucket(time_control: str) -> int:
    if not time_control or "+" not in time_control:
        return 4
    try:
        base, inc = map(int, time_control.split("+"))
        effective = base + 40 * inc
        if effective < 60:
            return 0
        if effective < 180:
            return 1
        if effective < 600:
            return 2
        if effective < 1800:
            return 3
        return 4
    except Exception:
        return 4


def _get_base_seconds(time_control: str) -> int:
    if not time_control or "+" not in time_control:
        return 600
    try:
        base, _ = map(int, time_control.split("+"))
        return base
    except Exception:
        return 600


def _mirror_square(square: str) -> str:
    return f"{square[0]}{9 - int(square[1])}"


def _mirror_move(move_uci: str) -> str:
    return f"{_mirror_square(move_uci[:2])}{_mirror_square(move_uci[2:4])}{move_uci[4:]}"


def _canonicalize_move(move_uci: str, turn: chess.Color) -> str:
    return _mirror_move(move_uci) if turn == chess.BLACK else move_uci


def _board_to_tensor(board: chess.Board, canonical: bool = True) -> torch.Tensor:
    """Encodes a python-chess Board into Otter's 18-channel (18, 8, 8) float tensor.

    Channels 0-5: White Pawns, Knights, Bishops, Rooks, Queens, Kings
    Channels 6-11: Black Pawns, Knights, Bishops, Rooks, Queens, Kings
    Channels 12-15: Castling rights (WK, WQ, BK, BQ) full 8x8 planes
    Channel 16: Legal en passant square (single 1.0 cell if legal EP exists)
    Channel 17: Side to move of original board (full plane of 1.0 if White, 0.0 if Black)
    """
    tensor = np.zeros((18, 8, 8), dtype=np.float32)
    original_turn = board.turn
    src = board.mirror() if (canonical and original_turn == chess.BLACK) else board

    # Channels 0-11: Pieces
    for sq in chess.SQUARES:
        piece = src.piece_at(sq)
        if piece is not None:
            pt = piece.piece_type  # 1..6
            col = 0 if piece.color == chess.WHITE else 1
            channel = (pt - 1) + (col * 6)
            row = 7 - chess.square_rank(sq)
            file = chess.square_file(sq)
            tensor[channel, row, file] = 1.0

    # Channels 12-15: Castling rights
    if src.has_kingside_castling_rights(chess.WHITE):
        tensor[12, :, :] = 1.0
    if src.has_queenside_castling_rights(chess.WHITE):
        tensor[13, :, :] = 1.0
    if src.has_kingside_castling_rights(chess.BLACK):
        tensor[14, :, :] = 1.0
    if src.has_queenside_castling_rights(chess.BLACK):
        tensor[15, :, :] = 1.0

    # Channel 16: En passant square (only if legal EP exists)
    if src.has_legal_en_passant() and src.ep_square is not None:
        row = 7 - chess.square_rank(src.ep_square)
        file = chess.square_file(src.ep_square)
        tensor[16, row, file] = 1.0

    # Channel 17: Original side to move
    if original_turn == chess.WHITE:
        tensor[17, :, :] = 1.0

    return torch.from_numpy(tensor).unsqueeze(0)


class OtterEngine(ChessEngine):
    """Otter specialist modeling human chess play conditioned on move history, rating, and clock."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__("otter", config)
        self.model_name = self.config.get("model", "otter-15.3m")
        self.engine_version = self.get_engine_version()
        self.checkpoint_path = self._locate_checkpoint()
        self.config_path = self._locate_config()
        self.vocab_dir = self._locate_vocab_dir()
        self.device = self.config.get("device", "cpu")
        self.history_window = self.config.get("history_window", 20)
        self.default_elo = self.config.get("default_elo", 1500)
        self.default_time_control = self.config.get("time_control", "600+0")
        self.multipv = self.config.get("multipv", 5)
        self.allow_synthetic_fallback = self.config.get("allow_synthetic_fallback", True)

        self._model: Optional[torch.nn.Module] = None
        self._policy_to_id: Optional[Dict[str, int]] = None
        self._id_to_policy: Optional[Dict[int, str]] = None
        self._history_to_id: Optional[Dict[str, int]] = None
        self._policy_dim: int = 4208

    def _locate_checkpoint(self) -> Optional[str]:
        cfg_path = self.config.get("checkpoint_path") or self.config.get("model_path")
        if cfg_path and Path(cfg_path).exists():
            return str(Path(cfg_path).resolve())

        candidates = [
            "Assets/step_995000.safetensors",
            "Assets/archive/step_995000.safetensors",
            "runtime/models/step_995000.safetensors",
            "engines/otter/step_995000.safetensors",
        ]
        for c in candidates:
            p = Path(c)
            if p.exists():
                return str(p.resolve())

        return None

    def _locate_config(self) -> Optional[str]:
        cfg_path = self.config.get("config_path")
        if cfg_path and Path(cfg_path).exists():
            return str(Path(cfg_path).resolve())

        candidates = [
            "Assets/step_995000.json",
            "Assets/archive/step_995000.json",
            "runtime/models/step_995000.json",
            "engines/otter/step_995000.json",
        ]
        for c in candidates:
            p = Path(c)
            if p.exists():
                return str(p.resolve())

        return None

    def _locate_vocab_dir(self) -> Optional[str]:
        cfg_vocab = self.config.get("vocab_dir")
        if cfg_vocab and Path(cfg_vocab).exists():
            return str(Path(cfg_vocab).resolve())

        candidates = [
            _OTTER_PKG_DIR / "otter_chess" / "vocab",
            Path("runtime/repos/otter-chess/package/otter_chess/vocab"),
            Path("engines/otter/vocab"),
        ]
        for c in candidates:
            if c.exists():
                return str(c.resolve())

        return None

    def is_available(self) -> bool:
        return (
            self.checkpoint_path is not None
            and Path(self.checkpoint_path).exists()
            and self.vocab_dir is not None
            and Path(self.vocab_dir).exists()
        )

    def get_engine_version(self) -> str:
        model_name = getattr(self, "model_name", self.config.get("model", "otter-15.3m"))
        return f"{model_name}-step995000"

    def get_model_identity(self) -> str:
        ckpt_name = Path(self.checkpoint_path).name if self.checkpoint_path else "unknown"
        return f"otter:{self.model_name}:{ckpt_name}"

    def get_search_config(self, **kwargs: Any) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "multipv": kwargs.get("multipv", self.multipv),
            "device": self.device,
            "history_window": self.history_window,
        }

    def get_conditioning(self, context: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        ctx = context or {}
        hist = ctx.get("move_history", [])
        rel_hist = hist[-self.history_window:] if self.history_window else hist
        return {
            "move_history": rel_hist,
            "white_elo": ctx.get("white_elo", self.default_elo),
            "black_elo": ctx.get("black_elo", self.default_elo),
            "time_control": ctx.get("time_control", self.default_time_control),
        }

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        # Load vocabularies
        v_dir = Path(self.vocab_dir)
        with open(v_dir / "policy_move_to_id.json", "r", encoding="utf-8") as f:
            self._policy_to_id = json.load(f)
        self._id_to_policy = {v: k for k, v in self._policy_to_id.items()}
        self._policy_dim = len(self._policy_to_id)

        with open(v_dir / "history_move_to_id.json", "r", encoding="utf-8") as f:
            self._history_to_id = json.load(f)

        # Import StrongPolicyModel directly from model.py
        model_py_path = _OTTER_PKG_DIR / "otter_chess" / "model.py"
        spec = importlib.util.spec_from_file_location("otter_model_mod", str(model_py_path))
        otter_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(otter_mod)
        strong_model_cls = otter_mod.StrongPolicyModel

        logger.info(f"Loading Otter checkpoint: {self.checkpoint_path} onto {self.device}...")
        model = strong_model_cls(history_k=self.history_window).to(self.device)
        weights = load_safetensors(self.checkpoint_path, device=str(self.device))
        model.load_state_dict(weights)
        model.eval()

        self._model = model
        logger.info("Otter model loaded successfully.")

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
                context=context,
                previous_analyses=previous_analyses,
                multipv=kwargs.get("multipv", self.multipv),
            )

        multipv = kwargs.get("multipv", self.multipv)

        if self.is_available():
            try:
                return self._run_model_analysis(
                    fen,
                    context=context,
                    previous_analyses=previous_analyses,
                    multipv=multipv,
                )
            except Exception as e:
                if not self.allow_synthetic_fallback:
                    logger.error(f"Otter model inference failed: {e}")
                    raise RuntimeError(f"Otter inference failed and fallback is disabled: {e}") from e
                logger.warning(f"Otter execution failed ({e}), falling back to synthetic specialist.")

        if not self.allow_synthetic_fallback:
            raise RuntimeError(
                f"Otter checkpoint not found at {self.checkpoint_path} and fallback is disabled."
            )

        return self._run_synthetic_analysis(
            fen,
            context=context,
            previous_analyses=previous_analyses,
            multipv=multipv,
        )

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
        previous_analyses: Optional[Dict[str, Any]],
        multipv: int,
    ) -> EngineAnalysisResult:
        start_time = time.perf_counter()
        self._ensure_loaded()

        board = chess.Board(fen)
        legal_moves_list = list(board.legal_moves)
        if not legal_moves_list:
            return self._run_terminal_result(fen)

        ctx = context or {}
        history_raw = ctx.get("move_history", [])
        turn = board.turn

        # Process history
        canonical_history = []
        temp_board = chess.Board()
        for m_str in history_raw:
            orig_turn = temp_board.turn
            try:
                temp_board.push(chess.Move.from_uci(m_str))
                canonical_history.append(_canonicalize_move(m_str, orig_turn))
            except Exception:
                canonical_history.append(_canonicalize_move(m_str, chess.WHITE))

        hist_ids = torch.zeros(self.history_window, dtype=torch.long)
        hist_mask = torch.zeros(self.history_window, dtype=torch.bool)
        window = canonical_history[-self.history_window:]
        start_idx = self.history_window - len(window)
        for i, mv in enumerate(window, start=start_idx):
            hist_ids[i] = self._history_to_id.get(mv, 0)
            hist_mask[i] = True

        hist_ids = hist_ids.unsqueeze(0).to(self.device)
        hist_mask = hist_mask.unsqueeze(0).to(self.device)

        # Elo conditioning
        player_elo = ctx.get("white_elo" if turn == chess.WHITE else "black_elo", self.default_elo)
        opponent_elo = ctx.get("black_elo" if turn == chess.WHITE else "white_elo", self.default_elo)
        active_elo_t = torch.tensor([_elo_to_bucket(int(player_elo))], dtype=torch.long, device=self.device)
        oppo_elo_t = torch.tensor([_elo_to_bucket(int(opponent_elo))], dtype=torch.long, device=self.device)

        # Time control & clock conditioning
        time_control = ctx.get("time_control", self.default_time_control)
        tc_t = torch.tensor([_time_control_to_bucket(time_control)], dtype=torch.long, device=self.device)

        white_clock = ctx.get("white_clock")
        black_clock = ctx.get("black_clock")
        active_clock = white_clock if turn == chess.WHITE else black_clock
        if active_clock is not None:
            base_s = _get_base_seconds(time_control)
            clock_frac = min(1.0, max(0.0, float(active_clock) / float(base_s)))
        else:
            clock_frac = 0.5
        clock_t = torch.tensor([[clock_frac, 0.0]], dtype=torch.float32, device=self.device)

        board_t = _board_to_tensor(board, canonical=True).to(self.device)

        with torch.no_grad():
            pol_logits, aux_logits, val_pred = self._model(
                board_t, hist_ids, hist_mask, active_elo_t, oppo_elo_t, tc_t, clock_t
            )

            # Mask legal moves
            legal_mask = torch.zeros(self._policy_dim, dtype=torch.bool, device=self.device)
            for m in legal_moves_list:
                canon = _canonicalize_move(m.uci(), turn)
                if canon in self._policy_to_id:
                    legal_mask[self._policy_to_id[canon]] = True

            masked_logits = pol_logits[0].masked_fill(~legal_mask, float("-inf"))
            probs = torch.softmax(masked_logits, dim=-1)
            aux_probs = torch.sigmoid(aux_logits[0])

        top_k = min(multipv, len(legal_moves_list))
        top_vals, top_idx = torch.topk(probs, k=top_k)

        top_moves: List[TopMoveInfo] = []
        for val_t, idx_t in zip(top_vals.tolist(), top_idx.tolist()):
            canon_m = self._id_to_policy[idx_t]
            real_m = _mirror_move(canon_m) if turn == chess.BLACK else canon_m
            p_val = round(float(val_t), 4)
            top_moves.append(
                TopMoveInfo(
                    move=real_m,
                    score={"type": "probability", "value": p_val},
                    pv=[real_m],
                    probability=p_val,
                )
            )

        best_move = top_moves[0].move if top_moves else None
        win_prob_scalar = round(float(val_pred.item()), 4)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # Decode Auxiliary Predictions
        piece_names = ["Pawn", "Knight", "Bishop", "Rook", "Queen", "King"]
        mv_idx = int(torch.argmax(aux_probs[0:6]).item())
        cap_idx = int(torch.argmax(aux_probs[6:12]).item())
        from_idx = int(torch.argmax(aux_probs[13:77]).item())
        to_idx = int(torch.argmax(aux_probs[77:141]).item())

        from_sq = f"{chr(ord('a') + (from_idx % 8))}{(from_idx // 8) + 1}"
        to_sq = f"{chr(ord('a') + (to_idx % 8))}{(to_idx // 8) + 1}"
        if turn == chess.BLACK:
            from_sq = _mirror_square(from_sq)
            to_sq = _mirror_square(to_sq)

        aux_dict = {
            "predicted_moving_piece": piece_names[mv_idx],
            "moving_piece_confidence": round(float(aux_probs[mv_idx].item()), 4),
            "predicted_captured_piece": piece_names[cap_idx],
            "captured_piece_confidence": round(float(aux_probs[6 + cap_idx].item()), 4),
            "check_probability": round(float(aux_probs[12].item()), 4),
            "predicted_from_square": from_sq,
            "predicted_to_square": to_sq,
        }

        # Convert win_probability [-1, 1] to normalized win_rate [0, 1]
        norm_win_rate = round((win_prob_scalar + 1.0) / 2.0, 4)

        return EngineAnalysisResult(
            engine="otter",
            engine_version="otter-15.3m-step995000",
            position_fen=fen,
            candidate_move=best_move,
            evaluation=EngineEvaluation(type="win_rate", value=norm_win_rate),
            nodes=1,
            time_ms=round(elapsed_ms, 2),
            principal_variation=[best_move] if best_move else [],
            top_moves=top_moves,
            engine_specific={
                "model": "otter-15.3m",
                "checkpoint": Path(self.checkpoint_path).name,
                "player_elo": player_elo,
                "opponent_elo": opponent_elo,
                "time_control": time_control,
                "clock_fraction": round(clock_frac, 4),
                "time_trouble_mode": bool(active_clock is not None and active_clock < 60.0),
                "history_length_used": len(window),
                "raw_win_prediction": win_prob_scalar,
                "aux_predictions": aux_dict,
                "move_probabilities": {tm.move: tm.probability for tm in top_moves},
            },
            raw_output={
                "checkpoint": Path(self.checkpoint_path).name,
                "config_file": Path(self.config_path).name if self.config_path else None,
                "win_prediction_scalar": win_prob_scalar,
                "aux_predictions": aux_dict,
                "top_moves": [{tm.move: tm.probability} for tm in top_moves],
            },
        )

    def _run_terminal_result(self, fen: str) -> EngineAnalysisResult:
        return EngineAnalysisResult(
            engine="otter",
            engine_version="otter-15.3m-step995000",
            position_fen=fen,
            candidate_move=None,
            evaluation=EngineEvaluation(type="win_rate", value=0.5),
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
        context: Optional[Dict[str, Any]],
        previous_analyses: Optional[Dict[str, Any]],
        multipv: int,
    ) -> EngineAnalysisResult:
        """Deterministic history- and clock-conditioned synthetic fallback."""
        start_time = time.perf_counter()
        board = chess.Board(fen)
        legal_moves = list(board.legal_moves)

        ctx = context or {}
        history = ctx.get("move_history", [])[-self.history_window:]
        white_clock = ctx.get("white_clock")
        black_clock = ctx.get("black_clock")
        active_clock = white_clock if board.turn == chess.WHITE else black_clock
        in_time_trouble = active_clock is not None and active_clock < 60.0

        recently_moved_squares = set()
        for mv_str in history[-4:]:
            try:
                m = chess.Move.from_uci(mv_str)
                recently_moved_squares.add(m.to_square)
            except ValueError:
                pass

        scored_moves = []
        for m in legal_moves:
            score = 10.0
            if m.from_square in recently_moved_squares:
                score += 15.0

            if in_time_trouble:
                board.push(m)
                if board.is_check():
                    score += 30.0
                board.pop()
                if board.is_capture(m):
                    score += 20.0
            else:
                if board.is_capture(m):
                    score += 15.0

            if previous_analyses:
                if "stockfish" in previous_analyses:
                    sf_best = previous_analyses["stockfish"].get("candidate_move")
                    if m.uci() == sf_best:
                        score += 5.0
                if "maia" in previous_analyses:
                    maia_best = previous_analyses["maia"].get("candidate_move")
                    if m.uci() == maia_best:
                        score += 8.0

            scored_moves.append((m.uci(), score))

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
            engine="otter",
            engine_version="otter-synthetic-v1.0",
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
                "model": self.model_name,
                "history_length_used": len(history),
                "active_clock_seconds": active_clock,
                "time_trouble_mode": in_time_trouble,
                "conditioned_on_previous_analyses": bool(previous_analyses),
            },
            raw_output={
                "status": "synthetic_fallback",
                "reason": "Synthetic mode active",
                "conditioning": {
                    "history_moves": len(history),
                    "active_clock": active_clock,
                    "previous_engines": list(previous_analyses.keys()) if previous_analyses else [],
                },
            },
        )
