"""Time-aware specialist evaluation for counterfactual candidate interventions.

Integrates Otter (15.3M parameter history-, rating-, and time-conditioned policy)
to model opponent defensive behavior under varying time controls and pressure conditions.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
from mosaic.counterfactual.multi_specialist import compute_entropy
from mosaic.engines.otter import OtterEngine
from mosaic.utils.config import load_config
from mosaic.utils.logging import get_logger

logger = get_logger("counterfactual.time_specialist")


def classify_time_pressure_tier(time_control: Optional[str]) -> str:
    """Classify a PGN time control into time-pressure tiers based on effective time.

    Effective time = base_seconds + 40 * increment_seconds.
    - 'severe': Bullet / UltraBullet (< 180s effective) - relentless clock pressure throughout.
    - 'moderate': Blitz (180s <= effective < 480s) - fast tactical play with mounting pressure.
    - 'normal': Rapid / Classical (>= 480s effective) - sufficient clock for deliberate calculation.
    """
    if not time_control or "+" not in time_control:
        return "normal"
    try:
        base, inc = map(int, time_control.split("+"))
        effective = base + 40 * inc
        if effective < 180:
            return "severe"
        if effective < 480:
            return "moderate"
        return "normal"
    except Exception:
        return "normal"


def extract_effective_time(time_control: Optional[str]) -> Tuple[int, int, int]:
    """Extract base, increment, and effective seconds from time control string."""
    if not time_control or "+" not in time_control:
        return (600, 0, 600)
    try:
        base, inc = map(int, time_control.split("+"))
        effective = base + 40 * inc
        return (base, inc, effective)
    except Exception:
        return (600, 0, 600)


@dataclass
class TimeSpecialistRecord:
    """Record of Otter evaluation for a single candidate move branch."""
    candidate_id: str
    position_id: str
    game_id: str
    fen: str
    intermediate_fen: str
    candidate_move: str
    stockfish_cpl: float
    quality_band: str
    composite_challenge_score: float
    is_observed_human_move: bool

    # Time control metadata (observed from PGN headers, non-fabricated)
    time_control: str
    time_pressure_tier: str  # "severe", "moderate", "normal"
    effective_time_s: int
    base_time_s: int
    increment_s: int
    is_time_forfeit_game: bool

    # Stockfish baseline responses (optimal counterfactual defense)
    sf_top_response: str
    sf_top_eval: float
    sf_top_k_responses: List[str]
    sf_top_k_evals: List[float]
    sf_eval_spread: float
    sf_defensive_narrowness: float

    # Maia-3 baseline responses (unconditioned human policy prior)
    maia_top_response: str
    maia_top_k_responses: List[str]
    maia_top_k_probs: List[float]
    maia_top1_prob: float
    maia_entropy: float
    maia_top_cpl: float
    maia_is_sound: bool

    # Otter time-conditioned responses (behavioral time-aware specialist)
    otter_top_response: str
    otter_top_k_responses: List[str]
    otter_top_k_probs: List[float]
    otter_top1_prob: float
    otter_entropy: float
    otter_top_cpl: float
    otter_is_sound: bool

    # Cross-specialist comparisons
    sf_maia_top1_match: bool
    sf_otter_top1_match: bool
    maia_otter_top1_match: bool
    sf_otter_topk_overlap: float
    maia_otter_topk_overlap: float
    eval_disagreement_cp_otter: float
    three_way_agreement_type: str  # "all_agree", "maia_otter_agree_sf_differs", "sf_otter_agree_maia_differs", "sf_maia_agree_otter_differs", "all_differ"

    # Actual human continuation (observational ground truth, populated only if is_observed_human_move is True)
    actual_opponent_reply: Optional[str] = None
    actual_response_eval: Optional[float] = None
    actual_response_cpl: Optional[float] = None
    actual_matches_sf_top1: Optional[bool] = None
    actual_matches_maia_top1: Optional[bool] = None
    actual_matches_otter_top1: Optional[bool] = None
    actual_in_sf_topk: Optional[bool] = None
    actual_in_maia_topk: Optional[bool] = None
    actual_in_otter_topk: Optional[bool] = None
    actual_maia_prob: Optional[float] = None
    actual_otter_prob: Optional[float] = None
    actual_sf_rank: Optional[int] = None
    actual_maia_rank: Optional[int] = None
    actual_otter_rank: Optional[int] = None
    human_defensive_gap: Optional[float] = None
    otter_realization_gap: Optional[float] = None


class TimeAwareEvaluator:
    """Evaluates candidate move intermediate positions using the Otter time-aware specialist."""

    def __init__(
        self,
        otter_config: Optional[Dict[str, Any]] = None,
        cache_dir: Optional[Path] = None,
        response_k: int = 3,
    ) -> None:
        self.response_k = response_k
        self.cache_dir = cache_dir
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        cfg = load_config("engines")
        o_cfg = otter_config or cfg.get("analysis", {}).get("otter", {})
        self.otter = OtterEngine(o_cfg)

    def _get_cache_path(self, intermediate_fen: str, time_control: str, elo: int, hist_hash: str) -> Optional[Path]:
        if not self.cache_dir:
            return None
        key_str = f"{intermediate_fen}|{time_control}|{elo}|{hist_hash}"
        key_hash = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"otter_{key_hash}.json"

    def evaluate_candidate_otter(
        self,
        intermediate_fen: str,
        game_context: Dict[str, Any],
        candidate_move: str,
        sf_top_resp: str,
        sf_top_eval: float,
        sf_replies: List[str],
        sf_evals: List[float],
        clock_fraction: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluate intermediate position with Otter conditioned on rating, time control, and history."""
        board = chess.Board(intermediate_fen)
        opponent_turn = board.turn

        move_history = list(game_context.get("move_history", []))
        if candidate_move:
            move_history.append(candidate_move)

        hist_hash = hashlib.md5("".join(move_history[-10:]).encode("utf-8")).hexdigest()[:12]
        tc = game_context.get("time_control", "600+0")
        opp_elo = game_context.get("white_elo" if opponent_turn == chess.WHITE else "black_elo", 1500)

        cache_path = self._get_cache_path(intermediate_fen, tc, int(opp_elo), hist_hash)
        if cache_path and cache_path.exists():
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass

        # Prepare conditioning context for Otter
        ctx: Dict[str, Any] = {
            "move_history": move_history,
            "white_elo": game_context.get("white_elo", 1500),
            "black_elo": game_context.get("black_elo", 1500),
            "time_control": tc,
        }
        if clock_fraction is not None:
            # Set remaining clock in seconds based on time control base seconds
            base_s, _, _ = extract_effective_time(tc)
            clock_s = base_s * clock_fraction
            if opponent_turn == chess.WHITE:
                ctx["white_clock"] = clock_s
            else:
                ctx["black_clock"] = clock_s

        res = self.otter.analyze_position(intermediate_fen, context=ctx, multipv=5)
        top_resp = res.candidate_move or ""
        top_k = [m.move for m in res.top_moves[: self.response_k]]
        top_probs = [m.probability or 0.0 for m in res.top_moves[: self.response_k]]
        top1_p = top_probs[0] if top_probs else 0.0

        all_prob_dict = {m.move: (m.probability or 0.0) for m in res.top_moves}
        otter_ent = compute_entropy(all_prob_dict)

        # Compute Otter top move CPL relative to Stockfish top response
        if top_resp == sf_top_resp:
            top_cpl = 0.0
            top_eval = sf_top_eval
        elif top_resp in sf_replies:
            idx = sf_replies.index(top_resp)
            top_eval = sf_evals[idx]
            top_cpl = max(0.0, top_eval - sf_top_eval)
        else:
            # Non-top-k move: fallback approximation (penalized beyond evaluated spread)
            spread = max(sf_evals) - min(sf_evals) if sf_evals else 50.0
            top_eval = sf_top_eval + max(spread, 100.0)
            top_cpl = max(0.0, top_eval - sf_top_eval)

        result_dict = {
            "otter_top_response": top_resp,
            "otter_top_k_responses": top_k,
            "otter_top_k_probs": top_probs,
            "otter_top1_prob": round(top1_p, 4),
            "otter_entropy": round(otter_ent, 4),
            "otter_top_cpl": round(top_cpl, 2),
            "otter_is_sound": bool(top_cpl <= 25.0),
            "all_top_moves": [{m.move: m.probability} for m in res.top_moves],
        }

        if cache_path:
            try:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(result_dict, f)
            except Exception:
                pass

        return result_dict
