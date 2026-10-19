"""Multi-specialist counterfactual response evaluation (Stockfish vs Maia-3 vs Human).

Evaluates candidate move interventions against both:
- Stockfish (optimal counterfactual defense)
- Maia-3 (behavioral human-like policy defense)
And compares them against actual downstream human continuations (observational ground truth).
"""

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine
from mosaic.counterfactual.tree import (
    CandidateRecord,
    ResponseBranchRecord,
    classify_quality_band,
)
from mosaic.engines.maia import MaiaEngine
from mosaic.utils.config import load_config
from mosaic.utils.logging import get_logger

logger = get_logger("counterfactual.multi_specialist")


def compute_entropy(prob_dict: Dict[str, float]) -> float:
    """Compute Shannon entropy H = -sum(p * log2(p)) in bits over a probability distribution."""
    total_p = sum(prob_dict.values())
    if total_p <= 0.0:
        return 0.0
    h = 0.0
    for p in prob_dict.values():
        if p > 1e-6:
            norm_p = p / total_p
            h -= norm_p * math.log2(norm_p)
    return round(h, 4)


@dataclass
class MultiSpecialistResponseRecord:
    """Record of dual Stockfish and Maia-3 response evaluation for a candidate move."""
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

    # Stockfish responses (optimal defense)
    sf_top_response: str
    sf_top_eval: float
    sf_top_k_responses: List[str]
    sf_top_k_evals: List[float]
    sf_eval_spread: float
    sf_defensive_narrowness: float

    # Maia-3 responses (human-like policy defense)
    maia_top_response: str
    maia_top_k_responses: List[str]
    maia_top_k_probs: List[float]
    maia_top1_prob: float
    maia_entropy: float
    maia_top_cpl: float
    maia_is_sound: bool

    # Cross-specialist metrics
    sf_maia_top1_match: bool
    sf_maia_topk_overlap: float
    sf_maia_prob_of_sf_top1: float
    eval_disagreement_cp: float
    agreement_category: str  # "sf_equals_maia", "sf_differs_maia_sound", "sf_differs_maia_inaccurate"

    # Actual human continuation (observational ground truth, populated if applicable)
    actual_opponent_reply: Optional[str] = None
    actual_response_eval: Optional[float] = None
    actual_response_cpl: Optional[float] = None
    actual_matches_sf_top1: Optional[bool] = None
    actual_matches_maia_top1: Optional[bool] = None
    actual_in_sf_topk: Optional[bool] = None
    actual_in_maia_topk: Optional[bool] = None
    actual_maia_prob: Optional[float] = None
    actual_sf_rank: Optional[int] = None
    actual_maia_rank: Optional[int] = None
    human_defensive_gap: Optional[float] = None
    maia_realization_gap: Optional[float] = None


class MultiSpecialistEvaluator:
    """Evaluates candidate interventions against both Stockfish and Maia-3."""

    def __init__(
        self,
        stockfish_path: Optional[str] = None,
        maia_config: Optional[Dict[str, Any]] = None,
        response_k: int = 3,
        response_depth: int = 8,
    ) -> None:
        self.response_k = response_k
        self.response_depth = response_depth

        if stockfish_path is None:
            cfg = load_config("engines")
            stockfish_path = (
                cfg.get("analysis", {}).get("stockfish", {}).get("binary_path")
                or cfg.get("engines", {}).get("stockfish", {}).get("binary_path")
            )
        self.stockfish_path = str(stockfish_path)
        self._sf_engine: Optional[chess.engine.SimpleEngine] = None

        # Initialize Maia engine
        cfg = load_config("engines")
        m_cfg = maia_config or cfg.get("analysis", {}).get("maia", {})
        self.maia = MaiaEngine(m_cfg)

    def _ensure_sf(self) -> chess.engine.SimpleEngine:
        if self._sf_engine is None:
            self._sf_engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
        return self._sf_engine

    def close(self) -> None:
        if self._sf_engine is not None:
            try:
                self._sf_engine.quit()
            except Exception:
                pass
            self._sf_engine = None

    def __enter__(self) -> "MultiSpecialistEvaluator":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def evaluate_candidate(
        self,
        cand: CandidateRecord,
        branch: Optional[ResponseBranchRecord],
        parent_pos: Dict[str, Any],
        actual_opponent_continuation: Optional[str] = None,
    ) -> MultiSpecialistResponseRecord:
        """Evaluate a single candidate intervention across Stockfish, Maia-3, and actual human response."""
        fen = cand.fen
        board = chess.Board(fen)
        cand_move = chess.Move.from_uci(cand.move)
        board.push(cand_move)
        intermediate_fen = board.fen()
        opp_turn = board.turn
        player_turn = chess.WHITE if opp_turn == chess.BLACK else chess.BLACK

        sf = self._ensure_sf()

        # 1. STOCKFISH RESPONSES
        if branch and branch.replies and branch.reply_evaluations:
            sf_replies = list(branch.replies[: self.response_k])
            sf_evals = list(branch.reply_evaluations[: self.response_k])
            sf_spread = branch.eval_spread_k
            sf_narrowness = branch.defensive_narrowness_index
        else:
            # Query Stockfish directly if branch is missing
            sf_info = sf.analyse(
                board,
                chess.engine.Limit(depth=self.response_depth),
                multipv=min(self.response_k, max(1, board.legal_moves.count())),
            )
            if not isinstance(sf_info, list):
                sf_info = [sf_info]

            sf_replies = []
            sf_evals = []
            for entry in sf_info:
                pv = entry.get("pv", [])
                if pv:
                    sf_replies.append(pv[0].uci())
                    score = entry.get("score")
                    pov = score.white() if player_turn == chess.WHITE else score.black()
                    sf_evals.append(float(pov.score(mate_score=10000)))

            if len(sf_evals) > 1:
                sf_spread = abs(sf_evals[0] - sf_evals[-1])
                sf_narrowness = min(1.0, sf_spread / 150.0)
            else:
                sf_spread = 0.0
                sf_narrowness = 0.0

        sf_top_resp = sf_replies[0] if sf_replies else ""
        sf_top_eval = sf_evals[0] if sf_evals else 0.0

        # 2. MAIA-3 RESPONSES
        # Build move history context
        history = list(parent_pos.get("move_history", [])) + [cand.move]
        ctx = {
            "move_history": history,
            "white_elo": parent_pos.get("white_elo", 1500),
            "black_elo": parent_pos.get("black_elo", 1500),
        }
        maia_res = self.maia.analyze_position(intermediate_fen, context=ctx, multipv=5)
        maia_top_resp = maia_res.candidate_move or ""
        maia_top_k = [m.move for m in maia_res.top_moves[: self.response_k]]
        maia_top_probs = [m.probability or 0.0 for m in maia_res.top_moves[: self.response_k]]
        maia_top1_p = maia_top_probs[0] if maia_top_probs else 0.0

        all_prob_dict = maia_res.engine_specific.get("move_probabilities", {})
        maia_entropy = compute_entropy(all_prob_dict)
        maia_prob_of_sf = all_prob_dict.get(sf_top_resp, 0.0)

        # 3. OBJECTIVE QUALITY OF MAIA'S TOP RESPONSE
        if maia_top_resp == sf_top_resp:
            maia_top_cpl = 0.0
            maia_eval = sf_top_eval
        elif maia_top_resp in sf_replies:
            idx = sf_replies.index(maia_top_resp)
            maia_eval = sf_evals[idx]
            # From player's POV: opponent's CPL is (maia_eval - sf_top_eval)
            maia_top_cpl = max(0.0, maia_eval - sf_top_eval)
        else:
            # Query Stockfish for Maia's move evaluation
            try:
                maia_mv_obj = chess.Move.from_uci(maia_top_resp)
                if maia_mv_obj in board.legal_moves:
                    m_info = sf.analyse(
                        board,
                        chess.engine.Limit(depth=self.response_depth),
                        root_moves=[maia_mv_obj],
                    )
                    score = m_info.get("score")
                    pov = score.white() if player_turn == chess.WHITE else score.black()
                    maia_eval = float(pov.score(mate_score=10000))
                    maia_top_cpl = max(0.0, maia_eval - sf_top_eval)
                else:
                    maia_eval = sf_top_eval + 300.0
                    maia_top_cpl = 300.0
            except Exception:
                maia_eval = sf_top_eval + 300.0
                maia_top_cpl = 300.0

        maia_is_sound = (maia_top_cpl <= 25.0)

        # 4. CROSS-SPECIALIST AGREEMENT
        sf_maia_match = (sf_top_resp == maia_top_resp)
        overlap_count = len(set(sf_replies).intersection(set(maia_top_k)))
        sf_maia_overlap = round(overlap_count / max(1, self.response_k), 2)
        eval_disagreement = round(abs(maia_eval - sf_top_eval), 2)

        if sf_maia_match:
            cat = "sf_equals_maia"
        elif maia_is_sound:
            cat = "sf_differs_maia_sound"
        else:
            cat = "sf_differs_maia_inaccurate"

        # 5. ACTUAL HUMAN RESPONSE (Only evaluated if candidate is the observed human move)
        actual_reply = None
        actual_eval = None
        actual_cpl = None
        act_match_sf = None
        act_match_maia = None
        act_in_sf_k = None
        act_in_maia_k = None
        act_maia_p = None
        act_sf_rank = None
        act_maia_rank = None
        human_def_gap = None
        maia_real_gap = None

        if cand.is_observed_human_move and actual_opponent_continuation:
            actual_reply = actual_opponent_continuation
            act_mv_obj = chess.Move.from_uci(actual_reply)

            # Check legality on intermediate board
            if act_mv_obj in board.legal_moves:
                act_match_sf = (actual_reply == sf_top_resp)
                act_match_maia = (actual_reply == maia_top_resp)
                act_in_sf_k = (actual_reply in sf_replies)
                act_in_maia_k = (actual_reply in maia_top_k)
                act_maia_p = all_prob_dict.get(actual_reply, 0.0)

                # Maia rank
                sorted_maia = sorted(all_prob_dict.items(), key=lambda kv: kv[1], reverse=True)
                maia_rank = 99
                for r_idx, (m_uci, _) in enumerate(sorted_maia, start=1):
                    if m_uci == actual_reply:
                        maia_rank = r_idx
                        break
                act_maia_rank = maia_rank

                # Stockfish evaluation of actual response
                if actual_reply == sf_top_resp:
                    actual_eval = sf_top_eval
                    actual_cpl = 0.0
                    act_sf_rank = 1
                elif actual_reply in sf_replies:
                    idx = sf_replies.index(actual_reply)
                    actual_eval = sf_evals[idx]
                    actual_cpl = max(0.0, actual_eval - sf_top_eval)
                    act_sf_rank = idx + 1
                else:
                    try:
                        act_info = sf.analyse(
                            board,
                            chess.engine.Limit(depth=self.response_depth),
                            root_moves=[act_mv_obj],
                        )
                        score = act_info.get("score")
                        pov = score.white() if player_turn == chess.WHITE else score.black()
                        actual_eval = float(pov.score(mate_score=10000))
                        actual_cpl = max(0.0, actual_eval - sf_top_eval)
                        act_sf_rank = 99
                    except Exception:
                        actual_eval = sf_top_eval + 300.0
                        actual_cpl = 300.0
                        act_sf_rank = 99

                # Human Defensive Gap: difference between actual response and optimal response (cp)
                human_def_gap = round(actual_cpl, 2)
                # Maia Realization Gap: difference between actual response and Maia's preferred response (cp)
                maia_real_gap = round(actual_eval - maia_eval, 2)

        return MultiSpecialistResponseRecord(
            candidate_id=cand.candidate_id,
            position_id=cand.position_id,
            game_id=cand.game_id,
            fen=cand.fen,
            intermediate_fen=intermediate_fen,
            candidate_move=cand.move,
            stockfish_cpl=cand.stockfish_cpl,
            quality_band=cand.quality_band,
            composite_challenge_score=cand.composite_challenge_score,
            is_observed_human_move=cand.is_observed_human_move,
            sf_top_response=sf_top_resp,
            sf_top_eval=round(sf_top_eval, 2),
            sf_top_k_responses=sf_replies,
            sf_top_k_evals=[round(e, 2) for e in sf_evals],
            sf_eval_spread=round(sf_spread, 2),
            sf_defensive_narrowness=round(sf_narrowness, 4),
            maia_top_response=maia_top_resp,
            maia_top_k_responses=maia_top_k,
            maia_top_k_probs=[round(p, 4) for p in maia_top_probs],
            maia_top1_prob=round(maia_top1_p, 4),
            maia_entropy=round(maia_entropy, 4),
            maia_top_cpl=round(maia_top_cpl, 2),
            maia_is_sound=maia_is_sound,
            sf_maia_top1_match=sf_maia_match,
            sf_maia_topk_overlap=sf_maia_overlap,
            sf_maia_prob_of_sf_top1=round(maia_prob_of_sf, 4),
            eval_disagreement_cp=eval_disagreement,
            agreement_category=cat,
            actual_opponent_reply=actual_reply,
            actual_response_eval=round(actual_eval, 2) if actual_eval is not None else None,
            actual_response_cpl=round(actual_cpl, 2) if actual_cpl is not None else None,
            actual_matches_sf_top1=act_match_sf,
            actual_matches_maia_top1=act_match_maia,
            actual_in_sf_topk=act_in_sf_k,
            actual_in_maia_topk=act_in_maia_k,
            actual_maia_prob=round(act_maia_p, 4) if act_maia_p is not None else None,
            actual_sf_rank=act_sf_rank,
            actual_maia_rank=act_maia_rank,
            human_defensive_gap=human_def_gap,
            maia_realization_gap=maia_real_gap,
        )
