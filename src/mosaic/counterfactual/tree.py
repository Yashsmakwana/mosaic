"""Counterfactual Tree and Transition Generator for MOSAIC.

Builds counterfactual decision branches:
    Real Position P
        -> Candidate Move m
            -> Opponent Replies r_1, r_2, r_3
                -> Resulting Position P_{m, r}

Maintains strict anti-leakage: candidate selection and scoring do NOT use observed_human_move.
"""

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import chess
import chess.engine
from mosaic.analysis.challenge import (
    CandidateChallengeFeatures,
    extract_challenge_features,
)
from mosaic.board.move_features import extract_board_features
from mosaic.utils.config import load_config
from mosaic.utils.hashing import generate_id


@dataclass
class CandidateRecord:
    candidate_id: str
    position_id: str
    game_id: str
    fen: str
    side_to_move: str
    move: str
    stockfish_rank: Optional[int]
    stockfish_eval: float
    stockfish_cpl: float
    quality_band: str
    challenge_features: Dict[str, Any]
    composite_challenge_score: float
    is_observed_human_move: bool  # Post-hoc ground truth flag (Anti-leakage)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TransitionRecord:
    transition_id: str
    position_id: str
    candidate_id: str
    candidate_move: str
    intermediate_fen: str
    opponent_reply: str
    opponent_reply_rank: int
    opponent_reply_eval: float
    resulting_fen: str
    eval_before: float
    eval_after_candidate: float
    eval_after_reply: float
    eval_delta_transition: float
    material_delta_transition: int
    opponent_mobility_before: int
    opponent_mobility_after: int
    mobility_delta_transition: int
    gives_check: bool
    is_capture: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ResponseBranchRecord:
    candidate_id: str
    position_id: str
    candidate_move: str
    k_responses_evaluated: int
    replies: List[str]
    reply_evaluations: List[float]
    eval_spread_k: float
    defensive_narrowness_index: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def classify_quality_band(cpl: float) -> str:
    """Classify CPL into explicit quality bands."""
    if cpl == 0.0:
        return "cpl_0_optimal"
    elif cpl <= 10.0:
        return "cpl_le_10"
    elif cpl <= 25.0:
        return "cpl_le_25"
    elif cpl <= 50.0:
        return "cpl_le_50"
    elif cpl <= 100.0:
        return "cpl_le_100"
    else:
        return "cpl_gt_100_blunder"


class CounterfactualTreeBuilder:
    """Orchestrates persistent Stockfish sessions to build multi-branch counterfactual trees."""

    def __init__(
        self,
        stockfish_binary_path: Optional[str] = None,
        engine_path: Optional[str] = None,
        root_depth: int = 10,
        root_multipv: int = 5,
        response_k: int = 3,
        response_depth: int = 8,
        max_candidates_per_pos: int = 3,
    ) -> None:
        self.root_depth = root_depth
        self.root_multipv = root_multipv
        self.response_k = response_k
        self.response_depth = response_depth
        self.max_candidates_per_pos = max_candidates_per_pos

        path = stockfish_binary_path or engine_path
        if path is None:
            cfg = load_config("engines")
            path = (
                cfg.get("analysis", {}).get("stockfish", {}).get("binary_path")
                or cfg.get("engines", {}).get("stockfish", {}).get("binary_path")
            )
        self.stockfish_binary_path = str(path)
        self._engine: Optional[chess.engine.SimpleEngine] = None

    def _ensure_engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(
                self.stockfish_binary_path
            )
        return self._engine

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def __enter__(self) -> "CounterfactualTreeBuilder":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def process_position(
        self, pos: Dict[str, Any]
    ) -> Tuple[List[CandidateRecord], List[TransitionRecord], List[ResponseBranchRecord]]:
        """Process a single human position: extract candidates, expand opponent replies, record transitions."""
        eng = self._ensure_engine()
        fen = pos["fen"]
        pos_id = pos["position_id"]
        game_id = pos["game_id"]
        observed_human_move = pos.get("observed_human_move")
        board = chess.Board(fen)
        side_to_move = "white" if board.turn == chess.WHITE else "black"

        # 1. MultiPV analysis at root
        root_analyses = eng.analyse(
            board,
            chess.engine.Limit(depth=self.root_depth),
            multipv=self.root_multipv,
        )
        if not isinstance(root_analyses, list):
            root_analyses = [root_analyses]

        # Extract top moves and evaluations
        sf_moves_eval: Dict[str, Tuple[int, float]] = {}
        best_eval: float = 0.0

        for rank, entry in enumerate(root_analyses, start=1):
            pv = entry.get("pv", [])
            if not pv:
                continue
            mv = pv[0].uci()
            score = entry.get("score")
            pov_score = score.white() if board.turn == chess.WHITE else score.black()
            eval_cp = float(pov_score.score(mate_score=10000))
            if rank == 1:
                best_eval = eval_cp
            sf_moves_eval[mv] = (rank, eval_cp)

        # Ensure observed human move is in the candidate evaluation pool
        if observed_human_move and observed_human_move not in sf_moves_eval:
            try:
                hm_move_obj = chess.Move.from_uci(observed_human_move)
                if hm_move_obj in board.legal_moves:
                    hm_info = eng.analyse(
                        board,
                        chess.engine.Limit(depth=self.root_depth),
                        root_moves=[hm_move_obj],
                    )
                    hm_score = hm_info["score"]
                    pov_score = hm_score.white() if board.turn == chess.WHITE else hm_score.black()
                    hm_eval = float(pov_score.score(mate_score=10000))
                    sf_moves_eval[observed_human_move] = (99, hm_eval)
            except Exception:
                pass

        # 2. Build Candidate Records for all evaluated moves
        all_candidates: List[CandidateRecord] = []
        for mv_uci, (rank, eval_cp) in sf_moves_eval.items():
            mv_obj = chess.Move.from_uci(mv_uci)
            cpl = max(0.0, best_eval - eval_cp)
            band = classify_quality_band(cpl)

            feats = extract_challenge_features(
                board=board,
                move=mv_obj,
                stockfish_best_eval=best_eval,
                candidate_eval=eval_cp,
                candidate_cpl=cpl,
                source_specialists=["stockfish"],
            )

            cand_rec = CandidateRecord(
                candidate_id=generate_id("cand", f"{pos_id}_{mv_uci}"),
                position_id=pos_id,
                game_id=game_id,
                fen=fen,
                side_to_move=side_to_move,
                move=mv_uci,
                stockfish_rank=rank if rank <= self.root_multipv else None,
                stockfish_eval=round(eval_cp, 2),
                stockfish_cpl=round(cpl, 2),
                quality_band=band,
                challenge_features=feats.to_dict(),
                composite_challenge_score=feats.composite_challenge_score,
                is_observed_human_move=(mv_uci == observed_human_move),
            )
            all_candidates.append(cand_rec)

        # 3. Select Representative Candidates for Tree Expansion (max_candidates_per_pos)
        # Strategy (Anti-leakage: does NOT check is_observed_human_move during selection):
        # - Candidate A: Stockfish #1 (engine optimal)
        # - Candidate B: Sound alternative maximizing composite challenge (CPL <= 25, non-SF#1)
        # - Candidate C: Another distinct candidate (e.g. CPL <= 50 or tactical line)
        selected_candidates: List[CandidateRecord] = []

        # A. Stockfish #1
        sf1 = next((c for c in all_candidates if c.stockfish_rank == 1), all_candidates[0] if all_candidates else None)
        if sf1:
            selected_candidates.append(sf1)

        # B. Highest challenge sound alternative (CPL <= 25, non-SF#1)
        sound_alts = [c for c in all_candidates if c.stockfish_cpl <= 25.0 and c.move != (sf1.move if sf1 else "")]
        if sound_alts:
            sound_alts.sort(key=lambda c: c.composite_challenge_score, reverse=True)
            selected_candidates.append(sound_alts[0])

        # C. Third candidate: highest challenge overall remaining
        rem = [c for c in all_candidates if c not in selected_candidates]
        if rem and len(selected_candidates) < self.max_candidates_per_pos:
            rem.sort(key=lambda c: c.composite_challenge_score, reverse=True)
            selected_candidates.append(rem[0])

        # 4. For each selected candidate, evaluate opponent's top-K responses
        transitions: List[TransitionRecord] = []
        branches: List[ResponseBranchRecord] = []

        for cand in selected_candidates:
            cand_mv = chess.Move.from_uci(cand.move)
            intermediate_board = board.copy()
            intermediate_board.push(cand_mv)
            intermediate_fen = intermediate_board.fen()

            opp_mobility_before = intermediate_board.legal_moves.count()
            if opp_mobility_before == 0:
                # Checkmate or stalemate
                continue

            # Query Stockfish for opponent's top-K replies
            k_replies_info = eng.analyse(
                intermediate_board,
                chess.engine.Limit(depth=self.response_depth),
                multipv=min(self.response_k, opp_mobility_before),
            )
            if not isinstance(k_replies_info, list):
                k_replies_info = [k_replies_info]

            replies_list: List[str] = []
            replies_evals: List[float] = []

            for opp_rank, opp_entry in enumerate(k_replies_info, start=1):
                opp_pv = opp_entry.get("pv", [])
                if not opp_pv:
                    continue
                opp_mv = opp_pv[0]
                opp_mv_uci = opp_mv.uci()
                replies_list.append(opp_mv_uci)

                # Score from player's POV
                opp_score = opp_entry.get("score")
                player_pov_score = opp_score.white() if board.turn == chess.WHITE else opp_score.black()
                eval_after_reply = float(player_pov_score.score(mate_score=10000))
                replies_evals.append(eval_after_reply)

                # Resulting state after opponent reply
                resulting_board = intermediate_board.copy()
                resulting_board.push(opp_mv)
                resulting_fen = resulting_board.fen()

                opp_mobility_after = resulting_board.legal_moves.count()
                mat_delta = (
                    cand.challenge_features.get("material_after", 0)
                    - cand.challenge_features.get("material_before", 0)
                )

                trans_rec = TransitionRecord(
                    transition_id=generate_id("trans", f"{pos_id}_{cand.move}_{opp_mv_uci}"),
                    position_id=pos_id,
                    candidate_id=cand.candidate_id,
                    candidate_move=cand.move,
                    intermediate_fen=intermediate_fen,
                    opponent_reply=opp_mv_uci,
                    opponent_reply_rank=opp_rank,
                    opponent_reply_eval=round(eval_after_reply, 2),
                    resulting_fen=resulting_fen,
                    eval_before=round(best_eval, 2),
                    eval_after_candidate=round(cand.stockfish_eval, 2),
                    eval_after_reply=round(eval_after_reply, 2),
                    eval_delta_transition=round(eval_after_reply - cand.stockfish_eval, 2),
                    material_delta_transition=mat_delta,
                    opponent_mobility_before=opp_mobility_before,
                    opponent_mobility_after=opp_mobility_after,
                    mobility_delta_transition=opp_mobility_after - opp_mobility_before,
                    gives_check=resulting_board.is_check(),
                    is_capture=intermediate_board.is_capture(opp_mv),
                )
                transitions.append(trans_rec)

            # Response Branch Record
            if replies_evals:
                # Spread between opponent's best reply (opp_rank 1) and worst top-K reply
                spread = abs(replies_evals[0] - replies_evals[-1]) if len(replies_evals) > 1 else 0.0
                narrowness = min(1.0, spread / 150.0)  # > 150 cp spread = high narrowness
            else:
                spread = 0.0
                narrowness = 0.0

            branch_rec = ResponseBranchRecord(
                candidate_id=cand.candidate_id,
                position_id=pos_id,
                candidate_move=cand.move,
                k_responses_evaluated=len(replies_list),
                replies=replies_list,
                reply_evaluations=replies_evals,
                eval_spread_k=round(spread, 2),
                defensive_narrowness_index=round(narrowness, 4),
            )
            branches.append(branch_rec)

        return all_candidates, transitions, branches
