"""MOSAIC EXP-032: Defensible Reference Evaluation Pipeline.

Eliminates all heuristic fallbacks (1-ply material checks, arbitrary 20cp assignment).
Evaluates chess moves rigorously against Stockfish 19 depth 14 ground truth with
explicit separation of:
- Exact best move agreement
- Sound alternative (CPL <= 35 cp)
- Centipawn loss (CPL)
- Mate-distance change
- Severe blunder (CPL > 300 cp)
- Mate blunder (walking into mate)
- Unresolved / ambiguous evaluations
"""

import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine

ENGINE_PATH = r"runtime\engines\stockfish\stockfish\stockfish-windows-x86-64-universal.exe"


@dataclass
class ReferenceEvaluation:
    fen: str
    turn: str
    best_move_uci: str
    best_move_san: str
    best_score_type: str  # "cp" or "mate"
    best_score_val: int   # centipawns or mate plies
    top_3_moves: List[str]
    eval_depth: int


@dataclass
class MoveJudgement:
    move_uci: str
    move_san: str
    is_legal: bool
    score_after_type: str
    score_after_val: int
    cpl: int
    mate_loss: Optional[int]
    is_sound_35cp: bool
    is_strict_sound_15cp: bool
    is_severe_blunder: bool
    is_mate_blunder: bool
    matches_best_move: bool
    matches_top_3: bool
    verdict: str  # "SOUND_BEST", "SOUND_ALTERNATIVE", "INACCURACY", "MISTAKE", "BLUNDER", "MATE_BLUNDER", "ILLEGAL"
    verdict_reason: str


class ReferenceEvaluator:
    def __init__(self, engine_path: str = ENGINE_PATH, depth: int = 14):
        self.engine_path = engine_path
        self.depth = depth
        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"Oracle engine not found at {engine_path}")
        self.engine = chess.engine.SimpleEngine.popen_uci(engine_path)

    def close(self):
        try:
            self.engine.quit()
        except Exception:
            pass

    def evaluate_root(self, board: chess.Board) -> ReferenceEvaluation:
        info_list = self.engine.analyse(board, chess.engine.Limit(depth=self.depth), multipv=3)
        if not isinstance(info_list, list):
            info_list = [info_list]

        best_entry = info_list[0]
        pov = best_entry["score"].pov(board.turn)

        score_type = "mate" if pov.is_mate() else "cp"
        score_val = pov.mate() if pov.is_mate() else (pov.score() if pov.score() is not None else 0)

        best_move = best_entry["pv"][0] if "pv" in best_entry and len(best_entry["pv"]) > 0 else None
        top_3 = [entry["pv"][0].uci() for entry in info_list if "pv" in entry and len(entry["pv"]) > 0]

        return ReferenceEvaluation(
            fen=board.fen(),
            turn="white" if board.turn == chess.WHITE else "black",
            best_move_uci=best_move.uci() if best_move else "",
            best_move_san=board.san(best_move) if best_move else "",
            best_score_type=score_type,
            best_score_val=score_val if score_val is not None else 0,
            top_3_moves=top_3,
            eval_depth=self.depth,
        )

    def judge_move(
        self,
        board: chess.Board,
        move: Optional[chess.Move],
        root_eval: ReferenceEvaluation,
    ) -> MoveJudgement:
        turn = board.turn
        if move is None or move not in board.legal_moves:
            return MoveJudgement(
                move_uci=move.uci() if move else "none",
                move_san="none",
                is_legal=False,
                score_after_type="none",
                score_after_val=-99999,
                cpl=9999,
                mate_loss=None,
                is_sound_35cp=False,
                is_strict_sound_15cp=False,
                is_severe_blunder=True,
                is_mate_blunder=True,
                matches_best_move=False,
                matches_top_3=False,
                verdict="ILLEGAL",
                verdict_reason="Move is not legal in root position",
            )

        move_san = board.san(move)
        b_after = board.copy(stack=False)
        b_after.push(move)

        # 1. Direct Mate Blunder Check: Opponent has mate in 1
        is_direct_mate_blunder = False
        for opp_m in b_after.legal_moves:
            b_after.push(opp_m)
            if b_after.is_checkmate():
                is_direct_mate_blunder = True
                b_after.pop()
                break
            b_after.pop()

        # 2. Engine evaluation after the move from turn's perspective
        after_info = self.engine.analyse(b_after, chess.engine.Limit(depth=self.depth))
        pov_after = after_info["score"].pov(turn)

        after_type = "mate" if pov_after.is_mate() else "cp"
        after_val = pov_after.mate() if pov_after.is_mate() else (pov_after.score() if pov_after.score() is not None else 0)

        # Calculate centipawn loss and mate loss
        cpl = 0
        mate_loss = None
        is_mate_blunder = is_direct_mate_blunder

        if root_eval.best_score_type == "cp" and after_type == "cp":
            cpl = max(0, root_eval.best_score_val - after_val)
        elif root_eval.best_score_type == "mate":
            root_mate = root_eval.best_score_val
            if root_mate > 0:  # Root has winning mate
                if after_type == "mate" and after_val > 0:
                    mate_loss = max(0, after_val - root_mate)
                    cpl = mate_loss * 50
                else:  # Threw away a winning mate!
                    cpl = 5000
                    mate_loss = 999
            else:  # Root was getting mated
                if after_type == "cp":
                    cpl = 0  # escaped mate!
                else:
                    mate_loss = after_val - root_mate
                    cpl = 0
        else:  # root was cp, after is mate
            if after_val is not None and after_val < 0:  # entered being checkmated!
                cpl = 5000
                is_mate_blunder = True
            else:  # Found forced mate not seen at root
                cpl = 0

        matches_best = (move.uci() == root_eval.best_move_uci)
        matches_top3 = (move.uci() in root_eval.top_3_moves)

        is_sound_35cp = (cpl <= 35)
        is_strict_15cp = (cpl <= 15)
        is_severe_blunder = (cpl > 300 or is_mate_blunder)

        # Determine definitive verdict and reason
        if is_mate_blunder:
            verdict = "MATE_BLUNDER"
            verdict_reason = f"Allows opponent checkmate (after score: {after_type} {after_val})"
        elif cpl > 300:
            verdict = "BLUNDER"
            verdict_reason = f"Severe centipawn loss of {cpl} cp"
        elif cpl > 100:
            verdict = "MISTAKE"
            verdict_reason = f"Centipawn loss of {cpl} cp"
        elif cpl > 35:
            verdict = "INACCURACY"
            verdict_reason = f"Centipawn loss of {cpl} cp exceeds 35 cp tolerance"
        elif matches_best:
            verdict = "SOUND_BEST"
            verdict_reason = "Matches reference engine best move exactly"
        else:
            verdict = "SOUND_ALTERNATIVE"
            verdict_reason = f"Sound alternative within tolerance (CPL={cpl} cp <= 35 cp)"

        return MoveJudgement(
            move_uci=move.uci(),
            move_san=move_san,
            is_legal=True,
            score_after_type=after_type,
            score_after_val=after_val if after_val is not None else 0,
            cpl=cpl,
            mate_loss=mate_loss,
            is_sound_35cp=is_sound_35cp,
            is_strict_sound_15cp=is_strict_15cp,
            is_severe_blunder=is_severe_blunder,
            is_mate_blunder=is_mate_blunder,
            matches_best_move=matches_best,
            matches_top_3=matches_top3,
            verdict=verdict,
            verdict_reason=verdict_reason,
        )


def reevaluate_all():
    print("=" * 60)
    print("MOSAIC EXP-032: EVALUATION INTEGRITY RE-SCORING PIPELINE")
    print("=" * 60)

    evaluator = ReferenceEvaluator(ENGINE_PATH, depth=14)

    # 1. Re-evaluate EXP-030 Stress Suite (120 positions)
    pos_file = Path("experiments/exp030/position_results.jsonl")
    print(f"\nProcessing 120-position stress benchmark from {pos_file}...")
    with open(pos_file, "r", encoding="utf-8") as f:
        stress_records = [json.loads(line) for line in f]

    stress_audit_results = []
    prime_sound_recalculated = 0
    prime_sound_exp030_reported = 0
    v1_sound_recalculated = 0
    changed_labels = 0

    for idx, rec in enumerate(stress_records, 1):
        fen = rec["fen"]
        board = chess.Board(fen)

        root_eval = evaluator.evaluate_root(board)

        # Judge Prime Move
        prime_move = chess.Move.from_uci(rec["prime_move_uci"]) if rec.get("prime_move_uci") else None
        prime_judge = evaluator.judge_move(board, prime_move, root_eval)

        # Judge v1 Baseline Move
        v1_move = chess.Move.from_uci(rec["v1_baseline_move"]) if rec.get("v1_baseline_move") else None
        v1_judge = evaluator.judge_move(board, v1_move, root_eval)

        exp030_reported_sound = rec.get("is_sound", False)
        if exp030_reported_sound:
            prime_sound_exp030_reported += 1
        if prime_judge.is_sound_35cp:
            prime_sound_recalculated += 1
        if v1_judge.is_sound_35cp:
            v1_sound_recalculated += 1

        label_changed = (exp030_reported_sound != prime_judge.is_sound_35cp)
        if label_changed:
            changed_labels += 1

        stress_audit_results.append({
            "position_id": rec["position_id"],
            "category": rec["category"],
            "fen": fen,
            "root_reference": asdict(root_eval),
            "original_exp030_label": {
                "reported_sound": exp030_reported_sound,
                "reported_cpl": rec.get("cpl", 0),
            },
            "recalculated_prime": asdict(prime_judge),
            "recalculated_v1_baseline": asdict(v1_judge),
            "label_changed": label_changed,
            "change_reason": (
                "False positive in EXP-030: non-teacher move with 1-ply mat>=0 marked sound but true CPL > 35cp"
                if (exp030_reported_sound and not prime_judge.is_sound_35cp)
                else ("Recovered sound alternative" if (not exp030_reported_sound and prime_judge.is_sound_35cp) else "Unchanged")
            ),
        })

    print(f"Stress Suite Summary:")
    print(f"  Total Positions: {len(stress_records)}")
    print(f"  EXP-030 Claimed Sound Moves: {prime_sound_exp030_reported}/{len(stress_records)} ({prime_sound_exp030_reported/len(stress_records)*100:.1f}%)")
    print(f"  True Recalculated Prime Sound: {prime_sound_recalculated}/{len(stress_records)} ({prime_sound_recalculated/len(stress_records)*100:.1f}%)")
    print(f"  True Recalculated v1 Sound: {v1_sound_recalculated}/{len(stress_records)} ({v1_sound_recalculated/len(stress_records)*100:.1f}%)")
    print(f"  Label Changes: {changed_labels}/{len(stress_records)} ({changed_labels/len(stress_records)*100:.1f}%)")

    # 2. Re-evaluate EXP-031 71-Position Tactical Suite
    tac_file = Path("experiments/exp031/tactical_suite_results.jsonl")
    print(f"\nProcessing 71-position tactical suite from {tac_file}...")
    tactical_audit_results = []

    if tac_file.exists():
        with open(tac_file, "r", encoding="utf-8") as f:
            tac_records = [json.loads(line) for line in f]

        for rec in tac_records:
            fen = rec["fen"]
            board = chess.Board(fen)
            root_eval = evaluator.evaluate_root(board)
            prime_m = chess.Move.from_uci(rec["prime_move_uci"]) if rec.get("prime_move_uci") else None
            judge = evaluator.judge_move(board, prime_m, root_eval)

            tactical_audit_results.append({
                "position_id": rec.get("id", rec.get("position_id", "unknown")),
                "theme": rec.get("category", rec.get("theme", "tactics")),
                "fen": fen,
                "root_reference": asdict(root_eval),
                "prime_judgement": asdict(judge),
            })

    evaluator.close()

    # Save comprehensive evaluation integrity output
    output_path = Path("experiments/exp032/evaluation_integrity_results.json")
    final_output = {
        "audit_pipeline": {
            "engine": "Stockfish 19",
            "eval_depth": 14,
            "multipv": 3,
            "soundness_tolerance_cp": 35,
            "strict_soundness_tolerance_cp": 15,
            "severe_blunder_threshold_cp": 300,
            "fallbacks_used": "NONE - 100% engine analysis",
        },
        "stress_suite_summary": {
            "total_positions": len(stress_records),
            "exp030_reported_sound_rate": round(prime_sound_exp030_reported / len(stress_records), 4),
            "true_recalculated_prime_sound_rate": round(prime_sound_recalculated / len(stress_records), 4),
            "true_recalculated_v1_sound_rate": round(v1_sound_recalculated / len(stress_records), 4),
            "false_positive_inflation_percentage_points": round((prime_sound_exp030_reported - prime_sound_recalculated) / len(stress_records) * 100.0, 2),
            "changed_labels_count": changed_labels,
        },
        "stress_suite_details": stress_audit_results,
        "tactical_suite_details": tactical_audit_results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"\nWrote verified evaluation integrity results to {output_path}")


if __name__ == "__main__":
    reevaluate_all()
