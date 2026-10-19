"""MOSAIC EXP-029 Track B — Teacher-Selected Position Stress Test.

Evaluates the 120-position stress-test suite across all 5 teachers and frozen MOSAIC v1.0.0.
Computes multi-perspective evaluations, centipawn loss, consensus status, and failure attribution.
Outputs results to experiments/exp029/position_results.jsonl.
"""

from collections import deque
import importlib.util
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import chess
import chess.engine
import numpy as np
import safetensors.torch
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.candidate_generator import CandidateGenerator, GeneratorMode
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.selection_intelligence import (
    ConfidenceAwareRanker,
    ImprovedLearnedRanker,
    StaticHeuristicRanker,
)


class TeacherPanelManager:
    def __init__(self):
        print("Initializing Teacher Panel Engines & Neural Backbones...", flush=True)

        # 1. T1: Stockfish
        sf_path = "runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe"
        self.sf_engine = chess.engine.SimpleEngine.popen_uci(sf_path)

        # 2. T2: Lc0 CPU
        lc0_path = "runtime/engines/lc0_cpu/lc0.exe"
        lc0_args = ["--weights=runtime/engines/lc0_cpu/791556.pb.gz"]
        self.lc0_engine = chess.engine.SimpleEngine.popen_uci([lc0_path] + lc0_args)

        # 3. T5: Dragon 3.3
        dragon_path = "runtime/engines/dragon/dragon-3.3-64bit.exe"
        self.dragon_engine = chess.engine.SimpleEngine.popen_uci(dragon_path)

        # 4. T3: Maia 3 (79M)
        import sys
        sys.path.insert(0, "runtime/repos/maia3")
        from maia3.models import MAIA3Model
        from maia3.model_registry import resolve_model_spec
        from maia3.dataset import tokenize_board, get_historical_tokens, get_legal_moves_mask
        from maia3.utils import get_all_possible_moves, mirror_move

        self.tokenize_board = tokenize_board
        self.get_historical_tokens = get_historical_tokens
        self.get_legal_moves_mask = get_legal_moves_mask
        self.maia_mirror_move = mirror_move

        spec = resolve_model_spec("79m")
        self.maia_cfg = SimpleNamespace(**spec.config)
        self.maia_cfg.device = "cpu"
        self.maia_cfg.use_amp = False

        self.maia_model = MAIA3Model(self.maia_cfg)
        maia_ckpt = torch.load("Assets/archive/maia3-79m.pt", map_location="cpu", weights_only=False)
        m_state = maia_ckpt["model_state_dict"] if "model_state_dict" in maia_ckpt else (maia_ckpt["model"] if "model" in maia_ckpt else maia_ckpt)
        remapped_maia = {k.replace("smolgen", "gab"): v for k, v in m_state.items()}
        self.maia_model.load_state_dict(remapped_maia, strict=True)
        self.maia_model.eval()

        self.all_moves = get_all_possible_moves()
        self.all_moves_dict = {m: i for i, m in enumerate(self.all_moves)}

        # 5. T4: Otter Chess (15.3M)
        otter_spec = importlib.util.spec_from_file_location("otter_model", "runtime/repos/otter-chess/package/otter_chess/model.py")
        otter_mod = importlib.util.module_from_spec(otter_spec)
        otter_spec.loader.exec_module(otter_mod)

        self.otter_model = otter_mod.StrongPolicyModel()
        otter_weights = safetensors.torch.load_file("Assets/archive/step_995000.safetensors")
        self.otter_model.load_state_dict(otter_weights, strict=True)
        self.otter_model.eval()

        with open("runtime/repos/otter-chess/package/otter_chess/vocab/policy_move_to_id.json") as f:
            self.otter_policy_to_id = json.load(f)
        self.otter_id_to_move = {v: k for k, v in self.otter_policy_to_id.items()}

        print("All 5 Teachers Successfully Initialized!", flush=True)

    def close(self):
        try: self.sf_engine.quit()
        except: pass
        try: self.lc0_engine.quit()
        except: pass
        try: self.dragon_engine.quit()
        except: pass

    def eval_stockfish(self, board: chess.Board, depth: int = 10, multipv: int = 5) -> Dict[str, Any]:
        """Runs Stockfish multi-pv analysis returning best move, top lines, and evaluations."""
        infos = self.sf_engine.analyse(board, chess.engine.Limit(depth=depth), multipv=multipv)
        if not infos:
            return {"best_move_uci": "0000", "score_cp": 0, "is_mate": False, "pv_moves": {}, "pv_scores": {}}

        top_info = infos[0]
        pv = top_info.get("pv", [])
        best_move = pv[0].uci() if pv else "0000"
        score = top_info.get("score")
        cp = score.white().score(mate_score=10000) if score else 0
        if board.turn == chess.BLACK:
            cp = -cp

        pv_moves = {}
        for info in infos:
            m_pv = info.get("pv", [])
            if m_pv:
                m_uci = m_pv[0].uci()
                m_sc = info.get("score")
                m_cp = m_sc.white().score(mate_score=10000) if m_sc else 0
                if board.turn == chess.BLACK:
                    m_cp = -m_cp
                pv_moves[m_uci] = m_cp

        return {
            "best_move_uci": best_move,
            "score_cp": cp,
            "is_mate": score.is_mate() if score else False,
            "pv_moves": pv_moves
        }

    def eval_stockfish_move(self, board: chess.Board, move_uci: str, depth: int = 8) -> int:
        """Evaluates position after move to compute score from active perspective."""
        try:
            m = chess.Move.from_uci(move_uci)
            if m not in board.legal_moves:
                return -10000
            b_after = board.copy()
            b_after.push(m)
            info = self.sf_engine.analyse(b_after, chess.engine.Limit(depth=depth))
            score = info.get("score")
            cp_after = score.white().score(mate_score=10000) if score else 0
            if b_after.turn == chess.BLACK:
                cp_after = -cp_after
            return -cp_after
        except Exception:
            return -10000

    def eval_lc0(self, board: chess.Board, nodes: int = 25) -> Dict[str, Any]:
        try:
            info = self.lc0_engine.analyse(board, chess.engine.Limit(nodes=nodes))
            pv = info.get("pv", [])
            best_move = pv[0].uci() if pv else "0000"
            score = info.get("score")
            cp = score.white().score(mate_score=10000) if score else 0
            if board.turn == chess.BLACK:
                cp = -cp
            return {"best_move_uci": best_move, "score_cp": cp}
        except Exception as e:
            return {"best_move_uci": "0000", "score_cp": 0, "error": str(e)}

    def eval_dragon(self, board: chess.Board, depth: int = 8) -> Dict[str, Any]:
        try:
            info = self.dragon_engine.analyse(board, chess.engine.Limit(depth=depth))
            pv = info.get("pv", [])
            best_move = pv[0].uci() if pv else "0000"
            score = info.get("score")
            cp = score.white().score(mate_score=10000) if score else 0
            if board.turn == chess.BLACK:
                cp = -cp
            return {"best_move_uci": best_move, "score_cp": cp}
        except Exception as e:
            return {"best_move_uci": "0000", "score_cp": 0, "error": str(e)}

    def eval_maia(self, board: chess.Board) -> Dict[str, Any]:
        try:
            history = deque([self.tokenize_board(board)], maxlen=self.maia_cfg.history)
            tokens = self.get_historical_tokens(history, self.maia_cfg, base=0.0, inc=0.0, clk_left_before=0.0, clk_ponder=0.0).unsqueeze(0)
            self_elos = torch.tensor([1900], dtype=torch.long)
            oppo_elos = torch.tensor([1900], dtype=torch.long)

            with torch.no_grad():
                logits_move, _, _ = self.maia_model(tokens, self_elos, oppo_elos)

            mask = self.get_legal_moves_mask(board, self.all_moves_dict)
            logits = logits_move[0].masked_fill(~mask, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            best_idx = logits.argmax().item()
            move_uci = self.all_moves[best_idx]
            if board.turn == chess.BLACK:
                move_uci = self.maia_mirror_move(move_uci)
            return {"best_move_uci": move_uci, "prob": float(probs[best_idx].item())}
        except Exception as e:
            return {"best_move_uci": "0000", "prob": 0.0, "error": str(e)}

    def eval_otter(self, board: chess.Board) -> Dict[str, Any]:
        try:
            tensor = np.zeros((18, 8, 8), dtype=np.float32)
            is_white = (board.turn == chess.WHITE)
            piece_map = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}

            for sq, piece in board.piece_map().items():
                r = 7 - chess.square_rank(sq)
                c = chess.square_file(sq)
                row = r if is_white else (7 - r)
                col = c
                is_piece_white = (piece.color == chess.WHITE)
                is_my_piece = (is_piece_white == is_white)
                ch = piece_map[piece.piece_type] + (0 if is_my_piece else 6)
                tensor[ch, row, col] = 1.0

            if is_white:
                if board.has_kingside_castling_rights(chess.WHITE): tensor[12, :, :] = 1.0
                if board.has_queenside_castling_rights(chess.WHITE): tensor[13, :, :] = 1.0
                if board.has_kingside_castling_rights(chess.BLACK): tensor[14, :, :] = 1.0
                if board.has_queenside_castling_rights(chess.BLACK): tensor[15, :, :] = 1.0
            else:
                if board.has_kingside_castling_rights(chess.BLACK): tensor[12, :, :] = 1.0
                if board.has_queenside_castling_rights(chess.BLACK): tensor[13, :, :] = 1.0
                if board.has_kingside_castling_rights(chess.WHITE): tensor[14, :, :] = 1.0
                if board.has_queenside_castling_rights(chess.WHITE): tensor[15, :, :] = 1.0

            if board.ep_square is not None:
                file = chess.square_file(board.ep_square)
                rank = chess.square_rank(board.ep_square) + 1
                row = (8 - rank) if is_white else (rank - 1)
                tensor[16, row, file] = 1.0

            if is_white:
                tensor[17, :, :] = 1.0

            inp = torch.from_numpy(tensor).unsqueeze(0)
            h_ids = torch.zeros(1, 20, dtype=torch.long)
            h_mask = torch.zeros(1, 20, dtype=torch.bool)
            active_elo = torch.tensor([10], dtype=torch.long)
            opp_elo = torch.tensor([10], dtype=torch.long)
            tc = torch.tensor([4], dtype=torch.long)
            clock = torch.tensor([[0.5, 0.0]], dtype=torch.float32)

            with torch.no_grad():
                pol, _, val = self.otter_model(inp, h_ids, h_mask, active_elo, opp_elo, tc, clock)

            def mirror_m(uci: str) -> str:
                f1, r1, f2, r2 = uci[0], int(uci[1]), uci[2], int(uci[3])
                promo = uci[4:] if len(uci) > 4 else ""
                return f"{f1}{9-r1}{f2}{9-r2}{promo}"

            legal_mask = torch.zeros(4208, dtype=torch.bool)
            for m in board.legal_moves:
                uci = m.uci() if is_white else mirror_m(m.uci())
                if uci in self.otter_policy_to_id:
                    legal_mask[self.otter_policy_to_id[uci]] = True

            logits = pol[0].masked_fill(~legal_mask, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            best_idx = logits.argmax().item()
            best_uci = self.otter_id_to_move[best_idx]
            if not is_white:
                best_uci = mirror_m(best_uci)

            return {"best_move_uci": best_uci, "prob": float(probs[best_idx].item()), "val": float(val.item())}
        except Exception as e:
            return {"best_move_uci": "0000", "prob": 0.0, "val": 0.0, "error": str(e)}


def run_track_b_stress_test(limit_positions: Optional[int] = None):
    manifest_path = Path("experiments/exp029/stress_test_manifest.jsonl")
    out_path = Path("experiments/exp029/position_results.jsonl")

    with open("experiments/exp027/implementation_manifest.json", "r", encoding="utf-8") as f:
        impl_cfg = json.load(f)["frozen_selector_parameters"]

    ckpt_path = Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")
    evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(ckpt_path, SoftMoEMosaicModel, device=torch.device("cpu"))
    s1_ranker = StaticHeuristicRanker(**impl_cfg["S1_StaticHeuristic"])
    s2_ranker = ImprovedLearnedRanker(evaluator=evaluator, **impl_cfg["S2_ImprovedLearned"])
    s3_selector = ConfidenceAwareRanker(learned_ranker=s2_ranker, heuristic_ranker=s1_ranker, **impl_cfg["S3_ConfidenceAware"])
    generator = CandidateGenerator(mode=GeneratorMode.G1, candidate_budget=5)

    positions = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                positions.append(json.loads(line))

    if limit_positions:
        positions = positions[:limit_positions]

    teachers = TeacherPanelManager()

    results = []
    print(f"\nBeginning Multi-Teacher Stress Test across {len(positions)} diagnostic positions...\n", flush=True)

    t_start = time.perf_counter()
    for idx, pos in enumerate(positions):
        pid = pos["position_id"]
        fen = pos["fen"]
        cat = pos["category"]
        board = chess.Board(fen)

        # 1. MOSAIC v1.0.0 Evaluation
        t0 = time.perf_counter()
        leaf = evaluator.evaluate(board)
        candidates = generator.generate(board, leaf.top_moves)
        cand_ucis = [m.uci() for m in candidates]

        res = s3_selector.select(board, cand_ucis)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        mosaic_move = res.selected_move_uci
        mosaic_score = res.selected_score
        uncertainty = res.uncertainty_score

        # 2. Teachers Evaluation
        sf_res = teachers.eval_stockfish(board, depth=10, multipv=5)
        lc0_res = teachers.eval_lc0(board, nodes=25)
        maia_res = teachers.eval_maia(board)
        otter_res = teachers.eval_otter(board)
        dragon_res = teachers.eval_dragon(board, depth=8)

        # Centipawn loss of MOSAIC move
        best_sf_move = sf_res["best_move_uci"]
        best_sf_score = sf_res["score_cp"]
        pv_dict = sf_res["pv_moves"]

        if mosaic_move == best_sf_move:
            cpl = 0
        elif mosaic_move in pv_dict:
            cpl = max(0, best_sf_score - pv_dict[mosaic_move])
        else:
            actual_eval = teachers.eval_stockfish_move(board, mosaic_move, depth=8)
            cpl = max(0, best_sf_score - actual_eval)

        # Check if any candidate was sound (cpl <= 25)
        sound_candidate_present = False
        for c in cand_ucis:
            if c == best_sf_move:
                sound_candidate_present = True
                break
            elif c in pv_dict:
                if (best_sf_score - pv_dict[c]) <= 25:
                    sound_candidate_present = True
                    break

        other_engine_agree = (mosaic_move == lc0_res["best_move_uci"] or mosaic_move == dragon_res["best_move_uci"])
        human_agree = (mosaic_move == maia_res["best_move_uci"] or mosaic_move == otter_res["best_move_uci"])

        # 3. Consensus Status
        if cpl <= 25:
            if cpl == 0 and other_engine_agree:
                consensus_status = "BEST_SUPPORTED"
            else:
                consensus_status = "SOUND"
        elif cpl <= 75 and (other_engine_agree or human_agree):
            consensus_status = "PLAYABLE_ALTERNATIVE"
        elif cpl > 300 or cpl >= 1000:
            consensus_status = "TACTICALLY_REFUTED"
        else:
            consensus_status = "DUBIOUS"

        # 4. Failure Attribution
        if consensus_status in ["SOUND", "BEST_SUPPORTED"]:
            failure_category = "NONE"
            root_cause = "Sound move successfully identified and selected by S3 ranker."
        else:
            if not sound_candidate_present:
                failure_category = "GENERATION_FAILURE"
                root_cause = "Candidate generator G1 truncated or missed all sound moves (K=5 budget constraint)."
            elif cpl >= 1000 or sf_res.get("is_mate"):
                failure_category = "MATE_HANDLING_FAILURE"
                root_cause = "Missing multi-ply checkmate horizon in leaf evaluation / SEE shield."
            elif cat in ["quiet_positional", "closed_maneuvering"]:
                failure_category = "POSITION_EVALUATION_FAILURE"
                root_cause = "SoftMoE value head misranked long-term positional compensation."
            elif human_agree and cpl > 75:
                failure_category = "BEHAVIORAL_OBJECTIVE_CONFLICT"
                root_cause = "Model favored human-like intuitive move over tactically required defense."
            else:
                failure_category = "RANKING_FAILURE"
                root_cause = "Value head / S3 confidence shield preferred tactically inferior candidate."

        rec = {
            "position_id": pid,
            "category": cat,
            "fen": fen,
            "source_game": pos.get("source_game", ""),
            "turn": pos["turn"],
            "candidates": cand_ucis,
            "mosaic_move_uci": mosaic_move,
            "mosaic_score": round(float(mosaic_score), 4),
            "uncertainty_score": round(float(uncertainty), 4),
            "latency_ms": round(float(lat_ms), 2),
            "cpl": int(cpl),
            "consensus_status": consensus_status,
            "failure_category": failure_category,
            "root_cause": root_cause,
            "teacher_moves": {
                "T1_Stockfish": sf_res["best_move_uci"],
                "T2_Lc0": lc0_res["best_move_uci"],
                "T3_Maia3": maia_res["best_move_uci"],
                "T4_Otter": otter_res["best_move_uci"],
                "T5_Dragon": dragon_res["best_move_uci"]
            },
            "teacher_scores": {
                "T1_Stockfish_cp": sf_res["score_cp"],
                "T2_Lc0_cp": lc0_res["score_cp"],
                "T3_Maia3_prob": round(float(maia_res["prob"]), 4),
                "T4_Otter_prob": round(float(otter_res["prob"]), 4),
                "T5_Dragon_cp": dragon_res["score_cp"]
            }
        }
        results.append(rec)

        if (idx + 1) % 10 == 0 or (idx + 1) == len(positions):
            print(f"[{idx+1:03d}/{len(positions)}] {pid} ({cat}) -> MOSAIC: {mosaic_move} (CPL: {cpl} cp, {consensus_status})", flush=True)

    teachers.close()
    elapsed = time.perf_counter() - t_start
    print(f"\nStress Test Complete in {elapsed:.2f} seconds.", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Saved {len(results)} detailed stress test records to {out_path}.", flush=True)


if __name__ == "__main__":
    run_track_b_stress_test()
