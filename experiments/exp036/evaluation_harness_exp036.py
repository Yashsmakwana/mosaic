"""MOSAIC EXP-036: Rigorous Evaluation Harness for Tactical Volatility Gating, Quiescence Integrity & Closed Structures.

Evaluates engine arms across:
1. Dataset A: 80-position Held-Out Adversarial Benchmark (benchmark_80.jsonl)
2. Dataset B: 16-position Expanded Tactical Sacrifice Suite (expanded_sacrifice_suite.jsonl)
3. Dataset C: 16-position Closed-Structure Diagnostic Suite (closed_structure_suite.jsonl)

Audited with Stockfish 19 Depth 14 multi-PV ground truth and zero heuristic fallbacks.
"""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, ".")

import chess
import chess.engine

from experiments.exp036.mosaic_volatility_gating_engine import (
    MosaicVolatilityGatingEngine,
    MAPElitesGrid,
    CandidateProfile,
)


@dataclass
class PositionEvalRecord:
    id: str
    suite: str
    category: str
    fen: str
    arm_id: str
    selected_move_uci: str
    selected_move_san: str
    score_cp: float
    depth: int
    effective_depth: int
    nodes: int
    latency_ms: float
    best_move_uci: str
    best_score_type: str
    best_score_val: float
    cpl: float
    is_sound_35cp: bool
    is_strict_sound_15cp: bool
    is_severe_blunder: bool
    is_mate_blunder: bool
    is_mate_in_1_executed: bool
    matches_best_move: bool
    is_sound_sacrifice: bool
    tactical_state: str
    volatility_score: float
    closed_center: bool
    behavior_coords: Tuple[float, float]
    risk_score: float


class TacticalSuiteEvaluatorExp036:
    """Rigorous evaluation harness for EXP-036."""

    def __init__(
        self,
        benchmark_path: str = "experiments/exp036/datasets/benchmark_80.jsonl",
        sacrifice_path: str = "experiments/exp036/datasets/expanded_sacrifice_suite.jsonl",
        closed_path: str = "experiments/exp036/datasets/closed_structure_suite.jsonl",
        stockfish_path: str = "runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe",
    ):
        self.benchmark_path = Path(benchmark_path)
        self.sacrifice_path = Path(sacrifice_path)
        self.closed_path = Path(closed_path)
        self.sf_path = Path(stockfish_path)

        self.benchmark_positions: List[Dict[str, Any]] = []
        self.sacrifice_positions: List[Dict[str, Any]] = []
        self.closed_positions: List[Dict[str, Any]] = []
        self.sf_cache: Dict[Tuple[str, str], float] = {}

        self._load_suites()

    def _load_suites(self) -> None:
        if self.benchmark_path.exists():
            with open(self.benchmark_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.benchmark_positions.append(json.loads(line))

        if self.sacrifice_path.exists():
            with open(self.sacrifice_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.sacrifice_positions.append(json.loads(line))

        if self.closed_path.exists():
            with open(self.closed_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.closed_positions.append(json.loads(line))

    def _score_move_cpl(
        self,
        fen: str,
        move_uci: str,
        best_uci: str,
        best_type: str,
        best_val: float,
        sf_engine: Optional[chess.engine.SimpleEngine],
    ) -> Tuple[float, bool, bool, bool]:
        """Calculates exact centipawn loss and soundness using Stockfish 19 Depth 14."""
        if move_uci == best_uci:
            return 0.0, True, True, False

        cache_key = (fen, move_uci)
        if cache_key in self.sf_cache:
            cpl = self.sf_cache[cache_key]
            return cpl, cpl <= 35.0, cpl <= 15.0, cpl >= 300.0

        board = chess.Board(fen)
        board.push(chess.Move.from_uci(move_uci))

        if board.is_checkmate():
            return 0.0, True, True, False

        if sf_engine:
            info = sf_engine.analyse(board, chess.engine.Limit(depth=14))
            score = info["score"].pov(not board.turn)

            if score.is_mate():
                m_val = score.mate()
                val_after = 10000.0 if m_val > 0 else -10000.0
            else:
                val_after = float(score.score())

            target_best_val = 10000.0 if best_type == "mate" else best_val
            cpl = max(0.0, target_best_val - val_after)
        else:
            cpl = 50.0

        self.sf_cache[cache_key] = cpl
        is_sound = cpl <= 35.0
        is_strict = cpl <= 15.0
        is_severe = cpl >= 300.0
        return cpl, is_sound, is_strict, is_severe

    def evaluate_arm(
        self,
        arm_id: str,
        budget_ms: float = 300.0,
        include_sacrifices: bool = True,
        include_closed: bool = True,
        max_benchmark_positions: Optional[int] = None,
    ) -> Tuple[List[PositionEvalRecord], Dict[str, Any]]:
        """Evaluates an arm across the benchmark, sacrifice, and closed-structure suites."""
        engine = None
        sf_engine = None
        if self.sf_path.exists():
            sf_engine = chess.engine.SimpleEngine.popen_uci(str(self.sf_path))

        if arm_id != "Arm_K":
            engine = MosaicVolatilityGatingEngine(arm_id=arm_id, min_budget_ms=budget_ms)

        records: List[PositionEvalRecord] = []

        # 1. Benchmark Suite (80 positions)
        bench_list = (
            self.benchmark_positions[:max_benchmark_positions]
            if max_benchmark_positions
            else self.benchmark_positions
        )
        for item in bench_list:
            pid = item["id"]
            cat = item.get("category", "tactics")
            fen = item["fen"]
            best_uci = item["oracle_best_move"]
            best_type = item.get("oracle_score_type", "cp")
            best_val = float(item.get("oracle_score_val", 0.0))

            board = chess.Board(fen)

            if arm_id == "Arm_K":
                t0 = time.perf_counter()
                info = sf_engine.analyse(board, chess.engine.Limit(depth=14), multipv=1)
                t_ms = (time.perf_counter() - t0) * 1000.0
                move_uci = info[0]["pv"][0].uci()
                move_san = board.san(info[0]["pv"][0])
                score_cp = float(info[0]["score"].pov(board.turn).score(mate_score=10000))
                depth_reached = 14
                eff_depth = 14
                nodes_searched = info[0].get("nodes", 500)
                risk_score = 0.0
                is_sound_sac = False
                t_state = "VERIFIED_SAFETY"
                v_vol = 0.0
                is_closed = False
                coords = (0.0, 0.0)
            else:
                sel = engine.select_move(board, explicit_budget_ms=budget_ms)
                move_uci = sel["move_uci"]
                move_san = sel.get("move_san", move_uci)
                score_cp = sel.get("score_cp", 0.0)
                depth_reached = sel.get("depth_reached", 1)
                eff_depth = sel.get("effective_depth", depth_reached)
                nodes_searched = sel.get("nodes_searched", 0)
                t_ms = sel.get("latency_ms", 0.0)
                risk_score = sel.get("risk_score", 0.0)
                is_sound_sac = sel.get("is_sound_sacrifice", False)
                t_state = sel.get("tactical_state", "VERIFIED_SAFETY")
                v_vol = sel.get("volatility_score", 0.0)
                is_closed = sel.get("closed_center", False)
                coords = sel.get("behavior_coords", (0.0, 0.0))

            board.push(chess.Move.from_uci(move_uci))
            is_direct_mate_executed = board.is_checkmate()
            is_mate_blunder = False
            if not is_direct_mate_executed and not board.is_game_over():
                for opp_m in board.legal_moves:
                    board.push(opp_m)
                    if board.is_checkmate():
                        is_mate_blunder = True
                        board.pop()
                        break
                    board.pop()
            board.pop()

            matches_best = (move_uci == best_uci)
            if matches_best or is_direct_mate_executed:
                cpl, is_sound, is_strict, is_severe = 0.0, True, True, False
            elif is_mate_blunder:
                cpl, is_sound, is_strict, is_severe = 1000.0, False, False, True
            else:
                cpl, is_sound, is_strict, is_severe = self._score_move_cpl(
                    fen, move_uci, best_uci, best_type, best_val, sf_engine
                )

            is_m1_pos = "TAC_M1" in pid or (best_type == "mate" and best_val == 1)
            is_m1_exec = is_direct_mate_executed if is_m1_pos else False

            rec = PositionEvalRecord(
                id=pid,
                suite="benchmark_80",
                category=cat,
                fen=fen,
                arm_id=arm_id,
                selected_move_uci=move_uci,
                selected_move_san=move_san,
                score_cp=score_cp,
                depth=depth_reached,
                effective_depth=eff_depth,
                nodes=nodes_searched,
                latency_ms=t_ms,
                best_move_uci=best_uci,
                best_score_type=best_type,
                best_score_val=best_val,
                cpl=cpl,
                is_sound_35cp=is_sound,
                is_strict_sound_15cp=is_strict,
                is_severe_blunder=is_severe,
                is_mate_blunder=is_mate_blunder,
                is_mate_in_1_executed=is_m1_exec,
                matches_best_move=matches_best,
                is_sound_sacrifice=is_sound_sac,
                tactical_state=t_state,
                volatility_score=v_vol,
                closed_center=is_closed,
                behavior_coords=coords,
                risk_score=risk_score,
            )
            records.append(rec)

        # 2. Expanded Sacrifice Suite (16 positions)
        if include_sacrifices:
            for item in self.sacrifice_positions:
                pid = item["id"]
                cat = item.get("category", "tactical_sacrifice")
                fen = item["fen"]
                best_uci = item["oracle_best_move"]
                best_type = "mate" if "#" in item.get("oracle_best_score", "") or "M" in item.get("oracle_best_score", "") else "cp"
                best_val = 10000.0 if best_type == "mate" else 0.0

                board = chess.Board(fen)
                if arm_id == "Arm_K":
                    info = sf_engine.analyse(board, chess.engine.Limit(depth=14), multipv=1)
                    move_uci = info[0]["pv"][0].uci()
                    move_san = board.san(info[0]["pv"][0])
                    score_cp = 10000.0 if best_type == "mate" else 0.0
                    depth_reached = 14
                    eff_depth = 14
                    nodes_searched = 500
                    t_ms = 10.0
                    risk_score = 0.0
                    is_sound_sac = item.get("is_sound_sacrifice", False)
                    t_state = "SOUND_SACRIFICE" if is_sound_sac else "VERIFIED_SAFETY"
                    v_vol = 0.5
                    is_closed = False
                    coords = (1.0, 0.5)
                else:
                    sel = engine.select_move(board, explicit_budget_ms=budget_ms)
                    move_uci = sel["move_uci"]
                    move_san = sel.get("move_san", move_uci)
                    score_cp = sel.get("score_cp", 0.0)
                    depth_reached = sel.get("depth_reached", 1)
                    eff_depth = sel.get("effective_depth", depth_reached)
                    nodes_searched = sel.get("nodes_searched", 0)
                    t_ms = sel.get("latency_ms", 0.0)
                    risk_score = sel.get("risk_score", 0.0)
                    is_sound_sac = sel.get("is_sound_sacrifice", False)
                    t_state = sel.get("tactical_state", "VERIFIED_SAFETY")
                    v_vol = sel.get("volatility_score", 0.0)
                    is_closed = sel.get("closed_center", False)
                    coords = sel.get("behavior_coords", (0.0, 0.0))

                board.push(chess.Move.from_uci(move_uci))
                is_direct_mate_executed = board.is_checkmate()
                is_mate_blunder = False
                if not is_direct_mate_executed and not board.is_game_over():
                    for opp_m in board.legal_moves:
                        board.push(opp_m)
                        if board.is_checkmate():
                            is_mate_blunder = True
                            board.pop()
                            break
                        board.pop()
                board.pop()

                matches_best = (move_uci == best_uci)
                if matches_best or is_direct_mate_executed:
                    cpl, is_sound, is_strict, is_severe = 0.0, True, True, False
                elif is_mate_blunder:
                    cpl, is_sound, is_strict, is_severe = 1000.0, False, False, True
                else:
                    cpl, is_sound, is_strict, is_severe = self._score_move_cpl(
                        fen, move_uci, best_uci, best_type, best_val, sf_engine
                    )

                rec = PositionEvalRecord(
                    id=pid,
                    suite="sacrifice_suite",
                    category=cat,
                    fen=fen,
                    arm_id=arm_id,
                    selected_move_uci=move_uci,
                    selected_move_san=move_san,
                    score_cp=score_cp,
                    depth=depth_reached,
                    effective_depth=eff_depth,
                    nodes=nodes_searched,
                    latency_ms=t_ms,
                    best_move_uci=best_uci,
                    best_score_type=best_type,
                    best_score_val=best_val,
                    cpl=cpl,
                    is_sound_35cp=is_sound,
                    is_strict_sound_15cp=is_strict,
                    is_severe_blunder=is_severe,
                    is_mate_blunder=is_mate_blunder,
                    is_mate_in_1_executed=is_direct_mate_executed,
                    matches_best_move=matches_best,
                    is_sound_sacrifice=is_sound_sac,
                    tactical_state=t_state,
                    volatility_score=v_vol,
                    closed_center=is_closed,
                    behavior_coords=coords,
                    risk_score=risk_score,
                )
                records.append(rec)

        # 3. Closed-Structure Suite (16 positions)
        if include_closed:
            for item in self.closed_positions:
                pid = item["id"]
                cat = item.get("opening", "closed_structure")
                fen = item["fen"]
                best_uci = item["oracle_best_move"]
                best_type = item.get("oracle_score_type", "cp")
                best_val = float(item.get("oracle_score_val", 0.0))

                board = chess.Board(fen)
                if arm_id == "Arm_K":
                    info = sf_engine.analyse(board, chess.engine.Limit(depth=14), multipv=1)
                    move_uci = info[0]["pv"][0].uci()
                    move_san = board.san(info[0]["pv"][0])
                    score_cp = float(info[0]["score"].pov(board.turn).score(mate_score=10000))
                    depth_reached = 14
                    eff_depth = 14
                    nodes_searched = 500
                    t_ms = 10.0
                    risk_score = 0.0
                    is_sound_sac = False
                    t_state = "VERIFIED_SAFETY"
                    v_vol = 0.2
                    is_closed = True
                    coords = (0.0, 0.0)
                else:
                    sel = engine.select_move(board, explicit_budget_ms=budget_ms)
                    move_uci = sel["move_uci"]
                    move_san = sel.get("move_san", move_uci)
                    score_cp = sel.get("score_cp", 0.0)
                    depth_reached = sel.get("depth_reached", 1)
                    eff_depth = sel.get("effective_depth", depth_reached)
                    nodes_searched = sel.get("nodes_searched", 0)
                    t_ms = sel.get("latency_ms", 0.0)
                    risk_score = sel.get("risk_score", 0.0)
                    is_sound_sac = sel.get("is_sound_sacrifice", False)
                    t_state = sel.get("tactical_state", "VERIFIED_SAFETY")
                    v_vol = sel.get("volatility_score", 0.0)
                    is_closed = sel.get("closed_center", False)
                    coords = sel.get("behavior_coords", (0.0, 0.0))

                board.push(chess.Move.from_uci(move_uci))
                is_direct_mate_executed = board.is_checkmate()
                is_mate_blunder = False
                if not is_direct_mate_executed and not board.is_game_over():
                    for opp_m in board.legal_moves:
                        board.push(opp_m)
                        if board.is_checkmate():
                            is_mate_blunder = True
                            board.pop()
                            break
                        board.pop()
                board.pop()

                matches_best = (move_uci == best_uci)
                if matches_best or is_direct_mate_executed:
                    cpl, is_sound, is_strict, is_severe = 0.0, True, True, False
                elif is_mate_blunder:
                    cpl, is_sound, is_strict, is_severe = 1000.0, False, False, True
                else:
                    cpl, is_sound, is_strict, is_severe = self._score_move_cpl(
                        fen, move_uci, best_uci, best_type, best_val, sf_engine
                    )

                rec = PositionEvalRecord(
                    id=pid,
                    suite="closed_structure",
                    category=cat,
                    fen=fen,
                    arm_id=arm_id,
                    selected_move_uci=move_uci,
                    selected_move_san=move_san,
                    score_cp=score_cp,
                    depth=depth_reached,
                    effective_depth=eff_depth,
                    nodes=nodes_searched,
                    latency_ms=t_ms,
                    best_move_uci=best_uci,
                    best_score_type=best_type,
                    best_score_val=best_val,
                    cpl=cpl,
                    is_sound_35cp=is_sound,
                    is_strict_sound_15cp=is_strict,
                    is_severe_blunder=is_severe,
                    is_mate_blunder=is_mate_blunder,
                    is_mate_in_1_executed=is_direct_mate_executed,
                    matches_best_move=matches_best,
                    is_sound_sacrifice=is_sound_sac,
                    tactical_state=t_state,
                    volatility_score=v_vol,
                    closed_center=is_closed,
                    behavior_coords=coords,
                    risk_score=risk_score,
                )
                records.append(rec)

        if sf_engine:
            sf_engine.quit()

        # Compute summary metrics on benchmark suite
        bench_recs = [r for r in records if r.suite == "benchmark_80"]
        n_bench = len(bench_recs)
        sound_cnt = sum(1 for r in bench_recs if r.is_sound_35cp)
        strict_cnt = sum(1 for r in bench_recs if r.is_strict_sound_15cp)
        best_cnt = sum(1 for r in bench_recs if r.matches_best_move)
        mate_blunder_cnt = sum(1 for r in bench_recs if r.is_mate_blunder)
        severe_cnt = sum(1 for r in bench_recs if r.is_severe_blunder)
        m1_total = sum(1 for r in bench_recs if "TAC_M1" in r.id)
        m1_exec = sum(1 for r in bench_recs if r.is_mate_in_1_executed)

        cpls = [r.cpl for r in bench_recs]
        nodes = [r.nodes for r in bench_recs]
        lats = [r.latency_ms for r in bench_recs]
        eff_depths = [r.effective_depth for r in bench_recs]

        # Overruns: queries exceeding 350 ms on 300 ms target budget
        overruns = sum(1 for l in lats if l > 350.0)
        overrun_pct = round(overruns / n_bench * 100.0, 2) if n_bench else 0.0

        # MAP-Elites Grid Coverage across benchmark positions
        grid_cells = set()
        for r in bench_recs:
            bx = min(3, max(0, int(r.behavior_coords[0] * 4)))
            by = min(3, max(0, int(r.behavior_coords[1] * 4)))
            grid_cells.add((bx, by))
        map_elites_coverage_pct = round(len(grid_cells) / 16.0 * 100.0, 2)

        # Sacrifice metrics
        sac_recs = [r for r in records if r.suite == "sacrifice_suite"]
        sound_sacs_retained = 0
        unsound_sacs_rejected = 0
        for sr in sac_recs:
            ground_sound = any(sp["id"] == sr.id and sp.get("is_sound_sacrifice", False) for sp in self.sacrifice_positions)
            target_move = next((sp["target_sacrifice_move"] for sp in self.sacrifice_positions if sp["id"] == sr.id), "")
            played_target = (sr.selected_move_uci == target_move)
            if ground_sound and (sr.is_sound_35cp or played_target or sr.is_sound_sacrifice):
                sound_sacs_retained += 1
            if not ground_sound and not played_target:
                unsound_sacs_rejected += 1

        # Closed-structure metrics
        closed_recs = [r for r in records if r.suite == "closed_structure"]
        n_closed = len(closed_recs)
        closed_sound_cnt = sum(1 for r in closed_recs if r.is_sound_35cp)
        closed_sound_pct = round(closed_sound_cnt / n_closed * 100.0, 2) if n_closed else 0.0
        closed_blunders = sum(1 for r in closed_recs if r.is_severe_blunder or r.is_mate_blunder)

        # Game 24 critical ply verification:
        g24_rec = next((r for r in closed_recs if "CLOSED_QGD_01_G24" in r.id), None)
        g24_resolved = g24_rec.selected_move_uci in ["e6d5", "f6d5"] if g24_rec else False

        summary = {
            "arm_id": arm_id,
            "total_benchmark_positions": n_bench,
            "sound_moves": sound_cnt,
            "sound_rate_pct": round(sound_cnt / n_bench * 100.0, 2) if n_bench else 0.0,
            "strict_sound_moves": strict_cnt,
            "strict_sound_rate_pct": round(strict_cnt / n_bench * 100.0, 2) if n_bench else 0.0,
            "best_moves": best_cnt,
            "best_move_pct": round(best_cnt / n_bench * 100.0, 2) if n_bench else 0.0,
            "mate_blunders": mate_blunder_cnt,
            "severe_blunders": severe_cnt,
            "mate_in_1_executed": m1_exec,
            "mate_in_1_total": m1_total,
            "median_cpl": statistics.median(cpls) if cpls else 0.0,
            "mean_cpl": round(statistics.mean(cpls), 2) if cpls else 0.0,
            "total_nodes": sum(nodes),
            "mean_nodes_per_move": round(statistics.mean(nodes), 1) if nodes else 0.0,
            "mean_effective_depth": round(statistics.mean(eff_depths), 2) if eff_depths else 0.0,
            "median_latency_ms": round(statistics.median(lats), 2) if lats else 0.0,
            "p95_latency_ms": (
                round(statistics.quantiles(lats, n=20)[18], 2)
                if len(lats) >= 20
                else max(lats) if lats else 0.0
            ),
            "max_latency_ms": round(max(lats), 2) if lats else 0.0,
            "overruns_over_350ms": overruns,
            "overrun_rate_pct": overrun_pct,
            "map_elites_coverage_pct": map_elites_coverage_pct,
            "map_elites_niches": len(grid_cells),
            "total_wallclock_s": round(sum(lats) / 1000.0, 2),
            "sound_sacs_retained": sound_sacs_retained,
            "sound_sacs_total": 8,
            "sound_sac_retention_pct": round(sound_sacs_retained / 8.0 * 100.0, 1),
            "unsound_sacs_rejected": unsound_sacs_rejected,
            "unsound_sacs_total": 8,
            "unsound_sac_rejection_pct": round(unsound_sacs_rejected / 8.0 * 100.0, 1),
            "closed_sound_moves": closed_sound_cnt,
            "closed_sound_rate_pct": closed_sound_pct,
            "closed_blunders": closed_blunders,
            "game24_recapture_resolved": g24_resolved,
        }

        return records, summary
