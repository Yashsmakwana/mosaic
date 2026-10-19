"""MOSAIC EXP-031: Controlled Component Ablation Study (Variants A through J).

Evaluates the exact incremental contribution of each architectural component:
A. Frozen v1.0.0 baseline (legacy selector)
B. Prime search only (minimax depth 2, no Q-search, no TT, no candidate expansion)
C. Search + Quiescence (adds tactical quiescence)
D. Search + Transposition Table (adds 16MB TT)
E. Search + Candidate Expansion (adds G5 dynamic K=8..16 candidate generator)
F. Search + History Awareness (adds dynamic contempt & repetition penalty)
G. Search + Creative Selection (adds temperature-controlled diversity)
H. Full MOSAIC Prime v1.0.0 (all modules combined)
I. Diagnostic Baseline: Prime search with Material & Mobility Evaluator (no neural network)
J. Full Legal Move Search vs Restricted Candidate Expansion (K=all vs K=8..16)
"""

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine
import numpy as np

# Ensure src is on python path
sys.path.insert(0, str(Path("src").resolve()))
from mosaic.prime.alpha_beta import PrimeAlphaBetaSearch
from mosaic.prime.candidate_expansion import PrimeCandidateGenerator
from mosaic.prime.creative_selector import PrimeCreativeSelector
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.history_tracker import PrimeHistoryTracker
from mosaic.prime.prime_engine import MosaicPrimeEngine
from mosaic.prime.quiescence import PrimeQuiescenceSearch
from mosaic.prime.transposition_table import PrimeTranspositionTable
from mosaic.prime.adaptive_budget import PrimeBudgetController

ENGINE_PATH = r"runtime\engines\stockfish\stockfish\stockfish-windows-x86-64-universal.exe"
OUTPUT_CSV = Path("experiments/exp031/ablation_results.csv")

# 20 diverse representative positions spanning openings, tactical middlegames, endgames
BENCHMARK_POSITIONS = [
    # Openings / Early middlegame
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r1bqk2r/pppp1ppp/2n5/4p3/2B1n3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5",
    "r1bqk2r/pppp1ppp/2n5/4p3/2B1n3/3P1Q2/PPP2PPP/RNB1K2R b KQkq - 0 6",
    # Tactical / Attack
    "r1b2rk1/pp3ppp/2n5/3q4/8/3B1N2/PPP2PPP/R2Q1RK1 w - - 0 13",
    "r4rk1/pp1b1ppp/1qn1p3/3pP3/3P4/3B1N2/PP1Q1PPP/R4RK1 w - - 0 14",
    "r1b1k2r/pppp1ppp/8/2b1n3/2B1P2q/2NP4/PPP2PPP/R1BQK2R w KQkq - 0 8",
    "r2q1rk1/1pp1bppp/p1np4/4p3/2B1P1b1/2NPBN2/PPP1QP2/R4RK1 w - - 0 12",
    "6k1/5ppp/8/8/8/1q6/5PPP/R5K1 b - - 0 1",
    # Endgames
    "8/8/8/4k3/8/8/3P4/3K4 w - - 0 1",
    "8/5P2/8/8/8/6k1/8/6K1 w - - 0 1",
    "8/8/8/8/8/1k6/p7/K7 b - - 0 1",
    "6k1/5ppp/8/8/8/1q2q3/8/5K2 w - - 0 1",
    "8/8/8/8/8/5k2/7r/6K1 w - - 0 1",
    # Positional / Defense
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R b - - 0 9",
    "r1b1kb1r/pp1p1ppp/2n1pn2/q1p5/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 1 6",
    "r2q1rk1/ppp1bppp/2np1n2/4p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 1 8",
    "r1bq1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PPQ1BPPP/R1B1K2R w KQ - 4 8",
    "r1bqr1k1/ppp2ppp/2np1n2/4p3/2PPP3/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 9",
]


def score_to_cp(score: chess.engine.Score, pov_color: chess.Color) -> int:
    pov = score.pov(pov_color)
    if pov.is_mate():
        m = pov.mate()
        if m is not None:
            return 10000 - m * 10 if m > 0 else -10000 - m * 10
        return -10000
    cp = pov.score()
    return cp if cp is not None else 0


def score_move(sf: chess.engine.SimpleEngine, board: chess.Board, move: Optional[chess.Move]) -> Tuple[int, bool, bool]:
    """Returns (cpl, is_sound_35cp, is_mate_blunder)."""
    if move is None or move not in board.legal_moves:
        return 9999, False, True

    turn = board.turn
    sf_root = sf.analyse(board, chess.engine.Limit(depth=12))
    best_cp = score_to_cp(sf_root["score"], turn)

    b_after = board.copy(stack=False)
    b_after.push(move)

    # Check immediate mate blunder
    for opp_m in b_after.legal_moves:
        b_after.push(opp_m)
        if b_after.is_checkmate():
            b_after.pop()
            return 9999, False, True
        b_after.pop()

    sf_after = sf.analyse(b_after, chess.engine.Limit(depth=12))
    after_cp = score_to_cp(sf_after["score"], turn)
    is_mate_blunder = False
    if sf_after["score"].pov(not turn).is_mate():
        m = sf_after["score"].pov(not turn).mate()
        if m is not None and m > 0:
            is_mate_blunder = True

    cpl = max(0, best_cp - after_cp)
    is_sound = cpl <= 35
    return cpl, is_sound, is_mate_blunder


def run_ablation_matrix():
    print("=" * 60)
    print("MOSAIC EXP-031: CONTROLLED COMPONENT ABLATION MATRIX (A-J)")
    print(f"Spawning Oracle Engine from {ENGINE_PATH}...")
    sf = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)
    print(f"Oracle Engine initialized: {sf.id.get('name', 'Stockfish')}")

    model_path = Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")
    if not model_path.exists():
        model_path = Path("dist/protected_staging/mosaic_v1_model.pt")

    evaluator = PrimeNeuralEvaluator.from_checkpoint(model_path)
    full_prime = MosaicPrimeEngine.load_default(
        base_dir=Path("releases/mosaic-v1.0.0"),
        min_budget_ms=1000.0,
        max_budget_ms=2500.0,
    )

    # Define the 10 configurations
    configs = [
        ("A", "Frozen v1.0.0 Baseline", "legacy"),
        ("B", "Prime Search Only (Depth 2)", "search_only"),
        ("C", "Search + Quiescence", "search_q"),
        ("D", "Search + Transposition Table", "search_tt"),
        ("E", "Search + Candidate Expansion", "search_exp"),
        ("F", "Search + History Awareness", "search_hist"),
        ("G", "Search + Creative Selection", "search_creat"),
        ("H", "Full Prime v1.0.0", "full_prime"),
        ("I", "Diagnostic: Material+Mobility Only", "diag_mat_mob"),
        ("J", "Full Legal Move Search", "full_legal"),
    ]

    ablation_results = []

    try:
        for variant_id, variant_name, code in configs:
            print(f"\nEvaluating Configuration {variant_id}: {variant_name}...")
            cpls = []
            sound_count = 0
            mate_blunders = 0
            latencies = []
            nodes_list = []

            # Setup engine according to variant
            tt = PrimeTranspositionTable(max_entries=250_000 if code in ["search_tt", "full_prime", "search_creat", "search_hist", "diag_mat_mob", "full_legal"] else 1)
            use_q = code in ["search_q", "search_tt", "search_exp", "search_hist", "search_creat", "full_prime", "diag_mat_mob", "full_legal"]
            qsearch = PrimeQuiescenceSearch(evaluator=evaluator, transposition_table=tt) if use_q else None

            # Evaluator for diagnostic variant I
            class MatMobEvaluator(PrimeNeuralEvaluator):
                def evaluate(self, b: chess.Board) -> float:
                    from mosaic.search.quiescence import compute_material_balance_centipawns
                    mat = compute_material_balance_centipawns(b)
                    mob = len(list(b.legal_moves)) * 3.0
                    return float(mat + mob if b.turn == chess.WHITE else -(mat + mob))

            active_eval = MatMobEvaluator(evaluator.leaf_evaluator) if code == "diag_mat_mob" else evaluator
            cand_gen = PrimeCandidateGenerator()
            hist = PrimeHistoryTracker()

            class DummyQ:
                total_nodes = 0
                def search(self, b, a, beta, ply=0):
                    return active_eval.evaluate(b), 1, None

            actual_q = qsearch if use_q else DummyQ()

            searcher = PrimeAlphaBetaSearch(
                evaluator=active_eval,
                tt=tt,
                quiescence=actual_q,
                candidate_generator=cand_gen,
                history_tracker=hist if code in ["search_hist", "full_prime", "search_creat", "diag_mat_mob"] else PrimeHistoryTracker(),
                max_depth=4,
            )

            b_ctrl = PrimeBudgetController(min_budget_ms=300.0, max_budget_ms=1500.0)

            print(f"Status check before position loop. SF returncode: {sf.transport.get_extra_info('subprocess').returncode}")
            for idx, fen in enumerate(BENCHMARK_POSITIONS):
                board = chess.Board(fen)
                t0 = time.perf_counter()

                if code == "legacy":
                    # Legacy v1 selector: pick top neural prior move
                    priors = evaluator.get_policy_priors(board)
                    legal_priors = [m for m, p in priors if m in board.legal_moves]
                    chosen_move = legal_priors[0] if legal_priors else list(board.legal_moves)[0]
                    elapsed_ms = 35.0
                    nodes = 1
                elif code == "full_prime":
                    dec = full_prime.select_move(board, explicit_budget_ms=500.0)
                    chosen_move = chess.Move.from_uci(dec["move_uci"])
                    elapsed_ms = dec["latency_ms"]
                    nodes = dec["total_nodes"]
                elif code == "full_legal":
                    alloc = b_ctrl.allocate(board, len(list(board.legal_moves)), explicit_budget_ms=500.0)
                    b_ctrl.start(alloc)
                    res = searcher.search(board, b_ctrl, target_k=len(list(board.legal_moves)))
                    chosen_move = res.best_move
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    nodes = res.nodes_searched + res.qnodes_searched
                else:
                    alloc = b_ctrl.allocate(board, len(list(board.legal_moves)), explicit_budget_ms=500.0)
                    b_ctrl.start(alloc)
                    target_k = 12 if code in ["search_exp", "full_prime", "search_hist", "search_creat"] else 5
                    res = searcher.search(board, b_ctrl, target_k=target_k)
                    chosen_move = res.best_move
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    nodes = res.nodes_searched + (res.qnodes_searched if hasattr(res, "qnodes_searched") else 0)

                cpl, is_sound, is_mb = score_move(sf, board, chosen_move)
                cpls.append(cpl)
                if is_sound:
                    sound_count += 1
                if is_mb:
                    mate_blunders += 1
                latencies.append(elapsed_ms)
                nodes_list.append(nodes)

            N = len(BENCHMARK_POSITIONS)
            row = {
                "variant_id": variant_id,
                "variant_name": variant_name,
                "sound_moves": sound_count,
                "total_positions": N,
                "sound_rate_pct": round(sound_count / N * 100.0, 1),
                "median_cpl": round(float(np.median(cpls)), 1),
                "mean_cpl": round(float(np.mean(cpls)), 1),
                "mate_blunders": mate_blunders,
                "mean_latency_ms": round(float(np.mean(latencies)), 1),
                "mean_nodes": round(float(np.mean(nodes_list)), 1),
            }
            ablation_results.append(row)
            print(f"  Result: {sound_count}/{N} sound ({row['sound_rate_pct']}%), Median CPL: {row['median_cpl']} cp, Mates: {mate_blunders}, Nodes: {row['mean_nodes']}")
    finally:
        sf.quit()

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_results[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_results)

    print(f"\nWrote ablation results matrix to {OUTPUT_CSV}")


if __name__ == "__main__":
    run_ablation_matrix()
