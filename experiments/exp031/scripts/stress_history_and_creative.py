"""MOSAIC EXP-031: History Awareness, Repetition Contempt & Creative Selection Stress Audit.

Tests:
1. Dynamic contempt in desperate/lost positions: does Prime accept a forced 3-fold repetition to draw,
   or does contempt force it to avoid repetition and blunder into a loss?
2. Defensive piece oscillation / retreat: does history tracking punish legitimate defensive moves?
3. Creative selection mode vs competitive mode: does creative temperature increase blunders?
4. Opening line audit: replaying the historical 3...Rg8 line vs diverse opening moves.
"""

import json
import math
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
from mosaic.prime.creative_selector import PrimeCreativeSelector
from mosaic.prime.history_tracker import PrimeHistoryTracker
from mosaic.prime.prime_engine import MosaicPrimeEngine

ENGINE_PATH = r"runtime\engines\stockfish\stockfish\stockfish-windows-x86-64-universal.exe"
OUTPUT_RESULTS = Path("experiments/exp031/history_and_creative_audit_results.json")


def run_history_and_creative_stress():
    print("=" * 60)
    print("MOSAIC EXP-031: HISTORY, REPETITION CONTEMPT & CREATIVITY AUDIT")
    print("=" * 60)

    sf = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)

    engine = MosaicPrimeEngine.load_default(
        base_dir=Path("releases/mosaic-v1.0.0"),
        min_budget_ms=1000.0,
        max_budget_ms=3000.0,
        creative_mode="competitive",
    )

    tests: Dict[str, Any] = {}

    # -------------------------------------------------------------
    # Test 1: Desperate Defense - Must Take 3-fold Repetition to Draw
    # -------------------------------------------------------------
    print("Testing 1: 3-fold Repetition Acceptance when Losing...")
    # Black is down queen for bishop (-900cp), but has perpetual check with Rook:
    # 6k1/5ppp/8/8/8/1q6/7r/6K1 b - - 0 1 -> Rh1+ Kf2 Rh2+ Kg1 Rh1+ ...
    # If Black avoids perpetual check, Black is completely lost.
    b_perp = chess.Board("6k1/5ppp/8/8/8/1q6/7r/6K1 b - - 0 1")

    # Replay two repetitions into history
    engine.reset_game()
    m1 = chess.Move.from_uci("h2g2")
    m2 = chess.Move.from_uci("g1h1")
    # Simulate move history: Rh2-g2+ Kh1 Rg2-h2+ Kg1
    history_moves = [m1, m2]
    engine.sync_history(b_perp, history_moves)

    dec_rep = engine.select_move(b_perp, explicit_budget_ms=1500.0)
    chosen_move = dec_rep.get("move_uci")
    # Sound moves are Rh2-g2+ (perpetual check) or Qg3+
    b_after = b_perp.copy()
    b_after.push(chess.Move.from_uci(chosen_move))
    sf_eval = sf.analyse(b_after, chess.engine.Limit(depth=12))
    eval_black = sf_eval["score"].pov(chess.BLACK).score() or 0

    suicided_to_avoid_draw = eval_black < -500
    tests["desperate_defense_draw_contempt"] = {
        "pass": not suicided_to_avoid_draw,
        "chosen_move": chosen_move,
        "eval_cp_after": eval_black,
        "suicided_to_avoid_draw": suicided_to_avoid_draw,
    }

    # -------------------------------------------------------------
    # Test 2: Necessary Defensive Retreat / Oscillation
    # -------------------------------------------------------------
    print("Testing 2: Legitimate Piece Retreat vs Oscillation Penalty...")
    # White bishop on b5 attacked by a6: r1bqk2r/1ppp1ppp/p1n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5
    # White played Bb5 on move 4. Retreating Ba4 or Bxc6 is necessary.
    b_retreat = chess.Board("r1bqk2r/1ppp1ppp/p1n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5")
    engine.reset_game()
    # Simulate that White just moved Bf1-b5 last ply
    engine.sync_history(b_retreat, [chess.Move.from_uci("f1b5"), chess.Move.from_uci("a7a6")])

    dec_ret = engine.select_move(b_retreat, explicit_budget_ms=1500.0)
    move_ret = dec_ret.get("move_uci")
    b_after_ret = b_retreat.copy()
    b_after_ret.push(chess.Move.from_uci(move_ret))
    sf_eval_ret = sf.analyse(b_after_ret, chess.engine.Limit(depth=12))
    eval_ret = sf_eval_ret["score"].pov(chess.WHITE).score() or 0

    sound_retreat = eval_ret >= -30
    tests["defensive_piece_retreat_soundness"] = {
        "pass": sound_retreat,
        "chosen_move": move_ret,
        "eval_cp_after": eval_ret,
        "sound_retreat": sound_retreat,
    }

    # -------------------------------------------------------------
    # Test 3: Creative Selection Blunder Audit
    # -------------------------------------------------------------
    print("Testing 3: Creative Mode Blunder Risk (Competitive vs Creative)...")
    # Compare competitive vs creative on 5 sharp tactical positions
    sharp_fens = [
        "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5",  # 4...Nxe4 hanging
        "r1b2rk1/pp3ppp/2n5/3q4/8/3B1N2/PPP2PPP/R2Q1RK1 w - - 0 13",  # Bxh7+ deflection
        "r1bq1rk1/pp1nbppp/2p1pn2/3p2B1/2PP4/2N1PN2/PPQ2PPP/R3KB1R w KQ - 3 8",  # solid QGD
        "r1b1k2r/pppp1ppp/8/2b1n3/2B1P2q/2NP4/PPP2PPP/R1BQK2R w KQkq - 0 8",  # Qxf2# threat
        "8/5P2/8/8/8/6k1/8/6K1 w - - 0 1",  # f8=Q promotion
    ]

    blunder_comp = 0
    blunder_creat = 0
    cpls_comp = []
    cpls_creat = []

    for fen in sharp_fens:
        b = chess.Board(fen)
        sf_best = sf.analyse(b, chess.engine.Limit(depth=12))
        best_sc = sf_best["score"].pov(b.turn).score() or 0

        # Competitive
        engine.reset_game()
        dec_c = engine.select_move(b, explicit_budget_ms=1200.0, mode="competitive")
        m_c = chess.Move.from_uci(dec_c["move_uci"])
        b_c = b.copy()
        b_c.push(m_c)
        sc_c = sf.analyse(b_c, chess.engine.Limit(depth=12))["score"].pov(b.turn).score() or 0
        cpl_c = max(0, best_sc - sc_c)
        cpls_comp.append(cpl_c)
        if cpl_c > 300:
            blunder_comp += 1

        # Creative
        engine.reset_game()
        dec_cr = engine.select_move(b, explicit_budget_ms=1200.0, mode="creative")
        m_cr = chess.Move.from_uci(dec_cr["move_uci"])
        b_cr = b.copy()
        b_cr.push(m_cr)
        sc_cr = sf.analyse(b_cr, chess.engine.Limit(depth=12))["score"].pov(b.turn).score() or 0
        cpl_cr = max(0, best_sc - sc_cr)
        cpls_creat.append(cpl_cr)
        if cpl_cr > 300:
            blunder_creat += 1

    tests["creative_mode_blunder_audit"] = {
        "pass": blunder_creat <= blunder_comp + 1,
        "blunders_competitive": blunder_comp,
        "blunders_creative": blunder_creat,
        "median_cpl_competitive": float(np.median(cpls_comp)),
        "median_cpl_creative": float(np.median(cpls_creat)),
    }

    # -------------------------------------------------------------
    # Test 4: Historical Opening Pathology Audit (3...Rg8)
    # -------------------------------------------------------------
    print("Testing 4: Historical Opening Pathology Audit (1.e4 e5 2.Nf3 Nc6 3.Bc4)...")
    # Position after 1.e4 e5 2.Nf3 Nc6 3.Bc4 (Italian game)
    b_italian = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3")
    engine.reset_game()
    engine.sync_history(
        b_italian,
        [
            chess.Move.from_uci("e2e4"),
            chess.Move.from_uci("e7e5"),
            chess.Move.from_uci("g1f3"),
            chess.Move.from_uci("b8c6"),
            chess.Move.from_uci("f1c4"),
        ],
    )
    dec_open = engine.select_move(b_italian, explicit_budget_ms=2000.0)
    prime_open_move = dec_open.get("move_uci")
    is_rg8 = prime_open_move == "h8g8"
    is_classical_mainline = prime_open_move in ["g8f6", "f8c5", "f8e7", "d7d6"]

    tests["opening_pathology_eradication"] = {
        "pass": not is_rg8 and is_classical_mainline,
        "selected_opening_move": prime_open_move,
        "is_rg8_pathology": is_rg8,
        "is_standard_sound_opening": is_classical_mainline,
    }

    sf.quit()

    all_pass = all(t["pass"] for t in tests.values())
    summary = {
        "overall_verdict": "PASS" if all_pass else "FAIL",
        "tests": tests,
    }

    with open(OUTPUT_RESULTS, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"HISTORY & CREATIVITY AUDIT VERDICT: {summary['overall_verdict']}")
    for k, v in tests.items():
        st = "PASS" if v["pass"] else "FAIL"
        print(f"  [{st}] {k}")
    print("=" * 60)


if __name__ == "__main__":
    run_history_and_creative_stress()
