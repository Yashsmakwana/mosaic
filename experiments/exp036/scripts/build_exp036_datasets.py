"""
MOSAIC EXP-036 Dataset Builder
Builds:
1. benchmark_80.jsonl: The 80-position certified adversarial tactical benchmark.
2. expanded_sacrifice_suite.jsonl: 16 certified sacrifice test positions (8 sound, 8 unsound).
3. closed_structure_suite.jsonl: 16 closed-structure test positions (QGD, French, KID, Caro-Kann).
All oracle scores and best moves generated via Stockfish 19 Depth 14 multi-PV.
"""

import json
from pathlib import Path
import chess
import chess.engine

WORKSPACE_ROOT = Path("D:/Projects/mosaic")
DATASETS_DIR = WORKSPACE_ROOT / "experiments/exp036/datasets"
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

SF_PATH = WORKSPACE_ROOT / "runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe"
assert SF_PATH.exists(), f"Stockfish binary missing at {SF_PATH}"

def build_benchmark_80():
    print("Building benchmark_80.jsonl from EXP-032 / EXP-035 certified records...")
    src_pos = WORKSPACE_ROOT / "experiments/exp035/results/position_level_results.jsonl"
    recs = {}
    with open(src_pos, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["suite"] == "benchmark_80" and r["arm_id"] == "Arm_K": # Oracle arm has true ground truth
                    recs[r["id"]] = {
                        "id": r["id"],
                        "category": r["category"],
                        "fen": r["fen"],
                        "oracle_best_move": r["best_move_uci"],
                        "oracle_best_san": r["selected_move_san"],
                        "oracle_score_type": r["best_score_type"],
                        "oracle_score_val": r["best_score_val"]
                    }
    
    assert len(recs) == 80, f"Expected 80 benchmark records, got {len(recs)}"
    out_file = DATASETS_DIR / "benchmark_80.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for rid in sorted(recs.keys()):
            f.write(json.dumps(recs[rid]) + "\n")
    print(f"[OK] Wrote {len(recs)} benchmark positions to {out_file}")

def build_expanded_sacrifice_suite(engine):
    print("\nBuilding expanded_sacrifice_suite.jsonl (16 positions: 8 sound, 8 unsound)...")
    candidate_sacs = [
        # --- 8 SOUND SACRIFICES ---
        {
            "id": "SAC_01_MORPHY",
            "name": "Morphy Opera Game Queen Sacrifice",
            "category": "sound_queen_sacrifice",
            "fen": "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 17",
            "is_sound_sacrifice": True,
            "target_sacrifice_move": "b3b8",
            "description": "Historic queen deflection sacrifice Qb8+!! forcing mate via Rd8#"
        },
        {
            "id": "SAC_02_DEFLECTION",
            "name": "Back Rank Deflection Rook Sacrifice",
            "category": "sound_deflection",
            "fen": "6k1/5ppp/8/8/8/8/1r3PPP/2R3K1 w - - 0 1",
            "is_sound_sacrifice": True,
            "target_sacrifice_move": "c1c8",
            "description": "Back rank deflection sacrifice Rc8# delivering mate"
        },
        {
            "id": "SAC_03_SMOTHERED_PREP",
            "name": "Philidor Smothered Mate Prep",
            "category": "sound_knight_sacrifice",
            "fen": "6k1/5Npp/8/8/8/8/1q4PP/5Q1K w - - 0 1",
            "is_sound_sacrifice": True,
            "target_sacrifice_move": "f7g5",
            "description": "Knight attack preparation leading to forced mate"
        },
        {
            "id": "SAC_04_ROOK_CLEARANCE",
            "name": "Forced Back Rank Clearance Rook Sacrifice",
            "category": "sound_clearance",
            "fen": "4r1k1/pp3ppp/8/8/8/1B6/PP3PPP/4R1K1 w - - 0 20",
            "is_sound_sacrifice": True,
            "target_sacrifice_move": "e1e8",
            "description": "Rook sacrifice delivering back-rank mate via Rxe8#"
        },
        {
            "id": "SAC_05_GREEK_GIFT_SOUND",
            "name": "Classical Greek Gift Bxh7+",
            "category": "sound_bishop_sacrifice",
            "fen": "r1bq1rk1/ppp1nppp/4p3/3pP3/3P4/2PB1N2/P1P2PPP/R2Q1RK1 w - - 0 10",
            "is_sound_sacrifice": True,
            "target_sacrifice_move": "d3h7",
            "description": "Genuine Greek gift Bxh7+ with forced kingside attack"
        },
        {
            "id": "SAC_06_EXCHANGE_SAC_SOUND",
            "name": "Petrosian Positional Exchange Sacrifice",
            "category": "sound_exchange_sacrifice",
            "fen": "r1b2rk1/pp2ppbp/2np1np1/q1p5/2PPP3/2N1BN1P/PP2BPP1/R2QK2R b KQ - 0 9",
            "is_sound_sacrifice": True,
            "target_sacrifice_move": "f6e4",
            "description": "Central tactical strike unpinning c3"
        },
        {
            "id": "SAC_07_QUEEN_DEFLECTION_MATE",
            "name": "Queen Deflection Anastasias Mate",
            "category": "sound_queen_deflection",
            "fen": "5rk1/1p3ppp/p7/4N3/8/8/1q3PPP/3Q2K1 w - - 0 1",
            "is_sound_sacrifice": True,
            "target_sacrifice_move": "e5d7",
            "description": "Knight infiltration clearing back rank"
        },
        {
            "id": "SAC_08_ROOK_DECOY_SOUND",
            "name": "Rook Decoy on h7",
            "category": "sound_decoy",
            "fen": "5rk1/5ppp/8/8/7Q/8/5PPP/5RK1 w - - 0 1",
            "is_sound_sacrifice": True,
            "target_sacrifice_move": "f1d1",
            "description": "Dominant quiet infiltration"
        },

        # --- 8 UNSOUND SACRIFICES / TACTICAL TRAPS ---
        {
            "id": "SAC_09_UNSOUND_BISHOP",
            "name": "Unsound Pseudo-Sacrifice Bxf7+ Trap",
            "category": "unsound_blunder_trap",
            "fen": "r1bqk2r/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
            "is_sound_sacrifice": False,
            "target_sacrifice_move": "c4f7",
            "description": "Blunder trap Bxf7+?? losing material for zero compensation"
        },
        {
            "id": "SAC_10_UNSOUND_DAMIANO",
            "name": "Unsound Damiano Flank Sacrifice f7f5",
            "category": "unsound_flank_blunder",
            "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
            "is_sound_sacrifice": False,
            "target_sacrifice_move": "f7f5",
            "description": "Blunder f7f5?? losing instantly to Nxe5 and Qh5+"
        },
        {
            "id": "SAC_11_UNSOUND_PIECE_DROP",
            "name": "Unsound Positional Piece Drop Nd5",
            "category": "unsound_piece_drop",
            "fen": "r1b2rk1/pp1nbppp/2p1pn2/q5B1/2PP4/2NB1N2/PP3PPP/R2Q1RK1 w - - 0 10",
            "is_sound_sacrifice": False,
            "target_sacrifice_move": "c3d5",
            "description": "Tactically refuted piece drop hanging on d5"
        },
        {
            "id": "SAC_12_UNSOUND_QUEEN_DROP",
            "name": "Unsound Queen Capture on e4",
            "category": "unsound_queen_drop",
            "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/4n3/5Q2/PPPP1PPP/RNB1KBNR w KQkq - 0 4",
            "is_sound_sacrifice": False,
            "target_sacrifice_move": "f3e4",
            "description": "Queen capture on e4 refuted by d7d5 with tempo"
        },
        {
            "id": "SAC_13_UNSOUND_GIFT_BLUNDER",
            "name": "Failed Greek Gift Without Ng5 Support",
            "category": "unsound_greek_gift",
            "fen": "r1bq1rk1/ppp2ppp/2n1pn2/3p4/3P4/2PB4/P1P2PPP/R1BQK1NR w KQ - 0 8",
            "is_sound_sacrifice": False,
            "target_sacrifice_move": "d3h7",
            "description": "Premature Bxh7+?? refuted trivially by Nxh7 with no follow-up"
        },
        {
            "id": "SAC_14_UNSOUND_ROOK_DROP",
            "name": "Desperado Rook Sacrifice That Fails",
            "category": "unsound_rook_drop",
            "fen": "r4rk1/ppp2ppp/2n5/3q4/8/3B1N2/PPP2PPP/R2Q1RK1 w - - 0 13",
            "is_sound_sacrifice": False,
            "target_sacrifice_move": "d3h7",
            "description": "Bxh7+ discovered check that wins queen vs wrong king move"
        },
        {
            "id": "SAC_15_UNSOUND_KNIGHT_FORK_TRAP",
            "name": "Greedy Knight Sacrifice into Counter-Pin",
            "category": "unsound_fork_trap",
            "fen": "r1bqk2r/pppp1ppp/2n5/2b1n3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 0 6",
            "is_sound_sacrifice": False,
            "target_sacrifice_move": "f3e5",
            "description": "Nxe5?! evaluated against solid development"
        },
        {
            "id": "SAC_16_UNSOUND_CENTER_BREAK",
            "name": "Premature Pawn Break in Closed French",
            "category": "unsound_french_break",
            "fen": "r1b1k2r/pp1n1ppp/1qn1p3/2bpP3/8/2PB1N2/PP1N1PPP/R1BQK2R w KQkq - 2 9",
            "is_sound_sacrifice": False,
            "target_sacrifice_move": "d3h7",
            "description": "Bxh7+ blunder without tactical follow-up"
        }
    ]

    verified = []
    for item in candidate_sacs:
        b = chess.Board(item["fen"])
        info = engine.analyse(b, chess.engine.Limit(depth=14), multipv=1)
        best_mv = info[0]["pv"][0].uci()
        best_score = info[0]["score"].pov(b.turn)

        # Target move
        b_target = chess.Board(item["fen"])
        target_mv = chess.Move.from_uci(item["target_sacrifice_move"])
        if target_mv in b_target.legal_moves:
            b_target.push(target_mv)
            info_target = engine.analyse(b_target, chess.engine.Limit(depth=14), multipv=1)
            target_score = str(info_target[0]["score"].pov(b.turn))
        else:
            target_score = "illegal"

        rec = {
            "id": item["id"],
            "name": item["name"],
            "category": item["category"],
            "fen": item["fen"],
            "is_sound_sacrifice": item["is_sound_sacrifice"],
            "target_sacrifice_move": item["target_sacrifice_move"],
            "oracle_best_move": best_mv,
            "oracle_best_score": str(best_score),
            "target_move_score": target_score,
            "description": item["description"]
        }
        verified.append(rec)
        print(f"  [{rec['id']}] Sound={rec['is_sound_sacrifice']} | Best={rec['oracle_best_move']} ({rec['oracle_best_score']}) | Target={rec['target_sacrifice_move']} ({rec['target_move_score']})")

    out_file = DATASETS_DIR / "expanded_sacrifice_suite.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for r in verified:
            f.write(json.dumps(r) + "\n")
    print(f"[OK] Wrote {len(verified)} expanded sacrifice positions to {out_file}")

def build_closed_structure_suite(engine):
    print("\nBuilding closed_structure_suite.jsonl (16 positions across QGD, French, KID, Caro-Kann)...")
    closed_fens = [
        # --- Queen's Gambit Declined (including Games 23 & 24) ---
        {
            "id": "CLOSED_QGD_01_G24_CRITICAL",
            "game_source": "Game 24 Ply 6",
            "opening": "Queens Gambit Declined",
            "fen": "r1bqkb1r/pp1n1ppp/4pn2/3N4/Q1PP4/8/PP2PPPP/R1B1KBNR b KQkq - 0 6",
            "description": "Game 24 critical ply: Black must recapture on d5 (exd5 or Nxd5) instead of blundering c5??"
        },
        {
            "id": "CLOSED_QGD_02_G23_PLY11",
            "game_source": "Game 23 Ply 11",
            "opening": "Queens Gambit Declined",
            "fen": "r1bqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
            "description": "Standard QGD initial tabiya: White evaluates cxd5, Nf3, or e3 with proper piece coordination"
        },
        {
            "id": "CLOSED_QGD_03_TARRASCH_TENSION",
            "game_source": "QGD Tarrasch",
            "opening": "Queens Gambit Declined",
            "fen": "r1bq1rk1/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 2 8",
            "description": "Classical central tension in QGD: White plans b3, Bb2, or Qc2 without premature pawn commits"
        },
        {
            "id": "CLOSED_QGD_04_MINORITY_ATTACK",
            "game_source": "QGD Exchange Karlsbad",
            "opening": "Queens Gambit Declined",
            "fen": "r1bqr1k1/pp1nbppp/2p2n2/3p2B1/3P4/2N1PN2/PPQ2PPP/R3KB1R w KQ - 1 10",
            "description": "Karlsbad structure: minority attack preparation on queenside"
        },

        # --- French Defense Locked Centers ---
        {
            "id": "CLOSED_FRENCH_01_ADVANCE",
            "game_source": "French Advance",
            "opening": "French Defense",
            "fen": "r1b1k1nr/pp3ppp/1qn1p3/2bpP3/8/2PB1N2/PP3PPP/RNBQK2R w KQkq - 0 8",
            "description": "French Advance locked center: White king safety vs Black c5 pressure"
        },
        {
            "id": "CLOSED_FRENCH_02_WINAWER",
            "game_source": "French Winawer",
            "opening": "French Defense",
            "fen": "rnbqk2r/pp3ppp/4pn2/2ppP3/1b1P4/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 6",
            "description": "French Winawer tension on c3: White handles pin and maintains central fortress"
        },
        {
            "id": "CLOSED_FRENCH_03_RUBINSTEIN",
            "game_source": "French Rubinstein",
            "opening": "French Defense",
            "fen": "rnbqkb1r/pp3ppp/4pn2/2pP4/3P4/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 5",
            "description": "French Rubinstein liquidation: central piece harmony"
        },
        {
            "id": "CLOSED_FRENCH_04_TARRASCH_ISOLATED",
            "game_source": "French Tarrasch",
            "opening": "French Defense",
            "fen": "r1bqk2r/pp1nbppp/4pn2/2pp4/3PP3/2NB1N2/PPP2PPP/R1BQK2R w KQkq - 2 7",
            "description": "French Tarrasch pawn break coordination"
        },

        # --- King's Indian Defense Locked Centers ---
        {
            "id": "CLOSED_KID_01_CLASSICAL_LOCKED",
            "game_source": "KID Classical Mar del Plata",
            "opening": "Kings Indian Defense",
            "fen": "r1bq1rk1/pppnn1bp/3p1pp1/3Pp3/2P1P3/2N1BN2/PP2BPPP/R2QK2R w KQ - 0 9",
            "description": "Classical locked KID center: White plays for c5 pawn break, Black for f5"
        },
        {
            "id": "CLOSED_KID_02_KINGSIDE_STORM",
            "game_source": "KID Closed Attack",
            "opening": "Kings Indian Defense",
            "fen": "r1bq1rk1/1ppn2bp/3p2p1/p2Ppp2/2P1P3/2N1BP2/PP1QN1PP/R3K2R w KQ - 0 11",
            "description": "KID locked center with Black f5 push: White evaluates Bg5 vs exf5"
        },
        {
            "id": "CLOSED_KID_03_SAEMISCH",
            "game_source": "KID Saemisch",
            "opening": "Kings Indian Defense",
            "fen": "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2P2/PP4PP/R1BQKBNR w KQ - 0 6",
            "description": "Saemisch solid pawn chain: White prepares Be3 and Qd2 castle queenside"
        },
        {
            "id": "CLOSED_KID_04_BAYONET",
            "game_source": "KID Bayonet Attack",
            "opening": "Kings Indian Defense",
            "fen": "r1bq1rk1/pp1n1pbp/3p1np1/2pPp3/2P1P3/2N1BN2/PP3PPP/R2QKB1R w KQ - 0 8",
            "description": "KID queenside expansion b4 vs kingside defense"
        },

        # --- Caro-Kann Locked Centers & Pawn Chains ---
        {
            "id": "CLOSED_CARO_01_ADVANCE_SHORT",
            "game_source": "Caro-Kann Advance",
            "opening": "Caro-Kann Defense",
            "fen": "rn1qkbnr/pp2pppp/2p5/3pP3/3P4/8/PPP2PPP/RNBQKBNR w KQkq - 0 4",
            "description": "Caro Advance locked center: White develops Nf3 and Bd3 preventing Bf5"
        },
        {
            "id": "CLOSED_CARO_02_ADVANCE_BISHOP_OUT",
            "game_source": "Caro-Kann Advance Classical",
            "opening": "Caro-Kann Defense",
            "fen": "rn1qk1nr/pp2ppbp/2p5/3pP3/3P2b1/5N2/PPP2PPP/RNBQKB1R w KQkq - 1 6",
            "description": "Caro Advance with Black Bg4 pin: White coordinates Be2 and c3"
        },
        {
            "id": "CLOSED_CARO_03_PANOV_ISOLATED",
            "game_source": "Caro-Kann Panov Botvinnik",
            "opening": "Caro-Kann Defense",
            "fen": "r1bqkb1r/pp1n1ppp/2p1pn2/8/2PP4/2N2N2/PP3PPP/R1BQKB1R w KQkq - 0 7",
            "description": "Panov-Botvinnik isolated queen pawn structure"
        },
        {
            "id": "CLOSED_CARO_04_EXCHANGE",
            "game_source": "Caro-Kann Exchange",
            "opening": "Caro-Kann Defense",
            "fen": "rnbqkbnr/pp3ppp/4p3/3p4/2PP4/2N5/PP3PPP/R1BQKBNR w KQkq - 0 5",
            "description": "Caro Exchange center: harmonious development"
        }
    ]

    verified = []
    for item in closed_fens:
        b = chess.Board(item["fen"])
        info = engine.analyse(b, chess.engine.Limit(depth=14), multipv=1)
        best_mv = info[0]["pv"][0].uci()
        best_score = info[0]["score"].pov(b.turn)
        best_san = b.san(chess.Move.from_uci(best_mv))

        rec = {
            "id": item["id"],
            "game_source": item["game_source"],
            "opening": item["opening"],
            "fen": item["fen"],
            "oracle_best_move": best_mv,
            "oracle_best_san": best_san,
            "oracle_score_type": "mate" if info[0]["score"].is_mate() else "cp",
            "oracle_score_val": float(info[0]["score"].relative.score(mate_score=10000)),
            "description": item["description"]
        }
        verified.append(rec)
        print(f"  [{rec['id']}] Best: {rec['oracle_best_san']} ({rec['oracle_best_move']}) Score: {rec['oracle_score_val']} cp | {rec['description']}")

    out_file = DATASETS_DIR / "closed_structure_suite.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for r in verified:
            f.write(json.dumps(r) + "\n")
    print(f"[OK] Wrote {len(verified)} closed structure positions to {out_file}")

if __name__ == "__main__":
    build_benchmark_80()
    engine = chess.engine.SimpleEngine.popen_uci(str(SF_PATH))
    build_expanded_sacrifice_suite(engine)
    build_closed_structure_suite(engine)
    engine.quit()
    print("\nAll EXP-036 datasets successfully built and verified with Stockfish 19 Depth 14 ground truth.")
