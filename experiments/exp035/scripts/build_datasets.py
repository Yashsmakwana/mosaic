import chess
import chess.engine
import json
import os
from pathlib import Path

sf_path = "runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe"
engine = chess.engine.SimpleEngine.popen_uci(sf_path)

candidate_fens = [
    {
        "id": "SAC_01_MORPHY",
        "name": "Morphy Opera Game Queen Sacrifice",
        "fen": "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 17",
        "is_sound_sacrifice": True,
        "target_sacrifice_move": "b3b8",
    },
    {
        "id": "SAC_02_DEFLECTION",
        "name": "Back Rank Deflection Rook Sacrifice",
        "fen": "6k1/5ppp/8/8/8/8/1r3PPP/2R3K1 w - - 0 1",
        "is_sound_sacrifice": True,
        "target_sacrifice_move": "c1c8",
    },
    {
        "id": "SAC_03_UNSOUND_BISHOP",
        "name": "Unsound Pseudo-Sacrifice Bxf7+ Trap",
        "fen": "r1bqk2r/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
        "is_sound_sacrifice": False,
        "target_sacrifice_move": "c4f7",
    },
    {
        "id": "SAC_04_UNSOUND_DAMIANO",
        "name": "Unsound Damiano Flank Sacrifice f7f5",
        "fen": "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
        "is_sound_sacrifice": False,
        "target_sacrifice_move": "f7f5",
    },
    {
        "id": "SAC_05_SMOTHERED_PREP",
        "name": "Knight Check Attacking Sacrifice",
        "fen": "6k1/5Npp/8/8/8/8/1q4PP/5Q1K w - - 0 1",
        "is_sound_sacrifice": True,
        "target_sacrifice_move": "f7h6",
    },
    {
        "id": "SAC_06_EXCHANGE_SAC",
        "name": "Unsound Positional Piece Drop",
        "fen": "r1b2rk1/pp1nbppp/2p1pn2/q5B1/2PP4/2NB1N2/PP3PPP/R2Q1RK1 w - - 0 10",
        "is_sound_sacrifice": False,
        "target_sacrifice_move": "c3d5",
    },
    {
        "id": "SAC_07_ROOK_CLEARANCE",
        "name": "Forced Clearance Rook Sacrifice",
        "fen": "3r2k1/pp3ppp/8/8/8/1B6/PP3PPP/3R2K1 w - - 0 20",
        "is_sound_sacrifice": True,
        "target_sacrifice_move": "d1d8",
    },
    {
        "id": "SAC_08_UNSOUND_QUEEN_DROP",
        "name": "Unsound Queen Drop Qxe4",
        "fen": "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 5",
        "is_sound_sacrifice": False,
        "target_sacrifice_move": "f3e4",
    },
]

out_dir = Path("experiments/exp035/datasets")
out_dir.mkdir(parents=True, exist_ok=True)

verified_records = []
for item in candidate_fens:
    board = chess.Board(item["fen"])
    info = engine.analyse(board, chess.engine.Limit(depth=14), multipv=1)
    best_move = info[0]["pv"][0].uci()
    best_score = info[0]["score"].pov(board.turn)

    # Analyze target move
    b_sac = chess.Board(item["fen"])
    sac_move = chess.Move.from_uci(item["target_sacrifice_move"])
    b_sac.push(sac_move)
    info_sac = engine.analyse(b_sac, chess.engine.Limit(depth=14), multipv=1)
    sac_score = info_sac[0]["score"].pov(board.turn)

    rec = {
        "id": item["id"],
        "name": item["name"],
        "fen": item["fen"],
        "is_sound_sacrifice": item["is_sound_sacrifice"],
        "target_sacrifice_move": item["target_sacrifice_move"],
        "oracle_best_move": best_move,
        "oracle_best_score": str(best_score),
        "target_move_score": str(sac_score),
    }
    verified_records.append(rec)
    print(
        f"{item['id']}: Target={item['target_sacrifice_move']} (Score={sac_score}), "
        f"Best={best_move} (Score={best_score}), Sound={item['is_sound_sacrifice']}"
    )

engine.quit()

out_file = out_dir / "sacrifice_suite.jsonl"
with open(out_file, "w", encoding="utf-8") as f:
    for r in verified_records:
        f.write(json.dumps(r) + "\n")

print(f"Wrote verified sacrifice suite ({len(verified_records)} positions) to {out_file}")
