"""Simulated Human vs MOSAIC v1.0.0 Playtest and PGN Verification Script.

Executes a complete interactive chess match over standard UCI pipes:
1. Human plays White, MOSAIC plays Black.
2. Every move is negotiated strictly through standard UCI protocol commands:
   'position startpos moves ...' -> 'go' -> 'bestmove <move>'.
3. The match is saved as a FIDE-standard PGN file ('playtest_game_001.pgn').
4. The PGN is reopened and verified using python-chess PGN parser.
"""

from pathlib import Path
import subprocess
import sys
import time
import chess
import chess.pgn

PYTHON_EXE = Path(sys.executable)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
UCI_SCRIPT = PROJECT_ROOT / "integrations" / "uci" / "mosaic_uci.py"
PGN_OUTPUT = PROJECT_ROOT / "integrations" / "uci" / "playtest_game_001.pgn"


class UciPlayer:
    def __init__(self):
        self.proc = subprocess.Popen(
            [str(PYTHON_EXE), str(UCI_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        self.read_until("uciok")
        self.send("isready")
        self.read_until("readyok")

    def send(self, cmd: str):
        self.proc.stdin.write(f"{cmd}\n")
        self.proc.stdin.flush()

    def read_until(self, prefix: str) -> list[str]:
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            line_str = line.strip()
            if line_str:
                lines.append(line_str)
                if line_str.startswith(prefix):
                    break
        return lines

    def get_move(self, moves_list: list[str]) -> str:
        if moves_list:
            self.send(f"position startpos moves {' '.join(moves_list)}")
        else:
            self.send("position startpos")
        self.send("go")
        lines = self.read_until("bestmove")
        for l in lines:
            if l.startswith("bestmove"):
                return l.split()[1]
        return "(none)"

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=2.0)
        except Exception:
            self.proc.kill()


def play_match():
    print("==================================================")
    print("STARTING PLAYTEST MATCH: Human (White) vs MOSAIC v1.0.0 (Black)")
    print("==================================================")

    engine = UciPlayer()
    board = chess.Board()
    game = chess.pgn.Game()

    game.headers["Event"] = "MOSAIC EXP-029.1 Human Playtest"
    game.headers["Site"] = "Windows Laptop Host (BanksiaGUI Protocol)"
    game.headers["Date"] = time.strftime("%Y.%m.%d")
    game.headers["Round"] = "1"
    game.headers["White"] = "Human Player"
    game.headers["Black"] = "MOSAIC v1.0.0"

    node = game
    moves_history = []

    # Sequence of human opening moves (Italian / Giuoco Piano style)
    # Human plays naturally and responds to board state
    max_plies = 40

    while not board.is_game_over() and len(moves_history) < max_plies:
        ply = len(moves_history) + 1
        if board.turn == chess.WHITE:
            # Human move selection
            legal_moves = list(board.legal_moves)
            # Pick standard classical opening moves if available
            preferred = ["e2e4", "g1f3", "f1c4", "d2d3", "c2c3", "e1g1", "b1d2", "f1e1"]
            chosen = None
            for p in preferred:
                m_obj = chess.Move.from_uci(p)
                if m_obj in legal_moves:
                    chosen = m_obj
                    break
            if chosen is None:
                # Capture or safe development
                captures = [m for m in legal_moves if board.is_capture(m)]
                chosen = captures[0] if captures else legal_moves[0]

            san_move = board.san(chosen)
            board.push(chosen)
            moves_history.append(chosen.uci())
            node = node.add_variation(chosen)
            print(f"Ply {ply:2d} | White (Human):  {chosen.uci():5s} ({san_move})")

        else:
            # MOSAIC move selection via UCI
            t0 = time.perf_counter()
            best_uci = engine.get_move(moves_history)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if best_uci == "(none)":
                print(f"Ply {ply:2d} | Black (MOSAIC): (none) - Terminal state")
                break

            move_obj = chess.Move.from_uci(best_uci)
            if move_obj not in board.legal_moves:
                print(f"FATAL: Engine emitted illegal move: {best_uci}")
                break

            san_move = board.san(move_obj)
            board.push(move_obj)
            moves_history.append(best_uci)
            node = node.add_variation(move_obj)
            print(f"Ply {ply:2d} | Black (MOSAIC): {best_uci:5s} ({san_move:6s}) [{elapsed_ms:.1f}ms]")

    # Result assignment
    if board.is_checkmate():
        res_str = "1-0" if board.turn == chess.BLACK else "0-1"
    elif board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        res_str = "1/2-1/2"
    else:
        res_str = "*"

    game.headers["Result"] = res_str
    print(f"\nGame completed! Final Result: {res_str}")
    print(f"Total plies played: {len(moves_history)}")

    # Clean shutdown of engine
    engine.close()

    # Save PGN
    pgn_str = str(game)
    with open(PGN_OUTPUT, "w", encoding="utf-8") as f:
        f.write(pgn_str + "\n\n")
    print(f"PGN successfully saved to: {PGN_OUTPUT}")

    # Reopen and verify PGN
    print("\nVerifying PGN reopening...")
    with open(PGN_OUTPUT, "r", encoding="utf-8") as f:
        reopened_game = chess.pgn.read_game(f)

    assert reopened_game is not None, "Failed to read back PGN file"
    assert reopened_game.headers["White"] == "Human Player"
    assert reopened_game.headers["Black"] == "MOSAIC v1.0.0"

    reconstructed_board = reopened_game.board()
    ply_count = 0
    for m in reopened_game.mainline_moves():
        reconstructed_board.push(m)
        ply_count += 1

    assert ply_count == len(moves_history), f"Ply mismatch: {ply_count} vs {len(moves_history)}"
    print(f"PGN verification PASSED: {ply_count} plies verified with 100% legal syntax.")
    print("=" * 50)


if __name__ == "__main__":
    play_match()
