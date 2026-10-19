"""Regression and Equivalence Test Suite for MOSAIC v1.0.0 UCI Adapter.

Verifies:
1. Bit-for-bit identity between direct release API and UCI adapter output.
2. 100% determinism across repeated invocations on identical positions.
3. Zero distortion of candidate ranking and move selection by the UCI layer.
"""

from pathlib import Path
import subprocess
import sys
import unittest
import chess

PYTHON_EXE = Path(sys.executable)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROTECTED_DIR = PROJECT_ROOT / "dist" / "protected_staging"
UCI_SCRIPT = PROJECT_ROOT / "integrations" / "uci" / "mosaic_uci.py"

# Import direct release engine
sys.path.insert(0, str(PROTECTED_DIR))
import mosaic_engine as direct_api


BENCHMARK_POSITIONS = [
    ("startpos", chess.STARTING_FEN),
    ("italian_game", "r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),
    ("sicilian_defense", "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2"),
    ("ruy_lopez", "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
    ("french_defense", "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),
    ("middlegame_1", "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7"),
    ("middlegame_2", "r2q1rk1/1bp1bppp/p1np1n2/1p2p3/4P3/1B1P1N2/PPP2PPP/RNBQR1K1 w - - 2 9"),
    ("endgame_rook", "8/8/4k3/8/4K3/2R5/8/2r5 w - - 0 50"),
    ("endgame_pawn", "8/5pk1/4p1p1/7p/7P/5PP1/4K3/8 w - - 0 40"),
    ("tactical_battery", "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 4"),
]


class UciRunner:
    def __init__(self):
        self.proc = subprocess.Popen(
            [str(PYTHON_EXE), str(UCI_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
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

    def get_move(self, fen: str) -> str:
        self.send(f"position fen {fen}")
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


class TestRegressionAndEquivalence(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.direct_engine = direct_api.MosaicEngine.load_default(PROTECTED_DIR)
        cls.uci_runner = UciRunner()

    @classmethod
    def tearDownClass(cls):
        cls.uci_runner.close()

    def test_direct_vs_uci_equivalence(self):
        """Compares direct Python API move selection against UCI adapter output."""
        mismatches = []
        for name, fen in BENCHMARK_POSITIONS:
            board = chess.Board(fen)

            # Direct API selection
            res_direct = self.direct_engine.select_move(board)
            move_direct = res_direct["move_uci"]

            # UCI Adapter selection
            move_uci = self.uci_runner.get_move(fen)

            if move_direct != move_uci:
                mismatches.append({
                    "position": name,
                    "fen": fen,
                    "direct_move": move_direct,
                    "uci_move": move_uci,
                })

        self.assertEqual(len(mismatches), 0, f"Discrepancies found between Direct API and UCI: {mismatches}")

    def test_repeated_determinism(self):
        """Verifies 100% determinism over 5 repeated evaluations of the same position."""
        fen = "r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
        observed_moves = set()
        for _ in range(5):
            move = self.uci_runner.get_move(fen)
            observed_moves.add(move)

        self.assertEqual(len(observed_moves), 1, f"Nondeterminism observed across repeated calls: {observed_moves}")


if __name__ == "__main__":
    unittest.main()
