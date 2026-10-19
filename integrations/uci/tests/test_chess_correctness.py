"""Chess Legality and Rule Conformance Test Suite for MOSAIC v1.0.0 UCI Adapter.

Verifies that the engine conforms to all FIDE chess rules via UCI protocol:
1. Opening positions.
2. Middlegames.
3. Endgames.
4. Castling legality (both kingside and queenside).
5. En passant capture opportunities.
6. Pawn promotion positions.
7. King under check (strict evasion legality).
8. Forced-mate tactical opportunities.
9. Terminal checkmate position (bestmove none).
10. Terminal stalemate position (bestmove none).
"""

from pathlib import Path
import subprocess
import sys
import unittest
import chess

PYTHON_EXE = Path(sys.executable)
UCI_SCRIPT = Path(__file__).resolve().parent.parent / "mosaic_uci.py"


class UciClient:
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

    def get_move_for_fen(self, fen: str) -> str:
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


class TestChessCorrectness(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = UciClient()

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def _verify_legality(self, fen: str):
        board = chess.Board(fen)
        move_str = self.client.get_move_for_fen(fen)
        if board.is_game_over() or not list(board.legal_moves):
            self.assertEqual(move_str, "(none)", f"Expected '(none)' in terminal position, got '{move_str}'")
        else:
            self.assertNotEqual(move_str, "(none)", f"Engine returned '(none)' when legal moves exist in FEN: {fen}")
            move_obj = chess.Move.from_uci(move_str)
            self.assertIn(
                move_obj,
                board.legal_moves,
                f"Engine emitted ILLEGAL move '{move_str}' in position: {fen}",
            )

    def test_01_openings(self):
        """Tests standard opening setups."""
        positions = [
            chess.STARTING_FEN,
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",  # 1. e4 e5
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",  # 1. e4 c5 (Sicilian)
            "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",  # 1. e4 e6 (French)
        ]
        for fen in positions:
            self._verify_legality(fen)

    def test_02_middlegames(self):
        """Tests dynamic middlegame positions."""
        positions = [
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
            "r2q1rk1/1bp1bppp/p1np1n2/1p2p3/4P3/1B1P1N2/PPP2PPP/RNBQR1K1 w - - 2 9",
            "r1b2rk1/pp1nqppp/2p1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R2Q1RK1 w - - 0 9",
        ]
        for fen in positions:
            self._verify_legality(fen)

    def test_03_endgames(self):
        """Tests technical endgame positions."""
        positions = [
            "8/5pk1/4p1p1/7p/7P/5PP1/4K3/8 w - - 0 40",  # King and pawn
            "8/8/4k3/8/4K3/2R5/8/2r5 w - - 0 50",      # Rook endgame
            "8/8/1k6/8/8/5K2/8/7R w - - 0 60",        # Simplified
        ]
        for fen in positions:
            self._verify_legality(fen)

    def test_04_castling(self):
        """Tests positions where castling is available."""
        # White can castle kingside or queenside
        fen = "r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 4 8"
        self._verify_legality(fen)

    def test_05_en_passant(self):
        """Tests en passant opportunities."""
        # Black just played ...d7-d5, white pawn on e5 can capture exd6 e.p.
        fen = "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"
        self._verify_legality(fen)

    def test_06_pawn_promotion(self):
        """Tests pawn promotion positions."""
        # White pawn on a7 ready to promote to a8
        fen = "8/P7/8/8/8/8/k7/7K w - - 0 1"
        self._verify_legality(fen)

    def test_07_check_evasion(self):
        """Tests positions where king is under check."""
        # White king is in check by black rook on e8
        fen = "4r1k1/5ppp/8/8/8/8/4KPPP/8 w - - 1 30"
        board = chess.Board(fen)
        self.assertTrue(board.is_check())
        self._verify_legality(fen)

    def test_08_forced_mate_opportunity(self):
        """Tests tactical positions with mate threats."""
        # White has Queen and Bishop battery against f7
        fen = "r1bqkb1r/pppp1ppp/2n5/4p3/2B1n3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 4"
        self._verify_legality(fen)

    def test_09_terminal_checkmate(self):
        """Verifies engine emits 'bestmove (none)' on checkmate."""
        # Scholar's mate checkmate position: black has 0 legal moves and is in check
        fen = "r1bqkb1r/pppp1Qpp/2n5/4p3/2B1n3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
        board = chess.Board(fen)
        self.assertTrue(board.is_checkmate())
        move_str = self.client.get_move_for_fen(fen)
        self.assertEqual(move_str, "(none)")

    def test_10_terminal_stalemate(self):
        """Verifies engine emits 'bestmove (none)' on stalemate."""
        # Black king trapped in corner with no legal moves, not in check
        fen = "k7/8/1Q6/8/8/8/8/7K b - - 0 1"
        board = chess.Board(fen)
        self.assertTrue(board.is_stalemate())
        move_str = self.client.get_move_for_fen(fen)
        self.assertEqual(move_str, "(none)")


if __name__ == "__main__":
    unittest.main()
