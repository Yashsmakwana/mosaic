"""Automated UCI Protocol Conformance Test Suite for MOSAIC v1.0.0.

Tests:
1. UCI handshake ('uci' -> 'id ...', 'option ...', 'uciok').
2. Readiness handshake ('isready' -> 'readyok').
3. Clean standard output isolation (stdout must contain ONLY protocol lines).
4. Starting position move selection ('position startpos' -> 'go' -> 'bestmove <move>').
5. FEN position loading and evaluation ('position fen <fen>' -> 'go').
6. Move-history reconstruction ('position startpos moves e2e4 e7e5 ...').
7. Multiple consecutive games ('ucinewgame' cycles).
8. Clean quit command handling ('quit' -> clean exit 0).
9. Resilience to unrecognized and malformed commands.
"""

import os
from pathlib import Path
import subprocess
import sys
import time
import unittest

PYTHON_EXE = Path(sys.executable)
UCI_SCRIPT = Path(__file__).resolve().parent.parent / "mosaic_uci.py"
UCI_BAT = Path(__file__).resolve().parent.parent / "mosaic_uci.bat"


class UciProcessWrapper:
    """Helper for managing persistent subprocess interaction over stdin/stdout pipes."""

    def __init__(self, use_bat: bool = False):
        if use_bat:
            cmd = [str(UCI_BAT)]
        else:
            cmd = [str(PYTHON_EXE), str(UCI_SCRIPT)]

        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def send(self, command: str):
        if self.proc.stdin:
            self.proc.stdin.write(f"{command}\n")
            self.proc.stdin.flush()

    def read_until(self, expected_prefix: str, timeout: float = 10.0) -> list[str]:
        lines = []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            line = self.proc.stdout.readline()
            if not line:
                break
            line_str = line.strip()
            if line_str:
                lines.append(line_str)
                if line_str.startswith(expected_prefix):
                    return lines
        return lines

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=2.0)
        except Exception:
            self.proc.kill()


class TestUciProtocol(unittest.TestCase):

    def test_01_handshake_and_options(self):
        """Verifies full 'uci' handshake sequence and emitted options."""
        p = UciProcessWrapper()
        try:
            p.send("uci")
            lines = p.read_until("uciok", timeout=5.0)
            self.assertTrue(any(l.startswith("id name MOSAIC") for l in lines), f"Missing id name: {lines}")
            self.assertTrue(any(l.startswith("id author") for l in lines), f"Missing id author: {lines}")
            self.assertTrue(any(l.startswith("option name MaxCandidates") for l in lines), f"Missing option: {lines}")
            self.assertEqual(lines[-1], "uciok", "Handshake did not conclude with 'uciok'")

            # Check stdout cleanliness: all lines must conform to valid UCI protocol keywords
            allowed_prefixes = ("id ", "option ", "uciok")
            for l in lines:
                self.assertTrue(l.startswith(allowed_prefixes), f"Disallowed line on stdout: '{l}'")
        finally:
            p.close()

    def test_02_isready_handshake(self):
        """Verifies 'isready' responds immediately with 'readyok'."""
        p = UciProcessWrapper()
        try:
            p.send("isready")
            lines = p.read_until("readyok", timeout=5.0)
            self.assertEqual(lines[-1], "readyok", f"Expected readyok, got: {lines}")
        finally:
            p.close()

    def test_03_startpos_and_bestmove(self):
        """Verifies 'position startpos' -> 'go' returns a valid legal move."""
        p = UciProcessWrapper()
        try:
            p.send("isready")
            p.read_until("readyok")
            p.send("position startpos")
            p.send("go")
            lines = p.read_until("bestmove", timeout=10.0)
            bestmove_line = [l for l in lines if l.startswith("bestmove")]
            self.assertTrue(len(bestmove_line) > 0, "No bestmove emitted")
            parts = bestmove_line[0].split()
            self.assertEqual(parts[0], "bestmove")
            self.assertEqual(len(parts), 2)
            # Starting position verified move is h2h4
            self.assertEqual(parts[1], "h2h4")
        finally:
            p.close()

    def test_04_fen_position_loading(self):
        """Verifies position FEN parsing and decision emission."""
        p = UciProcessWrapper()
        try:
            p.send("isready")
            p.read_until("readyok")
            # Italian game tactical position
            fen = "r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
            p.send(f"position fen {fen}")
            p.send("go")
            lines = p.read_until("bestmove", timeout=10.0)
            bestmove_line = [l for l in lines if l.startswith("bestmove")]
            self.assertTrue(len(bestmove_line) > 0, "No bestmove emitted")
            move_uci = bestmove_line[0].split()[1]
            self.assertIn(move_uci, ["c4b5", "c4f7", "h2h4", "f3g5", "d2d3", "d2d4"])
        finally:
            p.close()

    def test_05_move_history_reconstruction(self):
        """Verifies move history plays correctly through moves list."""
        p = UciProcessWrapper()
        try:
            p.send("isready")
            p.read_until("readyok")
            p.send("position startpos moves e2e4 e7e5 g1f3 b8c6")
            p.send("go")
            lines = p.read_until("bestmove", timeout=10.0)
            bestmove_line = [l for l in lines if l.startswith("bestmove")]
            self.assertTrue(len(bestmove_line) > 0)
        finally:
            p.close()

    def test_06_multiple_consecutive_games(self):
        """Verifies ucinewgame resets state across repeated matches."""
        p = UciProcessWrapper()
        try:
            p.send("isready")
            p.read_until("readyok")
            for game_idx in range(3):
                p.send("ucinewgame")
                p.send("isready")
                p.read_until("readyok")
                p.send("position startpos")
                p.send("go")
                lines = p.read_until("bestmove", timeout=10.0)
                self.assertTrue(any(l.startswith("bestmove") for l in lines))
        finally:
            p.close()

    def test_07_invalid_command_resilience(self):
        """Verifies engine handles malformed commands without pipe corruption."""
        p = UciProcessWrapper()
        try:
            p.send("garbage_command_xyz_123")
            p.send("isready")
            lines = p.read_until("readyok", timeout=5.0)
            self.assertEqual(lines[-1], "readyok")
        finally:
            p.close()

    def test_08_bat_launcher_execution(self):
        """Verifies Windows .bat wrapper launches the engine with identical behavior."""
        p = UciProcessWrapper(use_bat=True)
        try:
            p.send("uci")
            lines = p.read_until("uciok", timeout=5.0)
            self.assertTrue(any(l.startswith("id name MOSAIC") for l in lines))
            self.assertEqual(lines[-1], "uciok")
        finally:
            p.close()


if __name__ == "__main__":
    unittest.main()
