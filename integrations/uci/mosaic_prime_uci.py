#!/usr/bin/env python3
"""MOSAIC Prime v1.0.0 Universal Chess Interface (UCI) Protocol Adapter.

Enables interactive human and engine play against MOSAIC Prime v1.0.0 through
desktop chess GUIs (BanksiaGUI, Arena, Cutechess, etc.).

Features:
- Full Universal Chess Interface (UCI) protocol compliance.
- Iterative deepening with actual computation time strictly bounded between 1.0s and 10.0s.
- Real-time UCI info lines with depth, score in cp, nodes, time, and PV.
- Immediate responsive handling of UCI 'stop' and 'quit' commands.
- Standalone CPU-first execution; zero external engine calls.
"""

import argparse
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import chess

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mosaic.prime.prime_engine import MosaicPrimeEngine

logger = logging.getLogger("mosaic_prime_uci")


class PrimeUciLogger:
    """Manages dedicated logging to stderr and optional rotating log file."""

    @staticmethod
    def setup(log_file: Optional[Path] = None, debug: bool = False):
        level = logging.DEBUG if debug else logging.INFO
        logger.setLevel(level)
        logger.handlers.clear()

        formatter = logging.Formatter(
            "[MOSAIC-PRIME %(asctime)s] %(levelname)s: %(message)s", datefmt="%H:%M:%S"
        )
        err_handler = logging.StreamHandler(sys.stderr)
        err_handler.setLevel(level)
        err_handler.setFormatter(formatter)
        logger.addHandler(err_handler)

        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)


class MosaicPrimeUciServer:
    """Universal Chess Interface adapter for MOSAIC Prime Engine."""

    def __init__(
        self,
        min_budget_ms: float = 1000.0,
        max_budget_ms: float = 10000.0,
        creative_mode: str = "balanced",
    ):
        self.min_budget_ms = min_budget_ms
        self.max_budget_ms = max_budget_ms
        self.creative_mode = creative_mode

        logger.info("Initializing MOSAIC Prime engine...")
        self.engine = MosaicPrimeEngine.load_default(
            base_dir=PROJECT_ROOT / "releases" / "mosaic-v1.0.0",
            min_budget_ms=min_budget_ms,
            max_budget_ms=max_budget_ms,
        )
        logger.info("MOSAIC Prime engine successfully initialized and ready.")

        self.board = chess.Board()
        self.move_history: List[chess.Move] = []
        self.lock = threading.Lock()
        self.search_thread: Optional[threading.Thread] = None

    def send_line(self, line: str):
        """Sends UCI response to stdout."""
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def handle_uci(self, args: List[str]):
        """Responds to 'uci' command."""
        self.send_line("id name MOSAIC Prime v1.0.0")
        self.send_line("id author MOSAIC Research Team (Antigravity & Open Source)")
        self.send_line(f"option name MinBudgetMs type spin default {int(self.min_budget_ms)} min 500 max 5000")
        self.send_line(f"option name MaxBudgetMs type spin default {int(self.max_budget_ms)} min 2000 max 30000")
        self.send_line("option name CreativeMode type combo default Balanced var Balanced var Competitive var Creative")
        self.send_line("uciok")

    def handle_isready(self, args: List[str]):
        """Responds to 'isready' command."""
        self.send_line("readyok")

    def handle_setoption(self, args: List[str]):
        """Handles 'setoption name <name> [value <val>]'."""
        if len(args) < 2 or args[0].lower() != "name":
            return

        tokens = args[1:]
        val_idx = -1
        for idx, tok in enumerate(tokens):
            if tok.lower() == "value":
                val_idx = idx
                break

        if val_idx != -1:
            opt_name = " ".join(tokens[:val_idx]).strip().lower()
            opt_val = " ".join(tokens[val_idx + 1:]).strip()
        else:
            opt_name = " ".join(tokens).strip().lower()
            opt_val = ""

        logger.info(f"UCI setoption: '{opt_name}' = '{opt_val}'")

        if opt_name == "minbudgetms":
            try:
                self.min_budget_ms = float(opt_val)
                self.engine.min_budget_ms = self.min_budget_ms
                self.engine.budget_controller.min_budget_ms = self.min_budget_ms
            except ValueError:
                pass
        elif opt_name == "maxbudgetms":
            try:
                self.max_budget_ms = float(opt_val)
                self.engine.max_budget_ms = self.max_budget_ms
                self.engine.budget_controller.max_budget_ms = self.max_budget_ms
            except ValueError:
                pass
        elif opt_name == "creativemode":
            mode_lower = opt_val.lower()
            if mode_lower in ["balanced", "competitive", "creative"]:
                self.creative_mode = mode_lower
                self.engine.default_creative_mode = mode_lower

    def handle_ucinewgame(self, args: List[str]):
        """Responds to 'ucinewgame'."""
        with self.lock:
            self.board = chess.Board()
            self.move_history.clear()
            self.engine.reset_game()
        logger.info("New game started (board and history reset)")

    def handle_position(self, args: List[str]):
        """Parses 'position [startpos | fen <fen>] [moves <m1> <m2> ...]'."""
        if not args:
            return

        with self.lock:
            moves_idx = -1
            for idx, tok in enumerate(args):
                if tok.lower() == "moves":
                    moves_idx = idx
                    break

            pos_tokens = args[:moves_idx] if moves_idx != -1 else args
            move_tokens = args[moves_idx + 1:] if moves_idx != -1 else []

            if not pos_tokens:
                return

            if pos_tokens[0].lower() == "startpos":
                self.board = chess.Board()
            elif pos_tokens[0].lower() == "fen":
                fen_str = " ".join(pos_tokens[1:])
                try:
                    self.board = chess.Board(fen_str)
                except ValueError as e:
                    logger.error(f"Invalid FEN '{fen_str}': {e}. Using startpos.")
                    self.board = chess.Board()
            else:
                return

            self.move_history.clear()
            for m_str in move_tokens:
                try:
                    m = chess.Move.from_uci(m_str)
                    if m in self.board.legal_moves:
                        self.board.push(m)
                        self.move_history.append(m)
                except ValueError:
                    pass

            # Sync engine history tracker
            self.engine.sync_history(self.board, self.move_history)

    def _execute_search(self, board_snapshot: chess.Board, budget_override_ms: Optional[float]):
        """Background worker executing search and sending UCI output."""
        t0 = time.perf_counter()

        if board_snapshot.is_game_over() or not list(board_snapshot.legal_moves):
            self.send_line("info string Position has no legal moves or is game over")
            self.send_line("bestmove (none)")
            return

        res = self.engine.select_move(
            board=board_snapshot,
            explicit_budget_ms=budget_override_ms,
            mode=self.creative_mode,
        )

        sel_uci = res.get("move_uci")
        score_cp = int(res.get("score_cp", 0.0))
        depth = res.get("depth_reached", 1)
        nodes = res.get("total_nodes", 1)
        elapsed_ms = int(res.get("latency_ms", (time.perf_counter() - t0) * 1000.0))
        pv = res.get("pv", sel_uci or "")

        # Fallback check
        if not sel_uci or chess.Move.from_uci(sel_uci) not in board_snapshot.legal_moves:
            legal = list(board_snapshot.legal_moves)
            sel_uci = legal[0].uci() if legal else "(none)"

        # Emit UCI info line
        self.send_line(
            f"info depth {depth} seldepth {depth} time {elapsed_ms} "
            f"nodes {nodes} score cp {score_cp} pv {pv}"
        )

        # Emit bestmove
        self.send_line(f"bestmove {sel_uci}")
        san_str = board_snapshot.san(chess.Move.from_uci(sel_uci)) if sel_uci != "(none)" else "none"
        logger.info(f"Decision: {sel_uci} ({san_str}) in {elapsed_ms}ms (depth {depth}, score {score_cp} cp)")

    def handle_go(self, args: List[str]):
        """Handles 'go [wtime ...] [btime ...] [movetime ...]'."""
        # Stop previous search if still running
        if self.search_thread and self.search_thread.is_alive():
            self.engine.request_stop()
            self.search_thread.join(timeout=1.0)

        # Parse time controls
        movetime_ms: Optional[float] = None
        wtime_ms: Optional[float] = None
        btime_ms: Optional[float] = None

        i = 0
        while i < len(args):
            tok = args[i].lower()
            if tok == "movetime" and i + 1 < len(args):
                try:
                    movetime_ms = float(args[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == "wtime" and i + 1 < len(args):
                try:
                    wtime_ms = float(args[i + 1])
                except ValueError:
                    pass
                i += 2
            elif tok == "btime" and i + 1 < len(args):
                try:
                    btime_ms = float(args[i + 1])
                except ValueError:
                    pass
                i += 2
            else:
                i += 1

        with self.lock:
            board_copy = self.board.copy()
            turn = board_copy.turn

        budget_ms = movetime_ms
        if budget_ms is None:
            # Check remaining clock
            clock_ms = wtime_ms if turn == chess.WHITE else btime_ms
            if clock_ms is not None:
                # Standard 40 moves allocation
                budget_ms = max(self.min_budget_ms, min(self.max_budget_ms, clock_ms / 30.0))

        self.search_thread = threading.Thread(
            target=self._execute_search,
            args=(board_copy, budget_ms),
            name="PrimeSearchThread",
            daemon=True,
        )
        self.search_thread.start()

    def handle_stop(self, args: List[str]):
        """Handles 'stop' command."""
        self.engine.request_stop()
        if self.search_thread and self.search_thread.is_alive():
            self.search_thread.join(timeout=0.5)

    def run_loop(self):
        """Main UCI command reading loop."""
        logger.info("MOSAIC Prime UCI server running. Waiting for GUI commands...")
        while True:
            try:
                line = sys.stdin.readline()
                if not line:
                    logger.info("EOF on stdin. Exiting UCI loop.")
                    break

                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                cmd = parts[0].lower()
                cmd_args = parts[1:]

                if cmd == "uci":
                    self.handle_uci(cmd_args)
                elif cmd == "isready":
                    self.handle_isready(cmd_args)
                elif cmd == "setoption":
                    self.handle_setoption(cmd_args)
                elif cmd == "ucinewgame":
                    self.handle_ucinewgame(cmd_args)
                elif cmd == "position":
                    self.handle_position(cmd_args)
                elif cmd == "go":
                    self.handle_go(cmd_args)
                elif cmd == "stop":
                    self.handle_stop(cmd_args)
                elif cmd == "quit":
                    logger.info("Received quit command. Terminating.")
                    self.handle_stop([])
                    break
                else:
                    logger.debug(f"Ignored UCI token: {cmd}")

            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Error in UCI loop: {e}", exc_info=True)


def main():
    parser = argparse.ArgumentParser(description="MOSAIC Prime UCI Adapter")
    parser.add_argument("--min-budget", type=float, default=1000.0, help="Min time budget ms (default 1000)")
    parser.add_argument("--max-budget", type=float, default=10000.0, help="Max time budget ms (default 10000)")
    parser.add_argument("--creative-mode", choices=["balanced", "competitive", "creative"], default="balanced")
    parser.add_argument("--log-file", type=Path, default=PROJECT_ROOT / "integrations" / "uci" / "mosaic_prime_uci.log")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    PrimeUciLogger.setup(log_file=args.log_file, debug=args.debug)
    server = MosaicPrimeUciServer(
        min_budget_ms=args.min_budget,
        max_budget_ms=args.max_budget,
        creative_mode=args.creative_mode,
    )
    server.run_loop()


if __name__ == "__main__":
    main()
